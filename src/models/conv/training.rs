use burn::{
    backend::{BackendTypes, ops::ModuleOps},
    nn::{PaddingConfig2d, conv::Conv2d},
    tensor::{DType, Tensor, ops::ConvOptions},
};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn_wgpu::Wgpu;

type Primitive = <Wgpu as BackendTypes>::FloatTensorPrimitive;

/// Run Montgomery's FP32 spatial convolution with gradients on supported WGPU devices.
pub(super) fn forward(conv: &Conv2d, input: &Tensor<4>) -> Option<Tensor<4>> {
    if conv.kernel_size != [3, 3]
        || conv.bias.is_some()
        || conv.dilation != [1, 1]
        || !matches!(conv.stride, [1, 1] | [2, 2])
        || !matches!(conv.padding, PaddingConfig2d::Explicit(1, 1, 1, 1))
        || input.dtype() != DType::F32
    {
        return None;
    }
    let weight = conv.weight.val();
    let [outputs, inputs_per_group, _, _] = weight.dims();
    let channels = input.dims()[1];
    let dense = conv.groups == 1 && inputs_per_group == channels;
    let depthwise = conv.groups == channels && outputs == channels && inputs_per_group == 1;
    if !(dense || depthwise) {
        return None;
    }
    let (x, x_node) = input
        .clone()
        .try_into_primitive::<Autodiff<Wgpu>>()
        .ok()?
        .into_parts();
    let (w, w_node) = weight
        .try_into_primitive::<Autodiff<Wgpu>>()
        .ok()?
        .into_parts();
    let weight = Tensor::from_primitive::<Wgpu>(w.clone());
    if !super::dense_conv::supported(&weight) {
        return None;
    }
    let input = Tensor::from_primitive::<Wgpu>(x.clone());
    let bias = Tensor::zeros([outputs], &input.device());
    let output =
        super::dense_conv::prepared_conv(&input, weight, bias, conv.stride[0], false, None)?
            .try_into_primitive::<Wgpu>()
            .ok()?;
    let op = SpatialConv
        .prepare::<NoCheckpointing>([x_node, w_node])
        .compute_bound()
        .stateful();
    let output = match op {
        OpsKind::Tracked(op) => {
            let options = ConvOptions::new(conv.stride, [1; 2], conv.dilation, conv.groups);
            op.finish((x, w, options), output)
        }
        OpsKind::UnTracked(op) => op.finish(output),
    };
    Some(Tensor::from_primitive::<Autodiff<Wgpu>>(output))
}

#[derive(Debug)]
struct SpatialConv;

impl Backward<Wgpu, 2> for SpatialConv {
    type State = (Primitive, Primitive, ConvOptions<2>);

    fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _: &mut Checkpointer) {
        let [input, weight] = ops.parents;
        let (x, w, options) = ops.state;
        let grad = grads.consume::<Wgpu>(&ops.node);
        if let Some(node) = input {
            let dx = Wgpu::conv2d_x_backward(x.clone(), w.clone(), grad.clone(), options.clone());
            grads.register::<Wgpu>(node.id, dx);
        }
        if let Some(node) = weight {
            let dw = if options.groups > 1 {
                depthwise_weight_grad(&x, &grad, options.stride[0])
            } else {
                None
            }
            .unwrap_or_else(|| Wgpu::conv2d_weight_backward(x, w, grad, options));
            grads.register::<Wgpu>(node.id, dw);
        }
    }
}

fn depthwise_weight_grad(input: &Primitive, grad: &Primitive, stride: usize) -> Option<Primitive> {
    let grad = Tensor::<4>::from_primitive::<Wgpu>(grad.clone());
    let [batch, channels, height, width] = grad.dims();
    let rows = batch * height * width;
    // Sum each tap over blocks of output positions. Keep the nine-tap temporary
    // under 128 MiB and leave small or uneven reductions to Burn.
    const BLOCK: usize = 32;
    if rows < 1024
        || !rows.is_multiple_of(BLOCK)
        || rows * channels > (128 << 20) / (9 * size_of::<f32>())
    {
        return None;
    }
    let input = Tensor::<4>::from_primitive::<Wgpu>(input.clone()).permute([0, 2, 3, 1]);
    let windows = input
        .pad([(0, 0), (1, 1), (1, 1), (0, 0)], 0.)
        .unfold::<5, _>(1, 3, stride)
        .unfold::<6, _>(2, 3, stride);
    let grad = grad
        .permute([0, 2, 3, 1])
        .reshape([batch, height, width, channels, 1, 1]);
    let weight = (windows * grad)
        .reshape([rows / BLOCK, BLOCK, channels * 9])
        .sum_dim(1)
        .sum_dim(0)
        .reshape([channels, 1, 3, 3]);
    weight.try_into_primitive::<Wgpu>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{nn::conv::Conv2dConfig, tensor::TensorData};

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_training_convolution_matches_native_output_and_gradients() {
        let device = crate::default_wgpu_device().0;
        if !super::super::dense_conv::supported(&Tensor::zeros([1; 4], &device)) {
            return;
        }
        let device = device.autodiff();
        for (inputs, outputs, groups, stride, height, width) in [
            (3, 16, 1, 2, 9, 13),
            (16, 8, 1, 1, 9, 13),
            (7, 7, 7, 1, 35, 64),
            (7, 7, 7, 2, 35, 63),
            (7, 7, 7, 2, 9, 13),
        ] {
            let conv = Conv2dConfig::new([inputs, outputs], [3, 3])
                .with_groups(groups)
                .with_stride([stride; 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false)
                .init(&device);
            let samples = |shape: [usize; 4]| {
                let values = (0..shape.iter().product())
                    .map(|i: usize| (i.wrapping_mul(37) % 251) as f32 / 128. - 1.)
                    .collect();
                Tensor::<4>::from_data(TensorData::new(values, shape), &device)
            };
            let input = samples([2, height, width, inputs])
                .permute([0, 3, 1, 2])
                .require_grad();
            let reference = conv.forward(input.clone());
            let output = forward(&conv, &input).unwrap();
            let upstream = samples(reference.dims());
            let grads = (output.clone() * upstream.clone()).sum().backward();
            let native_grads = (reference.clone() * upstream).sum().backward();
            let weight = conv.weight.val();
            for (actual, expected) in [
                (output.inner(), reference.inner()),
                (
                    input.grad(&grads).unwrap(),
                    input.grad(&native_grads).unwrap(),
                ),
                (
                    weight.grad(&grads).unwrap(),
                    weight.grad(&native_grads).unwrap(),
                ),
            ] {
                let error = (actual - expected.clone()).abs().max().into_scalar::<f32>();
                let scale = expected.abs().max().into_scalar::<f32>();
                assert!(
                    error <= 1e-4 * (1.0 + scale),
                    "max error {error}, reference scale {scale}"
                );
            }
        }
    }
}
