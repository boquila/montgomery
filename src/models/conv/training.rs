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

mod activation;
mod depthwise;
pub(super) use activation::{batch_norm_silu, silu};

type Primitive = <Wgpu as BackendTypes>::FloatTensorPrimitive;

/// Run FP32 convolutions with blocked filter gradients on supported WGPU devices.
pub(super) fn forward(conv: &Conv2d, input: &Tensor<4>) -> Option<Tensor<4>> {
    if conv.bias.is_some() || conv.dilation != [1, 1] || input.dtype() != DType::F32 {
        return None;
    }
    let padding = match (&conv.padding, conv.kernel_size, conv.stride) {
        (PaddingConfig2d::Explicit(1, 1, 1, 1), [3, 3], [1, 1] | [2, 2]) => 1,
        (PaddingConfig2d::Explicit(0, 0, 0, 0), [1, 1], [1, 1]) if conv.groups == 1 => 0,
        _ => return None,
    };
    let weight = conv.weight.val();
    let [outputs, inputs_per_group, kh, kw] = weight.dims();
    if [kh, kw] != conv.kernel_size || input.device() != weight.device() {
        return None;
    }
    let channels = input.dims()[1];
    let dense = conv.groups == 1 && inputs_per_group == channels;
    let depthwise = conv.groups == channels && outputs == channels && inputs_per_group == 1;
    if channels == 0 || outputs == 0 || !(dense || depthwise) {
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
    let options = ConvOptions::new(conv.stride, [padding; 2], conv.dilation, conv.groups);
    // Burn's native forward handles 1×1 projections and the three-channel stem efficiently.
    let output = if padding == 0 || inputs_per_group == 3 {
        Wgpu::conv2d(x.clone(), w.clone(), None, options.clone())
    } else {
        let input = Tensor::from_primitive::<Wgpu>(x.clone());
        let bias = Tensor::zeros([outputs], &input.device());
        super::dense_conv::prepared_conv(&input, weight, bias, conv.stride[0], false, None)?
            .try_into_primitive::<Wgpu>()
            .ok()?
    };
    let op = SpatialConv
        .prepare::<NoCheckpointing>([x_node, w_node])
        .compute_bound()
        .stateful();
    let output = match op {
        OpsKind::Tracked(op) => op.finish((x, w, options), output),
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
        if let (Some(input), Some(weight)) = (&input, &weight)
            && let Some([dx, dw]) = depthwise::paired_gradients(&x, &w, &grad, &options)
        {
            grads.register::<Wgpu>(input.id, dx);
            grads.register::<Wgpu>(weight.id, dw);
            return;
        }
        if let Some(node) = input {
            let dx = Wgpu::conv2d_x_backward(x.clone(), w.clone(), grad.clone(), options.clone());
            grads.register::<Wgpu>(node.id, dx);
        }
        if let Some(node) = weight {
            let dw = depthwise::weight_grad(&x, &w, &grad, &options)
                .or_else(|| weight_grad(&x, &grad, &options))
                .unwrap_or_else(|| Wgpu::conv2d_weight_backward(x, w, grad, options));
            grads.register::<Wgpu>(node.id, dw);
        }
    }
}

fn weight_grad(input: &Primitive, grad: &Primitive, options: &ConvOptions<2>) -> Option<Primitive> {
    const MAX_FLOATS: usize = (128 << 20) / size_of::<f32>();
    let input = Tensor::<4>::from_primitive::<Wgpu>(input.clone());
    let grad = Tensor::<4>::from_primitive::<Wgpu>(grad.clone());
    blocked_weight_grad(input, grad, options, MAX_FLOATS)?
        .try_into_primitive::<Wgpu>()
        .ok()
}

fn blocked_weight_grad(
    input: Tensor<4>,
    grad: Tensor<4>,
    options: &ConvOptions<2>,
    max_floats: usize,
) -> Option<Tensor<4>> {
    let [batch, outputs, height, width] = grad.dims();
    let inputs = input.dims()[1];
    let rows = batch.checked_mul(height)?.checked_mul(width)?;
    if rows < 1024 {
        return None;
    }
    // Filter gradients add across images. Split oversized workspaces along the batch
    // dimension so each half can use the same bounded matrix or depthwise reduction.
    let split_batch = || {
        let mid = batch / 2;
        if mid == 0 {
            return None;
        }
        let part = |range: std::ops::Range<usize>| {
            blocked_weight_grad(
                input.clone().slice_dim(0, range.clone()),
                grad.clone().slice_dim(0, range),
                options,
                max_floats,
            )
        };
        Some(part(0..mid)? + part(mid..batch)?)
    };
    let stride = options.stride[0];
    let weight = if options.groups > 1 {
        const BLOCK: usize = 32;
        if rows > max_floats / inputs.checked_mul(9)? {
            return split_batch();
        }
        if !rows.is_multiple_of(BLOCK) {
            return None;
        }
        let grad = grad
            .permute([0, 2, 3, 1])
            .reshape([batch, height, width, outputs, 1, 1]);
        (windows(input, stride) * grad)
            .reshape([rows / BLOCK, BLOCK, inputs * 9])
            .sum_dim(1)
            .sum_dim(0)
            .reshape([outputs, 1, 3, 3])
    } else {
        // Each block computes its own [output, tap × input] matrix. Bound the
        // unpacked inputs and partial matrices together before allocating either.
        let block = (128..=256).rev().find(|&size| rows.is_multiple_of(size))?;
        let blocks = rows / block;
        let kernel = 2 * options.padding_begin()[0] + 1;
        let columns = inputs.checked_mul(kernel * kernel)?;
        let matrix_rows = rows.checked_add(blocks.checked_mul(outputs)?)?;
        if matrix_rows > max_floats / columns {
            return split_batch();
        }
        let input = if kernel == 1 {
            input
                .permute([0, 2, 3, 1])
                .reshape([blocks, block, columns])
        } else {
            windows(input, stride)
                .permute([0, 1, 2, 4, 5, 3])
                .reshape([blocks, block, columns])
        };
        grad.permute([0, 2, 3, 1])
            .reshape([blocks, block, outputs])
            .transpose()
            .matmul(input)
            .sum_dim(0)
            .reshape([outputs, kernel, kernel, inputs])
            .permute([0, 3, 1, 2])
    };
    Some(weight)
}

fn windows(input: Tensor<4>, stride: usize) -> Tensor<6> {
    input
        .permute([0, 2, 3, 1])
        .pad([(0, 0), (1, 1), (1, 1), (0, 0)], 0.)
        .unfold::<5, _>(1, 3, stride)
        .unfold::<6, _>(2, 3, stride)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{nn::conv::Conv2dConfig, tensor::TensorData};

    #[test]
    fn splitting_filter_gradients_includes_every_image_of_an_odd_batch() {
        let device = burn::tensor::Device::flex();
        let samples = |shape: [usize; 4], period: usize| {
            let values = (0..shape.iter().product())
                .map(|i| (i % period) as f32 - (period / 2) as f32)
                .collect();
            Tensor::<4>::from_data(TensorData::new(values, shape), &device)
        };
        for (kernel, stride, groups) in [(1, 1, 1), (3, 2, 1), (3, 1, 2)] {
            let inputs = 2;
            let outputs = if groups == 1 { 3 } else { inputs };
            let input = samples([5, inputs, 32 * stride, 32 * stride], 23);
            let grad = samples([5, outputs, 32, 32], 13);
            let options = ConvOptions::new([stride; 2], [kernel / 2; 2], [1; 2], groups);
            let compute =
                |budget| blocked_weight_grad(input.clone(), grad.clone(), &options, budget);
            // Two images fit at a time, so the five-image batch splits twice.
            let budget = (2 * 1024 + 8 * outputs) * inputs * kernel * kernel;
            let expected = compute(usize::MAX).unwrap().into_data();
            assert_eq!(compute(budget).unwrap().into_data(), expected);
            assert!(compute(1).is_none());
        }
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_training_convolution_matches_native_output_and_gradients() {
        let device = crate::default_wgpu_device().0;
        if !super::super::dense_conv::supported(&Tensor::zeros([1; 4], &device)) {
            return;
        }
        let device = device.autodiff();
        for (inputs, outputs, kernel, groups, stride, height, width) in [
            (3, 16, 3, 1, 2, 35, 63),
            (16, 8, 3, 1, 1, 32, 32),
            (16, 8, 3, 1, 1, 28, 28),
            (7, 11, 1, 1, 1, 32, 16),
            (16, 8, 3, 1, 1, 9, 13),
            (7, 7, 3, 7, 1, 35, 64),
            (7, 7, 3, 7, 2, 35, 63),
            (7, 7, 3, 7, 2, 9, 13),
            (40, 40, 3, 40, 1, 33, 65),
            (40, 40, 3, 40, 2, 65, 63),
        ] {
            let pad = kernel / 2;
            let conv = Conv2dConfig::new([inputs, outputs], [kernel; 2])
                .with_groups(groups)
                .with_stride([stride; 2])
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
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
