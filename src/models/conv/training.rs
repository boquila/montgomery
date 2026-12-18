use crate::training::autodiff::{Primitive, dispatch, gradient, tracked};
use burn::{
    backend::{Dispatch, ops::ModuleOps},
    nn::{PaddingConfig2d, conv::Conv2d},
    tensor::{DType, Tensor, ops::ConvOptions},
};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, Wgpu};

pub(in crate::models) mod activation;
mod columns;
mod depthwise;
mod product;
pub(super) use activation::{batch_norm_silu, silu};

/// Run FP32 convolutions with blocked filter gradients on supported WGPU devices.
pub(super) fn forward(conv: &Conv2d, input: &Tensor<4>) -> Option<Tensor<4>> {
    if conv.bias.is_some() || conv.dilation != [1, 1] || input.dtype() != DType::F32 {
        return None;
    }
    let weight = conv.weight.val();
    let frozen = !weight.is_tracked();
    let padding = match (&conv.padding, conv.kernel_size, conv.stride) {
        (PaddingConfig2d::Explicit(1, 1, 1, 1), [3, 3], [1, 1] | [2, 2]) => (1, 1),
        (PaddingConfig2d::Explicit(0, 0, 1, 1), [3, 3], [2, 2]) if frozen => (0, 1),
        (PaddingConfig2d::Explicit(0, 0, 0, 0), [1, 1], [1, 1]) if conv.groups == 1 => (0, 0),
        _ => return None,
    };
    let [outputs, inputs_per_group, kh, kw] = weight.dims();
    if [kh, kw] != conv.kernel_size || input.device() != weight.device() {
        return None;
    }
    let [batch, channels, h, width] = input.dims();
    let dense = conv.groups == 1 && inputs_per_group == channels;
    let depthwise = conv.groups == channels && outputs == channels && inputs_per_group == 1;
    if channels == 0 || outputs == 0 || !(dense || depthwise) {
        return None;
    }
    let (x, x_node) = tracked(input.clone())?;
    if weight.dtype() != DType::F32 {
        return None;
    }
    let (w, w_node) = tracked(weight)?;
    let weight = Tensor::from_primitive::<Wgpu>(w.clone());
    let prepared = super::dense_conv::supported(&weight);
    if !prepared && !frozen {
        return None;
    }
    let options =
        ConvOptions::new_with_padding(conv.stride, [padding; 2], conv.dilation, conv.groups);
    // Use the tiled product for pointwise projections as well as frozen filters.
    let output = if prepared
        && (frozen || kh == 1)
        && channels.is_multiple_of(8)
        && outputs >= 16
        && (dense || conv.stride == [1, 1])
    {
        let out_size = |d: usize| (d + padding.0 + padding.1 - kh) / conv.stride[0] + 1;
        spatial(
            x.clone(),
            w.clone(),
            [batch, outputs, out_size(h), out_size(width)],
            options.clone(),
            false,
        )
    } else if !prepared || padding.0 == 0 || inputs_per_group == 3 {
        Wgpu::conv2d(x.clone(), w.clone(), None, options.clone())
    } else {
        let input = Tensor::from_primitive::<Wgpu>(x.clone());
        let bias = Tensor::zeros([outputs], &input.device());
        super::dense_conv::prepared_conv(&input, weight, bias, conv.stride[0], false, None)?
            .try_into_primitive::<Wgpu>()
            .ok()?
    };
    if frozen {
        // A fixed filter only needs the original input shape to propagate gradients.
        // Release the activation now instead of retaining a full tensor per layer.
        let op = FrozenConv
            .prepare::<NoCheckpointing>([x_node])
            .compute_bound()
            .stateful();
        let output = dispatch(output);
        let output = match op {
            OpsKind::Tracked(op) => op.finish((x.shape.dims(), w, options), output),
            OpsKind::UnTracked(op) => op.finish(output),
        };
        return Some(Tensor::from_primitive::<Autodiff<Dispatch>>(output));
    }
    let op = SpatialConv
        .prepare::<NoCheckpointing>([x_node, w_node])
        .compute_bound()
        .stateful();
    let output = dispatch(output);
    let output = match op {
        OpsKind::Tracked(op) => op.finish((x, w, options), output),
        OpsKind::UnTracked(op) => op.finish(output),
    };
    Some(Tensor::from_primitive::<Autodiff<Dispatch>>(output))
}

#[derive(Debug)]
struct FrozenConv;

impl Backward<Dispatch, 1> for FrozenConv {
    type State = ([usize; 4], Primitive, ConvOptions<2>);

    fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        let [Some(parent)] = ops.parents else { return };
        let (shape, w, options) = ops.state;
        let dy = gradient(grads.consume::<Dispatch>(&ops.node));
        let dx = spatial(dy, w, shape, options, true);
        grads.register::<Dispatch>(parent.id, dispatch(dx));
    }
}

fn spatial(
    input: Primitive,
    weight: Primitive,
    shape: [usize; 4],
    options: ConvOptions<2>,
    backward: bool,
) -> Primitive {
    let client = input.client.clone();
    let id = client.create_empty_handle();
    let inputs = [input.into_ir(), weight.into_ir()];
    let out = TensorIr::uninit(id, shape.into(), DType::F32);
    let name = if backward {
        "montgomery::conv_dx"
    } else {
        "montgomery::conv_forward"
    };
    let op = CustomOpIr::new(name, &inputs, &[out]);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [x, w] = inputs
            .each_ref()
            .map(|t| handles.get_float_tensor::<CubeBackend>(t));
        let result = product::launch(&x, &w, shape, &options, backward).unwrap_or_else(|| {
            if backward {
                burn_cubecl::kernel::conv::conv_data_backward(
                    x,
                    w,
                    shape.into(),
                    options.clone(),
                    Default::default(),
                )
                .expect("convolution input gradient")
            } else {
                CubeBackend::conv2d(x, w, None, options.clone())
            }
        });
        handles.register_float_tensor::<CubeBackend>(&id, result);
        Ok(())
    });
    client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .pop()
        .unwrap()
}

#[derive(Debug)]
struct SpatialConv;

impl Backward<Dispatch, 2> for SpatialConv {
    type State = (Primitive, Primitive, ConvOptions<2>);

    fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _: &mut Checkpointer) {
        let [input, weight] = ops.parents;
        let (x, w, options) = ops.state;
        let grad = gradient(grads.consume::<Dispatch>(&ops.node));
        if let (Some(input), Some(weight)) = (&input, &weight)
            && let Some([dx, dw]) = depthwise::paired_gradients(&x, &w, &grad, &options)
        {
            grads.register::<Dispatch>(input.id, dispatch(dx));
            grads.register::<Dispatch>(weight.id, dispatch(dw));
            return;
        }
        if let Some(node) = input {
            let dx = if options.groups == 1 && x.shape[1] >= 16 && grad.shape[1].is_multiple_of(8) {
                spatial(
                    grad.clone(),
                    w.clone(),
                    x.shape.dims(),
                    options.clone(),
                    true,
                )
            } else {
                Wgpu::conv2d_x_backward(x.clone(), w.clone(), grad.clone(), options.clone())
            };
            grads.register::<Dispatch>(node.id, dispatch(dx));
        }
        if let Some(node) = weight {
            let dw = depthwise::weight_grad(&x, &w, &grad, &options)
                .or_else(|| weight_grad(&x, &grad, &options))
                .unwrap_or_else(|| Wgpu::conv2d_weight_backward(x, w, grad, options));
            grads.register::<Dispatch>(node.id, dispatch(dw));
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
    if rows < 32 {
        return None;
    }
    let stride = options.stride[0];
    let [pad_y, pad_x] = options.padding_begin();
    let kernel = 2 * pad_x + 1;
    // Filter gradients add across images and output rows. Split the batch first.
    let split = || {
        let mid = batch / 2;
        if mid == 0 {
            // A single large image can exceed the workspace. Each strip owns
            // disjoint output rows but reads the full overlapping input windows.
            if height < 2 {
                return None;
            }
            let padded = if pad_y == 0 {
                input.clone()
            } else {
                input
                    .clone()
                    .pad([(0, 0), (0, 0), (pad_y, pad_y), (0, 0)], 0.)
            };
            let strip =
                ConvOptions::new(options.stride, [0, pad_x], options.dilation, options.groups);
            let part = |range: std::ops::Range<usize>| {
                let start = range.start * stride;
                let end = (range.end - 1) * stride + kernel;
                blocked_weight_grad(
                    padded.clone().slice_dim(2, start..end),
                    grad.clone().slice_dim(2, range),
                    &strip,
                    max_floats,
                )
            };
            let mid = height / 2;
            return Some(part(0..mid)? + part(mid..height)?);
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
    let weight = if options.groups > 1 {
        const BLOCK: usize = 32;
        if rows > max_floats / inputs.checked_mul(9)? {
            return split();
        }
        if !rows.is_multiple_of(BLOCK) {
            return None;
        }
        let grad = grad
            .permute([0, 2, 3, 1])
            .reshape([batch, height, width, outputs, 1, 1]);
        (windows(input, stride, pad_y) * grad)
            .reshape([rows / BLOCK, BLOCK, inputs * 9])
            .sum_dim(1)
            .sum_dim(0)
            .reshape([outputs, 1, 3, 3])
    } else {
        // Each block computes its own [output, tap × input] matrix. Bound the
        // unpacked inputs and partial matrices together before allocating either.
        let block = if rows < 1024 {
            rows
        } else {
            (128..=256).rev().find(|&size| rows.is_multiple_of(size))?
        };
        let blocks = rows / block;
        let columns = inputs.checked_mul(kernel * kernel)?;
        let matrix_rows = rows.checked_add(blocks.checked_mul(outputs)?)?;
        if matrix_rows > max_floats / columns {
            return split();
        }
        let input = if kernel == 1 {
            input
                .permute([0, 2, 3, 1])
                .reshape([blocks, block, columns])
        } else if let Some(data) = columns::matrix(&input, [batch, height, width], stride, pad_y) {
            data.reshape([blocks, block, columns])
        } else {
            windows(input, stride, pad_y)
                .permute([0, 1, 2, 4, 5, 3])
                .reshape([blocks, block, columns])
        };
        let grad = grad
            .permute([0, 2, 3, 1])
            .reshape([blocks, block, outputs])
            .transpose();
        let product = grad.matmul(input);
        if blocks == 1 {
            product
        } else {
            product.sum_dim(0)
        }
        .reshape([outputs, kernel, kernel, inputs])
        .permute([0, 3, 1, 2])
    };
    Some(weight)
}

fn windows(input: Tensor<4>, stride: usize, pad_y: usize) -> Tensor<6> {
    input
        .permute([0, 2, 3, 1])
        .pad([(0, 0), (pad_y, pad_y), (1, 1), (0, 0)], 0.)
        .unfold::<5, _>(1, 3, stride)
        .unfold::<6, _>(2, 3, stride)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{nn::conv::Conv2dConfig, tensor::TensorData};

    #[test]
    fn splitting_filter_gradients_preserves_batch_and_spatial_boundaries() {
        let device = burn::tensor::Device::flex();
        let samples = |shape: [usize; 4], period: usize| {
            let values = (0..shape.iter().product())
                .map(|i| (i % period) as f32 - (period / 2) as f32)
                .collect();
            Tensor::<4>::from_data(TensorData::new(values, shape), &device)
        };
        // Split an odd batch, then force multiple overlapping strips within one image.
        for (batch, height, width, limit) in [(5, 32, 32, 2048), (1, 65, 64, 1152)] {
            for (kernel, stride, groups) in [(1, 1, 1), (3, 1, 1), (3, 2, 1), (3, 1, 2)] {
                let inputs = 2;
                let outputs = if groups == 1 { 3 } else { inputs };
                let input = samples([batch, inputs, height * stride, width * stride], 23);
                let grad = samples([batch, outputs, height, width], 13);
                let options = ConvOptions::new([stride; 2], [kernel / 2; 2], [1; 2], groups);
                let compute =
                    |budget| blocked_weight_grad(input.clone(), grad.clone(), &options, budget);
                let budget = (limit + 8 * outputs) * inputs * kernel * kernel;
                let expected = compute(usize::MAX).unwrap().into_data();
                assert_eq!(compute(budget).unwrap().into_data(), expected);
                assert!(compute(1).is_none());
            }
        }
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_frozen_convolution_matches_native_output_and_input_gradient() {
        use super::super::ConvConfig;
        use burn::{
            module::{Module, Param},
            tensor::{Tolerance, activation::silu},
        };
        let device = crate::default_wgpu_device().0.autodiff();
        let asymmetric = PaddingConfig2d::Explicit(0, 0, 1, 1);
        for config in [
            ConvConfig::new(8, 4, 1, 1).without_act(),
            ConvConfig::new(80, 48, 1, 1).without_act(),
            ConvConfig::new(48, 80, 3, 1),
            ConvConfig::new(80, 320, 3, 1),
            ConvConfig::new(48, 192, 3, 1),
            ConvConfig::new(32, 64, 3, 2),
            ConvConfig::new(32, 48, 1, 1),
            ConvConfig::new(48, 48, 3, 1).depthwise(),
            ConvConfig::new(24, 96, 3, 2).with_padding(asymmetric.clone()),
            ConvConfig::new(4, 4, 3, 1).depthwise(),
            ConvConfig::new(4, 4, 3, 2).with_padding(asymmetric.clone()),
            ConvConfig::new(4, 4, 3, 2)
                .depthwise()
                .with_padding(asymmetric),
        ] {
            let mut layer = config.init(&device);
            let param = |v: [f32; 4]| {
                let channels = layer.bn.gamma.val().dims()[0];
                Param::from_tensor(Tensor::from_data(
                    TensorData::new(v.repeat(channels / 4), [channels]),
                    &device,
                ))
            };
            let gamma = param([0., -0.75, 1.25, 0.5]);
            layer.bn.beta = param([0.2, -1., 0.6, -0.4]);
            layer.bn.gamma = gamma;
            let layer = layer.freeze();
            let shape = [2, 16, 14, config.in_channels];
            let values = (0..shape.iter().product::<usize>())
                .map(|k| (k % 17) as f32 * 0.3 - 1.8)
                .collect();
            let x = Tensor::<4>::from_data(TensorData::new(values, shape), &device)
                .permute([0, 3, 1, 2])
                .require_grad();
            let x_ref = x.clone().detach().require_grad();
            let raw = forward(&layer.conv, &x).unwrap();
            let y = activation::frozen::forward(&layer.bn, &raw, layer.act).unwrap();
            let reference = layer.bn.forward(layer.conv.forward(x_ref.clone()));
            let reference = if layer.act {
                silu(reference)
            } else {
                reference
            };
            let tolerance = Tolerance::rel_abs(1e-4, 1e-4);
            y.to_data()
                .assert_approx_eq::<f32>(&reference.to_data(), tolerance);
            let dy = if layer.act {
                Tensor::from_data(reference.to_data(), &device)
            } else {
                y.clone().detach()
            };
            let grad = (y * dy.clone()).sum().backward();
            let grad_ref = (reference * dy).sum().backward();
            x.grad(&grad)
                .unwrap()
                .to_data()
                .assert_approx_eq::<f32>(&x_ref.grad(&grad_ref).unwrap().to_data(), tolerance);
        }
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_training_convolution_matches_native_output_and_gradients() {
        use burn::{module::Param, tensor::Device};

        let device = crate::default_wgpu_device().0;
        if !super::super::dense_conv::supported(&Tensor::zeros([1; 4], &device)) {
            return;
        }
        let device = device.autodiff();
        let cpu = Device::flex().autodiff();
        for (inputs, outputs, kernel, groups, stride, height, width) in [
            (3, 16, 3, 1, 2, 35, 63),
            (16, 32, 1, 1, 1, 24, 32),
            (16, 32, 1, 1, 1, 7, 7),
            (16, 32, 3, 1, 2, 14, 14),
            (16, 32, 3, 1, 2, 32, 64),
            (16, 32, 3, 1, 2, 35, 63),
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
            let config = Conv2dConfig::new([inputs, outputs], [kernel; 2])
                .with_groups(groups)
                .with_stride([stride; 2])
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .with_bias(false);
            let conv = config.init(&device);
            let samples = |shape: [usize; 4], device: &Device| {
                let values = (0..shape.iter().product())
                    .map(|i: usize| (i.wrapping_mul(37) % 251) as f32 / 128. - 1.)
                    .collect();
                Tensor::<4>::from_data(TensorData::new(values, shape), device)
            };
            let make_input = |device| {
                samples([2, height, width, inputs], device)
                    .permute([0, 3, 1, 2])
                    .require_grad()
            };
            let input = make_input(&device);
            let output = forward(&conv, &input).unwrap();
            let grads = (output.clone() * samples(output.dims(), &device))
                .sum()
                .backward();

            // Use the same weights on Flex so the reference has independent backward kernels.
            let mut native = config.init(&cpu);
            native.weight =
                Param::from_tensor(Tensor::from_data(conv.weight.val().to_data(), &cpu));
            let native_input = make_input(&cpu);
            let reference = native.forward(native_input.clone());
            assert_eq!(output.dims(), reference.dims());
            let native_grads = (reference.clone() * samples(reference.dims(), &cpu))
                .sum()
                .backward();
            for (actual, expected) in [
                (output.inner(), reference.inner()),
                (
                    input.grad(&grads).unwrap(),
                    native_input.grad(&native_grads).unwrap(),
                ),
                (
                    conv.weight.val().grad(&grads).unwrap(),
                    native.weight.val().grad(&native_grads).unwrap(),
                ),
            ] {
                assert_eq!(actual.dims(), expected.dims());
                let actual = Tensor::<4>::from_data(actual.into_data(), &expected.device());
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
