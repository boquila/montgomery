mod paired;
use super::{super::dense_conv::nhwc_binding, Primitive};
use burn::{
    backend::ops::ModuleOps,
    tensor::{DType, ops::ConvOptions},
};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor};
use cubecl::ir::{ElemType, FloatKind};
use cubek::convolution::{
    ConvolutionArgs, DepthwiseWeightBackwardTensors, launch_depthwise_weight_backward,
};
pub(super) use paired::gradients as paired_gradients;

/// Accumulate the nine filter gradients per channel directly from the input and upstream gradient.
pub(super) fn weight_grad(
    input: &Primitive,
    weight: &Primitive,
    grad: &Primitive,
    options: &ConvOptions<2>,
) -> Option<Primitive> {
    if options.groups == 1 {
        return None;
    }
    let [batch, _, height, width] = grad.shape.dims::<4>();
    let pixels = batch.checked_mul(height)?.checked_mul(width)?;
    let filter_bytes = weight.shape.num_elements().checked_mul(size_of::<f32>())?;
    // CubeK stores at most one partial per filter weight per 128 output pixels.
    let partial_bytes = pixels.div_ceil(128).checked_mul(filter_bytes)?;
    let client = &input.client;
    let device_limit = client.device().client().properties().memory.max_page_size;
    if pixels < 1024 || partial_bytes as u64 > device_limit.min(128 << 20) {
        return None;
    }
    let id = client.create_empty_handle();
    let inputs = [
        input.clone().into_ir(),
        weight.clone().into_ir(),
        grad.clone().into_ir(),
    ];
    let output = TensorIr::uninit(id, weight.shape.clone(), DType::F32);
    let name = if options.stride[0] == 1 {
        "montgomery::depthwise_weight_grad_s1"
    } else {
        "montgomery::depthwise_weight_grad_s2"
    };
    let op = CustomOpIr::new(name, &inputs, &[output]);
    let options = options.clone();
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [x, w, dy] = inputs
            .each_ref()
            .map(|t| handles.get_float_tensor::<CubeBackend>(t));
        let launch = || {
            let result = CubeTensor::new_contiguous(
                x.client.clone(),
                x.device.clone(),
                w.meta.shape().clone(),
                x.client.empty(filter_bytes),
                DType::F32,
            );
            launch_depthwise_weight_backward(
                &x.client,
                DepthwiseWeightBackwardTensors {
                    input: nhwc_binding(&x)?,
                    out_grad: nhwc_binding(&dy)?,
                    weight_grad: nhwc_binding(&result)?,
                },
                ConvolutionArgs {
                    stride: options.stride,
                    padding: [1; 2],
                    dilation: options.dilation,
                },
                options.groups,
                ElemType::Float(FloatKind::F32),
            )
            .ok()?;
            Some(result)
        };
        let result = launch()
            .unwrap_or_else(|| CubeBackend::conv2d_weight_backward(x, w, dy, options.clone()));
        handles.register_float_tensor::<CubeBackend>(&id, result);
        Ok(())
    });
    client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .pop()
}
