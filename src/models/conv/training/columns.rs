//! Materialize padded 3x3 patch rows directly for the filter-gradient product.
use super::activation::channel_stats::empty;
use burn::tensor::{DType, Tensor as BurnTensor};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, Wgpu};
use cubecl::prelude::*;

#[cube(launch)]
fn gather(
    input: &Tensor<f32>,
    out: &mut Tensor<f32>,
    #[comptime] stride: usize,
    #[comptime] pad: usize,
) {
    let idx = ABSOLUTE_POS;
    if idx >= out.len() / 9 {
        terminate!();
    }
    let channels = input.shape(1);
    let channel = idx % channels;
    let pixel = idx / channels;
    let width = out.shape(2);
    let height = out.shape(1);
    let batch = pixel / (width * height);
    let y = pixel / width % height * stride;
    let x = pixel % width * stride;
    let base = batch * input.stride(0) + channel * input.stride(1);
    let start = pixel * 9 * channels + channel;
    #[unroll]
    for ky in 0..3usize {
        #[unroll]
        for kx in 0..3usize {
            let iy = y + ky;
            let ix = x + kx;
            let mut value = 0.0f32;
            if iy >= pad && iy < input.shape(2) + pad && ix > 0 && ix <= input.shape(3) {
                value = input[base + (iy - pad) * input.stride(2) + (ix - 1) * input.stride(3)];
            }
            out[start + (ky * 3 + kx) * channels] = value;
        }
    }
}

pub(super) fn matrix(
    input: &BurnTensor<4>,
    [batch, h, w]: [usize; 3],
    stride: usize,
    pad: usize,
) -> Option<BurnTensor<4>> {
    let channels = input.dims()[1];
    let elements = batch * h * w * channels;
    let x = input.clone().try_into_primitive::<Wgpu>().ok()?;
    let client = x.client.clone();
    if (elements * 36) as u64 > client.device().client().properties().memory.max_page_size {
        return None;
    }
    let id = client.create_empty_handle();
    let shape = [batch, h, w, 9 * channels];
    let inputs = [x.into_ir()];
    let output = TensorIr::uninit(id, shape.into(), DType::F32);
    let op = CustomOpIr::new("montgomery::conv_columns", &inputs, &[output]);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let x = burn_cubecl::kernel::untile(handles.get_float_tensor::<CubeBackend>(&inputs[0]));
        let result = empty(&x, shape, DType::F32);
        let dim = CubeDim::new_1d(128);
        let client = x.client.clone();
        gather::launch(
            &client,
            cubecl::calculate_cube_count_elemwise(&client, elements, dim),
            dim,
            x.into_tensor_arg(),
            result.clone().into_tensor_arg(),
            stride,
            pad,
        );
        handles.register_float_tensor::<CubeBackend>(&id, result);
        Ok(())
    });
    let y = client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .pop()?;
    Some(BurnTensor::from_primitive::<Wgpu>(y))
}
