use super::{
    ConvOptions, CubeBackend, CubeTensor, CustomOpIr, DType, HandleContainer, OperationFn,
    OperationIr, Primitive, StreamId, TensorIr,
};
use burn::backend::ops::FloatTensorOps;
use cubecl::prelude::*;

const STRIP: usize = 16;

#[cube]
fn padded_gradient(dy: &Tensor<f32>, base: usize, row: usize, col: usize) -> f32 {
    if row > 0 && row <= dy.shape(2) && col > 0 && col <= dy.shape(3) {
        dy[base + (row - 1) * dy.stride(2) + (col - 1) * dy.stride(3)]
    } else {
        0.0f32
    }
}

// Each input pixel contributes to the same nine upstream pixels for both derivatives.
#[cube(launch)]
fn depthwise_grad(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    dy: &Tensor<f32>,
    dx: &mut Tensor<f32>,
    partial: &mut Tensor<f32>,
) {
    let idx = ABSOLUTE_POS;
    let channels = x.shape(1);
    let tile = idx / channels;
    if tile >= partial.shape(0) {
        terminate!();
    }
    let c = idx % channels;
    let width = x.shape(3);
    let height = x.shape(2);
    let tiles = width.div_ceil(STRIP);
    let left = tile % tiles * STRIP;
    let row = tile / tiles % height;
    let image = tile / (tiles * height);
    let mut previous = Array::<f32>::new(3usize);
    let mut current = Array::<f32>::new(3usize);
    let mut sums = Array::<f32>::new(9usize);
    let mut weight = Array::<f32>::new(9usize);
    let grad_base = image * dy.stride(0) + c * dy.stride(1);
    let input_base = image * x.stride(0) + c * x.stride(1) + row * x.stride(2);
    #[unroll]
    for ky in 0..3usize {
        previous[ky] = padded_gradient(dy, grad_base, row + ky, left);
        current[ky] = padded_gradient(dy, grad_base, row + ky, left + 1);
        #[unroll]
        for kx in 0..3usize {
            sums[ky * 3 + kx] = 0.0;
            weight[ky * 3 + kx] =
                w[c * w.stride(0) + (2 - ky) * w.stride(2) + (2 - kx) * w.stride(3)];
        }
    }
    for col in left..clamp_max(width, left + STRIP) {
        let input = x[input_base + col * x.stride(3)];
        let mut input_grad = 0.0;
        #[unroll]
        for ky in 0..3usize {
            let right = padded_gradient(dy, grad_base, row + ky, col + 2);
            let left_grad = previous[ky];
            let middle_grad = current[ky];
            let i = ky * 3;
            sums[i] += input * left_grad;
            sums[i + 1] += input * middle_grad;
            sums[i + 2] += input * right;
            input_grad += weight[i] * left_grad;
            input_grad += weight[i + 1] * middle_grad;
            input_grad += weight[i + 2] * right;
            previous[ky] = middle_grad;
            current[ky] = right;
        }
        dx[((image * height + row) * width + col) * channels + c] = input_grad;
    }
    #[unroll]
    for k in 0..9usize {
        partial[(tile * 9 + 8 - k) * channels + c] = sums[k];
    }
}

pub(in crate::models::conv::training) fn gradients(
    x: &Primitive,
    w: &Primitive,
    dy: &Primitive,
    options: &ConvOptions<2>,
) -> Option<[Primitive; 2]> {
    let [batch, channels, height, width] = x.shape.dims::<4>();
    if options.stride != [1, 1] || options.groups <= 1 || dy.shape != x.shape {
        return None;
    }
    let tiles = batch
        .checked_mul(height)?
        .checked_mul(width.div_ceil(STRIP))?;
    let partials = tiles.checked_mul(channels)?.checked_mul(9)?;
    let elements = x.shape.num_elements();
    let client = &x.client;
    let limit = client
        .device()
        .client()
        .properties()
        .memory
        .max_page_size
        .min(u32::MAX as u64);
    if elements < 16384
        || partials.checked_mul(4)? > 128 << 20
        || elements.max(partials) as u64 > limit / 4
    {
        return None;
    }
    let inputs = [x, w, dy].map(|t| t.clone().into_ir());
    let outputs =
        [x, w].map(|t| TensorIr::uninit(client.create_empty_handle(), t.shape.clone(), DType::F32));
    let op = CustomOpIr::new("montgomery::depthwise_grad", &inputs, &outputs);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [x, w, dy] = inputs
            .each_ref()
            .map(|t| burn_cubecl::kernel::untile(handles.get_float_tensor::<CubeBackend>(t)));
        let client = x.client.clone();
        let dx = CubeTensor::new_contiguous(
            client.clone(),
            x.device.clone(),
            [batch, height, width, channels].into(),
            client.empty(elements * 4),
            DType::F32,
        );
        let work = CubeTensor::new_contiguous(
            client.clone(),
            x.device.clone(),
            [tiles, 9, channels].into(),
            client.empty(partials * 4),
            DType::F32,
        );
        let dim = CubeDim::new_1d(64);
        depthwise_grad::launch(
            &client,
            cubecl::calculate_cube_count_elemwise(&client, tiles * channels, dim),
            dim,
            x.into_tensor_arg(),
            w.into_tensor_arg(),
            dy.into_tensor_arg(),
            dx.clone().into_tensor_arg(),
            work.clone().into_tensor_arg(),
        );
        let dw = CubeBackend::float_reshape(
            CubeBackend::float_sum_dim(work, 0),
            [3, 3, channels, 1].into(),
        );
        handles.register_float_tensor::<CubeBackend>(
            &outputs[0].id,
            burn_cubecl::ops::permute_nhwc_to_nchw(dx),
        );
        handles.register_float_tensor::<CubeBackend>(
            &outputs[1].id,
            burn_cubecl::ops::permute(dw, &[2, 3, 0, 1]),
        );
        Ok(())
    });
    client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .try_into()
        .ok()
}
