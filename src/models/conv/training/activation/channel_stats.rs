use super::{Primitive, channel_grad::spatial_offset};
use burn::tensor::{DType, Tensor as BurnTensor};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

const LANES: usize = 128;

/// Read each activation once. Only the tile means and variances need a second reduction.
pub(super) fn moments(x: &Primitive) -> Option<(Primitive, Primitive)> {
    let [batch, channels, height, width] = x.shape.dims();
    let spatial = height.checked_mul(width)?;
    let samples = batch.checked_mul(spatial)?;
    // Equal-sized tiles let both final reductions take an unweighted mean.
    let tile = if spatial.is_multiple_of(32) { 32 } else { 16 };
    if samples < 1024 || channels < 4 || !spatial.is_multiple_of(tile) {
        return None;
    }
    let tensor = BurnTensor::<4>::from_primitive::<Wgpu>(x.clone());
    if !tensor.device().supports_dtype(DType::F64) {
        return None;
    }
    let groups = samples / tile;
    let shape = [2, channels, groups];
    let bytes = groups
        .checked_mul(channels)?
        .checked_mul(2 * size_of::<f64>())?;
    let client = &x.client;
    if bytes as u64
        > client
            .device()
            .client()
            .properties()
            .memory
            .max_page_size
            .min(u32::MAX as u64)
    {
        return None;
    }
    let ids = [client.create_empty_handle(), client.create_empty_handle()];
    let input = x.clone().into_ir();
    let outputs = ids.map(|id| TensorIr::uninit(id, [channels].into(), DType::F32));
    let op = CustomOpIr::new(
        "montgomery::channel_moments",
        std::slice::from_ref(&input),
        &outputs,
    );
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let x = burn_cubecl::kernel::untile(handles.get_float_tensor::<CubeBackend>(&input));
        let client = &x.client;
        let partials = CubeTensor::new_contiguous(
            client.clone(),
            x.device.clone(),
            shape.into(),
            client.empty(bytes),
            DType::F64,
        );
        let dim = CubeDim::new_1d(LANES as u32);
        tile_moments::launch(
            client,
            cubecl::calculate_cube_count_elemwise(client, groups * channels, dim),
            dim,
            x.clone().into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            tile,
            x.meta.strides()[1] == 1,
            x.meta.strides()[2] == width * x.meta.strides()[3],
        );
        let [mean, variance] = ids.map(|_| {
            CubeTensor::new_contiguous(
                client.clone(),
                x.device.clone(),
                [channels].into(),
                client.empty(channels * size_of::<f32>()),
                DType::F32,
            )
        });
        finish_moments::launch(
            client,
            cubecl::calculate_cube_count_elemwise(client, channels * LANES, dim),
            dim,
            partials.into_tensor_arg(),
            mean.clone().into_tensor_arg(),
            variance.clone().into_tensor_arg(),
        );
        handles.register_float_tensor::<CubeBackend>(&ids[0], mean);
        handles.register_float_tensor::<CubeBackend>(&ids[1], variance);
        Ok(())
    });
    let [mean, variance] = client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .try_into()
        .ok()?;
    Some((mean, variance))
}

#[cube]
fn workgroup_sum(value: f64) -> f64 {
    let lane = UNIT_POS as usize;
    let mut shared = Shared::<[f64]>::new_slice(LANES);
    shared[lane] = value;
    sync_cube();
    #[unroll]
    for level in 0..7usize {
        let half = LANES >> (level + 1);
        if lane < half {
            let left = shared[lane];
            let right = shared[lane + half];
            shared[lane] = left + right;
        }
        sync_cube();
    }
    let sum = shared[0];
    sync_cube();
    sum
}

#[cube(launch)]
fn finish_moments(partials: &Tensor<f64>, mean: &mut Tensor<f32>, variance: &mut Tensor<f32>) {
    let channel = CUBE_POS;
    let channels = mean.len();
    if channel >= channels {
        terminate!();
    }
    let groups = partials.shape(2);
    let base = channel * groups;
    let mut sum = 0.0f64;
    let mut group = UNIT_POS as usize;
    while group < groups {
        sum += partials[base + group];
        group += LANES;
    }
    let center = f32::cast_from(workgroup_sum(sum) / groups as f64);
    // Variance is centered on the rounded mean actually used by normalization.
    let mut sum = 0.0f64;
    let mut group = UNIT_POS as usize;
    while group < groups {
        let delta = partials[base + group] - f64::cast_from(center);
        sum += partials[channels * groups + base + group] + delta * delta;
        group += LANES;
    }
    let var = f32::cast_from(workgroup_sum(sum) / groups as f64);
    if UNIT_POS == 0 {
        mean[channel] = center;
        variance[channel] = var;
    }
}

#[cube(launch)]
fn tile_moments(
    x: &Tensor<f32>,
    output: &mut Tensor<f64>,
    #[comptime] tile: usize,
    #[comptime] channels_last: bool,
    #[comptime] linear_spatial: bool,
) {
    let pos = ABSOLUTE_POS;
    let channels = output.shape(1);
    let groups = output.shape(2);
    if pos >= groups * channels {
        terminate!();
    }
    let (channel, group) = if comptime!(channels_last) {
        (pos % channels, pos / channels)
    } else {
        (pos / groups, pos % groups)
    };
    let per_image = x.shape(2) * x.shape(3) / tile;
    let base = group / per_image * x.stride(0) + channel * x.stride(1);
    let first = group % per_image;
    let mut origin = 0.0f64;
    let mut sum = 0.0f64;
    let mut squares = 0.0f64;
    #[unroll]
    for i in 0..tile {
        let flat = first + i * per_image;
        let offset = spatial_offset(x, flat, linear_spatial);
        let value = f64::cast_from(x[base + offset]);
        if i == 0 {
            origin = value;
        }
        let delta = value - origin;
        sum += delta;
        squares += delta * delta;
    }
    let shift = sum / tile as f64;
    let out = channel * groups + group;
    output[out] = origin + shift;
    output[channels * groups + out] = squares / tile as f64 - shift * shift;
}
