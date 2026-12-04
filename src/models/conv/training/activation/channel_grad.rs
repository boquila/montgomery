use super::{BatchStats, Primitive};
use burn::tensor::{DType, Tensor as BurnTensor};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

const TILE: usize = 32;

/// Accumulate the two batch-norm parameter gradients while differentiating SiLU.
pub(super) fn backward(stats: &BatchStats, upstream: &Primitive) -> Option<[Primitive; 3]> {
    let x = BurnTensor::<4>::from_primitive::<Wgpu>(stats.input.clone());
    let [batch, channels, height, width] = x.dims();
    let spatial = height.checked_mul(width)?;
    let samples = batch.checked_mul(spatial)?;
    if samples < 1024 || channels < 4 || !x.device().supports_dtype(DType::F64) {
        return None;
    }

    let groups = batch.checked_mul(spatial.div_ceil(TILE))?;
    let lanes = groups.checked_mul(channels)?;
    let partial_bytes = lanes.checked_mul(2 * size_of::<f64>())?;
    let grad_bytes = samples
        .checked_mul(channels)?
        .checked_mul(size_of::<f32>())?;
    let client = &stats.input.client;
    let limit = client
        .device()
        .client()
        .properties()
        .memory
        .max_page_size
        .min(u32::MAX as u64);
    if grad_bytes.max(partial_bytes) as u64 > limit {
        return None;
    }

    let inv = BurnTensor::<1>::from_primitive::<Wgpu>(stats.inv_std.clone());
    let inputs = [
        stats.input.clone(),
        upstream.clone(),
        stats.mean.clone(),
        stats.inv_std.clone(),
        stats.gamma.clone(),
        stats.beta.clone(),
    ]
    .map(|t| t.into_ir());
    let partial_shape = [2, channels, groups];
    let grad_shape = [batch, height, width, channels];
    let partial_id = client.create_empty_handle();
    let grad_id = client.create_empty_handle();
    let outputs = [
        TensorIr::uninit(partial_id, partial_shape.into(), DType::F64),
        TensorIr::uninit(grad_id, grad_shape.into(), DType::F32),
    ];
    let op = CustomOpIr::new("montgomery::batch_norm_silu_grad", &inputs, &outputs);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [x, dy, mean, inv, gamma, beta] = inputs
            .each_ref()
            .map(|t| burn_cubecl::kernel::untile(handles.get_float_tensor::<CubeBackend>(t)));
        let client = &x.client;
        let partials = CubeTensor::new_contiguous(
            client.clone(),
            x.device.clone(),
            partial_shape.into(),
            client.empty(partial_bytes),
            DType::F64,
        );
        let dz = CubeTensor::new_contiguous(
            client.clone(),
            x.device.clone(),
            grad_shape.into(),
            client.empty(grad_bytes),
            DType::F32,
        );
        let linear = [&x, &dy]
            .iter()
            .all(|t| t.meta.strides()[2] == width * t.meta.strides()[3]);
        let dim = CubeDim::new_1d(128);
        channel_partials::launch(
            client,
            cubecl::calculate_cube_count_elemwise(client, lanes, dim),
            dim,
            x.clone().into_tensor_arg(),
            dy.into_tensor_arg(),
            mean.into_tensor_arg(),
            inv.into_tensor_arg(),
            gamma.into_tensor_arg(),
            beta.into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            dz.clone().into_tensor_arg(),
            linear,
        );
        handles.register_float_tensor::<CubeBackend>(&partial_id, partials);
        handles.register_float_tensor::<CubeBackend>(&grad_id, dz);
        Ok(())
    });
    let [partials, dz] = client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .try_into()
        .ok()?;
    let sums = BurnTensor::<3>::from_primitive::<Wgpu>(partials)
        .sum_dim(2)
        .reshape([2, channels]);
    // The full parameter gradient can overflow FP32 even when its per-channel mean is finite.
    let means = (sums.clone() / samples as f64).cast(DType::F32);
    let shape = [1, channels, 1, 1];
    let mean_dz = means.clone().slice_dim(0, 0..1).reshape(shape);
    let mean_dz_norm = means.slice_dim(0, 1..2).reshape(shape);
    let mean = BurnTensor::<1>::from_primitive::<Wgpu>(stats.mean.clone());
    let gamma = BurnTensor::<1>::from_primitive::<Wgpu>(stats.gamma.clone());
    let normalized = (x - mean.reshape(shape)) * inv.clone().reshape(shape);
    let dz = BurnTensor::<4>::from_primitive::<Wgpu>(dz).permute([0, 3, 1, 2]);
    let dx = (gamma * inv).reshape(shape) * (dz - mean_dz - normalized * mean_dz_norm);
    let sums = sums.cast(DType::F32);
    let dg = sums.clone().slice_dim(0, 1..2).reshape([channels]);
    let db = sums.slice_dim(0, 0..1).reshape([channels]);
    Some([
        dx.try_into_primitive::<Wgpu>().ok()?,
        dg.try_into_primitive::<Wgpu>().ok()?,
        db.try_into_primitive::<Wgpu>().ok()?,
    ])
}

#[cube]
pub(super) fn spatial_offset(t: &Tensor<f32>, flat: usize, #[comptime] linear: bool) -> usize {
    if comptime!(linear) {
        flat * t.stride(3)
    } else {
        (flat / t.shape(3)) * t.stride(2) + (flat % t.shape(3)) * t.stride(3)
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn channel_partials(
    x: &Tensor<f32>,
    dy: &Tensor<f32>,
    mean: &Tensor<f32>,
    inv: &Tensor<f32>,
    gamma: &Tensor<f32>,
    beta: &Tensor<f32>,
    partials: &mut Tensor<f64>,
    dz: &mut Tensor<f32>,
    #[comptime] linear: bool,
) {
    let idx = ABSOLUTE_POS;
    let channels = x.shape(1);
    let groups = partials.shape(2);
    let lanes = groups * channels;
    if idx >= lanes {
        terminate!();
    }
    let spatial = x.shape(2) * x.shape(3);
    let tiles = spatial.div_ceil(TILE);
    let channel = idx % channels;
    let group = idx / channels;
    let image = group / tiles;
    let start = (group % tiles) * TILE;
    let xb = image * x.stride(0) + channel * x.stride(1);
    let yb = image * dy.stride(0) + channel * dy.stride(1);
    let center = mean[channel * mean.stride(0)];
    let scale = inv[channel * inv.stride(0)];
    let weight = gamma[channel * gamma.stride(0)];
    let bias = beta[channel * beta.stride(0)];
    let mut db = 0.0f64;
    let mut dg = 0.0f64;
    for flat in start..clamp_max(start + TILE, spatial) {
        let norm = (x[xb + spatial_offset(x, flat, linear)] - center) * scale;
        let z = norm * weight + bias;
        let gate = 1.0 / (1.0 + f32::exp(-z));
        let grad = dy[yb + spatial_offset(dy, flat, linear)] * (gate + (z * gate) * (1.0 - gate));
        dz[(image * spatial + flat) * channels + channel] = grad;
        db += f64::cast_from(grad);
        dg += f64::cast_from(norm) * f64::cast_from(grad);
    }
    let out = channel * groups + group;
    partials[out] = db;
    partials[lanes + out] = dg;
}
