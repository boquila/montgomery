use super::{
    BatchStats, Primitive,
    channel_stats::{
        LANES, Quad, WideQuad, channel_sum, empty, nhwc_output, packed_channels, packed_parameter,
        pixel, reduction_lanes, spatial_offset,
    },
};
use burn::tensor::{DType, Tensor as BurnTensor};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, Wgpu};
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
    let ids = std::array::from_fn::<_, 3, _>(|_| client.create_empty_handle());
    let outputs = [
        TensorIr::uninit(ids[0], stats.input.shape.clone(), DType::F32),
        TensorIr::uninit(ids[1], [channels].into(), DType::F32),
        TensorIr::uninit(ids[2], [channels].into(), DType::F32),
    ];
    let op = CustomOpIr::new("montgomery::batch_norm_silu_grad", &inputs, &outputs);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [x, dy, mean, inv, gamma, beta] = inputs
            .each_ref()
            .map(|t| burn_cubecl::kernel::untile(handles.get_float_tensor::<CubeBackend>(t)));
        let client = &x.client;
        let partials = empty(&x, partial_shape, DType::F64);
        let (dz, out) = nhwc_output(&x, Some((&dy, 1)));
        let linear = [&x, &dy]
            .iter()
            .all(|t| t.meta.strides()[2] == width * t.meta.strides()[3]);
        let dim = CubeDim::new_1d(LANES as u32);
        if spatial.is_multiple_of(TILE)
            && packed_channels(&x)
            && packed_channels(&dy)
            && packed_parameter(&gamma)
            && packed_parameter(&beta)
        {
            packed_partials::launch(
                client,
                cubecl::calculate_cube_count_elemwise(client, lanes / 4, dim),
                dim,
                x.clone().into_tensor_arg(),
                dy.into_tensor_arg(),
                mean.clone().into_tensor_arg(),
                inv.clone().into_tensor_arg(),
                gamma.clone().into_tensor_arg(),
                beta.into_tensor_arg(),
                partials.clone().into_tensor_arg(),
                out,
            );
        } else {
            channel_partials::launch(
                client,
                cubecl::calculate_cube_count_elemwise(client, lanes, dim),
                dim,
                x.clone().into_tensor_arg(),
                dy.into_tensor_arg(),
                mean.clone().into_tensor_arg(),
                inv.clone().into_tensor_arg(),
                gamma.clone().into_tensor_arg(),
                beta.into_tensor_arg(),
                partials.clone().into_tensor_arg(),
                out,
                linear,
            );
        }
        let means = empty(&x, [2, channels], DType::F32);
        let dg = empty(&x, [channels], DType::F32);
        let db = empty(&x, [channels], DType::F32);
        let units = reduction_lanes(&x);
        let reduce = CubeDim::new_1d(units as u32);
        finish_partials::launch(
            client,
            cubecl::calculate_cube_count_elemwise(client, channels * units, reduce),
            reduce,
            partials.into_tensor_arg(),
            means.clone().into_tensor_arg(),
            dg.clone().into_tensor_arg(),
            db.clone().into_tensor_arg(),
            samples as f64,
            units,
        );
        if packed_channels(&x) && packed_parameter(&gamma) {
            input_packed::launch(
                client,
                cubecl::calculate_cube_count_elemwise(client, samples * channels / 4, dim),
                dim,
                x.clone().into_tensor_arg(),
                mean.into_tensor_arg(),
                inv.into_tensor_arg(),
                gamma.into_tensor_arg(),
                means.into_tensor_arg(),
                dz.clone().into_tensor_arg(),
            );
        } else {
            input_grad::launch(
                client,
                cubecl::calculate_cube_count_elemwise(client, samples * channels, dim),
                dim,
                x.clone().into_tensor_arg(),
                mean.into_tensor_arg(),
                inv.into_tensor_arg(),
                gamma.into_tensor_arg(),
                means.into_tensor_arg(),
                dz.clone().into_tensor_arg(),
            );
        }
        let dx = burn_cubecl::ops::permute(dz, &[0, 3, 1, 2]);
        for (id, value) in ids.iter().zip([dx, dg, db]) {
            handles.register_float_tensor::<CubeBackend>(id, value);
        }
        Ok(())
    });
    client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .try_into()
        .ok()
}

#[cube(launch)]
fn finish_partials(
    partials: &Tensor<f64>,
    means: &mut Tensor<f32>,
    dg: &mut Tensor<f32>,
    db: &mut Tensor<f32>,
    samples: f64,
    #[comptime] units: usize,
) {
    let c = CUBE_POS;
    let channels = partials.shape(1);
    if c >= channels {
        terminate!();
    }
    let groups = partials.shape(2);
    let mut group = UNIT_POS as usize;
    let mut bias = 0.0f64;
    let mut scale = 0.0f64;
    while group < groups {
        bias += partials[c * groups + group];
        scale += partials[(channels + c) * groups + group];
        group += units;
    }
    let bias = channel_sum(bias, units);
    let scale = channel_sum(scale, units);
    if UNIT_POS == 0 {
        // Divide before narrowing. A finite mean may have an overflowing FP32 sum.
        means[c] = f32::cast_from(bias / samples);
        means[channels + c] = f32::cast_from(scale / samples);
        dg[c] = f32::cast_from(scale);
        db[c] = f32::cast_from(bias);
    }
}

#[cube(launch)]
fn input_packed(
    x: &Tensor<Quad>,
    mean: &Tensor<Quad>,
    inv: &Tensor<Quad>,
    gamma: &Tensor<Quad>,
    means: &Tensor<Quad>,
    dz: &mut Tensor<Quad>,
) {
    let p = ABSOLUTE_POS;
    if p >= dz.len() {
        terminate!();
    }
    let channels = mean.len();
    let c = p % channels;
    let scale = inv[c];
    let norm = (x[p] - mean[c]) * scale;
    dz[p] = (gamma[c] * scale) * (dz[p] - means[c] - norm * means[channels + c]);
}

#[cube(launch)]
fn input_grad(
    x: &Tensor<f32>,
    mean: &Tensor<f32>,
    inv: &Tensor<f32>,
    gamma: &Tensor<f32>,
    means: &Tensor<f32>,
    dz: &mut Tensor<f32>,
) {
    let pos = ABSOLUTE_POS;
    if pos >= dz.len() {
        terminate!();
    }
    let (c, offset) = pixel(x, pos, true);
    let scale = inv[c * inv.stride(0)];
    let norm = (x[offset] - mean[c * mean.stride(0)]) * scale;
    dz[pos] =
        (gamma[c * gamma.stride(0)] * scale) * (dz[pos] - means[c] - norm * means[x.shape(1) + c]);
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

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn packed_partials(
    x: &Tensor<Quad>,
    dy: &Tensor<Quad>,
    mean: &Tensor<Quad>,
    inv: &Tensor<Quad>,
    gamma: &Tensor<Quad>,
    beta: &Tensor<Quad>,
    partials: &mut Tensor<f64>,
    dz: &mut Tensor<Quad>,
) {
    let idx = ABSOLUTE_POS;
    let channels = mean.len();
    let groups = partials.shape(2);
    if idx >= channels * groups {
        terminate!();
    }
    let c = idx % channels;
    let group = idx / channels;
    let spatial = x.shape(2) * x.shape(3);
    let per_image = spatial / TILE;
    let start = (group / per_image * spatial + group % per_image) * channels + c;
    let mut db = WideQuad::new(0.0);
    let mut dg = WideQuad::new(0.0);
    #[unroll]
    for i in 0..TILE {
        let p = start + i * per_image * channels;
        let norm = (x[p] - mean[c]) * inv[c];
        let z = norm * gamma[c] + beta[c];
        let gate = Quad::one() / (Quad::one() + Quad::exp(-z));
        let grad = dy[p] * (gate + (z * gate) * (Quad::one() - gate));
        dz[p] = grad;
        db += WideQuad::cast_from(grad);
        dg += WideQuad::cast_from(norm) * WideQuad::cast_from(grad);
    }
    #[unroll]
    for lane in 0..4usize {
        let base = (4 * c + lane) * groups + group;
        partials[base] = db.extract(lane);
        partials[4 * channels * groups + base] = dg.extract(lane);
    }
}
