use super::Primitive;
use burn::tensor::{DType, Tensor as BurnTensor};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

pub(in crate::models) const LANES: usize = 128;

// A single fixed-width subgroup can reduce a channel without shared-memory barriers.
pub(in crate::models) fn reduction_lanes(x: &CubeTensor) -> usize {
    let p = x.client.properties();
    if x.meta.shape()[1] >= 128
        && x.client.name() == "wgpu<spirv>"
        && p.features.plane.contains(cubecl::ir::features::Plane::Ops)
        && p.hardware.plane_size_min == 32
        && p.hardware.plane_size_max == 32
    {
        32
    } else {
        LANES
    }
}

#[cube]
pub(in crate::models) fn channel_sum(value: f64, #[comptime] lanes: usize) -> f64 {
    if comptime!(lanes == 32) {
        plane_sum(value)
    } else {
        workgroup_sum(value)
    }
}

/// Reduce tile statistics in FP64, then normalize and apply SiLU in one pass.
pub(super) fn forward(
    x: &Primitive,
    gamma: &Primitive,
    beta: &Primitive,
    epsilon: f64,
    running: [&Primitive; 2],
    momentum: f64,
) -> Option<[Primitive; 5]> {
    let [batch, channels, height, width] = x.shape.dims();
    let spatial = height.checked_mul(width)?;
    let samples = batch.checked_mul(spatial)?;
    // Equal-sized tiles let both final reductions take an unweighted mean.
    let tile = moment_tile(spatial)?;
    if samples < 32 || channels < 4 {
        return None;
    }
    let tensor = BurnTensor::<4>::from_primitive::<Wgpu>(x.clone());
    if !tensor.device().supports_dtype(DType::F64) {
        return None;
    }
    let groups = samples / tile;
    let bytes = groups
        .checked_mul(channels)?
        .checked_mul(2 * size_of::<f64>())?;
    let client = &x.client;
    let elements = samples.checked_mul(channels)?;
    let limit = client
        .device()
        .client()
        .properties()
        .memory
        .max_page_size
        .min(u32::MAX as u64);
    if bytes.max(elements.checked_mul(size_of::<f32>())?) as u64 > limit {
        return None;
    }
    let ids = std::array::from_fn::<_, 5, _>(|_| client.create_empty_handle());
    let inputs = [x, gamma, beta, running[0], running[1]].map(|t| t.clone().into_ir());
    let outputs = [
        TensorIr::uninit(ids[0], [channels].into(), DType::F32),
        TensorIr::uninit(ids[1], [channels].into(), DType::F32),
        TensorIr::uninit(ids[2], [channels].into(), DType::F32),
        TensorIr::uninit(ids[3], x.shape.clone(), DType::F32),
        TensorIr::uninit(ids[4], [channels].into(), DType::F32),
    ];
    let op = CustomOpIr::new("montgomery::batch_norm_silu", &inputs, &outputs);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [x, gamma, beta, old_mean, old_var] = inputs
            .each_ref()
            .map(|t| burn_cubecl::kernel::untile(handles.get_float_tensor::<CubeBackend>(t)));
        let client = &x.client;
        let partials = partial_moments(&x, tile);
        let [mean, updated_var, inv, updated_mean] =
            std::array::from_fn(|_| empty(&x, [channels], DType::F32));
        let dim = CubeDim::new_1d(LANES as u32);
        let lanes = reduction_lanes(&x);
        let reduce = CubeDim::new_1d(lanes as u32);
        finish_moments::launch(
            client,
            cubecl::calculate_cube_count_elemwise(client, channels * lanes, reduce),
            reduce,
            partials.into_tensor_arg(),
            mean.clone().into_tensor_arg(),
            updated_var.clone().into_tensor_arg(),
            updated_mean.clone().into_tensor_arg(),
            old_mean.into_tensor_arg(),
            old_var.into_tensor_arg(),
            inv.clone().into_tensor_arg(),
            epsilon as f32,
            (1. - momentum) as f32,
            momentum as f32,
            lanes,
        );
        let channels_last = x.meta.strides()[1] == 1;
        let y = empty(
            &x,
            if channels_last {
                [batch, height, width, channels]
            } else {
                [batch, channels, height, width]
            },
            DType::F32,
        );
        let packed = packed_channels(&x) && packed_parameter(&gamma) && packed_parameter(&beta);
        if packed {
            normalize_packed::launch(
                client,
                cubecl::calculate_cube_count_elemwise(client, elements / 4, dim),
                dim,
                x.clone().into_tensor_arg(),
                mean.clone().into_tensor_arg(),
                inv.clone().into_tensor_arg(),
                gamma.into_tensor_arg(),
                beta.into_tensor_arg(),
                y.clone().into_tensor_arg(),
            );
        } else {
            normalize_silu::launch(
                client,
                cubecl::calculate_cube_count_elemwise(client, elements, dim),
                dim,
                x.clone().into_tensor_arg(),
                mean.clone().into_tensor_arg(),
                inv.clone().into_tensor_arg(),
                gamma.into_tensor_arg(),
                beta.into_tensor_arg(),
                y.clone().into_tensor_arg(),
                channels_last,
            );
        }
        let y = if channels_last {
            burn_cubecl::ops::permute_nhwc_to_nchw(y)
        } else {
            y
        };
        for (id, value) in ids.iter().zip([mean, updated_var, inv, y, updated_mean]) {
            handles.register_float_tensor::<CubeBackend>(id, value);
        }
        Ok(())
    });
    client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .try_into()
        .ok()
}

pub(in crate::models) fn moment_tile(spatial: usize) -> Option<usize> {
    [32, 16, 7, 4]
        .into_iter()
        .find(|t| spatial.is_multiple_of(*t))
}

/// Shared by training normalization and inversion. The tile must divide each image.
pub(in crate::models) fn partial_moments(x: &CubeTensor, tile: usize) -> CubeTensor {
    let [batch, channels, height, width] = x.meta.shape().dims();
    let groups = batch * height * width / tile;
    let shape = [2, channels, groups];
    let client = &x.client;
    let partials = empty(x, shape, DType::F64);
    let dim = CubeDim::new_1d(LANES as u32);
    if packed_channels(x) {
        packed_moments::launch(
            client,
            cubecl::calculate_cube_count_elemwise(client, channels * groups / 4, dim),
            dim,
            x.clone().into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            tile,
        );
    } else {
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
    }
    partials
}

// All normalization kernels write one NHWC element for the same element
// they just read. Only a uniquely owned, tightly packed gradient can alias it.
pub(super) fn nhwc_output(
    x: &CubeTensor,
    reuse: Option<(&CubeTensor, usize)>,
) -> (CubeTensor, TensorArg) {
    if let Some((dy, index)) = reuse
        && packed_channels(dy)
        && dy.can_mut()
    {
        let out = burn_cubecl::ops::permute(dy.clone(), &[0, 2, 3, 1]);
        return (out, dy.as_tensor_alias(index));
    }
    let [batch, channels, height, width] = x.meta.shape().dims();
    let out = empty(x, [batch, height, width, channels], DType::F32);
    (out.clone(), out.into_tensor_arg())
}

pub(in crate::models) fn packed_channels(x: &CubeTensor) -> bool {
    let [_, channels, height, width] = x.meta.shape().dims();
    channels.is_multiple_of(4)
        && quad_aligned(x)
        && **x.meta.strides() == [height * width * channels, 1, width * channels, channels]
}

fn quad_aligned(tensor: &CubeTensor) -> bool {
    tensor
        .handle
        .offset_start
        .unwrap_or(0)
        .is_multiple_of(4 * size_of::<f32>() as u64)
}

pub(in crate::models::conv::training) fn packed_parameter(tensor: &CubeTensor) -> bool {
    tensor.is_contiguous() && quad_aligned(tensor)
}

pub(super) type WideQuad = Vector<f64, Const<4>>;
pub(super) type Quad = Vector<f32, Const<4>>;

#[cube(launch)]
fn normalize_packed(
    x: &Tensor<Quad>,
    mean: &Tensor<Quad>,
    inv: &Tensor<Quad>,
    gamma: &Tensor<Quad>,
    beta: &Tensor<Quad>,
    y: &mut Tensor<Quad>,
) {
    let p = ABSOLUTE_POS;
    if p >= y.len() {
        terminate!();
    }
    let c = p % mean.len();
    let z = (x[p] - mean[c]) * inv[c] * gamma[c] + beta[c];
    y[p] = z * (Quad::one() / (Quad::one() + Quad::exp(-z)));
}

pub(in crate::models) fn empty<const D: usize>(
    x: &CubeTensor,
    shape: [usize; D],
    dtype: DType,
) -> CubeTensor {
    CubeTensor::new_contiguous(
        x.client.clone(),
        x.device.clone(),
        shape.into(),
        x.client
            .empty(shape.iter().product::<usize>() * dtype.size()),
        dtype,
    )
}

#[cube]
pub(super) fn spatial_offset(t: &Tensor<f32>, flat: usize, #[comptime] linear: bool) -> usize {
    if comptime!(linear) {
        flat * t.stride(3)
    } else {
        (flat / t.shape(3)) * t.stride(2) + (flat % t.shape(3)) * t.stride(3)
    }
}

#[cube]
pub(in crate::models) fn pixel(
    x: &Tensor<f32>,
    pos: usize,
    #[comptime] channels_last: bool,
) -> (usize, usize) {
    let spatial = x.shape(2) * x.shape(3);
    let channels = x.shape(1);
    let n = pos / (channels * spatial);
    let (c, flat) = if comptime!(channels_last) {
        (pos % channels, pos / channels % spatial)
    } else {
        (pos / spatial % channels, pos % spatial)
    };
    (
        c,
        n * x.stride(0)
            + c * x.stride(1)
            + flat / x.shape(3) * x.stride(2)
            + flat % x.shape(3) * x.stride(3),
    )
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn normalize_silu(
    x: &Tensor<f32>,
    mean: &Tensor<f32>,
    inv: &Tensor<f32>,
    gamma: &Tensor<f32>,
    beta: &Tensor<f32>,
    y: &mut Tensor<f32>,
    #[comptime] channels_last: bool,
) {
    let pos = ABSOLUTE_POS;
    if pos >= y.len() {
        terminate!();
    }
    let (c, offset) = pixel(x, pos, channels_last);
    let z = (x[offset] - mean[c]) * inv[c] * gamma[c * gamma.stride(0)] + beta[c * beta.stride(0)];
    y[pos] = z * (1.0 / (1.0 + f32::exp(-z)));
}

#[cube]
pub(in crate::models) fn workgroup_sum(value: f64) -> f64 {
    let lane = UNIT_POS as usize;
    let mut shared = Shared::<[f64]>::new_slice(LANES);
    shared[lane] = value;
    sync_cube();
    #[unroll]
    for level in 0..comptime!(LANES.ilog2() as usize) {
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

#[cube]
pub(in crate::models) fn channel_moments(
    partials: &Tensor<f64>,
    channel: usize,
    #[comptime] lanes: usize,
) -> (f32, f32) {
    let channels = partials.shape(1);
    let groups = partials.shape(2);
    let base = channel * groups;
    let mut sum = 0.0f64;
    let mut group = UNIT_POS as usize;
    while group < groups {
        sum += partials[base + group];
        group += lanes;
    }
    let center = f32::cast_from(channel_sum(sum, lanes) / groups as f64);
    // Variance is centered on the rounded mean actually used by normalization.
    let mut sum = 0.0f64;
    let mut group = UNIT_POS as usize;
    while group < groups {
        let delta = partials[base + group] - f64::cast_from(center);
        sum += partials[channels * groups + base + group] + delta * delta;
        group += lanes;
    }
    let var = f32::cast_from(channel_sum(sum, lanes) / groups as f64);
    (center, var)
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn finish_moments(
    partials: &Tensor<f64>,
    mean: &mut Tensor<f32>,
    updated_var: &mut Tensor<f32>,
    updated_mean: &mut Tensor<f32>,
    old_mean: &Tensor<f32>,
    old_var: &Tensor<f32>,
    inv: &mut Tensor<f32>,
    epsilon: f32,
    keep: f32,
    incoming: f32,
    #[comptime] lanes: usize,
) {
    let channel = CUBE_POS;
    let channels = mean.len();
    if channel >= channels {
        terminate!();
    }
    let (center, var) = channel_moments(partials, channel, lanes);
    if UNIT_POS == 0 {
        mean[channel] = center;
        updated_mean[channel] = old_mean[channel * old_mean.stride(0)] * keep + center * incoming;
        updated_var[channel] = old_var[channel * old_var.stride(0)] * keep + var * incoming;
        inv[channel] = 1.0 / f32::sqrt(var + epsilon);
    }
}

// Four adjacent channels share one vector load at each spatial position.
#[cube(launch)]
fn packed_moments(x: &Tensor<Quad>, output: &mut Tensor<f64>, #[comptime] tile: usize) {
    let pos = ABSOLUTE_POS;
    let channels = output.shape(1) / 4;
    let groups = output.shape(2);
    if pos >= groups * channels {
        terminate!();
    }
    let c = pos % channels;
    let group = pos / channels;
    let spatial = x.shape(2) * x.shape(3);
    let per_image = spatial / tile;
    let start = (group / per_image * spatial + group % per_image) * channels + c;
    let origin = WideQuad::cast_from(x[start]);
    let mut sum = WideQuad::new(0.0);
    let mut squares = WideQuad::new(0.0);
    #[unroll]
    for i in 1..tile {
        let delta = WideQuad::cast_from(x[start + i * per_image * channels]) - origin;
        sum += delta;
        squares += delta * delta;
    }
    let shift = sum / WideQuad::new(tile as f64);
    let center = origin + shift;
    let variance = squares / WideQuad::new(tile as f64) - shift * shift;
    #[unroll]
    for lane in 0..4usize {
        let base = (4 * c + lane) * groups + group;
        output[base] = center.extract(lane);
        output[4 * channels * groups + base] = variance.extract(lane);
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
