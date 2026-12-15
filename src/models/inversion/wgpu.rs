//! Differentiate the two per-layer L2 distances without retaining a transposed
//! copy of the input, centered pixels, or a graph of reductions and broadcasts.
use crate::models::conv::training::activation::channel_stats::{
    LANES, channel_moments, channel_sum, empty, moment_tile, packed_channels, pixel,
    reduction_lanes,
};
use burn::{
    backend::BackendTypes,
    tensor::{DType, Tensor as BurnTensor},
};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, Wgpu};
use cubecl::prelude::*;

type Primitive = <Wgpu as BackendTypes>::FloatTensorPrimitive;

pub(in crate::models) fn normalize(
    tensors: &[Primitive; 5],
    input: &BurnTensor<4>,
    epsilon: f32,
    activate: bool,
) -> Option<(Primitive, Primitive)> {
    if !super::FEATURES.with_borrow(Option::is_some) || !input.device().supports_dtype(DType::F64) {
        return None;
    }
    let x = &tensors[0];
    let [batch, channels, height, width] = input.dims();
    let spatial = height.checked_mul(width)?;
    let samples = batch.checked_mul(spatial)?;
    let tile = if samples.is_multiple_of(28) {
        28
    } else if samples.is_multiple_of(14) {
        14
    } else {
        moment_tile(samples).unwrap_or(1)
    };
    let bytes = samples
        .checked_mul(channels)?
        .checked_mul(4.max(16 / tile))?;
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
    let inputs = tensors.clone().map(|t| t.into_ir());
    let outputs = [
        TensorIr::uninit(client.create_empty_handle(), x.shape.clone(), DType::F32),
        TensorIr::uninit(
            client.create_empty_handle(),
            [3, channels].into(),
            DType::F32,
        ),
    ];
    let op = CustomOpIr::new("montgomery::feature_norm", &inputs, &outputs);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [x, rm, rv, gamma, beta] = inputs
            .each_ref()
            .map(|t| burn_cubecl::kernel::untile(handles.get_float_tensor::<CubeBackend>(t)));
        let blocks = samples / tile;
        let partials = empty(&x, [2, channels, blocks], DType::F64);
        let y = empty(&x, [batch, height, width, channels], DType::F32);
        let dim = CubeDim::new_1d(LANES as u32);
        features::launch(
            &x.client,
            cubecl::calculate_cube_count_elemwise(&x.client, blocks * channels, dim),
            dim,
            x.clone().into_tensor_arg(),
            rm.clone().into_tensor_arg(),
            rv.clone().into_tensor_arg(),
            gamma.into_tensor_arg(),
            beta.into_tensor_arg(),
            y.clone().into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            epsilon,
            tile,
            activate,
            packed_channels(&x),
        );
        let coeff = empty(&x, [3, channels], DType::F32);
        let lanes = if blocks > 1024 {
            LANES
        } else {
            reduction_lanes(&x)
        };
        let dim = CubeDim::new_1d(lanes as u32);
        deltas::launch(
            &x.client,
            cubecl::calculate_cube_count_elemwise(&x.client, channels * lanes, dim),
            dim,
            partials.into_tensor_arg(),
            rm.into_tensor_arg(),
            rv.into_tensor_arg(),
            coeff.clone().into_tensor_arg(),
            lanes,
        );
        let dim = CubeDim::new_1d(LANES as u32);
        distance::launch(
            &x.client,
            CubeCount::new_1d(1),
            dim,
            coeff.clone().into_tensor_arg(),
            1.0 / samples as f32,
        );
        handles.register_float_tensor::<CubeBackend>(
            &outputs[0].id,
            burn_cubecl::ops::permute_nhwc_to_nchw(y),
        );
        handles.register_float_tensor::<CubeBackend>(&outputs[1].id, coeff);
        Ok(())
    });
    let [y, coeff]: [_; 2] = client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .try_into()
        .ok()?;
    super::FEATURES.with_borrow_mut(|f| f.as_mut().unwrap().fused = true);
    Some((y, coeff))
}

// Every lane owns a column of samples from the same channel, so each load
// contributes to both the population moments and the normalized output.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn features(
    x: &Tensor<f32>,
    rm: &Tensor<f32>,
    rv: &Tensor<f32>,
    gamma: &Tensor<f32>,
    beta: &Tensor<f32>,
    y: &mut Tensor<f32>,
    partial: &mut Tensor<f64>,
    epsilon: f32,
    #[comptime] tile: usize,
    #[comptime] activate: bool,
    #[comptime] packed: bool,
) {
    let idx = ABSOLUTE_POS;
    let channels = x.shape(1);
    let groups = partial.shape(2);
    if idx >= groups * channels {
        terminate!();
    }
    let c = idx % channels;
    let g = idx / channels;

    let mean = rm[c * rm.stride(0)];
    let std = f32::sqrt(rv[c * rv.stride(0)] + epsilon);
    let scale = gamma[c * gamma.stride(0)];
    let shift = beta[c * beta.stride(0)];
    let mut origin = 0.0f64;
    let mut sum = 0.0f64;
    let mut squares = 0.0f64;
    #[unroll]
    for i in 0..tile {
        let p = idx + i * groups * channels;
        let value = if comptime!(packed) {
            x[p]
        } else {
            x[pixel(x, p, true).1]
        };
        let z = (value - mean) / std * scale + shift;
        y[p] = if comptime!(activate) {
            z * (1.0 / (1.0 + f32::exp(-z)))
        } else {
            z
        };
        let raw = f64::cast_from(value);
        if i == 0 {
            origin = raw;
        }
        let delta = raw - origin;
        sum += delta;
        squares += delta * delta;
    }
    let center = sum / tile as f64;
    let base = c * groups + g;
    partial[base] = origin + center;
    partial[channels * groups + base] = squares / tile as f64 - center * center;
}

#[cube(launch)]
fn deltas(
    partials: &Tensor<f64>,
    rm: &Tensor<f32>,
    rv: &Tensor<f32>,
    coeff: &mut Tensor<f32>,
    #[comptime] lanes: usize,
) {
    let c = CUBE_POS;
    let channels = rm.len();
    if c >= channels {
        terminate!();
    }
    let (mean, variance) = channel_moments(partials, c, lanes);
    if UNIT_POS == 0 {
        coeff[c] = mean;
        coeff[channels + c] = mean - rm[c * rm.stride(0)];
        coeff[2 * channels + c] = variance - rv[c * rv.stride(0)];
    }
}

#[cube(launch)]
fn distance(coeff: &mut Tensor<f32>, scale: f32) {
    let channels = coeff.shape(1);
    let mut dm = 0.0f64;
    let mut dv = 0.0f64;
    let mut c = UNIT_POS as usize;
    while c < channels {
        let m = f64::cast_from(coeff[channels + c]);
        let v = f64::cast_from(coeff[2 * channels + c]);
        dm += m * m;
        dv += v * v;
        c += LANES;
    }
    let norm_m = f32::sqrt(f32::cast_from(channel_sum(dm, LANES)) + 1e-12);
    let norm_v = f32::sqrt(f32::cast_from(channel_sum(dv, LANES)) + 1e-12);
    // d mean/dx = 1/N, d variance/dx = 2(x - mean)/N.
    let mut c = UNIT_POS as usize;
    while c < channels {
        coeff[channels + c] = coeff[channels + c] * scale / norm_m;
        coeff[2 * channels + c] = coeff[2 * channels + c] * (2.0 * scale) / norm_v;
        c += LANES;
    }
}
