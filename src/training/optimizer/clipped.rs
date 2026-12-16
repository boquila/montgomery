use super::SelectiveAdamW;
use burn::{
    backend::ops::FloatTensorOps,
    optim::AdaptiveMomentumState,
    tensor::{DType, Tensor as BurnTensor},
};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

const LANES: usize = 128;
const BLOCK: usize = 8 * LANES;

#[cube]
fn offset(
    t: &Tensor<f32>,
    index: usize,
    #[comptime] contiguous: bool,
    #[comptime] rank: usize,
) -> usize {
    if comptime!(contiguous) {
        index
    } else {
        let mut i = index;
        let mut pos = 0usize;
        // Fixed axes avoid dynamic shape and stride lookups in divergent lanes on llvmpipe.
        #[unroll]
        for axis in 0..rank {
            let d = rank - 1 - axis;
            pos += i % t.shape(d) * t.stride(d);
            i /= t.shape(d);
        }
        pos
    }
}

#[cube]
fn workgroup_sum(sum: f32) -> f32 {
    let lane = UNIT_POS as usize;
    let mut partials = Shared::<[f32]>::new_slice(LANES);
    partials[lane] = sum;
    sync_cube();
    #[unroll]
    for level in 0..comptime!(LANES.ilog2() as usize) {
        let half = LANES >> (level + 1);
        if lane < half {
            let a = partials[lane];
            let b = partials[lane + half];
            partials[lane] = a + b;
        }
        sync_cube();
    }
    partials[0]
}

#[cube]
fn block_squares(
    grad: &Tensor<f32>,
    start: usize,
    #[comptime] contiguous: bool,
    #[comptime] rank: usize,
) -> f32 {
    let mut p = start + UNIT_POS as usize;
    let end = clamp_max(start + BLOCK, grad.len());
    let mut sum = 0.0;
    while p < end {
        let value = grad[offset(grad, p, contiguous, rank)];
        sum += value * value;
        p += LANES;
    }
    workgroup_sum(sum)
}

#[cube(launch)]
fn gradient_squares(
    grad: &Tensor<f32>,
    partials: &mut Tensor<f32>,
    #[comptime] contiguous: bool,
    #[comptime] rank: usize,
) {
    let group = CUBE_POS;
    if group >= partials.len() {
        terminate!();
    }
    let sum = block_squares(grad, group * BLOCK, contiguous, rank);
    if UNIT_POS == 0 {
        partials[group] = sum;
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn clipped_adam(
    w: &Tensor<f32>,
    grad: &Tensor<f32>,
    m: &Tensor<f32>,
    v: &Tensor<f32>,
    squares: &Tensor<f32>,
    new_weight: &mut Tensor<f32>,
    new_first: &mut Tensor<f32>,
    new_second: &mut Tensor<f32>,
    limit: f32,
    beta1: f32,
    beta2: f32,
    correction1: f32,
    correction2: f32,
    epsilon: f32,
    lr: f32,
    decay: f32,
    #[comptime] first_step: bool,
    #[comptime] local: bool,
    #[comptime] grouped: bool,
    #[comptime] weight_contiguous: bool,
    #[comptime] grad_contiguous: bool,
    #[comptime] first_contiguous: bool,
    #[comptime] second_contiguous: bool,
    #[comptime] rank: usize,
) {
    let start = CUBE_POS * BLOCK;
    if start >= new_weight.len() {
        terminate!();
    }
    let sum = if comptime!(local) {
        block_squares(grad, 0, grad_contiguous, rank)
    } else if comptime!(grouped) {
        let mut i = UNIT_POS as usize;
        let mut sum = 0.0;
        while i < squares.len() {
            sum += squares[i];
            i += LANES;
        }
        workgroup_sum(sum)
    } else {
        squares[0]
    };
    let clip = f32::min(1.0, limit / (f32::sqrt(sum) + f32::MIN_POSITIVE));
    let mut p = start + UNIT_POS as usize;
    let end = clamp_max(start + BLOCK, new_weight.len());
    while p < end {
        let g = grad[offset(grad, p, grad_contiguous, rank)] * clip;
        let first = if comptime!(first_step) {
            g * (1.0 - beta1)
        } else {
            m[offset(m, p, first_contiguous, rank)] * beta1 + g * (1.0 - beta1)
        };
        let second = if comptime!(first_step) {
            (g * g) * (1.0 - beta2)
        } else {
            v[offset(v, p, second_contiguous, rank)] * beta2 + (g * g) * (1.0 - beta2)
        };
        new_first[p] = first;
        new_second[p] = second;
        new_weight[p] = w[offset(w, p, weight_contiguous, rank)] * decay
            - lr * ((first / correction1) / (f32::sqrt(second / correction2) + epsilon));
        p += LANES;
    }
}

/// Small tensors reduce their norm and update both moments in a single workgroup.
/// Larger tensors write one sum of squares per block. Each update workgroup can sum a
/// short list itself. For longer lists a separate reduction shares the result across groups.
pub(super) fn step<const D: usize>(
    opt: &SelectiveAdamW,
    limit: f32,
    lr: f64,
    weight: &BurnTensor<D>,
    grad: &BurnTensor<D>,
    momentum: Option<&AdaptiveMomentumState<D>>,
) -> Option<(BurnTensor<D>, AdaptiveMomentumState<D>)> {
    let n = weight.shape().num_elements();
    if n == 0 || n > u32::MAX as usize / 4 {
        return None;
    }
    let first_step = momentum.is_none();
    let inputs = match momentum {
        Some(m) => [weight, grad, &m.moment_1, &m.moment_2],
        // The first update specializes out both moment reads. Reuse an existing
        // binding instead of allocating two zero tensors per parameter.
        None => [weight, grad, weight, weight],
    };
    if inputs.iter().any(|t| {
        t.dtype() != DType::F32 || t.dims() != weight.dims() || t.device() != weight.device()
    }) {
        return None;
    }
    let [Some(w), Some(g), Some(m), Some(v)] =
        inputs.map(|t| t.clone().try_into_primitive::<Wgpu>().ok())
    else {
        return None;
    };
    let client = w.client.clone();
    if n as u64 * 4 > client.device().client().properties().memory.max_page_size {
        return None;
    }
    let outputs = std::array::from_fn::<_, 3, _>(|_| {
        TensorIr::uninit(client.create_empty_handle(), w.shape.clone(), DType::F32)
    });
    let input = [w, g, m, v].map(|t| t.into_ir());
    let blocks = n.div_ceil(BLOCK);
    let local = blocks == 1;
    let grouped = blocks > 1 && blocks <= 2 * LANES;
    let op = CustomOpIr::new("montgomery::clipped_adamw", &input, &outputs);
    let time = momentum.map_or(1, |m| m.time + 1);
    let beta1 = opt.beta_1;
    let beta2 = opt.beta_2;
    let epsilon = opt.epsilon;
    let decay = if D >= 2 {
        (1.0 - lr * f64::from(opt.weight_decay)) as f32
    } else {
        1.0
    };
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [w, g, m, v] = input
            .each_ref()
            .map(|t| burn_cubecl::kernel::untile(handles.get_float_tensor::<CubeBackend>(t)));
        let cube = CubeDim::new_1d(LANES as u32);
        let count = cubecl::calculate_cube_count_elemwise(&w.client, blocks * LANES, cube);
        let squares = if local {
            g.clone()
        } else {
            let partials = CubeTensor::new_contiguous(
                g.client.clone(),
                g.device.clone(),
                [blocks].into(),
                g.client.empty(blocks * 4),
                DType::F32,
            );
            gradient_squares::launch(
                &g.client,
                count.clone(),
                cube,
                g.clone().into_tensor_arg(),
                partials.clone().into_tensor_arg(),
                g.is_contiguous(),
                D,
            );
            if grouped {
                partials
            } else {
                CubeBackend::float_sum(partials)
            }
        };
        let result = std::array::from_fn::<_, 3, _>(|_| {
            CubeTensor::new_contiguous(
                w.client.clone(),
                w.device.clone(),
                w.meta.shape().clone(),
                w.client.empty(n * 4),
                DType::F32,
            )
        });
        let [updated_weight, updated_first, updated_second] =
            result.clone().map(|x| x.into_tensor_arg());
        let [
            weight_contiguous,
            grad_contiguous,
            first_contiguous,
            second_contiguous,
        ] = [&w, &g, &m, &v].map(|t| t.is_contiguous());
        let client = w.client.clone();
        clipped_adam::launch(
            &client,
            count,
            cube,
            w.into_tensor_arg(),
            g.into_tensor_arg(),
            m.into_tensor_arg(),
            v.into_tensor_arg(),
            squares.into_tensor_arg(),
            updated_weight,
            updated_first,
            updated_second,
            limit,
            beta1,
            beta2,
            1.0 - beta1.powi(time as i32),
            1.0 - beta2.powi(time as i32),
            epsilon,
            lr as f32,
            decay,
            first_step,
            local,
            grouped,
            weight_contiguous,
            grad_contiguous,
            first_contiguous,
            second_contiguous,
            D,
        );
        for (out, value) in outputs.iter().zip(result) {
            handles.register_float_tensor::<CubeBackend>(&out.id, value);
        }
        Ok(())
    });
    let result: [_; 3] = client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .try_into()
        .ok()?;
    let [weight, moment_1, moment_2] = result.map(BurnTensor::from_primitive::<Wgpu>);
    Some((
        weight,
        AdaptiveMomentumState {
            time,
            moment_1,
            moment_2,
            max_moment_2: momentum.and_then(|m| m.max_moment_2.clone()),
        },
    ))
}
