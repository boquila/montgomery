//! A frozen BatchNorm has a fixed affine map per channel. Keep the same raw
//! activation used for inversion statistics and reconstruct SiLU during backward.
use super::{
    Primitive,
    channel_stats::{nhwc_output, packed_channels, pixel},
};
use crate::models::inversion;
use burn::{
    nn::BatchNorm,
    tensor::{DType, Tensor as BurnTensor},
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
use cubecl::prelude::*;

#[derive(Clone, Debug)]
struct FrozenNorm {
    tensors: [Primitive; 5],
    coeff: Option<Primitive>,
    epsilon: f32,
    activate: bool,
}

pub(in crate::models) fn forward(
    bn: &BatchNorm,
    input: &BurnTensor<4>,
    activate: bool,
) -> Option<BurnTensor<4>> {
    if input.dtype() != DType::F32 {
        return None;
    }
    let (x, node) = input
        .clone()
        .try_into_primitive::<Autodiff<Wgpu>>()
        .ok()?
        .into_parts();
    let bytes = x.shape.num_elements().checked_mul(size_of::<f32>())?;
    let limit = x.client.device().client().properties().memory.max_page_size;
    if bytes == 0 || bytes as u64 > limit.min(u32::MAX as u64) {
        return None;
    }
    let channels = x.shape[1];
    let device = input.device();
    let parameter = |t: BurnTensor<1>| {
        if t.is_tracked() || t.dtype() != DType::F32 || t.dims() != [channels] {
            return None;
        }
        Some(
            t.to_device(&device)
                .try_into_primitive::<Autodiff<Wgpu>>()
                .ok()?
                .into_parts()
                .0,
        )
    };
    let mut stats = FrozenNorm {
        tensors: [
            x,
            parameter(bn.running_mean.value())?,
            parameter(bn.running_var.value())?,
            parameter(bn.gamma.val())?,
            parameter(bn.beta.val())?,
        ],
        coeff: None,
        epsilon: bn.epsilon as f32,
        activate,
    };
    let y = if let Some((y, coeff)) =
        inversion::normalize(&stats.tensors, input, stats.epsilon, activate)
    {
        stats.coeff = Some(coeff);
        y
    } else {
        inversion::observe(bn, input);
        stats.apply(None)
    };
    let op = FrozenNormOp
        .prepare::<NoCheckpointing>([node])
        .compute_bound()
        .stateful();
    let y = match op {
        OpsKind::Tracked(op) => op.finish(stats, y),
        OpsKind::UnTracked(op) => op.finish(y),
    };
    Some(BurnTensor::from_primitive::<Autodiff<Wgpu>>(y))
}

#[derive(Debug)]
struct FrozenNormOp;

impl Backward<Wgpu, 1> for FrozenNormOp {
    type State = FrozenNorm;
    fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        if let [Some(parent)] = ops.parents {
            let grad = grads.consume::<Wgpu>(&ops.node);
            grads.register::<Wgpu>(parent.id, ops.state.apply(Some(grad)));
        }
    }
}

impl FrozenNorm {
    fn apply(&self, grad: Option<Primitive>) -> Primitive {
        let x = &self.tensors[0];
        let client = &x.client;
        let id = client.create_empty_handle();
        let output = TensorIr::uninit(id, x.shape.clone(), DType::F32);
        let backward = grad.is_some();
        let fused = backward && self.coeff.is_some();
        let inputs = self
            .tensors
            .iter()
            .cloned()
            .chain(grad)
            .chain(self.coeff.iter().filter(|_| backward).cloned())
            .map(|t| t.into_ir())
            .collect::<Vec<_>>();
        let op = CustomOpIr::new("montgomery::frozen_norm", &inputs, &[output]);
        let (epsilon, activate) = (self.epsilon, self.activate);
        let run = OperationFn(move |handles: &mut HandleContainer<_>| {
            let mut fetch = |i: usize| {
                burn_cubecl::kernel::untile(handles.get_float_tensor::<CubeBackend>(&inputs[i]))
            };
            let [x, mean, var, gamma, beta] = [0, 1, 2, 3, 4].map(&mut fetch);
            let dy = backward.then(|| fetch(5));
            let (y, out) = nhwc_output(&x, dy.as_ref().map(|t| (t, 5)));
            let dim = CubeDim::new_1d(256);
            let packed = packed_channels(&x) && dy.as_ref().is_none_or(packed_channels);
            normalize::launch(
                &x.client,
                cubecl::calculate_cube_count_elemwise(
                    &x.client,
                    x.meta.shape().num_elements(),
                    dim,
                ),
                dim,
                x.clone().into_tensor_arg(),
                mean.into_tensor_arg(),
                var.into_tensor_arg(),
                gamma.into_tensor_arg(),
                beta.into_tensor_arg(),
                dy.map(|t| t.into_tensor_arg()).into(),
                fused.then(|| fetch(6).into_tensor_arg()).into(),
                out,
                epsilon,
                activate,
                packed,
            );
            handles.register_float_tensor::<CubeBackend>(
                &id,
                burn_cubecl::ops::permute_nhwc_to_nchw(y),
            );
            Ok(())
        });
        client
            .register(StreamId::current(), OperationIr::Custom(op), run)
            .pop()
            .unwrap()
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn normalize(
    x: &Tensor<f32>,
    mean: &Tensor<f32>,
    var: &Tensor<f32>,
    gamma: &Tensor<f32>,
    beta: &Tensor<f32>,
    grad: ComptimeOption<&Tensor<f32>>,
    coeff: ComptimeOption<&Tensor<f32>>,
    y: &mut Tensor<f32>,
    epsilon: f32,
    #[comptime] activate: bool,
    #[comptime] packed: bool,
) {
    let p = ABSOLUTE_POS;
    if p >= y.len() {
        terminate!();
    }
    let c = p % x.shape(1);
    let offset = if comptime!(packed) {
        p
    } else {
        pixel(x, p, true).1
    };
    let std = f32::sqrt(var[c * var.stride(0)] + epsilon);
    let scale = gamma[c * gamma.stride(0)];
    let z = (x[offset] - mean[c * mean.stride(0)]) / std * scale + beta[c * beta.stride(0)];
    let gate = if comptime!(activate) {
        1.0 / (1.0 + f32::exp(-z))
    } else {
        f32::new(1.0)
    };
    #[comptime]
    let result = match grad {
        ComptimeOption::Some(dy) => {
            let index = if comptime!(packed) {
                p
            } else {
                pixel(dy, p, true).1
            };
            let slope = if comptime!(activate) {
                gate + z * gate * (1.0 - gate)
            } else {
                f32::new(1.0)
            };
            dy[index] * slope * scale / std
        }
        ComptimeOption::None => z * gate,
    };
    #[comptime]
    let result = match coeff {
        ComptimeOption::Some(f) => {
            let channels = x.shape(1);
            result
                + (f[channels + c] + f[2 * channels + c] * (x[offset] - f[c])) * inversion::WEIGHT
        }
        ComptimeOption::None => result,
    };
    y[p] = result;
}
