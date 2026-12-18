use super::Primitive;
use crate::training::autodiff::{dispatch, gradient, tracked};
use burn::{
    backend::{Dispatch, ops::FloatTensorOps},
    nn::BatchNorm,
    tensor::Tensor,
};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn_cubecl::kernel::reduce::reduce_dims;
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, Wgpu};
use cubek::reduce::ReduceOperation;
mod channel_grad;
pub(in crate::models) mod channel_stats;
pub(in crate::models) mod frozen;

fn sigmoid(x: Primitive) -> Primitive {
    let exp = Wgpu::float_exp(Wgpu::float_neg(x));
    Wgpu::float_recip(Wgpu::float_add_scalar(exp, 1.0.into()))
}

fn silu_value(x: Primitive) -> Primitive {
    Wgpu::float_mul(x.clone(), sigmoid(x))
}

fn silu_grad(x: Primitive, upstream: Primitive) -> Primitive {
    let gate = sigmoid(x.clone());
    let y = Wgpu::float_mul(x, gate.clone());
    let complement = Wgpu::float_add_scalar(Wgpu::float_neg(gate.clone()), 1.0.into());
    let slope = Wgpu::float_add(gate, Wgpu::float_mul(y, complement));
    Wgpu::float_mul(upstream, slope)
}

pub(in crate::models::conv) fn silu(input: &Tensor<4>) -> Option<Tensor<4>> {
    let (x, node) = tracked(input.clone())?;
    let y = silu_value(x.clone());
    let op = Silu
        .prepare::<NoCheckpointing>([node])
        .compute_bound()
        .stateful();
    let y = dispatch(y);
    let y = match op {
        OpsKind::Tracked(op) => op.finish(x, y),
        OpsKind::UnTracked(op) => op.finish(y),
    };
    Some(Tensor::from_primitive::<Autodiff<Dispatch>>(y))
}

#[derive(Debug)]
struct Silu;

impl Backward<Dispatch, 1> for Silu {
    type State = Primitive;

    fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        if let [Some(parent)] = ops.parents {
            // Recompute the sigmoid from x so backward retains only one activation tensor.
            let grad = gradient(grads.consume::<Dispatch>(&ops.node));
            grads.register::<Dispatch>(parent.id, dispatch(silu_grad(ops.state, grad)));
        }
    }
}

#[derive(Clone, Debug)]
struct BatchStats {
    input: Primitive,
    gamma: Primitive,
    beta: Primitive,
    mean: Primitive,
    inv_std: Primitive,
}

/// Keep the channel axis and let Burn fold the batch and spatial axes in storage order.
fn channel_mean(x: Primitive) -> Primitive {
    let client = x.client.clone();
    let id = client.create_empty_handle();
    let out = TensorIr::uninit(id, [1, x.shape[1], 1, 1].into(), x.dtype);
    let x = x.into_ir();
    let op = CustomOpIr::new("montgomery::channel_mean", std::slice::from_ref(&x), &[out]);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let x = handles.get_float_tensor::<CubeBackend>(&x);
        let mean = reduce_dims(
            burn_cubecl::kernel::untile(x),
            None,
            &[0, 2, 3],
            Default::default(),
            ReduceOperation::Mean,
        )
        .expect("channel mean reduction");
        handles.register_float_tensor::<CubeBackend>(&id, mean);
        Ok(())
    });
    client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .pop()
        .expect("channel mean has one output")
}

pub(in crate::models::conv) fn batch_norm_silu(
    bn: &BatchNorm,
    input: &Tensor<4>,
) -> Option<Tensor<4>> {
    if !bn.training.is_enabled()
        || !input.device().is_autodiff()
        || input.dtype() != burn::tensor::DType::F32
    {
        return None;
    }
    let (x, x_node) = tracked(input.clone())?;
    let gamma = bn.gamma.val();
    let beta = bn.beta.val();
    let channels = [x.shape[1]];
    if gamma.dims() != channels
        || beta.dims() != channels
        || gamma.dtype() != input.dtype()
        || beta.dtype() != input.dtype()
    {
        return None;
    }
    let (gamma, gamma_node) = tracked(gamma)?;
    let (beta, beta_node) = tracked(beta)?;
    let device = input.device();
    let running_mean = bn.running_mean.value_sync().to_device(&device);
    let running_var = bn.running_var.value_sync().to_device(&device);
    let fast = || {
        if [&running_mean, &running_var]
            .iter()
            .any(|t| t.dims() != channels || t.dtype() != input.dtype())
        {
            return None;
        }
        let [Some(a), Some(b)] = [&running_mean, &running_var].map(|v| {
            v.clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()
        }) else {
            return None;
        };
        channel_stats::forward(&x, &gamma, &beta, bn.epsilon, [&a, &b], bn.momentum)
    };
    let [mean, inv_std, y] = if let Some([mean, updated_var, inv_std, y, updated_mean]) = fast() {
        bn.running_mean
            .update(Tensor::<1>::from_primitive::<Wgpu>(updated_mean).autodiff());
        bn.running_var
            .update(Tensor::<1>::from_primitive::<Wgpu>(updated_var).autodiff());
        [mean, inv_std, y]
    } else {
        let mean = channel_mean(x.clone());
        let centered = Wgpu::float_sub(x.clone(), mean.clone());
        let variance = channel_mean(Wgpu::float_mul(centered.clone(), centered));
        let mean = Wgpu::float_reshape(mean, gamma.shape.clone());
        let variance = Wgpu::float_reshape(variance, gamma.shape.clone());
        let inv_std = Wgpu::float_recip(Wgpu::float_sqrt(Wgpu::float_add_scalar(
            variance.clone(),
            bn.epsilon.into(),
        )));
        let broadcast = |t| Wgpu::float_reshape(t, [1, x.shape[1], 1, 1].into());
        let xhat = Wgpu::float_mul(
            Wgpu::float_sub(x.clone(), broadcast(mean.clone())),
            broadcast(inv_std.clone()),
        );
        let normalized = Wgpu::float_add(
            Wgpu::float_mul(xhat, broadcast(gamma.clone())),
            broadcast(beta.clone()),
        );
        let update = |running: Tensor<1>, observed: Primitive| {
            let observed = Tensor::<1>::from_primitive::<Wgpu>(observed).autodiff();
            (running * (1.0 - bn.momentum) + observed * bn.momentum).detach()
        };
        bn.running_mean.update(update(running_mean, mean.clone()));
        bn.running_var.update(update(running_var, variance));
        [mean, inv_std, silu_value(normalized)]
    };

    let op = BatchNormSilu
        .prepare::<NoCheckpointing>([x_node, gamma_node, beta_node])
        .compute_bound()
        .stateful();
    let y = dispatch(y);
    let y = match op {
        OpsKind::Tracked(op) => op.finish(
            BatchStats {
                input: x,
                gamma,
                beta,
                mean,
                inv_std,
            },
            y,
        ),
        OpsKind::UnTracked(op) => op.finish(y),
    };
    Some(Tensor::from_primitive::<Autodiff<Dispatch>>(y))
}

#[derive(Debug)]
struct BatchNormSilu;

impl Backward<Dispatch, 3> for BatchNormSilu {
    type State = BatchStats;

    fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _: &mut Checkpointer) {
        let upstream = gradient(grads.consume::<Dispatch>(&ops.node));
        let gradients = channel_grad::backward(&ops.state, &upstream).unwrap_or_else(|| {
            let stats = ops.state;
            let channels = stats.gamma.shape.clone();
            let broadcast = |t| Wgpu::float_reshape(t, [1, channels[0], 1, 1].into());
            let inv = stats.inv_std;
            let xhat = Wgpu::float_mul(
                Wgpu::float_sub(stats.input, broadcast(stats.mean)),
                broadcast(inv.clone()),
            );
            let z = Wgpu::float_add(
                Wgpu::float_mul(xhat.clone(), broadcast(stats.gamma.clone())),
                broadcast(stats.beta),
            );
            let dz = silu_grad(z, upstream);
            let dz_xhat = Wgpu::float_mul(dz.clone(), xhat.clone());
            let sum =
                |x| Wgpu::float_reshape(Wgpu::float_sum_dims(x, &[0, 2, 3]), channels.clone());
            let db = sum(dz.clone());
            let dg = sum(dz_xhat.clone());
            // A finite mean may have an overflowing sum. Reduce the means independently.
            let mean_dz = channel_mean(dz.clone());
            let mean_dz_xhat = channel_mean(dz_xhat);
            let centered = Wgpu::float_sub(
                Wgpu::float_sub(dz, mean_dz),
                Wgpu::float_mul(xhat, mean_dz_xhat),
            );
            let dx = Wgpu::float_mul(broadcast(Wgpu::float_mul(stats.gamma, inv)), centered);
            [dx, dg, db]
        });
        for (parent, grad) in ops.parents.into_iter().zip(gradients) {
            if let Some(node) = parent {
                grads.register::<Dispatch>(node.id, dispatch(grad));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Tensor, TensorData};

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_batch_norm_silu_matches_native_backward_and_running_stats() {
        use burn::{
            module::{Module, Param},
            nn::BatchNormConfig,
            tensor::{Tolerance, activation::silu},
        };

        let device = crate::default_wgpu_device().0.autodiff();
        let init = || {
            let mut bn = BatchNormConfig::new(4).with_momentum(0.3).init(&device);
            bn.gamma = Param::from_tensor(Tensor::from_data([0.0, -0.75, 1.25, 0.5], &device));
            bn.beta = Param::from_tensor(Tensor::from_data([0.2, -1.0, 0.6, -0.4], &device));
            bn
        };
        let (actual, reference) = (init(), init());
        let shape = [2, 34, 32, 4];
        let data = (0..shape.iter().product())
            .map(|k: usize| (k % 17) as f32 * 0.3 - 1.8)
            .collect();
        let input =
            Tensor::<4>::from_data(TensorData::new(data, shape), &device).permute([0, 3, 1, 2]);
        let nchw = Tensor::<4>::from_data(input.to_data(), &device);
        let tolerance = Tolerance::rel_abs(1e-4, 1e-4);
        // The small crop exercises the backward path also used on devices without FP64.
        for sample in [
            nchw,
            input.clone(),
            input.clone().swap_dims(2, 3).slice_dim(3, 1..33),
            input.clone().slice_dim(2, 1..34).slice_dim(3, 1..32),
            input.clone().slice_dim(2, 0..28).slice_dim(3, 0..21),
            input.clone().slice_dim(2, 0..26).slice_dim(3, 0..26),
            input.clone().slice_dim(2, 1..6),
            input.clone().slice_dim(2, 0..2).slice_dim(3, 0..7),
        ] {
            let x = sample.clone().require_grad();
            let x_ref = x.clone().detach().require_grad();
            let y = super::batch_norm_silu(&actual, &x).unwrap();
            let y_ref = silu(reference.forward(x_ref.clone()));
            y.to_data()
                .assert_approx_eq::<f32>(&y_ref.to_data(), tolerance);
            let grad = (y * sample.clone()).sum().backward();
            let grad_ref = (y_ref * sample).sum().backward();
            x.grad(&grad)
                .unwrap()
                .to_data()
                .assert_approx_eq::<f32>(&x_ref.grad(&grad_ref).unwrap().to_data(), tolerance);
            for (a, b) in [
                (&actual.gamma, &reference.gamma),
                (&actual.beta, &reference.beta),
            ] {
                a.val()
                    .grad(&grad)
                    .unwrap()
                    .to_data()
                    .assert_approx_eq::<f32>(
                        &b.val().grad(&grad_ref).unwrap().to_data(),
                        tolerance,
                    );
            }
            for (a, b) in [
                (&actual.running_mean, &reference.running_mean),
                (&actual.running_var, &reference.running_var),
            ] {
                a.value_sync()
                    .to_data()
                    .assert_approx_eq::<f32>(&b.value_sync().to_data(), tolerance);
            }
        }
        assert!(super::batch_norm_silu(&actual.freeze(), &input).is_none());
        let wrong_channels = BatchNormConfig::new(1).init(&device);
        assert!(super::batch_norm_silu(&wrong_channels, &input).is_none());
    }

    #[test]
    #[ignore = "requires a WGPU device with FP64"]
    fn channel_moments_preserve_small_variance_at_large_offsets() {
        use burn::tensor::DType;
        use burn_wgpu::Wgpu;

        let device = crate::default_wgpu_device().0;
        if !device.supports_dtype(DType::F64) {
            return;
        }
        let (batch, channels, height, width) = (4, 4, 65, 16);
        let samples = batch * height * width;
        let values = |i: usize, c: usize| match c {
            0 => 1e30,
            1 => 16_777_216.0 + (i % 3) as f32 * 2.0,
            2 if i == 0 => -1e12,
            2 => 1e12,
            _ => (i % 127) as f32 - 60.0,
        };
        let data = (0..samples)
            .flat_map(|i| (0..channels).map(move |c| values(i, c)))
            .collect();
        let x = Tensor::<4>::from_data(
            TensorData::new(data, [batch, height, width, channels]),
            &device,
        )
        .permute([0, 3, 1, 2]);
        let nchw = Tensor::<4>::from_data(x.to_data(), &device);
        for input in [nchw, x.clone(), x.swap_dims(2, 3)] {
            let x = input.try_into_primitive::<Wgpu>().unwrap();
            let parameter = Tensor::<1>::ones([channels], &device)
                .try_into_primitive::<Wgpu>()
                .unwrap();
            let [mean, variance, _, _, _] = super::channel_stats::forward(
                &x,
                &parameter,
                &parameter,
                1e-3,
                [&parameter, &parameter],
                1.,
            )
            .unwrap();
            let read = |t| {
                Tensor::<1>::from_primitive::<Wgpu>(t)
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap()
            };
            let (mean, variance) = (read(mean), read(variance));
            for c in 0..channels {
                let expected_mean = ((0..samples).map(|i| f64::from(values(i, c))).sum::<f64>()
                    / samples as f64) as f32;
                let expected_var = (0..samples)
                    .map(|i| (f64::from(values(i, c)) - f64::from(expected_mean)).powi(2))
                    .sum::<f64>()
                    / samples as f64;
                assert_eq!(mean[c], expected_mean);
                assert!(
                    (f64::from(variance[c]) - expected_var).abs() <= 1e-6 * expected_var,
                    "channel {c}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a WGPU device with FP64"]
    fn constant_batch_has_zero_input_gradient_when_beta_gradient_overflows() {
        use burn::{module::Param, nn::BatchNormConfig, tensor::DType};
        let device = crate::default_wgpu_device().0.autodiff();
        if !device.supports_dtype(DType::F64) {
            return;
        }
        let mut bn = BatchNormConfig::new(4).init(&device);
        bn.beta = Param::from_tensor(Tensor::from_data([0.2, -0.75, 0.6, 1.0], &device));
        let x = Tensor::<4>::zeros([4, 4, 32, 32], &device).require_grad();
        let y = super::batch_norm_silu(&bn, &x).unwrap();
        let grads = (y * 1.0e37).sum().backward();
        let dx = x
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert!(dx.iter().all(|v| *v == 0.0));
        let db = bn
            .beta
            .val()
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert_eq!(db, [f32::INFINITY; 4]);
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_silu_matches_value_and_derivative() {
        let device = crate::default_wgpu_device().0.autodiff();
        let values = [
            -80.0_f32,
            -20.0,
            -4.0,
            -1.2785,
            -0.0,
            0.0,
            1.0,
            5.0,
            20.0,
            1e30,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ];
        let shape = [1, 1, 1, values.len()];
        let tensor =
            |data: &[f32]| Tensor::<4>::from_data(TensorData::new(data.to_vec(), shape), &device);
        let weights: Vec<f32> = (0..values.len()).map(|i| (i as f32 - 4.5) * 0.5).collect();
        let x = tensor(&values).require_grad();
        let y = super::silu(&x).unwrap();
        let grads = (y.clone() * tensor(&weights)).sum().backward();
        let outputs = y.into_data().try_into_vec::<f32>().unwrap();
        let gradients = x
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (i, &v) in values.iter().enumerate() {
            if v.is_finite() {
                let v = f64::from(v);
                let s = 1.0 / (1.0 + (-v).exp());
                let expected = v * s;
                let slope = f64::from(weights[i]) * (s + expected * (1.0 - s));
                for (got, want) in [(outputs[i], expected), (gradients[i], slope)] {
                    assert!((f64::from(got) - want).abs() <= 2e-6 * want.abs().max(1.0));
                }
            } else {
                if v == f32::INFINITY {
                    assert_eq!(outputs[i], f32::INFINITY);
                } else {
                    assert!(outputs[i].is_nan());
                }
                assert!(gradients[i].is_nan());
            }
        }
    }
}
