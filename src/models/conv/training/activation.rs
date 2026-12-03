use super::Primitive;
use burn::{
    backend::ops::{FloatTensorOps, ModuleOps},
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
use cubek::reduce::components::instructions::ReduceOperationConfig;
mod channel_grad;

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
    let (x, node) = input
        .clone()
        .try_into_primitive::<Autodiff<Wgpu>>()
        .ok()?
        .into_parts();
    let y = silu_value(x.clone());
    let op = Silu
        .prepare::<NoCheckpointing>([node])
        .compute_bound()
        .stateful();
    let y = match op {
        OpsKind::Tracked(op) => op.finish(x, y),
        OpsKind::UnTracked(op) => op.finish(y),
    };
    Some(Tensor::from_primitive::<Autodiff<Wgpu>>(y))
}

#[derive(Debug)]
struct Silu;

impl Backward<Wgpu, 1> for Silu {
    type State = Primitive;

    fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        if let [Some(parent)] = ops.parents {
            // Recompute the sigmoid from x so backward retains only one activation tensor.
            let grad = grads.consume::<Wgpu>(&ops.node);
            grads.register::<Wgpu>(parent.id, silu_grad(ops.state, grad));
        }
    }
}

#[derive(Clone, Debug)]
struct BatchStats {
    input: Primitive,
    gamma: Primitive,
    beta: Primitive,
    mean: Primitive,
    variance: Primitive,
    epsilon: f64,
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
            ReduceOperationConfig::Mean,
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
    let (x, x_node) = input
        .clone()
        .try_into_primitive::<Autodiff<Wgpu>>()
        .ok()?
        .into_parts();
    let gamma = bn.gamma.val();
    let beta = bn.beta.val();
    if gamma.dtype() != input.dtype() || beta.dtype() != input.dtype() {
        return None;
    }
    let (gamma, gamma_node) = gamma
        .try_into_primitive::<Autodiff<Wgpu>>()
        .ok()?
        .into_parts();
    let (beta, beta_node) = beta
        .try_into_primitive::<Autodiff<Wgpu>>()
        .ok()?
        .into_parts();
    let mean = channel_mean(x.clone());
    let centered = Wgpu::float_sub(x.clone(), mean.clone());
    let variance = channel_mean(Wgpu::float_mul(centered.clone(), centered));
    let mean = Wgpu::float_reshape(mean, gamma.shape.clone());
    let variance = Wgpu::float_reshape(variance, gamma.shape.clone());
    let normalized = Wgpu::batch_norm(
        x.clone(),
        gamma.clone(),
        beta.clone(),
        mean.clone(),
        variance.clone(),
        bn.epsilon,
    );
    let device = input.device();
    let update = |running: Tensor<1>, observed: Primitive| {
        let observed = Tensor::<1>::from_primitive::<Wgpu>(observed).autodiff();
        (running.to_device(&device) * (1.0 - bn.momentum) + observed * bn.momentum).detach()
    };
    bn.running_mean
        .update(update(bn.running_mean.value_sync(), mean.clone()));
    bn.running_var
        .update(update(bn.running_var.value_sync(), variance.clone()));

    let y = silu_value(normalized);
    let op = BatchNormSilu
        .prepare::<NoCheckpointing>([x_node, gamma_node, beta_node])
        .compute_bound()
        .stateful();
    let y = match op {
        OpsKind::Tracked(op) => op.finish(
            BatchStats {
                input: x,
                gamma,
                beta,
                mean,
                variance,
                epsilon: bn.epsilon,
            },
            y,
        ),
        OpsKind::UnTracked(op) => op.finish(y),
    };
    Some(Tensor::from_primitive::<Autodiff<Wgpu>>(y))
}

#[derive(Debug)]
struct BatchNormSilu;

impl Backward<Wgpu, 3> for BatchNormSilu {
    type State = BatchStats;

    fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _: &mut Checkpointer) {
        let upstream = grads.consume::<Wgpu>(&ops.node);
        let gradients = channel_grad::backward(&ops.state, &upstream).unwrap_or_else(|| {
            let stats = ops.state;
            let channels = stats.gamma.shape.clone();
            let broadcast = |t| Wgpu::float_reshape(t, [1, channels[0], 1, 1].into());
            let inv = Wgpu::float_recip(Wgpu::float_sqrt(Wgpu::float_add_scalar(
                stats.variance,
                stats.epsilon.into(),
            )));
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
                grads.register::<Wgpu>(node.id, grad);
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
        let shape = [2, 31, 19, 4];
        let data = (0..shape.iter().product())
            .map(|k: usize| (k % 17) as f32 * 0.3 - 1.8)
            .collect();
        let input =
            Tensor::<4>::from_data(TensorData::new(data, shape), &device).permute([0, 3, 2, 1]);
        let tolerance = Tolerance::rel_abs(1e-4, 1e-4);
        // The small crop exercises the backward path also used on devices without FP64.
        for (shift, input) in [
            (4.0, input.clone()),
            (-1.0, input.clone().slice_dim(2, 1..6)),
        ] {
            let x = (input.clone() + shift).require_grad();
            let x_ref = x.clone().detach().require_grad();
            let y = super::batch_norm_silu(&actual, &x).unwrap();
            let y_ref = silu(reference.forward(x_ref.clone()));
            y.to_data()
                .assert_approx_eq::<f32>(&y_ref.to_data(), tolerance);
            let grad = (y * input.clone()).sum().backward();
            let grad_ref = (y_ref * input.clone()).sum().backward();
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
