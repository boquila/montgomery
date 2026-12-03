use super::Primitive;
use burn::{backend::ops::FloatTensorOps, tensor::Tensor};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn_wgpu::Wgpu;

fn sigmoid(x: Primitive) -> Primitive {
    let exp = Wgpu::float_exp(Wgpu::float_neg(x));
    Wgpu::float_recip(Wgpu::float_add_scalar(exp, 1.0.into()))
}

pub(in crate::models::conv) fn silu(input: &Tensor<4>) -> Option<Tensor<4>> {
    let (x, node) = input
        .clone()
        .try_into_primitive::<Autodiff<Wgpu>>()
        .ok()?
        .into_parts();
    let y = Wgpu::float_mul(x.clone(), sigmoid(x.clone()));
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
            let x = ops.state;
            let s = sigmoid(x.clone());
            let y = Wgpu::float_mul(x, s.clone());
            let complement = Wgpu::float_add_scalar(Wgpu::float_neg(s.clone()), 1.0.into());
            let slope = Wgpu::float_add(s, Wgpu::float_mul(y, complement));
            let grad = grads.consume::<Wgpu>(&ops.node);
            grads.register::<Wgpu>(parent.id, Wgpu::float_mul(grad, slope));
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Tensor, TensorData};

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
