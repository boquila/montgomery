use burn::{
    backend::BackendTypes,
    tensor::{DType, Int, Tensor, activation, ops::IndexingUpdateOp},
};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn_wgpu::Wgpu;

type Primitive = <Wgpu as BackendTypes>::FloatTensorPrimitive;
type Positives = Option<(Tensor<1, Int>, Tensor<1>)>;

pub(super) fn loss(logits: Tensor<1>, positives: Positives, normalization: f64) -> Tensor<1> {
    if logits.dtype() == DType::F32
        && let Ok(tracked) = logits.clone().try_into_primitive::<Autodiff<Wgpu>>()
    {
        let (x, node) = tracked.into_parts();
        let logits = Tensor::<1>::from_primitive::<Wgpu>(x.clone());
        let positives = positives.map(|(indices, scores)| (indices.inner(), scores.inner()));
        let value = value(logits, &positives, normalization)
            .try_into_primitive::<Wgpu>()
            .expect("WGPU loss");
        let op = SparseBce
            .prepare::<NoCheckpointing>([node])
            .compute_bound()
            .stateful();
        let output = match op {
            OpsKind::Tracked(op) => op.finish((x, positives, normalization), value),
            OpsKind::UnTracked(op) => op.finish(value),
        };
        return Tensor::from_primitive::<Autodiff<Wgpu>>(output);
    }
    value(logits, &positives, normalization)
}

fn value(logits: Tensor<1>, positives: &Positives, normalization: f64) -> Tensor<1> {
    let background = (logits.clone() - activation::log_sigmoid(logits.clone())).sum();
    let sum = match positives {
        Some((indices, scores)) => {
            background - (logits.select(0, indices.clone()) * scores.clone()).sum()
        }
        None => background,
    };
    sum / normalization
}

#[derive(Debug)]
struct SparseBce;

impl Backward<Wgpu, 1> for SparseBce {
    type State = (Primitive, Positives, f64);

    fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        if let [Some(parent)] = ops.parents {
            let (x, positives, normalization) = ops.state;
            let logits = Tensor::<1>::from_primitive::<Wgpu>(x);
            let scale = Tensor::<1>::from_primitive::<Wgpu>(grads.consume::<Wgpu>(&ops.node))
                / normalization;
            // BCE contributes sigmoid(logit) at every position and subtracts each positive target.
            let mut dx = ((-logits).exp() + 1.0).recip() * scale.clone();
            if let Some((indices, scores)) = positives {
                dx = dx.select_assign(0, indices, -scores * scale, IndexingUpdateOp::Add);
            }
            grads.register::<Wgpu>(
                parent.id,
                dx.try_into_primitive::<Wgpu>().expect("WGPU gradient"),
            );
        }
    }
}
