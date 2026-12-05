use std::collections::BTreeMap;

use burn::tensor::{Tensor, Transaction, activation::log_sigmoid};

/// Differentiable scalar plus detached diagnostics returned by every native criterion.
///
/// Assignment is deliberately allowed to synchronize detached predictions to the host, but the
/// `total` tensor always remains connected to the original model output.
pub struct LossOutput {
    pub total: Tensor<1>,
    /// Scale for each microbatch before summing gradients. YOLOX averages the accumulation group.
    pub backward_multiplier: Option<usize>,
    /// Host diagnostic when the criterion already had to synchronize for its result.
    pub total_value: f32,
    /// Detached scalar diagnostics read together by the engine instead of synchronizing each
    /// microbatch. A scalar may update the event total, a named component, or both.
    pub deferred: Vec<DeferredScalar>,
    pub components: BTreeMap<String, f32>,
    pub targets: usize,
    pub foreground: usize,
    pub finite: bool,
}

pub struct DeferredScalar {
    pub value: Tensor<1>,
    pub component: Option<String>,
    pub total: bool,
}

impl DeferredScalar {
    pub fn total(value: Tensor<1>) -> Self {
        Self {
            value: value.detach(),
            component: None,
            total: true,
        }
    }

    pub fn component(name: impl Into<String>, value: Tensor<1>) -> Self {
        Self {
            value: value.detach(),
            component: Some(name.into()),
            total: false,
        }
    }

    pub fn total_and_component(name: impl Into<String>, value: Tensor<1>) -> Self {
        Self {
            value: value.detach(),
            component: Some(name.into()),
            total: true,
        }
    }
}

impl LossOutput {
    pub(crate) fn backward_loss(&self, group_len: usize) -> Tensor<1> {
        let multiplier = self
            .backward_multiplier
            .map_or(1.0 / group_len as f64, |n| n as f64);
        if multiplier == 1.0 {
            self.total.clone()
        } else {
            self.total.clone() * multiplier
        }
    }

    pub fn has_deferred_total(&self) -> bool {
        self.deferred.iter().any(|value| value.total)
    }

    pub fn replace_deferred_total(&mut self) {
        self.deferred.retain(|value| !value.total);
        self.deferred
            .push(DeferredScalar::total(self.total.clone()));
    }

    pub fn defer_component(&mut self, name: impl Into<String>, value: Tensor<1>) {
        self.deferred.push(DeferredScalar::component(name, value));
    }
}

pub fn scalar_value(value: Tensor<1>) -> f32 {
    value
        .detach()
        .into_data()
        .as_slice::<f32>()
        .expect("loss scalar must use f32 storage")[0]
}

/// Read several detached scalar diagnostics with a single backend synchronization.
pub fn scalar_values<const N: usize>(values: [Tensor<1>; N]) -> [f32; N] {
    let transaction = values
        .into_iter()
        .fold(Transaction::default(), |transaction, value| {
            transaction.register(value.detach())
        });
    let values = transaction.execute();
    assert_eq!(values.len(), N, "loss diagnostic count must be preserved");
    std::array::from_fn(|index| {
        values[index]
            .as_slice::<f32>()
            .expect("loss scalars must use f32 storage")[0]
    })
}

pub fn connected_zero<const D: usize>(tensor: Tensor<D>) -> Tensor<1> {
    // Zero each value before reducing so finite inputs cannot overflow the sum.
    (tensor * 0.0).sum()
}

/// Numerically stable binary cross entropy from a raw logit.
pub fn bce_with_logits(logit: f32, target: f32) -> f32 {
    logit.max(0.0) - logit * target + (-logit.abs()).exp().ln_1p()
}

/// Elementwise differentiable BCE-with-logits for Burn training graphs.
pub fn bce_with_logits_tensor<const D: usize>(logits: Tensor<D>, targets: Tensor<D>) -> Tensor<D> {
    (targets.neg() + 1.0) * logits.clone() - log_sigmoid(logits)
}

fn log_softmax_terms(logits: &[f32]) -> (f32, f32) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = logits
        .iter()
        .map(|value| (*value - max).exp())
        .sum::<f32>()
        .ln();
    (max, log_sum)
}

pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let (max, log_sum) = log_softmax_terms(logits);
    logits.iter().map(|value| *value - max - log_sum).collect()
}

pub fn cross_entropy(logits: &[f32], class: usize) -> Result<f32, &'static str> {
    let target = logits.get(class).ok_or("class index outside logits")?;
    let (max, log_sum) = log_softmax_terms(logits);
    Ok(-(target - max - log_sum))
}

pub fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connected_zero_preserves_nonfinite_input() {
        let device = burn::tensor::Device::flex();
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let tensor = Tensor::<1>::from_floats([2., value], &device);
            assert!(connected_zero(tensor).into_scalar::<f32>().is_nan());
        }
    }

    #[test]
    fn backward_scaling_preserves_the_reported_loss() {
        let device = burn::tensor::Device::flex().autodiff();
        for (multiplier, expected_gradient) in [(Some(2), 2.0), (Some(1), 1.0), (None, 0.25)] {
            let total = Tensor::<1>::from_floats([3.0], &device).require_grad();
            let output = LossOutput {
                total: total.clone(),
                backward_multiplier: multiplier,
                total_value: 3.0,
                deferred: Vec::new(),
                components: Default::default(),
                targets: 0,
                foreground: 0,
                finite: true,
            };
            let gradients = output.backward_loss(4).backward();
            assert_eq!(
                total.grad(&gradients).unwrap().into_scalar::<f32>(),
                expected_gradient
            );
            assert_eq!(scalar_value(output.total), 3.0);
        }
    }

    #[test]
    fn extreme_logits_remain_finite() {
        for logit in [-100.0, 100.0] {
            for target in [0.0, 1.0] {
                assert!(bce_with_logits(logit, target).is_finite());
            }
        }
        assert!(cross_entropy(&[-100.0, 100.0], 0).unwrap().is_finite());
    }

    #[test]
    fn tensor_bce_matches_scalar_reference() {
        use burn::tensor::Tensor;

        let device = burn::tensor::Device::flex();
        let logits = [-100.0, -2.0, 0.0, 2.0, 100.0];
        let targets = [0.0, 1.0, 0.0, 1.0, 1.0];
        let actual = bce_with_logits_tensor(
            Tensor::<1>::from_floats(logits, &device),
            Tensor::<1>::from_floats(targets, &device),
        )
        .into_data();
        let actual = actual.as_slice::<f32>().unwrap();
        for ((logit, target), actual) in logits.into_iter().zip(targets).zip(actual) {
            let expected = bce_with_logits(logit, target);
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }
}
