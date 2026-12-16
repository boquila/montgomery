mod clipped;

use std::collections::{BTreeMap, BTreeSet};

use burn::{
    module::{Module, ModuleMapper, Param},
    optim::{
        AdaptiveMomentumState, ModuleOptimizer, Optimizer, RecordState, Sgd, SgdConfig, SgdState,
        momentum::MomentumConfig,
    },
    tensor::{Device, Tensor},
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ParameterRole {
    ConvWeight,
    LinearWeight,
    NormalizationScale,
    NormalizationBias,
    Bias,
    OtherNoDecay,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterDescriptor {
    pub key: String,
    pub shape: Vec<usize>,
    pub role: ParameterRole,
    pub trainable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ParameterGroup {
    Decay,
    NoDecay,
    Frozen,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterGroupManifest {
    pub parameters: BTreeMap<String, ParameterGroup>,
    pub elements: BTreeMap<String, usize>,
}

pub fn classify_parameters(
    descriptors: &[ParameterDescriptor],
) -> Result<ParameterGroupManifest, &'static str> {
    let mut seen = BTreeSet::new();
    let mut parameters = BTreeMap::new();
    let mut elements = BTreeMap::<String, usize>::new();
    for descriptor in descriptors {
        if descriptor.key.is_empty() || !seen.insert(&descriptor.key) {
            return Err("parameter keys must be non-empty and unique");
        }
        let group = if !descriptor.trainable {
            ParameterGroup::Frozen
        } else if matches!(
            descriptor.role,
            ParameterRole::ConvWeight | ParameterRole::LinearWeight
        ) {
            ParameterGroup::Decay
        } else {
            ParameterGroup::NoDecay
        };
        let count = descriptor
            .shape
            .iter()
            .try_fold(1_usize, |total, value| total.checked_mul(*value))
            .ok_or("parameter element count overflow")?;
        *elements.entry(format!("{group:?}")).or_default() += count;
        parameters.insert(descriptor.key.clone(), group);
    }
    Ok(ParameterGroupManifest {
        parameters,
        elements,
    })
}

/// Apply decoupled weight decay only to matrix/kernel parameters (`D >= 2`). Burn modules model
/// convolution and linear weights with rank two or greater, while biases and normalization scales
/// are rank one. This keeps AdamW decay off BN and bias tensors without graph-specific key lists.
pub fn apply_selective_weight_decay<M: Module>(model: M, learning_rate: f64, penalty: f64) -> M {
    if penalty == 0.0 {
        return model;
    }
    struct Decay {
        factor: f64,
    }
    impl ModuleMapper for Decay {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, value, mapper) = param.consume();
            let value = if D >= 2 && value.is_require_grad() {
                // Scaling a tracked leaf yields a graph node, which receives no parameter
                // gradient on the next backward pass. Restart the lineage so the decayed weight
                // stays a trainable leaf.
                (value * self.factor).detach().require_grad()
            } else {
                value
            };
            Param::from_mapped_value(id, value, mapper)
        }
    }
    model.map(&mut Decay {
        factor: 1.0 - learning_rate * penalty,
    })
}

/// AdamW with PyTorch's epsilon and Ultralytics-style selective decay. Burn's stock AdamW applies
/// decay to every parameter, while Ultralytics excludes rank-one normalization and bias tensors.
#[derive(Clone)]
pub struct SelectiveAdamW {
    clip: Option<f32>,
    weight_decay: f32,
    beta_1: f32,
    beta_2: f32,
    epsilon: f32,
}

#[derive(RecordState, Clone)]
pub struct SelectiveAdamWState<const D: usize> {
    momentum: AdaptiveMomentumState<D>,
}

impl Optimizer for SelectiveAdamW {
    type State<const D: usize> = SelectiveAdamWState<D>;

    fn step<const D: usize>(
        &self,
        learning_rate: f64,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        let grad = if let Some(limit) = self.clip {
            if let Some((weight, momentum)) = clipped::step(
                self,
                limit,
                learning_rate,
                &tensor,
                &grad,
                state.as_ref().map(|s| &s.momentum),
            ) {
                return (weight, Some(SelectiveAdamWState { momentum }));
            }
            burn::grad_clipping::GradientClipping::Norm(limit).clip_gradient(grad)
        } else {
            grad
        };
        let factor_1 = 1.0 - self.beta_1;
        let factor_2 = 1.0 - self.beta_2;
        let momentum = if let Some(mut state) = state.map(|state| state.momentum) {
            state.moment_1 = state.moment_1 * self.beta_1 + grad.clone() * factor_1;
            state.moment_2 = state.moment_2 * self.beta_2 + grad.square() * factor_2;
            state.time += 1;
            state
        } else {
            AdaptiveMomentumState {
                time: 1,
                moment_1: grad.clone() * factor_1,
                moment_2: grad.square() * factor_2,
                max_moment_2: None,
            }
        };
        let time = momentum.time as i32;
        let moment_1 = momentum.moment_1.clone() / (1.0 - self.beta_1.powi(time));
        let moment_2 = momentum.moment_2.clone() / (1.0 - self.beta_2.powi(time));
        let update = moment_1 / (moment_2.sqrt() + self.epsilon);
        let tensor = if D >= 2 && self.weight_decay != 0.0 {
            tensor * (1.0 - learning_rate * f64::from(self.weight_decay))
        } else {
            tensor
        };
        (
            tensor - update * learning_rate,
            Some(SelectiveAdamWState { momentum }),
        )
    }

    fn to_device<const D: usize>(mut state: Self::State<D>, device: &Device) -> Self::State<D> {
        state.momentum = state.momentum.to_device(device);
        state
    }
}

pub fn selective_adamw(weight_decay: f32, gradient_clip: f32) -> ModuleOptimizer {
    use burn::grad_clipping::GradientClipping;

    ModuleOptimizer::from(adamw_parameters(weight_decay, None))
        .with_grad_clipping(GradientClipping::Norm(gradient_clip))
}

// The trainer owns its clipping policy. Keep clipping on the outer optimizer in the
// public builder so a caller can still replace it with ModuleOptimizer::with_grad_clipping.
pub(crate) fn training_adamw(weight_decay: f32, gradient_clip: f32) -> ModuleOptimizer {
    ModuleOptimizer::from(adamw_parameters(weight_decay, Some(gradient_clip)))
}

/// Keep Burn's velocity record so old SGD checkpoints can resume with either path.
#[derive(Clone)]
struct ClippedSgd {
    momentum: f32,
    limit: f32,
    fallback: Sgd,
}

impl ClippedSgd {
    fn new(momentum: f64, limit: f32) -> Self {
        let fallback = SgdConfig::new()
            .with_momentum(Some(
                MomentumConfig::new()
                    .with_momentum(momentum)
                    .with_dampening(0.)
                    .with_nesterov(true),
            ))
            .build();
        Self {
            momentum: momentum as f32,
            limit,
            fallback,
        }
    }
}

impl Optimizer for ClippedSgd {
    type State<const D: usize> = SgdState<D>;

    fn step<const D: usize>(
        &self,
        lr: f64,
        weight: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        let velocity = state
            .as_ref()
            .and_then(|s| s.momentum.as_ref())
            .map(|m| &m.velocity);
        if let Some([weight, velocity]) = clipped::sgd(
            self.limit,
            self.momentum,
            lr as f32,
            &weight,
            &grad,
            velocity,
        ) {
            return (
                weight,
                Some(SgdState {
                    momentum: Some(burn::optim::momentum::MomentumState { velocity }),
                }),
            );
        }
        let grad = burn::grad_clipping::GradientClipping::Norm(self.limit).clip_gradient(grad);
        self.fallback.step(lr, weight, grad, state)
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        Sgd::to_device(state, device)
    }
}

pub(crate) fn training_sgd(momentum: f64, limit: f32) -> ModuleOptimizer {
    ModuleOptimizer::from(ClippedSgd::new(momentum, limit))
}

fn adamw_parameters(weight_decay: f32, clip: Option<f32>) -> SelectiveAdamW {
    SelectiveAdamW {
        clip,
        weight_decay,
        beta_1: 0.9,
        beta_2: 0.999,
        epsilon: 1e-8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::nn::LinearConfig;

    #[test]
    fn decay_is_role_based_and_exclusive() {
        let manifest = classify_parameters(&[
            ParameterDescriptor {
                key: "conv.weight".into(),
                shape: vec![4, 3, 3, 3],
                role: ParameterRole::ConvWeight,
                trainable: true,
            },
            ParameterDescriptor {
                key: "bn.gamma".into(),
                shape: vec![4],
                role: ParameterRole::NormalizationScale,
                trainable: true,
            },
            ParameterDescriptor {
                key: "head.bias".into(),
                shape: vec![3],
                role: ParameterRole::Bias,
                trainable: true,
            },
        ])
        .unwrap();
        assert_eq!(manifest.parameters["conv.weight"], ParameterGroup::Decay);
        assert_eq!(manifest.parameters["bn.gamma"], ParameterGroup::NoDecay);
        assert_eq!(manifest.parameters.len(), 3);
    }

    #[test]
    fn selective_decay_changes_weight_but_not_bias() {
        let device = burn::tensor::Device::flex().autodiff();
        let model = LinearConfig::new(2, 2).with_bias(true).init(&device);
        let zeros = Tensor::<2>::zeros([1, 2], &device);
        let ones = Tensor::<2>::ones([1, 2], &device);
        let before_bias_only = model.forward(zeros.clone()).into_data();
        let before_with_weight = model.forward(ones.clone()).into_data();
        let model = apply_selective_weight_decay(model, 0.1, 0.5);
        let after_bias_only = model.forward(zeros).into_data();
        let after_with_weight = model.forward(ones).into_data();
        assert_eq!(before_bias_only, after_bias_only);
        assert_ne!(before_with_weight, after_with_weight);
    }

    #[test]
    fn clipped_sgd_resumes_burn_velocity_in_both_directions() {
        use burn::{grad_clipping::GradientClipping, nn::Linear, optim::GradientsParams};

        let device = Device::flex().autodiff();
        let model = LinearConfig::new(2, 1).with_bias(false).init(&device);
        let stock = || {
            ModuleOptimizer::from(ClippedSgd::new(0.9, LIMIT).fallback)
                .with_grad_clipping(GradientClipping::Norm(LIMIT))
        };
        let step = |opt: &mut ModuleOptimizer, model: Linear| {
            let input = Tensor::<2>::from_floats([[3., -4.]], &device);
            let grad = GradientsParams::from_grads(model.forward(input).sum().backward(), &model);
            opt.step(0.01, model, grad)
        };

        let mut reference = stock();
        let first = step(&mut reference, model);
        let mut resumed = training_sgd(0.9, LIMIT).load_record(reference.to_record());
        let second = step(&mut resumed, first.clone());
        let expected = step(&mut reference, first);
        assert_close(&second.weight.val(), &expected.weight.val());
        let mut restored = stock().load_record(resumed.to_record());
        assert_close(
            &step(&mut restored, second).weight.val(),
            &step(&mut reference, expected).weight.val(),
        );
    }

    #[test]
    fn sgd_with_external_decay_keeps_training_weights() {
        use burn::{
            nn::Linear,
            optim::{GradientsParams, SgdConfig, momentum::MomentumConfig},
        };

        let device = Device::flex().autodiff();
        let mut model = LinearConfig::new(2, 2).with_bias(true).init(&device);
        let mut optimizer = SgdConfig::new()
            .with_momentum(Some(
                MomentumConfig::new()
                    .with_momentum(0.9)
                    .with_dampening(0.0)
                    .with_nesterov(true),
            ))
            .init();
        let input = Tensor::<2>::from_floats([[1.0, -2.0], [0.5, 3.0]], &device);
        let (learning_rate, penalty) = (0.01, 0.5);
        let factor = (1.0 - learning_rate * penalty) as f32;
        let weight = |model: &Linear| {
            model
                .weight
                .val()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap()
        };
        for step in 0..4 {
            let before = weight(&model);
            let loss = model.forward(input.clone()).powi_scalar(2).sum();
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(learning_rate, model, gradients);
            model = apply_selective_weight_decay(model, learning_rate, penalty);
            assert!(
                model.weight.val().is_require_grad(),
                "step {step}: decayed weight is no longer a gradient leaf"
            );
            // Decay alone rescales the weight, so only a departure from `before * factor` shows
            // that the optimizer still received a weight gradient.
            let update = before
                .iter()
                .zip(weight(&model))
                .map(|(before, after)| (after - before * factor).abs())
                .fold(0.0, f32::max);
            assert!(
                update > 1e-5,
                "step {step}: weight decayed without an update"
            );
        }
    }

    #[test]
    fn clipped_adamw_matches_pytorch_steps_and_moments() {
        check_pytorch_steps(Device::flex());
    }

    fn check_pytorch_steps(device: Device) {
        // PyTorch 2.11 CPU, clip_grad_norm_([weight], 1), then AdamW(lr=.01, weight_decay=.1).
        // The clipped, unclipped, zero and sign-reversing steps exercise the persisted moments.
        let cases = [
            (
                [3., -4.],
                [0.989, -1.988],
                [0.06, -0.08],
                [0.00036, 0.00064],
            ),
            (
                [0.02, 0.04],
                [0.9810662, -1.9796916],
                [0.056, -0.068],
                [0.00036004, 0.00064096],
            ),
            (
                [0., 0.],
                [0.9747167, -1.9728262],
                [0.0504, -0.0612],
                [0.0003596799, 0.0006403188],
            ),
            (
                [-8., 6.],
                [0.9757558, -1.9711394],
                [-0.03464, 0.00492],
                [0.0009993201, 0.0009996785],
            ),
        ];
        let optimizer = adamw_parameters(0.1, Some(1.));
        let mut weight = Tensor::<2>::from_floats([[1., -2.]], &device);
        let mut state = None;
        for (i, (grad, values, first, second)) in cases.into_iter().enumerate() {
            (weight, state) =
                optimizer.step(0.01, weight, Tensor::from_floats([grad], &device), state);
            let momentum = &state.as_ref().unwrap().momentum;
            assert_eq!(momentum.time, i + 1);
            for (tensor, expected, tolerance) in [
                (&weight, values, 2e-6),
                (&momentum.moment_1, first, 3e-7),
                (&momentum.moment_2, second, 3e-8),
            ] {
                let data = tensor.to_data();
                for (value, reference) in data.as_slice::<f32>().unwrap().iter().zip(expected) {
                    assert!(
                        (value - reference).abs() < tolerance,
                        "step {i}: {value} vs {reference}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_clipped_adamw_matches_weights_and_resume_state() {
        check_pytorch_steps(crate::default_wgpu_device().0);
        check_clipped_steps(
            adamw_parameters(0.25, Some(LIMIT)),
            adamw_parameters(0.25, None),
            |got, want| {
                assert_eq!(got.momentum.time, want.momentum.time);
                assert_close(&got.momentum.moment_1, &want.momentum.moment_1);
                assert_close(&got.momentum.moment_2, &want.momentum.moment_2);
            },
        );
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_clipped_sgd_matches_weights_and_resume_state() {
        let fused = ClippedSgd::new(0.9, LIMIT);
        let reference = fused.fallback.clone();
        check_clipped_steps(fused, reference, |got, want| {
            assert_close(
                &got.momentum.as_ref().unwrap().velocity,
                &want.momentum.as_ref().unwrap().velocity,
            );
        });
    }

    const LIMIT: f32 = 0.7;

    fn assert_close(a: &Tensor<2>, b: &Tensor<2>) {
        a.to_data()
            .assert_approx_eq::<f32>(&b.to_data(), burn::tensor::Tolerance::rel_abs(2e-5, 2e-6));
    }

    fn check_clipped_steps<F: Optimizer, R: Optimizer>(
        fused: F,
        reference: R,
        check_state: impl Fn(&F::State<2>, &R::State<2>),
    ) {
        use burn::{grad_clipping::GradientClipping, tensor::TensorData};
        let device = crate::default_wgpu_device().0;
        for rows in [9, 129, 20_173] {
            let shape = [rows, 13];
            let values = (0..rows * 13).map(|i| (i % 19) as f32 - 9.).collect();
            let data = TensorData::new(values, shape);
            let reference_samples = Tensor::<2>::from_data(data.clone(), &Device::flex());
            let samples = Tensor::<2>::from_data(data, &device);
            let mut weight = samples.clone().transpose();
            let mut expected = reference_samples.clone().transpose();
            let (mut state, mut reference_state) = (None, None);
            for scale in [0.002, 2., 0., -0.001] {
                let grad = (samples.clone() * scale).transpose();
                (expected, reference_state) = reference.step(
                    0.01,
                    expected,
                    GradientClipping::Norm(LIMIT)
                        .clip_gradient((reference_samples.clone() * scale).transpose()),
                    reference_state,
                );
                (weight, state) = fused.step(0.01, weight, grad, state);
                assert_close(&weight, &expected);
                check_state(state.as_ref().unwrap(), reference_state.as_ref().unwrap());
            }
        }
    }

    #[test]
    fn selective_adamw_decays_matrices_but_not_vectors() {
        let device = burn::tensor::Device::flex();
        let optimizer = SelectiveAdamW {
            clip: None,
            weight_decay: 0.5,
            beta_1: 0.9,
            beta_2: 0.999,
            epsilon: 1e-8,
        };
        let matrix = Tensor::<2>::ones([1, 1], &device);
        let matrix_grad = Tensor::<2>::ones([1, 1], &device);
        let vector = Tensor::<1>::ones([1], &device);
        let vector_grad = Tensor::<1>::ones([1], &device);
        let matrix = optimizer.step(0.1, matrix, matrix_grad, None).0;
        let vector = optimizer.step(0.1, vector, vector_grad, None).0;
        let matrix = matrix.into_data().as_slice::<f32>().unwrap()[0];
        let vector = vector.into_data().as_slice::<f32>().unwrap()[0];
        assert!((matrix - 0.85).abs() < 1e-5);
        assert!((vector - 0.9).abs() < 1e-5);
    }
}
