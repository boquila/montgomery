mod blend;
use serde::{Deserialize, Serialize};

use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    optim::GradientsParams,
    tensor::Tensor,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmaState {
    pub updates: u64,
    pub base_decay: f64,
}

impl EmaState {
    pub fn new(base_decay: f64) -> Result<Self, &'static str> {
        if !base_decay.is_finite() || !(0.0..1.0).contains(&base_decay) {
            return Err("EMA decay must be finite and in (0, 1)");
        }
        Ok(Self {
            updates: 0,
            base_decay,
        })
    }

    /// Ultralytics/YOLOX warm EMA decay: `decay * (1 - exp(-updates / 2000))`.
    pub fn next_decay(&mut self) -> f64 {
        self.updates += 1;
        self.base_decay * (1.0 - (-(self.updates as f64) / 2000.0).exp())
    }

    pub fn update_slice(&mut self, ema: &mut [f32], current: &[f32]) -> Result<(), &'static str> {
        if ema.len() != current.len() {
            return Err("EMA and current tensor shapes differ");
        }
        if current.iter().any(|value| !value.is_finite()) {
            return Err("current parameter contains a non-finite value");
        }
        let decay = self.next_decay() as f32;
        for (ema, current) in ema.iter_mut().zip(current) {
            *ema = *ema * decay + *current * (1.0 - decay);
        }
        if ema.iter().any(|value| !value.is_finite()) {
            return Err("EMA parameter contains a non-finite value");
        }
        Ok(())
    }
}

/// Copy a training model into an EMA model that owns its BatchNorm running statistics.
///
/// `Clone` shares each `RunningState`'s storage, so a cloned EMA would read and overwrite the
/// live model's statistics instead of averaging them. `Module::train` rebuilds every running
/// state with the same parameter ID and separate storage, and keeps parameter values and IDs.
pub fn init_model<M: Module>(model: &M) -> M {
    model.clone().train()
}

/// Update every floating model parameter and running buffer with one warm-decay EMA step.
///
/// Tensors are paired by stable parameter ID through Burn's dimension-erased parameter container,
/// then blended on the backend device. This covers trainable parameters and BN running state
/// without synchronizing every tensor to the host.
pub fn update_model<M>(ema: M, current: &M, state: &mut EmaState) -> Result<M, &'static str>
where
    M: Module,
{
    update_except(ema, current, state, &Default::default(), u64::MAX)
}

pub(crate) fn update_except<M: Module>(
    ema: M,
    current: &M,
    state: &mut EmaState,
    frozen: &std::collections::HashSet<burn::module::ParamId>,
    total_steps: u64,
) -> Result<M, &'static str> {
    struct Collector<'a> {
        frozen: &'a std::collections::HashSet<burn::module::ParamId>,
        values: GradientsParams,
    }
    impl ModuleVisitor for Collector<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if self.frozen.contains(&param.id) {
                return;
            }
            self.values.register(param.id, param.val());
        }
    }
    let mut collector = Collector {
        frozen,
        values: GradientsParams::new(),
    };
    // A direct visit sees BatchNorm statistics one forward late. The validation view flushes
    // pending RunningState updates on-device and shares the live parameter storage.
    current.valid().visit(&mut collector);
    let decay = state.next_decay() as f32;
    struct EmaMapper<'a> {
        frozen: &'a std::collections::HashSet<burn::module::ParamId>,
        current: GradientsParams,
        decay: f32,
        direct: bool,
        error: Option<&'static str>,
    }
    impl ModuleMapper for EmaMapper<'_> {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            if self.frozen.contains(&param.id) {
                return param;
            }
            let (id, tensor, mapper) = param.consume();
            let Some(current) = self.current.remove::<D>(id) else {
                self.error = Some("EMA model parameter IDs differ from current model");
                return Param::from_mapped_value(id, tensor, mapper);
            };
            if current.dims() != tensor.dims() {
                self.error = Some("EMA and current parameter shapes differ");
                return Param::from_mapped_value(id, tensor, mapper);
            }
            // Both inputs to the blend must be outside autodiff, including a freshly initialized EMA.
            let tensor = tensor.without_autodiff();
            let tensor = if self.direct
                && let Some(result) = blend::apply(&tensor, &current, self.decay)
            {
                result
            } else {
                tensor * self.decay + current * (1.0 - self.decay)
            };
            Param::from_mapped_value(id, tensor, mapper)
        }
    }
    let mut mapper = EmaMapper {
        frozen,
        current: collector.values,
        decay,
        // A direct kernel avoids per-shape fusion setup on short runs. Over
        // many updates Burn's grouped execution has lower steady-state cost.
        direct: total_steps <= 64,
        error: None,
    };
    let ema = ema.map(&mut mapper);
    if let Some(error) = mapper.error {
        return Err(error);
    }
    if !mapper.current.is_empty() {
        return Err("current model contains parameters absent from EMA model");
    }
    Ok(ema)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{module::ModuleMapper, nn::LinearConfig};

    #[test]
    fn updates_once_and_persists_counter() {
        let mut state = EmaState::new(0.9999).unwrap();
        let mut ema = [0.0];
        state.update_slice(&mut ema, &[1.0]).unwrap();
        assert_eq!(state.updates, 1);
        let restored: EmaState =
            serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        assert_eq!(state, restored);
    }

    #[test]
    fn model_ema_updates_parameters_by_stable_id() {
        struct AddOne;
        impl ModuleMapper for AddOne {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                let (id, value, mapper) = param.consume();
                Param::from_mapped_value(id, value + 1.0, mapper)
            }
        }
        let device = burn::tensor::Device::flex();
        let initial = LinearConfig::new(2, 2).init(&device);
        let current = initial.clone().map(&mut AddOne);
        let mut state = EmaState::new(0.9999).unwrap();
        let ema = update_model(initial.clone(), &current, &mut state).unwrap();
        let input = Tensor::<2>::ones([1, 2], &device);
        let before = initial.forward(input.clone()).into_data();
        let after = ema.forward(input.clone()).into_data();
        let target = current.forward(input).into_data();
        assert_ne!(before, after);
        let after = after.as_slice::<f32>().unwrap();
        let target = target.as_slice::<f32>().unwrap();
        assert!(after.iter().zip(target).all(|(a, b)| (a - b).abs() < 5e-3));
        assert_eq!(state.updates, 1);
    }

    #[test]
    fn resumed_ema_preserves_values_and_parameter_training_state() {
        use crate::training::checkpoint::{decode_record, encode_record};

        let device = burn::tensor::Device::flex().autodiff();
        let initial = LinearConfig::new(2, 1).init(&device);
        let mut live = initial.clone();
        live.weight = live
            .weight
            .map(|value| (value + 1.0).detach().require_grad());
        let mut state = EmaState {
            base_decay: 0.9999,
            updates: 2000,
        };
        let ema = update_model(init_model(&initial), &live, &mut state).unwrap();
        assert!(!ema.weight.val().is_autodiff());
        assert!(live.weight.val().is_require_grad());

        let bytes = encode_record(ema.clone().into_record()).unwrap();
        let restored = init_model(&initial).load_record(decode_record(bytes, &device).unwrap());
        let mut resumed_state = state.clone();
        let expected = update_model(ema, &live, &mut state).unwrap();
        let resumed = update_model(restored, &live, &mut resumed_state).unwrap();
        assert_eq!(resumed_state, state);
        assert_eq!(state.updates, 2002);
        assert_eq!(resumed.weight.id, live.weight.id);
        assert_eq!(
            resumed.weight.val().into_data(),
            expected.weight.val().into_data()
        );
        assert!(resumed.train().weight.val().is_require_grad());
    }

    #[test]
    fn optimizer_step_ema_includes_the_latest_batch_norm_statistics() {
        use burn::{nn::BatchNormConfig, optim::SgdConfig, tensor::Device};

        let device = Device::flex().autodiff();
        let live = BatchNormConfig::new(1).init(&device);
        let ema = init_model(&live);
        let input = Tensor::<2>::from_floats([[2.0], [6.0]], &device);
        let gradients = GradientsParams::from_grads(live.forward(input).mean().backward(), &live);
        let live = SgdConfig::new().init().step(0.01, live, gradients);
        let mut state = EmaState::new(0.9999).unwrap();
        let decay = state.clone().next_decay() as f32;
        let ema = update_model(ema, &live, &mut state).unwrap();

        // Inspect only after the step: reading live stats earlier would flush Burn's pending update.
        for (live, ema, initial, expected) in [
            (live.running_mean, ema.running_mean, 0.0, 0.4),
            (live.running_var, ema.running_var, 1.0, 1.3),
        ] {
            let actual = live.value_sync().into_scalar::<f32>();
            assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
            let actual = ema.value_sync().into_scalar::<f32>();
            let expected = decay * initial + (1.0 - decay) * expected;
            assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
        }
    }
}
