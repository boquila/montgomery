use std::{
    collections::BTreeMap,
    error::Error,
    fmt,
    time::{Duration, Instant},
};

use burn::{
    module::Module,
    optim::{GradientsAccumulator, GradientsParams, ModuleOptimizer},
    tensor::{Tensor, Transaction},
};

use crate::training::{
    TrainingConfig,
    checkpoint::CheckpointManifest,
    loss::common::LossOutput,
    report::{RunDirectory, StepEvent},
    scheduler::LrScheduler,
    state::TrainingState,
};

const DIAGNOSTIC_CHUNK_SIZE: usize = 1024;
struct DeferredDiagnostic {
    event_index: usize,
    batch_index: usize,
    component: Option<String>,
    total: bool,
    value: Tensor<1>,
}

fn diagnostic_chunk_full(events: &[StepEvent]) -> bool {
    events.len() >= DIAGNOSTIC_CHUNK_SIZE
}

/// Family-specific model adapter used by the explicit native loop.
pub trait TrainableTask: Module {
    type Batch;

    fn frozen_parameters(&self) -> Vec<burn::module::ParamId> {
        Vec::new()
    }

    fn forward_loss(&self, batch: &Self::Batch, context: LossContext)
    -> Result<LossOutput, String>;
}

/// Native sources may provide a compact batch while public callers use the model's standard batch.
pub(crate) trait BatchLoss<M: TrainableTask> {
    fn loss(&self, model: &M, context: LossContext) -> Result<LossOutput, String>;
}

impl<M: TrainableTask> BatchLoss<M> for M::Batch {
    fn loss(&self, model: &M, context: LossContext) -> Result<LossOutput, String> {
        model.forward_loss(self, context)
    }
}

/// Bounded, epoch-scoped batch producer. Implementations may decode and prefetch lazily, but must
/// yield exactly `batch_count` batches in deterministic order.
pub trait EpochBatchSource<Batch> {
    fn batch_count(&self) -> usize;
    fn next_batch(&mut self) -> Result<Option<Batch>, String>;
}

/// Epoch-dependent loss settings and reusable detection geometry. The loss schedule is
/// restored from [`TrainingState`], and the grid is rebuilt on demand.
#[derive(Debug)]
pub struct LossContext<'a> {
    pub anchors: &'a mut super::geometry::AnchorCache,
    pub yolox_l1: bool,
    pub one_to_many: f32,
    pub one_to_one: f32,
}

impl<'a> LossContext<'a> {
    pub(crate) fn from_state(
        state: &TrainingState,
        anchors: &'a mut super::geometry::AnchorCache,
    ) -> Self {
        let (one_to_many, one_to_one) = state.dual_loss.as_ref().map_or((1.0, 1.0), |schedule| {
            (schedule.one_to_many, schedule.one_to_one)
        });
        Self {
            anchors,
            yolox_l1: state.yolox_l1,
            one_to_many,
            one_to_one,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpochSummary {
    pub mean_loss: f32,
    pub mean_components: BTreeMap<String, f32>,
    pub microbatches: usize,
    pub optimizer_steps: usize,
}

/// Stateful run owner. Concrete model dispatch happens once, then
/// [`train_epoch`](Self::train_epoch) remains fully monomorphized over the task and batch source.
pub struct Trainer {
    pub config: TrainingConfig,
    pub state: TrainingState,
    pub scheduler: LrScheduler,
    pub run: RunDirectory,
}

impl Trainer {
    pub fn create(
        config: TrainingConfig,
        name: &str,
        batches_per_epoch: usize,
    ) -> Result<Self, EngineError> {
        config
            .validate()
            .map_err(|error| EngineError(error.to_string()))?;
        if batches_per_epoch == 0 {
            return Err(EngineError("training split produces no batches".into()));
        }
        let optimizer_steps_per_epoch = batches_per_epoch.div_ceil(config.accumulation);
        let total_steps = optimizer_steps_per_epoch
            .checked_mul(config.epochs)
            .ok_or_else(|| EngineError("optimizer step count overflow".into()))?
            as u64;
        let warmup_steps = match config.schedule {
            crate::training::config::ScheduleKind::YoloxWarmCosine => config.warmup_steps,
            _ => config.warmup_steps.min(total_steps.saturating_sub(1)),
        };
        let scheduler = LrScheduler::new(
            config.schedule,
            config.initial_lr,
            config.final_lr_ratio,
            warmup_steps,
            total_steps,
        )
        .map_err(|error| EngineError(error.into()))?;
        let mut state = TrainingState::new(config.seed);
        if crate::training::dispatch::recipe_for(config.model.architecture).end_to_end {
            state.dual_loss = Some(crate::training::state::DualLossSchedule::new(config.epochs));
        }
        let run = RunDirectory::create(&config, name).map_err(EngineError::io)?;
        Ok(Self {
            config,
            state,
            scheduler,
            run,
        })
    }

    pub fn from_checkpoint(checkpoint: impl AsRef<std::path::Path>) -> Result<Self, EngineError> {
        let checkpoint = checkpoint.as_ref();
        let manifest = crate::training::checkpoint::load(checkpoint)
            .map_err(|error| EngineError(error.to_string()))?;
        Self::from_manifest(checkpoint, manifest)
    }

    pub(super) fn from_manifest(
        checkpoint: &std::path::Path,
        manifest: CheckpointManifest,
    ) -> Result<Self, EngineError> {
        let run_root = checkpoint
            .parent()
            .and_then(std::path::Path::parent)
            .ok_or_else(|| {
                EngineError("checkpoint is not inside a run checkpoints directory".into())
            })?;
        let run = RunDirectory::open(run_root).map_err(EngineError::io)?;
        Ok(Self {
            config: manifest.config,
            state: manifest.state,
            scheduler: manifest.scheduler,
            run,
        })
    }

    pub fn train_epoch<M, F, S>(
        &mut self,
        model: M,
        optimizer: ModuleOptimizer,
        batches: &mut S,
        external_weight_decay: bool,
        after_step: F,
    ) -> Result<(M, ModuleOptimizer, EpochSummary), EngineError>
    where
        M: TrainableTask,
        F: FnMut(&M, u64) -> Result<(), String>,
        S: EpochBatchSource<M::Batch> + ?Sized,
    {
        self.train_batches(model, optimizer, batches, external_weight_decay, after_step)
    }

    pub(crate) fn train_batches<M, B, F, S>(
        &mut self,
        mut model: M,
        mut optimizer: ModuleOptimizer,
        batches: &mut S,
        external_weight_decay: bool,
        mut after_step: F,
    ) -> Result<(M, ModuleOptimizer, EpochSummary), EngineError>
    where
        M: TrainableTask,
        F: FnMut(&M, u64) -> Result<(), String>,
        B: BatchLoss<M>,
        S: EpochBatchSource<B> + ?Sized,
    {
        let batch_count = batches.batch_count();
        if batch_count == 0 {
            return Err(EngineError("cannot train an empty epoch".into()));
        }
        let mut accumulator = GradientsAccumulator::<M>::new();
        let mut loss_sum = 0.0_f64;
        let mut component_sums = BTreeMap::<String, f64>::new();
        let diagnostic_capacity = batch_count.min(DIAGNOSTIC_CHUNK_SIZE);
        let mut events = Vec::with_capacity(diagnostic_capacity);
        let mut deferred = Vec::<DeferredDiagnostic>::with_capacity(diagnostic_capacity);
        let mut deferred_totals =
            Vec::<DeferredDiagnostic>::with_capacity(self.config.accumulation.min(batch_count));
        let mut optimizer_steps = 0;
        let mut anchors = Default::default();
        let mut group_start = 0;
        let profile = std::env::var_os("MONTGOMERY_PROFILE_TRAINING").is_some();
        let mut data_time = Duration::ZERO;
        let mut forward_time = Duration::ZERO;
        let mut backward_time = Duration::ZERO;
        let mut optimizer_time = Duration::ZERO;
        let mut after_step_time = Duration::ZERO;
        while group_start < batch_count {
            let group_len = self.config.accumulation.min(batch_count - group_start);
            let group_end = group_start + group_len;
            deferred_totals.clear();
            let mut direct_gradients = None;
            let mut group_device = None;
            for batch_index in group_start..group_end {
                let data_started = Instant::now();
                let batch = batches.next_batch().map_err(EngineError)?.ok_or_else(|| {
                    EngineError(format!(
                        "epoch batch source ended at batch {batch_index} of {batch_count}"
                    ))
                })?;
                if profile {
                    data_time += data_started.elapsed();
                }
                let forward_started = Instant::now();
                let mut output = batch
                    .loss(&model, LossContext::from_state(&self.state, &mut anchors))
                    .map_err(EngineError)?;
                let device = output.total.device();
                if profile {
                    device
                        .sync()
                        .map_err(|error| EngineError(error.to_string()))?;
                    forward_time += forward_started.elapsed();
                }
                let total_value = output.total_value;
                let has_deferred_total = output.has_deferred_total();
                if !output.finite || (!has_deferred_total && !total_value.is_finite()) {
                    return Err(EngineError(format!(
                        "non-finite loss at epoch {} batch {}",
                        self.state.epoch, batch_index
                    )));
                }
                if !has_deferred_total {
                    loss_sum += f64::from(total_value);
                }
                let output_deferred = std::mem::take(&mut output.deferred);
                let backward_loss = output.backward_loss(group_len);
                let event_index = events.len();
                events.push(StepEvent {
                    epoch: self.state.epoch,
                    micro_step: self.state.micro_step + (batch_index - group_start + 1) as u64,
                    optimizer_step: self.state.optimizer_step,
                    learning_rate: self.scheduler.current_lr(),
                    total_loss: total_value,
                    components: output.components,
                    targets: output.targets,
                    foreground: output.foreground,
                });
                for value in output_deferred {
                    let diagnostic = DeferredDiagnostic {
                        event_index,
                        batch_index,
                        component: value.component,
                        total: value.total,
                        value: value.value,
                    };
                    if diagnostic.total {
                        deferred_totals.push(diagnostic);
                    } else {
                        deferred.push(diagnostic);
                    }
                }
                // Read the group losses while the final backward pass is still unqueued.
                // A failed group cannot update the optimizer, scheduler, or EMA.
                if batch_index + 1 == group_end {
                    resolve_deferred_totals(
                        self.state.epoch,
                        &mut deferred_totals,
                        &mut events,
                        &mut loss_sum,
                    )?;
                }
                let backward_started = Instant::now();
                let gradients = GradientsParams::from_grads(backward_loss.backward(), &model);
                if profile {
                    device
                        .sync()
                        .map_err(|error| EngineError(error.to_string()))?;
                    backward_time += backward_started.elapsed();
                }
                group_device = Some(device);
                if gradients.is_empty() {
                    return Err(EngineError("loss produced no model gradients".into()));
                }
                if group_len == 1 {
                    direct_gradients = Some(gradients);
                } else {
                    accumulator.accumulate(&model, gradients);
                }
            }
            let lr = self.scheduler.step();
            let optimizer_started = Instant::now();
            let gradients = direct_gradients.unwrap_or_else(|| accumulator.grads());
            model = optimizer.step(lr, model, gradients);
            if external_weight_decay {
                model = crate::training::optimizer::apply_selective_weight_decay(
                    model,
                    lr,
                    self.config.weight_decay,
                );
            }
            if profile {
                group_device
                    .as_ref()
                    .expect("a training group has a device")
                    .sync()
                    .map_err(|error| EngineError(error.to_string()))?;
                optimizer_time += optimizer_started.elapsed();
            }
            // Advance persisted progress only after the complete group has updated the model.
            self.state.micro_step += group_len as u64;
            self.state.next_batch = group_end;
            self.state.optimizer_step += 1;
            self.state.accumulation_position = 0;
            let after_step_started = Instant::now();
            after_step(&model, self.state.optimizer_step).map_err(EngineError)?;
            // Bound queued optimizer and EMA work to one completed step.
            group_device
                .as_ref()
                .expect("a training group has a device")
                .sync()
                .map_err(|error| EngineError(error.to_string()))?;
            if profile {
                after_step_time += after_step_started.elapsed();
            }
            optimizer_steps += 1;
            group_start = group_end;
            if diagnostic_chunk_full(&events) {
                flush_events(
                    &self.run,
                    self.state.epoch,
                    &mut deferred,
                    &mut events,
                    &mut loss_sum,
                    &mut component_sums,
                )?;
            }
        }
        flush_events(
            &self.run,
            self.state.epoch,
            &mut deferred,
            &mut events,
            &mut loss_sum,
            &mut component_sums,
        )?;
        let mean_loss = (loss_sum / batch_count as f64) as f32;
        let mean_components = component_sums
            .into_iter()
            .map(|(name, value)| (name, (value / batch_count as f64) as f32))
            .collect();
        if profile {
            eprintln!(
                "training-profile epoch={} batches={} data_ms={:.3} forward_ms={:.3} backward_ms={:.3} optimizer_ms={:.3} after_step_ms={:.3}",
                self.state.epoch + 1,
                batch_count,
                data_time.as_secs_f64() * 1e3,
                forward_time.as_secs_f64() * 1e3,
                backward_time.as_secs_f64() * 1e3,
                optimizer_time.as_secs_f64() * 1e3,
                after_step_time.as_secs_f64() * 1e3,
            );
        }
        self.state.epoch += 1;
        self.state.next_batch = 0;
        if let Some(schedule) = &mut self.state.dual_loss {
            schedule.complete_epoch();
        }
        self.state
            .resolve_augmentation_phase(self.config.epochs, self.config.augmentation.close_mosaic);
        if matches!(
            crate::training::dispatch::recipe_for(self.config.model.architecture).loss,
            crate::training::dispatch::LossFamily::YoloxSimOta
        ) {
            self.state.no_augmentation =
                self.state.augmentation_phase == crate::data::augmentation::PipelinePhase::Closed;
            self.state.yolox_l1 = self.state.no_augmentation;
        }
        Ok((
            model,
            optimizer,
            EpochSummary {
                mean_loss,
                mean_components,
                microbatches: batch_count,
                optimizer_steps,
            },
        ))
    }
}

fn resolve_deferred_totals(
    epoch: usize,
    deferred: &mut Vec<DeferredDiagnostic>,
    events: &mut [StepEvent],
    loss_sum: &mut f64,
) -> Result<(), EngineError> {
    if deferred.is_empty() {
        return Ok(());
    }
    debug_assert!(deferred.iter().all(|item| item.total));
    let transaction = deferred
        .iter()
        .fold(Transaction::default(), |transaction, item| {
            transaction.register(item.value.clone())
        });
    let values = transaction.execute();
    assert_eq!(
        values.len(),
        deferred.len(),
        "deferred total count must be preserved"
    );
    for (diagnostic, value) in deferred.drain(..).zip(values) {
        let value = value
            .as_slice::<f32>()
            .expect("loss totals must use f32 storage")[0];
        if !value.is_finite() {
            return Err(EngineError(format!(
                "non-finite loss at epoch {epoch} batch {}",
                diagnostic.batch_index,
            )));
        }
        *loss_sum += f64::from(value);
        events[diagnostic.event_index].total_loss = value;
        if let Some(component) = diagnostic.component {
            events[diagnostic.event_index]
                .components
                .insert(component, value);
        }
    }
    Ok(())
}

fn flush_events(
    run: &RunDirectory,
    epoch: usize,
    deferred: &mut Vec<DeferredDiagnostic>,
    events: &mut Vec<StepEvent>,
    loss_sum: &mut f64,
    component_sums: &mut BTreeMap<String, f64>,
) -> Result<(), EngineError> {
    if !deferred.is_empty() {
        let transaction = deferred
            .iter()
            .fold(Transaction::default(), |transaction, item| {
                transaction.register(item.value.clone())
            });
        let values = transaction.execute();
        assert_eq!(
            values.len(),
            deferred.len(),
            "diagnostic count must be preserved"
        );
        for (diagnostic, value) in deferred.drain(..).zip(values) {
            let value = value
                .as_slice::<f32>()
                .expect("loss diagnostics must use f32 storage")[0];
            if !value.is_finite() {
                return Err(EngineError(format!(
                    "non-finite loss at epoch {epoch} batch {}",
                    diagnostic.batch_index,
                )));
            }
            if diagnostic.total {
                *loss_sum += f64::from(value);
                events[diagnostic.event_index].total_loss = value;
            }
            if let Some(component) = diagnostic.component {
                events[diagnostic.event_index]
                    .components
                    .insert(component, value);
            }
        }
    }
    for event in events.iter() {
        for (name, value) in &event.components {
            *component_sums.entry(name.clone()).or_default() += f64::from(*value);
        }
    }
    run.append_events(events).map_err(EngineError::io)?;
    events.clear();
    Ok(())
}

#[derive(Debug)]
pub struct EngineError(String);

impl EngineError {
    fn io(error: std::io::Error) -> Self {
        Self(error.to_string())
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl Error for EngineError {}

#[cfg(test)]
mod tests {
    use super::{
        DIAGNOSTIC_CHUNK_SIZE, DeferredDiagnostic, Trainer, diagnostic_chunk_full,
        resolve_deferred_totals,
    };
    use burn::tensor::Tensor;

    fn event() -> crate::training::report::StepEvent {
        crate::training::report::StepEvent {
            epoch: 0,
            micro_step: 0,
            optimizer_step: 0,
            learning_rate: 0.0,
            total_loss: 0.0,
            components: Default::default(),
            targets: 0,
            foreground: 0,
        }
    }

    #[test]
    fn trainer_preserves_explicit_warmup_and_records_the_resolved_recipe() {
        use crate::{
            ModelId,
            training::{ModelSpec, TrainingConfig},
        };
        let spec = ModelSpec::new(ModelId::YoloxNano, vec!["object".into()], None).unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("montgomery-warmup-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        for (requested, expected) in [(Some(0), 0), (Some(7), 7), (None, 500)] {
            let mut config = TrainingConfig::yolox(spec.clone(), "data.yaml".into(), root.clone());
            if let Some(steps) = requested {
                config.warmup_steps = steps;
            } else {
                config.set_automatic_warmup(100);
            }
            let trainer = Trainer::create(config, &format!("steps-{expected}"), 100).unwrap();
            let resolved: TrainingConfig = serde_json::from_slice(
                &std::fs::read(trainer.run.root.join("config.resolved.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(resolved.warmup_steps, expected);
            assert_eq!(trainer.scheduler.warmup_steps, expected);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn accumulation_releases_each_batch_and_commits_only_complete_groups() {
        use super::{EpochBatchSource, LossContext, TrainableTask};
        use crate::{
            ModelId,
            training::{ModelSpec, TrainingConfig, loss::common::LossOutput},
        };
        use burn::{
            nn::{Linear, LinearConfig},
            optim::SgdConfig,
        };
        use std::rc::{Rc, Weak};

        #[derive(burn::module::Module, Debug)]
        struct Probe {
            linear: Linear,
        }
        impl TrainableTask for Probe {
            type Batch = Rc<f32>;
            fn forward_loss(
                &self,
                batch: &Self::Batch,
                _: LossContext,
            ) -> Result<LossOutput, String> {
                let total = self.linear.weight.val().sum() * **batch;
                Ok(LossOutput {
                    total_value: f32::NAN,
                    deferred: vec![crate::training::loss::common::DeferredScalar::total(
                        total.clone(),
                    )],
                    total,
                    finite: true,
                    backward_multiplier: None,
                    components: Default::default(),
                    targets: 0,
                    foreground: 0,
                })
            }
        }
        struct Source {
            remaining: usize,
            previous: Weak<f32>,
            non_finite: bool,
        }
        impl EpochBatchSource<Rc<f32>> for Source {
            fn batch_count(&self) -> usize {
                4
            }
            fn next_batch(&mut self) -> Result<Option<Rc<f32>>, String> {
                assert!(self.previous.upgrade().is_none());
                if self.remaining == 0 {
                    return Ok(None);
                }
                let batch = Rc::new(if self.non_finite && self.remaining == 2 {
                    f32::NAN
                } else {
                    self.remaining as f32
                });
                self.remaining -= 1;
                self.previous = Rc::downgrade(&batch);
                Ok(Some(batch))
            }
        }
        let spec = ModelSpec::new(ModelId::YoloxNano, vec!["object".into()], None).unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "montgomery-accumulation-{}-{nonce}",
            std::process::id()
        ));
        for (available, non_finite, micro, updates) in [
            (4, false, 4, 2),
            (3, false, 3, 1),
            (2, false, 0, 0),
            (4, true, 0, 0),
        ] {
            let mut config = TrainingConfig::yolox(spec.clone(), "data.yaml".into(), root.clone());
            config.accumulation = 3;
            let mut trainer =
                Trainer::create(config, &format!("stream-{available}-{non_finite}"), 4).unwrap();
            let model = Probe {
                linear: LinearConfig::new(1, 1).init(&burn::tensor::Device::flex().autodiff()),
            };
            let mut source = Source {
                remaining: available,
                previous: Weak::new(),
                non_finite,
            };
            let mut ema = crate::training::ema::EmaState::new(0.9999).unwrap();
            let result = trainer.train_epoch(
                model,
                SgdConfig::new().init(),
                &mut source,
                false,
                |_, _| {
                    ema.next_decay();
                    Ok(())
                },
            );
            assert_eq!(result.is_ok(), available == 4 && !non_finite);
            assert_eq!(ema.updates, updates);
            assert_eq!(trainer.scheduler.next_step, updates);
            assert_eq!(
                (trainer.state.micro_step, trainer.state.optimizer_step),
                (micro, updates)
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn deferred_diagnostics_have_a_bounded_chunk() {
        let event = event();
        let mut events = vec![event; DIAGNOSTIC_CHUNK_SIZE - 1];
        assert!(!diagnostic_chunk_full(&events));
        events.push(events[0].clone());
        assert!(diagnostic_chunk_full(&events));
    }

    #[test]
    fn fresh_yolov10_training_uses_dual_loss_schedule() {
        use crate::{
            ModelId,
            training::{ModelSpec, TrainingConfig, state::DualLossSchedule},
        };
        let spec = ModelSpec::new(ModelId::Yolov10N, vec!["object".into()], None).unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("montgomery-dual-{}-{nonce}", std::process::id()));
        let mut config = TrainingConfig::yolox(spec, "data.yaml".into(), root.clone());
        config.epochs = 3;
        let trainer = Trainer::create(config, "yolov10", 2).unwrap();
        assert_eq!(trainer.state.dual_loss, Some(DualLossSchedule::new(3)));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn deferred_non_finite_total_fails_at_optimizer_boundary() {
        let device = burn::tensor::Device::flex().autodiff();
        let mut deferred = vec![DeferredDiagnostic {
            event_index: 0,
            batch_index: 7,
            component: None,
            total: true,
            value: Tensor::from_floats([f32::NAN], &device),
        }];
        let mut events = [event()];
        let mut loss_sum = 0.0;

        let error = resolve_deferred_totals(3, &mut deferred, &mut events, &mut loss_sum)
            .expect_err("a non-finite total must stop the optimizer boundary");

        assert!(error.to_string().contains("epoch 3 batch 7"));
        assert_eq!(loss_sum, 0.0);
        assert_eq!(events[0].total_loss, 0.0);
    }
}
