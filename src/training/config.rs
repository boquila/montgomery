use std::{error::Error, fmt, path::PathBuf};

use serde::{Deserialize, Serialize};

use crate::ModelId;
use crate::data::augmentation::AugmentationConfig;

/// Conservative automatic preprocessing parallelism for interactive training.
///
/// Half the logical CPUs leaves room for the WGPU driver and filesystem work; the cap avoids
/// multiplying decoded-image memory on high-core-count workstations.
pub fn automatic_worker_count() -> usize {
    let logical_cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(2);
    recommended_worker_count(logical_cpus)
}

fn recommended_worker_count(logical_cpus: usize) -> usize {
    logical_cpus.max(1).div_ceil(2).clamp(1, 8)
}

/// Task represented by a trainable model graph.
///
/// `Semantic` covers the YOLO26-sem dense-segmentation family and `Depth` the YOLO26-depth
/// dense-estimation family; both are inference-only and native training rejects them before
/// any loss is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TaskKind {
    Detect,
    Segment,
    Semantic,
    Depth,
    Classify,
    PointDetect,
    Embeddings,
}

impl TaskKind {
    pub(crate) fn ensure_trainable(self) -> crate::Result<()> {
        match self {
            Self::Embeddings => Err("DINOv3 embeddings are inference-only".into()),
            Self::Semantic => Err(
                "semantic segmentation models are inference-only; native training is not supported"
                    .into(),
            ),
            Self::Depth => Err(
                "depth estimation models are inference-only; native training is not supported"
                    .into(),
            ),
            Self::Detect | Self::Segment | Self::Classify | Self::PointDetect => Ok(()),
        }
    }

    pub const fn for_model(model: ModelId) -> Self {
        use crate::ModelTask;
        match model.task() {
            ModelTask::Embeddings => Self::Embeddings,
            ModelTask::Detection => Self::Detect,
            ModelTask::PointDetection => Self::PointDetect,
            ModelTask::Segmentation => Self::Segment,
            ModelTask::Semantic => Self::Semantic,
            ModelTask::Depth => Self::Depth,
            ModelTask::Classification => Self::Classify,
        }
    }
}

/// Architecture plus dataset-dependent output contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub architecture: ModelId,
    pub task: TaskKind,
    pub num_classes: usize,
    pub class_names: Vec<String>,
    pub input_size: [usize; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_stride: Option<crate::PointStride>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_backbone: Option<crate::models::dinov3::BackboneTuning>,
}

impl ModelSpec {
    pub fn new(
        architecture: ModelId,
        class_names: Vec<String>,
        input_size: Option<[usize; 2]>,
    ) -> Result<Self, ConfigError> {
        let task = TaskKind::for_model(architecture);
        let default = architecture.default_input_size();
        let spec = Self {
            architecture,
            task,
            num_classes: class_names.len(),
            class_names,
            input_size: input_size.unwrap_or([default, default]),
            train_backbone: None,
            point_stride: (task == TaskKind::PointDetect).then(crate::PointStride::default),
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if let Some(policy) = self.train_backbone {
            let ModelId::DinoPoints(scale) = self.architecture else {
                return Err(ConfigError::new(
                    "train-backbone requires DINOv3 point detection",
                ));
            };
            if let crate::models::dinov3::BackboneTuning::Last(n) = policy
                && (n == 0 || n > scale.depth())
            {
                return Err(ConfigError::new(format!(
                    "{} supports 1 to {} trailing blocks or stages",
                    scale.name(),
                    scale.depth()
                )));
            }
        }
        if self.task != TaskKind::for_model(self.architecture) {
            return Err(ConfigError::new("model suffix and task disagree"));
        }
        if self.point_stride.is_some() && self.task != TaskKind::PointDetect {
            return Err(ConfigError::new(
                "point stride requires a point-detection model",
            ));
        }
        if self.task == TaskKind::PointDetect && self.num_classes != 1 {
            return Err(ConfigError::new("point-detect requires one class"));
        }
        if self.num_classes == 0 {
            return Err(ConfigError::new("num_classes must be greater than zero"));
        }
        if self.class_names.len() != self.num_classes {
            return Err(ConfigError::new(format!(
                "class_names contains {} entries but num_classes is {}",
                self.class_names.len(),
                self.num_classes
            )));
        }
        let mut names = std::collections::BTreeSet::new();
        for name in &self.class_names {
            if name.trim().is_empty() {
                return Err(ConfigError::new("class names must not be empty"));
            }
            if !names.insert(name) {
                return Err(ConfigError::new(format!("duplicate class name {name:?}")));
            }
        }
        let [height, width] = self.input_size;
        if height == 0 || width == 0 {
            return Err(ConfigError::new("input dimensions must be positive"));
        }
        if matches!(self.architecture, ModelId::EfficientNet(config) if config.species())
            && height < 32
        {
            return Err(ConfigError::new(
                "SpeciesNet needs a square input of at least 32 pixels",
            ));
        }
        if self.task == TaskKind::Classify {
            if height != width {
                return Err(ConfigError::new("classification input must be square"));
            }
        } else if height % 32 != 0 || width % 32 != 0 {
            return Err(ConfigError::new(
                "detection and segmentation input dimensions must be multiples of 32",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OptimizerKind {
    Sgd,
    AdamW,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScheduleKind {
    Cosine,
    Linear,
    YoloxWarmCosine,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationConfig {
    pub confidence: f32,
    pub iou: f32,
    pub max_detections: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_radius: Option<f32>,
}

impl Default for ValidationConfig {
    fn default() -> Self {
        Self {
            confidence: 0.001,
            iou: 0.7,
            max_detections: 300,
            point_radius: None,
        }
    }
}

/// Fully resolved settings persisted in native checkpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    pub model: ModelSpec,
    pub data: PathBuf,
    pub run_root: PathBuf,
    pub epochs: usize,
    pub batch_size: usize,
    pub accumulation: usize,
    pub workers: usize,
    pub prefetch: usize,
    pub seed: u64,
    pub optimizer: OptimizerKind,
    pub schedule: ScheduleKind,
    pub initial_lr: f64,
    pub final_lr_ratio: f64,
    pub momentum: f64,
    pub weight_decay: f64,
    pub warmup_steps: u64,
    pub gradient_clip: f64,
    #[serde(default = "validation_enabled_by_default")]
    pub validation_enabled: bool,
    pub validation_interval: usize,
    #[serde(default = "default_checkpoint_interval")]
    pub checkpoint_interval: usize,
    pub patience: usize,
    #[serde(default)]
    pub validation: ValidationConfig,
    #[serde(default)]
    pub augmentation: AugmentationConfig,
}

impl TrainingConfig {
    pub(super) fn yolox_initial_lr(batch_size: usize, accumulation: usize) -> f64 {
        (0.01 / 64.0) * batch_size as f64 * accumulation as f64
    }

    pub fn yolox(model: ModelSpec, data: PathBuf, run_root: PathBuf) -> Self {
        let imgsz = model.input_size[0];
        let batch_size = 8;
        let task = model.task;
        Self {
            model,
            data,
            run_root,
            epochs: 300,
            batch_size,
            accumulation: 1,
            workers: automatic_worker_count(),
            prefetch: 2,
            seed: 0,
            optimizer: OptimizerKind::Sgd,
            schedule: ScheduleKind::YoloxWarmCosine,
            initial_lr: Self::yolox_initial_lr(batch_size, 1),
            final_lr_ratio: 0.05,
            momentum: 0.9,
            weight_decay: 5e-4,
            warmup_steps: 0,
            gradient_clip: 10.0,
            validation_enabled: true,
            validation_interval: 1,
            checkpoint_interval: 10,
            patience: 50,
            validation: if task == TaskKind::PointDetect {
                ValidationConfig {
                    confidence: 0.25,
                    ..Default::default()
                }
            } else {
                Default::default()
            },
            augmentation: AugmentationConfig {
                imgsz,
                ..AugmentationConfig::for_task(task)
            },
        }
    }

    /// Resolve a new run's warmup in optimizer updates. YOLOX ramps over five full epochs.
    pub(super) fn set_automatic_warmup(&mut self, batches_per_epoch: usize) {
        use crate::training::dispatch::{LossFamily, recipe_for};
        let steps_per_epoch = batches_per_epoch.div_ceil(self.accumulation) as u64;
        let total_steps = steps_per_epoch.saturating_mul(self.epochs as u64);
        self.warmup_steps = match recipe_for(self.model.architecture).loss {
            LossFamily::YoloxSimOta => steps_per_epoch.saturating_mul(5),
            _ => steps_per_epoch.saturating_mul(3).min(total_steps / 10),
        };
    }

    pub(super) fn apply_run_overrides(
        &mut self,
        validation_enabled: Option<bool>,
        checkpoint_interval: Option<usize>,
    ) {
        self.validation_enabled = validation_enabled.unwrap_or(self.validation_enabled);
        self.checkpoint_interval = checkpoint_interval.unwrap_or(self.checkpoint_interval);
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        self.model.validate()?;
        if self.epochs == 0 || self.batch_size == 0 || self.accumulation == 0 {
            return Err(ConfigError::new(
                "epochs, batch_size, and accumulation must be greater than zero",
            ));
        }
        if self.workers == 0
            || self.prefetch == 0
            || self.validation_interval == 0
            || self.checkpoint_interval == 0
        {
            return Err(ConfigError::new(
                "workers, prefetch, validation_interval, and checkpoint_interval must be greater than zero",
            ));
        }
        if !self.initial_lr.is_finite() || self.initial_lr <= 0.0 {
            return Err(ConfigError::new("initial_lr must be finite and positive"));
        }
        if !(0.0..=1.0).contains(&self.final_lr_ratio) {
            return Err(ConfigError::new("final_lr_ratio must be in [0, 1]"));
        }
        if !self.gradient_clip.is_finite() || self.gradient_clip <= 0.0 {
            return Err(ConfigError::new(
                "gradient_clip must be finite and positive",
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(ConfigError::new(
                "weight_decay must be finite and non-negative",
            ));
        }
        self.validate_thresholds()?;
        self.augmentation
            .resolve(self.model.task, true)
            .map_err(|error| ConfigError::new(error.to_string()))?;
        Ok(())
    }

    pub(crate) fn validate_thresholds(&self) -> Result<(), ConfigError> {
        if let Some(radius) = self.validation.point_radius
            && (self.model.task != TaskKind::PointDetect || !radius.is_finite() || radius <= 0.)
        {
            return Err(ConfigError::new(
                "point radius requires point detection and a finite positive pixel distance",
            ));
        }
        if !self.validation.confidence.is_finite()
            || !(0.0..=1.0).contains(&self.validation.confidence)
            || !self.validation.iou.is_finite()
            || !(0.0..=1.0).contains(&self.validation.iou)
            || self.validation.max_detections == 0
        {
            return Err(ConfigError::new(
                "validation confidence/IoU must be in [0, 1] and max_detections must be positive",
            ));
        }
        Ok(())
    }
}

const fn validation_enabled_by_default() -> bool {
    true
}

const fn default_checkpoint_interval() -> usize {
    10
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(String);

impl ConfigError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for ConfigError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yolox_learning_rate_scales_with_images_per_optimizer_update() {
        assert_eq!(TrainingConfig::yolox_initial_lr(64, 1), 0.01);
        assert_eq!(TrainingConfig::yolox_initial_lr(16, 1), 0.0025);
        assert_eq!(TrainingConfig::yolox_initial_lr(4, 4), 0.0025);
    }

    #[test]
    fn automatic_warmup_uses_optimizer_updates_and_the_family_recipe() {
        for (model, epochs, expected_steps) in [
            (ModelId::YoloxNano, 100, 25),
            (ModelId::Yolo11N, 100, 15),
            (ModelId::YoloxNano, 4, 25),
            (ModelId::Yolo11N, 1, 0),
        ] {
            let spec = ModelSpec::new(model, vec!["object".into()], None).unwrap();
            let mut config = TrainingConfig::yolox(spec, "data.yaml".into(), "runs".into());
            config.accumulation = 2;
            config.epochs = epochs;
            config.set_automatic_warmup(9);
            assert_eq!(config.warmup_steps, expected_steps);
        }
    }

    #[test]
    fn resume_applies_only_explicit_settings() {
        let spec = ModelSpec::new(ModelId::YoloxNano, vec!["object".into()], None).unwrap();
        let mut config = TrainingConfig::yolox(spec, "data.yaml".into(), "runs".into());
        config.validation_enabled = false;
        config.checkpoint_interval = 2;
        config.apply_run_overrides(None, None);
        assert!(!config.validation_enabled);
        assert_eq!(config.checkpoint_interval, 2);
        config.apply_run_overrides(None, Some(10));
        assert!(!config.validation_enabled);
        assert_eq!(config.checkpoint_interval, 10);
        config.validation_enabled = true;
        config.apply_run_overrides(Some(false), None);
        assert!(!config.validation_enabled);
        assert_eq!(config.checkpoint_interval, 10);
    }

    #[test]
    fn model_spec_enforces_task_names_and_geometry() {
        assert!(ModelSpec::new(ModelId::Yolo11N, vec!["cat".into()], Some([640, 640])).is_ok());
        assert!(ModelSpec::new(ModelId::Yolo11N, vec!["cat".into()], Some([641, 640])).is_err());
        assert!(ModelSpec::new(ModelId::Yolo11NCls, vec!["cat".into()], Some([224, 225])).is_err());
        assert!(ModelSpec::new(ModelId::Yolo11N, vec!["cat".into(), "cat".into()], None).is_err());
    }

    #[test]
    fn nano_and_tiny_default_to_official_416_canvas() {
        let spec = ModelSpec::new(ModelId::YoloxNano, vec!["object".into()], None).unwrap();
        assert_eq!(spec.input_size, [416, 416]);
    }

    #[test]
    fn preprocessing_workers_scale_conservatively_with_cpu_count() {
        assert_eq!(recommended_worker_count(1), 1);
        assert_eq!(recommended_worker_count(8), 4);
        assert_eq!(recommended_worker_count(16), 8);
        assert_eq!(recommended_worker_count(32), 8);
        assert_eq!(recommended_worker_count(128), 8);
    }
}
