use clap::ValueEnum;
use serde::{Deserialize, Serialize};

pub use crate::catalog::ModelFamily as ExportFamily;
use crate::{ModelId, ModelTask};

pub const EXPORT_SPEC_VERSION: &str = "montgomery-export-spec-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportTask {
    Detect,
    Segment,
    Semantic,
    Depth,
    Classify,
    #[serde(rename = "point-detect")]
    PointDetect,
    Embeddings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum OnnxProfile {
    Portable,
    Ultralytics,
    End2end,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum OnnxPrecision {
    Fp32,
    Fp16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum ExternalDataPolicy {
    Never,
    Auto,
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoxFormat {
    Xywh,
    Xyxy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct OutputTensorSpec {
    pub name: &'static str,
    pub rank: usize,
    pub semantic: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ExportSpec {
    pub model_id: ModelId,
    pub family: ExportFamily,
    pub task: ExportTask,
    pub scale: &'static str,
    pub default_input: [usize; 4],
    pub stride: usize,
    pub num_classes: usize,
    pub box_format: Option<BoxFormat>,
    pub outputs: &'static [OutputTensorSpec],
    pub graph_config: &'static str,
    pub graph_source: &'static str,
    pub key_map_version: &'static str,
    pub license: &'static str,
    pub nms: bool,
}

const DETECT_OUTPUTS: &[OutputTensorSpec] = &[
    OutputTensorSpec {
        name: "boxes",
        rank: 3,
        semantic: "decoded boxes in model-input pixels",
    },
    OutputTensorSpec {
        name: "scores",
        rank: 3,
        semantic: "per-class detection scores",
    },
];
const SEGMENT_OUTPUTS: &[OutputTensorSpec] = &[
    OutputTensorSpec {
        name: "boxes",
        rank: 3,
        semantic: "decoded boxes in model-input pixels",
    },
    OutputTensorSpec {
        name: "scores",
        rank: 3,
        semantic: "per-class sigmoid probabilities",
    },
    OutputTensorSpec {
        name: "coefficients",
        rank: 3,
        semantic: "raw mask coefficients",
    },
    OutputTensorSpec {
        name: "prototypes",
        rank: 4,
        semantic: "stride-4 mask prototypes",
    },
];
const SEMANTIC_OUTPUTS: &[OutputTensorSpec] = &[OutputTensorSpec {
    name: "logits",
    rank: 4,
    semantic: "unnormalized per-pixel class logits at stride 8",
}];
const DEPTH_OUTPUTS: &[OutputTensorSpec] = &[OutputTensorSpec {
    name: "depth",
    rank: 4,
    semantic: "calibrated per-pixel depth in meters at stride 4",
}];
const CLASSIFY_OUTPUTS: &[OutputTensorSpec] = &[
    OutputTensorSpec {
        name: "logits",
        rank: 2,
        semantic: "unnormalized class logits",
    },
    OutputTensorSpec {
        name: "probabilities",
        rank: 2,
        semantic: "softmax class probabilities",
    },
];

impl ExportSpec {
    pub fn for_model(model_id: ModelId) -> Self {
        let family = model_id.family();
        let task = match model_id.task() {
            ModelTask::Detection => ExportTask::Detect,
            ModelTask::Segmentation => ExportTask::Segment,
            ModelTask::Classification => ExportTask::Classify,
            ModelTask::Semantic => ExportTask::Semantic,
            ModelTask::Depth => ExportTask::Depth,
            ModelTask::PointDetection => ExportTask::PointDetect,
            ModelTask::Embeddings => ExportTask::Embeddings,
        };
        let default_size = model_id.default_input_size();
        let outputs = match task {
            ExportTask::Embeddings => &[
                OutputTensorSpec {
                    name: "image_embedding",
                    rank: 2,
                    semantic: "Layer-normalized image descriptor",
                },
                OutputTensorSpec {
                    name: "patch_embeddings",
                    rank: 4,
                    semantic: "LayerNorm patch grid in NCHW order",
                },
            ][..],
            ExportTask::PointDetect => &[
                OutputTensorSpec {
                    name: "heatmap",
                    rank: 4,
                    semantic: "center logits at the trained output stride",
                },
                OutputTensorSpec {
                    name: "offsets",
                    rank: 4,
                    semantic: "XY in cell units",
                },
            ][..],
            ExportTask::Detect => DETECT_OUTPUTS,
            ExportTask::Segment => SEGMENT_OUTPUTS,
            ExportTask::Semantic => SEMANTIC_OUTPUTS,
            ExportTask::Depth => DEPTH_OUTPUTS,
            ExportTask::Classify => CLASSIFY_OUTPUTS,
        };
        let box_format = match (family, task) {
            (_, ExportTask::Embeddings)
            | (_, ExportTask::PointDetect)
            | (_, ExportTask::Classify)
            | (_, ExportTask::Semantic)
            | (_, ExportTask::Depth) => None,
            (ExportFamily::Yolo11 | ExportFamily::Yolov8 | ExportFamily::Yolo12, _) => {
                Some(BoxFormat::Xywh)
            }
            _ => Some(BoxFormat::Xyxy),
        };
        let graph_source = if task == ExportTask::PointDetect
            || matches!(family, ExportFamily::Dinov3 | ExportFamily::Efficientnetv2)
        {
            "montgomery"
        } else if family == ExportFamily::Yolox {
            "yolox@0.1.1rc0"
        } else {
            "ultralytics@461196cf09175b64c9b9bd8babebf081c0540520"
        };
        let license = if family == ExportFamily::Dinov3 {
            "DINOv3 License (encoder weights)"
        } else if let ModelId::EfficientNet(config) = model_id {
            if config.species() {
                "Apache-2.0 (SpeciesNet release)"
            } else {
                "See source checkpoint and ImageNet terms"
            }
        } else if family == ExportFamily::Yolox {
            "Apache-2.0"
        } else {
            "AGPL-3.0"
        };

        Self {
            model_id,
            family,
            task,
            scale: model_id.scale(),
            default_input: [1, 3, default_size, default_size],
            stride: if let ModelId::DinoEmbeddings(encoder) = model_id {
                encoder.patch_stride()
            } else {
                32
            },
            num_classes: if task == ExportTask::Embeddings {
                0
            } else if matches!(model_id, ModelId::EfficientNet(config) if config.species()) {
                2498
            } else if task == ExportTask::Classify {
                1000
            } else if task == ExportTask::Semantic {
                19
            } else if matches!(task, ExportTask::Depth | ExportTask::PointDetect) {
                1
            } else {
                80
            },
            box_format,
            outputs,
            graph_config: model_id.graph_config(),
            graph_source,
            key_map_version: "montgomery-pytorch-v1",
            license,
            nms: matches!(
                family,
                ExportFamily::Yolox
                    | ExportFamily::Yolov3Tiny
                    | ExportFamily::Yolo11
                    | ExportFamily::Yolov8
                    | ExportFamily::Yolo12
            ),
        }
    }

    pub fn supports_profile(self, profile: OnnxProfile) -> bool {
        match profile {
            OnnxProfile::Portable => true,
            OnnxProfile::Ultralytics => {
                !matches!(
                    self.family,
                    ExportFamily::Efficientnetv2 | ExportFamily::Dinov3 | ExportFamily::Yolox
                ) && self.task != ExportTask::PointDetect
            }
            OnnxProfile::End2end => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn registry_is_exhaustive_and_unique() {
        let specs = ModelId::ALL.map(ExportSpec::for_model);
        let ids = specs
            .map(|spec| spec.model_id.as_str())
            .into_iter()
            .collect::<HashSet<_>>();
        assert_eq!(ids.len(), ModelId::ALL.len());
        for spec in specs {
            assert_eq!(spec.default_input[1], 3);
            assert_eq!(spec.default_input[2] % spec.stride, 0);
            assert!(!spec.outputs.is_empty());
            if spec.task == ExportTask::PointDetect {
                assert_eq!(spec.model_id.task(), crate::ModelTask::PointDetection);
                assert!(spec.supports_profile(OnnxProfile::Portable));
                assert!(!spec.supports_profile(OnnxProfile::Ultralytics));
                assert_eq!(
                    spec.outputs
                        .iter()
                        .map(|output| output.name)
                        .collect::<Vec<_>>(),
                    ["heatmap", "offsets"]
                );
            }
        }
    }

    #[test]
    fn yolox_uses_the_portable_detection_contract() {
        let spec = ExportSpec::for_model(ModelId::YoloxNano);
        assert_eq!(spec.default_input, [1, 3, 416, 416]);
        assert_eq!(
            spec.outputs
                .iter()
                .map(|output| output.name)
                .collect::<Vec<_>>(),
            ["boxes", "scores"]
        );
        assert_eq!(spec.box_format, Some(BoxFormat::Xyxy));
    }
}
