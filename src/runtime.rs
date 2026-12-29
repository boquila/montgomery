//! Erase the scale after construction. Each task exposes only its own forward pass.

use burn::tensor::Tensor;

use crate::{
    ModelFamily, ModelId, ModelTask,
    models::{
        self, dinov3::DinoEmbeddings, point::PointForward,
        yolo26::classification::ClassificationOutput, yolov3_tiny::Yolov3Tiny, yolox::Yolox,
    },
    postprocess::scores::Selection,
};

#[cfg_attr(not(feature = "pretrained"), allow(dead_code))]
pub(crate) enum RuntimeModel {
    Detection(Box<dyn Detector>),
    Segmentation(Box<dyn Segmenter>),
    Semantic(Box<dyn Dense>),
    Depth(Box<dyn Dense>),
    Classification(Box<dyn Classifier>),
    PointDetection(Box<dyn PointRuntime>),
    Embeddings(Box<DinoEmbeddings>),
}

impl RuntimeModel {
    pub(crate) fn detector(&self) -> Option<&dyn Detector> {
        match self {
            Self::Detection(model) => Some(model.as_ref()),
            Self::Segmentation(model) => Some(model.as_ref()),
            _ => None,
        }
    }

    #[cfg(feature = "onnx")]
    pub(crate) fn snapshot(&self) -> &dyn RuntimeModule {
        match self {
            Self::Detection(model) => model.as_ref(),
            Self::Segmentation(model) => model.as_ref(),
            Self::Semantic(model) | Self::Depth(model) => model.as_ref(),
            Self::Classification(model) => model.as_ref(),
            Self::PointDetection(model) => model.as_ref(),
            Self::Embeddings(model) => model.as_ref(),
        }
    }
}

// Burn's Module is not object-safe. Keep snapshot access on the erased model.
pub(crate) trait RuntimeModule: Send + Sync {
    #[cfg(feature = "onnx")]
    fn save_snapshot(&self, store: &mut burn_store::SafetensorsStore) -> crate::Result<()>;
}

impl<M: burn::module::Module + Sync> RuntimeModule for M {
    #[cfg(feature = "onnx")]
    fn save_snapshot(&self, store: &mut burn_store::SafetensorsStore) -> crate::Result<()> {
        use burn_store::ModuleSnapshot;
        self.save_into(store)
            .map_err(|error| format!("snapshot materialization failed: {error}").into())
    }
}

pub(crate) trait PointRuntime: PointForward + RuntimeModule {}
impl<M: PointForward + RuntimeModule> PointRuntime for M {}

pub(crate) trait Classifier: RuntimeModule {
    fn classify(&self, input: Tensor<4>) -> ClassificationOutput;
}

pub(crate) trait Dense: RuntimeModule {
    fn predict_map(&self, input: Tensor<4>) -> Tensor<4>;
}

impl ModelId {
    /// Classic heads use center-size boxes and NMS. End-to-end heads emit XYXY for top-k.
    pub(crate) fn box_selection(self) -> Selection {
        debug_assert!(matches!(
            self.task(),
            ModelTask::Detection | ModelTask::Segmentation
        ));
        match self.family() {
            ModelFamily::Yolov10 => Selection::EndToEnd(models::yolov10::head::MAX_DETECTIONS),
            ModelFamily::Yolo26 => Selection::EndToEnd(models::yolo26::head::MAX_DETECTIONS),
            _ => Selection::Classic,
        }
    }
}

pub(crate) trait Detector: RuntimeModule {
    fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>);

    fn detect_selected(
        &self,
        input: Tensor<4>,
        _threshold: f32,
        _keep: usize,
    ) -> (Tensor<3>, Tensor<3>) {
        self.detect(input)
    }

    /// The portable ONNX contract preserves the original graph's box format.
    #[cfg(feature = "onnx")]
    fn reference(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        self.detect(input)
    }
}

impl Detector for Yolox {
    fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        let raw = self.forward_train(input);
        let scores = burn::tensor::activation::sigmoid(raw.class_logits)
            * burn::tensor::activation::sigmoid(raw.objectness_logits);
        (raw.decoded_boxes, scores)
    }

    #[cfg(feature = "onnx")]
    fn reference(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        let (boxes, scores) = self.detect(input);
        let center = boxes.clone().slice_dim(2, 0..2);
        let half = boxes.slice_dim(2, 2..4) / 2.0;
        (
            Tensor::cat(vec![center.clone() - half.clone(), center + half], 2),
            scores,
        )
    }
}

impl Detector for Yolov3Tiny {
    fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        let output = self.forward(input);
        let left_top = output.boxes.clone().slice_dim(2, 0..2);
        let right_bottom = output.boxes.slice_dim(2, 2..4);
        let center = (left_top.clone() + right_bottom.clone()) / 2.0;
        let size = right_bottom - left_top;
        (Tensor::cat(vec![center, size], 2), output.scores)
    }

    #[cfg(feature = "onnx")]
    fn reference(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        let output = self.forward(input);
        (output.boxes, output.scores)
    }
}

pub(crate) trait Segmenter: Detector {
    fn segment(&self, input: Tensor<4>) -> MaskPredictions;
}

/// Keep the head's native box format until the shared selection step.
#[derive(Clone)]
pub(crate) struct MaskPredictions {
    pub boxes: Tensor<3>,
    pub scores: Tensor<3>,
    pub coefficients: Tensor<3>,
    pub prototypes: Tensor<4>,
}

impl From<models::yolo11::SegmentOutput> for MaskPredictions {
    fn from(out: models::yolo11::SegmentOutput) -> Self {
        Self {
            boxes: out.boxes,
            scores: out.scores,
            coefficients: out.coefficients,
            prototypes: out.prototypes,
        }
    }
}

impl From<models::yolo26::segmentation::SegmentOutput> for MaskPredictions {
    fn from(out: models::yolo26::segmentation::SegmentOutput) -> Self {
        Self {
            boxes: out.decoded.boxes,
            scores: out.decoded.scores,
            coefficients: out.coefficients,
            prototypes: out.prototypes,
        }
    }
}

impl Classifier for models::efficientnetv2::EfficientNet {
    fn classify(&self, input: Tensor<4>) -> ClassificationOutput {
        self.forward(input)
    }
}
