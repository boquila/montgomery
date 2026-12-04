use burn::{
    module::Module,
    nn::conv::{Conv2d, Conv2dConfig},
    tensor::{Device, Tensor, activation},
};

use super::body::{Conv, ConvConfig, Yolov3TinyFeatures};
use crate::models::conv::pointwise_predictions;
use crate::models::decode::DecodeCache;

const DEFAULT_NUM_CLASSES: usize = 80;
const REG_MAX: usize = 16;

/// Raw predictions before DFL projection and anchor-grid decoding.
pub struct RawPredictions {
    /// `[batch, 4 * reg_max, anchors]`.
    pub boxes: Tensor<3>,
    /// `[batch, classes, anchors]`.
    pub scores: Tensor<3>,
}

/// Decoded predictions in model-input space.
pub struct DecodedPredictions {
    /// Unnormalized `XYXY` model-input pixels, `[batch, anchors, 4]`.
    pub boxes: Tensor<3>,
    /// Per-class sigmoid probabilities, `[batch, anchors, classes]`.
    pub scores: Tensor<3>,
}

#[derive(Module, Debug)]
struct DetectionBranch {
    box_0: Conv,
    box_1: Conv,
    box_2: Conv2d,
    cls_0: Conv,
    cls_1: Conv,
    cls_2: Conv2d,
}

impl DetectionBranch {
    fn forward(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        let boxes = self.box_1.forward(self.box_0.forward(input.clone()));
        let cls = self.cls_1.forward(self.cls_0.forward(input));
        (
            pointwise_predictions(&self.box_2, boxes),
            pointwise_predictions(&self.cls_2, cls),
        )
    }
}

struct DetectionBranchConfig {
    input_channels: usize,
    num_classes: usize,
}

impl DetectionBranchConfig {
    fn init(&self, device: &Device) -> DetectionBranch {
        // Detect.legacy=True for v3/v5/v8/v9: both towers use ordinary Conv blocks.
        let box_channels = 64;
        let class_channels = 256;
        DetectionBranch {
            box_0: ConvConfig::new(self.input_channels, box_channels, 3, 1).init(device),
            box_1: ConvConfig::new(box_channels, box_channels, 3, 1).init(device),
            box_2: Conv2dConfig::new([box_channels, 4 * REG_MAX], [1, 1])
                .with_bias(true)
                .init(device),
            cls_0: ConvConfig::new(self.input_channels, class_channels, 3, 1).init(device),
            cls_1: ConvConfig::new(class_channels, class_channels, 3, 1).init(device),
            cls_2: Conv2dConfig::new([class_channels, self.num_classes], [1, 1])
                .with_bias(true)
                .init(device),
        }
    }
}

/// Ultralytics anchor-free, objectness-free split detection head used by YOLOv3-Tiny-U.
#[derive(Module, Debug)]
pub struct DetectHead {
    #[module(skip)]
    decode: DecodeCache<2, REG_MAX>,
    p4: DetectionBranch,
    p5: DetectionBranch,
}

impl DetectHead {
    pub fn forward_raw(&self, features: Yolov3TinyFeatures) -> RawPredictions {
        let (boxes_p4, scores_p4) = self.p4.forward(features.p4);
        let (boxes_p5, scores_p5) = self.p5.forward(features.p5);
        RawPredictions {
            boxes: Tensor::cat(vec![boxes_p4, boxes_p5], 2),
            scores: Tensor::cat(vec![scores_p4, scores_p5], 2),
        }
    }

    pub fn forward(&self, features: Yolov3TinyFeatures) -> DecodedPredictions {
        self.forward_selected(features, None)
    }

    pub(super) fn forward_selected(
        &self,
        features: Yolov3TinyFeatures,
        threshold: Option<(f32, usize)>,
    ) -> DecodedPredictions {
        let p4_shape = features.p4.dims();
        let p5_shape = features.p5.dims();
        let device = features.p4.device();
        let raw = self.forward_raw(features);

        let grid = self.decode.grid(
            [
                (p4_shape[2], p4_shape[3], 16),
                (p5_shape[2], p5_shape[3], 32),
            ],
            &device,
        );
        let (grid, boxes, scores) = grid.select_confident(raw.boxes, raw.scores, threshold);
        let [batch, _, anchors_count] = boxes.dims();

        let distances = grid.dfl_distances(boxes);
        let anchors = grid.anchors;
        let strides = grid.strides;
        let left_top = distances.clone().slice([0..batch, 0..anchors_count, 0..2]);
        let right_bottom = distances.slice([0..batch, 0..anchors_count, 2..4]);
        let boxes =
            Tensor::cat(vec![anchors.clone() - left_top, anchors + right_bottom], 2) * strides;

        DecodedPredictions {
            boxes,
            scores: activation::sigmoid(scores).swap_dims(1, 2),
        }
    }
}

#[derive(Debug)]
pub struct DetectHeadConfig {
    num_classes: usize,
}

impl Default for DetectHeadConfig {
    fn default() -> Self {
        Self::new(DEFAULT_NUM_CLASSES)
    }
}

impl DetectHeadConfig {
    pub fn new(num_classes: usize) -> Self {
        assert!(num_classes > 0, "class count must be positive");
        Self { num_classes }
    }

    pub fn init(&self, device: &Device) -> DetectHead {
        DetectHead {
            decode: DecodeCache::default(),
            p4: DetectionBranchConfig {
                input_channels: 256,
                num_classes: self.num_classes,
            }
            .init(device),
            p5: DetectionBranchConfig {
                input_channels: 512,
                num_classes: self.num_classes,
            }
            .init(device),
        }
    }
}

#[cfg(feature = "pretrained")]
impl crate::models::PrepareForInference for DetectionBranch {
    fn prepare_for_inference(&mut self, _: crate::models::KernelPolicy) {
        for layer in [
            &mut self.box_0,
            &mut self.box_1,
            &mut self.cls_0,
            &mut self.cls_1,
        ] {
            layer.prepare_dense_conv(true);
        }
    }
}
fold_children!(DetectHead => [p4, p5]);
