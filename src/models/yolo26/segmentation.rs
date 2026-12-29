//! YOLO26 instance segmentation. The detector and mask towers share P3–P5.
//! Proto26 projects P4/P5, upsamples them onto P3 and emits stride-4 prototypes.
//! The runtime gathers mask coefficients for the top 300 class scores without NMS.

use burn::{
    module::Module,
    nn::conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig},
    tensor::{Device, Tensor},
};

use super::blocks::{Conv, ConvConfig};
use super::body::{Yolo26BodyLarge, Yolo26BodySmall};
#[cfg(feature = "training")]
use super::head::DualRawPredictions;
use super::head::{DecodedPredictions, Yolo26Head, Yolo26HeadConfig};
use crate::models::conv::pointwise_predictions;

/// Number of mask prototypes and per-detection mask coefficients (`nm`).
pub const NUM_MASKS: usize = 32;

/// `Proto26`: multi-scale prototype generator.
///
/// Field names deliberately match the official `model.23.proto.*` checkpoint keys after
/// remapping. The semantic tower exists only in training builds and is therefore absent from the
/// default inference graph.
#[derive(Module, Debug)]
pub struct Proto26 {
    cv1: Conv,
    upsample: ConvTranspose2d,
    cv2: Conv,
    cv3: Conv,
    feat_refine_0: Conv,
    feat_refine_1: Conv,
    feat_fuse: Conv,
    #[cfg(feature = "training")]
    sem_0: Conv,
    #[cfg(feature = "training")]
    sem_1: Conv,
    #[cfg(feature = "training")]
    sem_out: Conv2d,
}

impl Proto26 {
    /// Fuse the P4/P5 features onto P3 and project to the prototype maps at stride 4.
    pub fn forward(&self, p3: Tensor<4>, p4: Tensor<4>, p5: Tensor<4>) -> Tensor<4> {
        self.prototypes(self.fuse_features(p3, p4, p5))
    }

    fn fuse_features(&self, p3: Tensor<4>, p4: Tensor<4>, p5: Tensor<4>) -> Tensor<4> {
        let feat = p3 + super::blocks::upsample_nearest_2x(self.feat_refine_0.forward(p4));
        feat + crate::models::resample::upsample_nearest(self.feat_refine_1.forward(p5), 4)
    }

    fn prototypes(&self, feat: Tensor<4>) -> Tensor<4> {
        let x = self.cv1.forward(self.feat_fuse.forward(feat));
        let x = crate::models::conv::upsample_prototypes(&self.upsample, x);
        self.cv3.forward(self.cv2.forward(x))
    }

    #[cfg(feature = "training")]
    fn forward_train(&self, p3: Tensor<4>, p4: Tensor<4>, p5: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let feat = self.fuse_features(p3, p4, p5);
        let prototypes = self.prototypes(feat.clone());
        let [_, _, height, width] = feat.dims();
        let semantic =
            pointwise_predictions(&self.sem_out, self.sem_1.forward(self.sem_0.forward(feat)));
        let [batch, classes, _] = semantic.dims();
        (
            prototypes,
            semantic.reshape([batch, classes, height, width]),
        )
    }
}

#[derive(Debug)]
struct Proto26Config {
    p3_channels: usize,
    p4_channels: usize,
    p5_channels: usize,
    hidden_channels: usize,
    #[cfg(feature = "training")]
    num_classes: usize,
}

impl Proto26Config {
    fn init(&self, device: &Device) -> Proto26 {
        Proto26 {
            cv1: ConvConfig::new(self.hidden_channels, self.hidden_channels, 3, 1).init(device),
            upsample: ConvTranspose2dConfig::new(
                [self.hidden_channels, self.hidden_channels],
                [2, 2],
            )
            .with_stride([2, 2])
            .init(device),
            cv2: ConvConfig::new(self.hidden_channels, self.hidden_channels, 3, 1).init(device),
            cv3: ConvConfig::new(self.hidden_channels, NUM_MASKS, 1, 1).init(device),
            feat_refine_0: ConvConfig::new(self.p4_channels, self.p3_channels, 1, 1).init(device),
            feat_refine_1: ConvConfig::new(self.p5_channels, self.p3_channels, 1, 1).init(device),
            feat_fuse: ConvConfig::new(self.p3_channels, self.hidden_channels, 3, 1).init(device),
            #[cfg(feature = "training")]
            sem_0: ConvConfig::new(self.p3_channels, self.hidden_channels, 3, 1).init(device),
            #[cfg(feature = "training")]
            sem_1: ConvConfig::new(self.hidden_channels, self.hidden_channels, 3, 1).init(device),
            #[cfg(feature = "training")]
            sem_out: Conv2dConfig::new([self.hidden_channels, self.num_classes], [1, 1])
                .with_bias(true)
                .init(device),
        }
    }
}

/// One mask-coefficient scale of the YOLO26 `Segment26` head (`one2one_cv4`).
///
/// Like the classic Segment head, the mask tower is built from full 3x3 `Conv` layers (not the
/// light DWConv classification flavor). Field names match the official `one2one_cv4` checkpoint
/// keys after remapping.
#[derive(Module, Debug)]
struct MaskBranch {
    mask_0: Conv,
    mask_1: Conv,
    mask_out: Conv2d,
}

impl MaskBranch {
    fn forward(&self, input: Tensor<4>) -> Tensor<3> {
        let x = self.mask_1.forward(self.mask_0.forward(input));
        pointwise_predictions(&self.mask_out, x)
    }
}

struct MaskBranchConfig {
    input_channels: usize,
    mask_channels: usize,
}

impl MaskBranchConfig {
    fn init(&self, device: &Device) -> MaskBranch {
        MaskBranch {
            mask_0: ConvConfig::new(self.input_channels, self.mask_channels, 3, 1).init(device),
            mask_1: ConvConfig::new(self.mask_channels, self.mask_channels, 3, 1).init(device),
            mask_out: Conv2dConfig::new([self.mask_channels, NUM_MASKS], [1, 1])
                .with_bias(true)
                .init(device),
        }
    }
}

/// YOLO26-seg model output: the shared end-to-end detection decode plus the mask tensors.
#[derive(Clone)]
pub struct SegmentOutput {
    /// Decoded end-to-end detection predictions in model-input space.
    pub decoded: DecodedPredictions,
    /// Raw (unnormalized) mask coefficients, `[batch, num_masks, anchors]`.
    pub coefficients: Tensor<3>,
    /// Mask prototypes, `[batch, num_masks, proto_height, proto_width]` at stride 4.
    pub prototypes: Tensor<4>,
}

#[cfg(feature = "training")]
pub struct DualSegmentTrainOutput {
    pub detection: DualRawPredictions,
    pub one_to_many_coefficients: Tensor<3>,
    pub one_to_one_coefficients: Tensor<3>,
    pub one_to_many_prototypes: Tensor<4>,
    pub one_to_one_prototypes: Tensor<4>,
    pub one_to_many_semantic: Tensor<4>,
    pub one_to_one_semantic: Tensor<4>,
}

/// Ultralytics YOLO26 `Segment26` head: the shared end-to-end detect head plus the Proto26 module
/// and one one2one mask-coefficient branch per scale.
#[derive(Module, Debug)]
pub struct Yolo26SegHead {
    detect: Yolo26Head,
    proto: Proto26,
    p3_mask: MaskBranch,
    p4_mask: MaskBranch,
    p5_mask: MaskBranch,
    #[cfg(feature = "training")]
    o2m_p3_mask: MaskBranch,
    #[cfg(feature = "training")]
    o2m_p4_mask: MaskBranch,
    #[cfg(feature = "training")]
    o2m_p5_mask: MaskBranch,
}

impl Yolo26SegHead {
    #[cfg(feature = "training")]
    pub fn forward_train(&self, features: super::body::Yolo26Features) -> DualSegmentTrainOutput {
        let super::body::Yolo26Features { p3, p4, p5 } = features;
        let detection = self.detect.forward_dual(super::body::Yolo26Features {
            p3: p3.clone(),
            p4: p4.clone(),
            p5: p5.clone(),
        });
        let one_to_many_coefficients = Tensor::cat(
            vec![
                self.o2m_p3_mask.forward(p3.clone()),
                self.o2m_p4_mask.forward(p4.clone()),
                self.o2m_p5_mask.forward(p5.clone()),
            ],
            2,
        );
        let one_to_one_coefficients = Tensor::cat(
            vec![
                self.p3_mask.forward(p3.clone().detach()),
                self.p4_mask.forward(p4.clone().detach()),
                self.p5_mask.forward(p5.clone().detach()),
            ],
            2,
        );
        let (prototypes, semantic) = self.proto.forward_train(p3, p4, p5);
        DualSegmentTrainOutput {
            detection,
            one_to_many_coefficients,
            one_to_one_coefficients,
            one_to_many_prototypes: prototypes.clone(),
            one_to_one_prototypes: prototypes.detach(),
            one_to_many_semantic: semantic.clone(),
            one_to_one_semantic: semantic.detach(),
        }
    }

    pub fn forward(&self, features: super::body::Yolo26Features) -> SegmentOutput {
        let coefficients = Tensor::cat(
            vec![
                self.p3_mask.forward(features.p3.clone()),
                self.p4_mask.forward(features.p4.clone()),
                self.p5_mask.forward(features.p5.clone()),
            ],
            2,
        );
        let prototypes = self.proto.forward(
            features.p3.clone(),
            features.p4.clone(),
            features.p5.clone(),
        );
        let decoded = self.detect.forward(features);
        SegmentOutput {
            decoded,
            coefficients,
            prototypes,
        }
    }
}

#[derive(Debug)]
pub struct Yolo26SegHeadConfig {
    p3_channels: usize,
    p4_channels: usize,
    p5_channels: usize,
    proto_channels: usize,
    mask_channels: usize,
    num_classes: usize,
}

impl Yolo26SegHeadConfig {
    /// Declare the segment head for one scale.
    ///
    /// `parse_model` width-scales the prototype channels as
    /// `make_divisible(min(256, max_channels) * width, 8)` (64 at n, 128 at s, 256 at m/l, 384 at
    /// x) and builds the mask tower with hidden width `max(ch[0] / 4, nm)` (32 at n/s, 64 at m/l,
    /// 96 at x).
    pub fn new(
        p3_channels: usize,
        p4_channels: usize,
        p5_channels: usize,
        proto_channels: usize,
    ) -> Self {
        Self {
            p3_channels,
            p4_channels,
            p5_channels,
            proto_channels,
            mask_channels: (p3_channels / 4).max(NUM_MASKS),
            num_classes: 80,
        }
    }

    pub fn with_num_classes(mut self, num_classes: usize) -> Self {
        assert!(num_classes > 0, "class count must be positive");
        self.num_classes = num_classes;
        self
    }

    pub fn init(&self, device: &Device) -> Yolo26SegHead {
        Yolo26SegHead {
            detect: Yolo26HeadConfig::new(self.p3_channels, self.p4_channels, self.p5_channels)
                .with_num_classes(self.num_classes)
                .init(device),
            proto: Proto26Config {
                p3_channels: self.p3_channels,
                p4_channels: self.p4_channels,
                p5_channels: self.p5_channels,
                hidden_channels: self.proto_channels,
                #[cfg(feature = "training")]
                num_classes: self.num_classes,
            }
            .init(device),
            p3_mask: MaskBranchConfig {
                input_channels: self.p3_channels,
                mask_channels: self.mask_channels,
            }
            .init(device),
            p4_mask: MaskBranchConfig {
                input_channels: self.p4_channels,
                mask_channels: self.mask_channels,
            }
            .init(device),
            p5_mask: MaskBranchConfig {
                input_channels: self.p5_channels,
                mask_channels: self.mask_channels,
            }
            .init(device),
            #[cfg(feature = "training")]
            o2m_p3_mask: MaskBranchConfig {
                input_channels: self.p3_channels,
                mask_channels: self.mask_channels,
            }
            .init(device),
            #[cfg(feature = "training")]
            o2m_p4_mask: MaskBranchConfig {
                input_channels: self.p4_channels,
                mask_channels: self.mask_channels,
            }
            .init(device),
            #[cfg(feature = "training")]
            o2m_p5_mask: MaskBranchConfig {
                input_channels: self.p5_channels,
                mask_channels: self.mask_channels,
            }
            .init(device),
        }
    }
}

yolo_models! {
    dual_segment: Yolo26SegHead(Yolo26SegHeadConfig) -> SegmentOutput, crate::COCO_CLASSES.len();
    Yolo26SegN(Yolo26SegNConfig) => Yolo26BodySmall(super::body::Yolo26BodyNConfig) [64, 128, 256, 64];
    Yolo26SegS(Yolo26SegSConfig) => Yolo26BodySmall(super::body::Yolo26BodySConfig) [128, 256, 512, 128];
    Yolo26SegM(Yolo26SegMConfig) => Yolo26BodyLarge(super::body::Yolo26BodyMConfig) [256, 512, 512, 256];
    Yolo26SegL(Yolo26SegLConfig) => Yolo26BodyLarge(super::body::Yolo26BodyLConfig) [256, 512, 512, 256];
    Yolo26SegX(Yolo26SegXConfig) => Yolo26BodyLarge(super::body::Yolo26BodyXConfig) [384, 768, 768, 384];
}

fold_children!(Proto26 => [cv1, cv2, cv3, feat_refine_0, feat_refine_1, feat_fuse]);
fold_children!(MaskBranch => [mask_0, mask_1]);
fold_children!(Yolo26SegHead => [detect, proto, p3_mask, p4_mask, p5_mask]);

#[cfg(all(test, feature = "pretrained"))]
mod parity_tests {
    use super::*;
    use crate::models::golden::GoldenFixture;
    use crate::models::ultralytics::parity;
    use crate::models::yolo26::body::Yolo26Features;

    fn assert_parity_tensors(
        features: Yolo26Features,
        head: &Yolo26SegHead,
        fixture: &GoldenFixture,
    ) {
        let raw = head.detect.forward_raw(Yolo26Features {
            p3: features.p3.clone(),
            p4: features.p4.clone(),
            p5: features.p5.clone(),
        });
        let output = head.forward(features);

        fixture.check("raw_boxes", raw.boxes);
        fixture.check("raw_scores", raw.scores);
        fixture.check("decoded_boxes_xyxy", output.decoded.boxes);
        fixture.check("decoded_scores", output.decoded.scores);
        fixture.check("mask_coeffs", output.coefficients);
        fixture.check("protos", output.prototypes);
    }

    parity::model_tests!(
        "yolo26n-seg",
        Yolo26SegNConfig,
        assert_parity_tensors,
        yolo26n_seg_imports_official_checkpoint_and_runs_forward,
        yolo26n_seg_matches_ultralytics_golden_tensors,
        yolo26n_seg_measures_single_inference_latency,
        yolo26n_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26s-seg",
        Yolo26SegSConfig,
        assert_parity_tensors,
        yolo26s_seg_imports_official_checkpoint_and_runs_forward,
        yolo26s_seg_matches_ultralytics_golden_tensors,
        yolo26s_seg_measures_single_inference_latency,
        yolo26s_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26m-seg",
        Yolo26SegMConfig,
        assert_parity_tensors,
        yolo26m_seg_imports_official_checkpoint_and_runs_forward,
        yolo26m_seg_matches_ultralytics_golden_tensors,
        yolo26m_seg_measures_single_inference_latency,
        yolo26m_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26l-seg",
        Yolo26SegLConfig,
        assert_parity_tensors,
        yolo26l_seg_imports_official_checkpoint_and_runs_forward,
        yolo26l_seg_matches_ultralytics_golden_tensors,
        yolo26l_seg_measures_single_inference_latency,
        yolo26l_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26x-seg",
        Yolo26SegXConfig,
        assert_parity_tensors,
        yolo26x_seg_imports_official_checkpoint_and_runs_forward,
        yolo26x_seg_matches_ultralytics_golden_tensors,
        yolo26x_seg_measures_single_inference_latency,
        yolo26x_seg_measures_single_inference_latency_gpu,
    );
}
