use alloc::{vec, vec::Vec};
use burn::{
    module::Module,
    nn::{
        Initializer, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{Device, Tensor, activation::sigmoid},
};
use itertools::multiunzip;

use crate::models::conv::pointwise_predictions;
use crate::models::decode::DecodeCache;

use super::{
    blocks::{BaseConv, BaseConvConfig, ConvBlock, ConvBlockConfig, expand},
    pafpn::FpnFeatures,
};

const STRIDES: [usize; 3] = [8, 16, 32];
const IN_CHANNELS: [usize; 3] = [256, 512, 1024];
const PRIOR_PROB: f64 = 1e-2;

/// YOLOX head.
#[derive(Module, Debug)]
pub struct Head {
    stems: Vec<BaseConv>,
    cls_convs: Vec<ConvBlock>,
    reg_convs: Vec<ConvBlock>,
    cls_preds: Vec<Conv2d>,
    reg_preds: Vec<Conv2d>,
    obj_preds: Vec<Conv2d>,
    num_classes: usize,
    // YOLOX predicts centers relative to the integer corner of each grid cell.
    #[module(skip)]
    decode: DecodeCache<3, 1, false>,
}

/// One feature level's geometry in a YOLOX raw training output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureLevelShape {
    pub height: usize,
    pub width: usize,
    pub stride: usize,
}

/// Raw YOLOX predictions consumed by SimOTA and the native loss.
pub struct RawPredictions {
    /// Raw center offsets and log-width/log-height, `[batch, anchors, 4]`.
    pub regression: Tensor<3>,
    /// Raw objectness logits, `[batch, anchors, 1]`.
    pub objectness_logits: Tensor<3>,
    /// Raw class logits, `[batch, anchors, classes]`.
    pub class_logits: Tensor<3>,
    /// Differentiably decoded center-size boxes in canvas pixels, `[batch, anchors, 4]`.
    pub decoded_boxes: Tensor<3>,
    pub levels: [FeatureLevelShape; 3],
}

pub(crate) fn decode_boxes<const D: usize>(
    regression: Tensor<D>,
    grid: Tensor<D>,
    strides: Tensor<D>,
) -> Tensor<D> {
    let centers = (regression.clone().slice_dim(D - 1, 0..2) + grid) * strides.clone();
    let sizes = regression.slice_dim(D - 1, 2..4).exp() * strides;
    Tensor::cat(vec![centers, sizes], D - 1)
}

impl Head {
    pub fn forward(&self, x: FpnFeatures) -> Tensor<3> {
        let raw = self.forward_train(x);
        Tensor::cat(
            vec![
                raw.decoded_boxes,
                sigmoid(raw.objectness_logits),
                sigmoid(raw.class_logits),
            ],
            2,
        )
    }

    /// Run the shared towers without sigmoid or post-processing.
    pub fn forward_train(&self, x: FpnFeatures) -> RawPredictions {
        let features: [Tensor<4>; 3] = [x.0, x.1, x.2];

        let levels = core::array::from_fn(|i| {
            let [_, _, height, width] = features[i].dims();
            FeatureLevelShape {
                height,
                width,
                stride: STRIDES[i],
            }
        });
        let (boxes, objects, classes): (Vec<_>, Vec<_>, Vec<_>) =
            multiunzip(features.into_iter().enumerate().map(|(i, feature)| {
                let stem = self.stems[i].forward(feature);
                let classes = self.cls_convs[i].forward(stem.clone());
                let boxes = self.reg_convs[i].forward(stem);
                (
                    pointwise_predictions(&self.reg_preds[i], boxes.clone()),
                    pointwise_predictions(&self.obj_preds[i], boxes),
                    pointwise_predictions(&self.cls_preds[i], classes),
                )
            }));

        let regression = Tensor::cat(boxes, 2).swap_dims(1, 2);
        let objectness_logits = Tensor::cat(objects, 2).swap_dims(1, 2);
        let class_logits = Tensor::cat(classes, 2).swap_dims(1, 2);
        debug_assert_eq!(class_logits.dims()[2], self.num_classes);
        let grid = self.decode.grid(
            levels.map(|l| (l.height, l.width, l.stride)),
            &regression.device(),
        );
        RawPredictions {
            decoded_boxes: decode_boxes(regression.clone(), grid.anchors, grid.strides),
            regression,
            objectness_logits,
            class_logits,
            levels,
        }
    }
}

/// [YOLOX head](Head) configuration.
pub struct HeadConfig {
    stems: Vec<BaseConvConfig>,
    cls_convs: Vec<ConvBlockConfig>,
    reg_convs: Vec<ConvBlockConfig>,
    cls_preds: Vec<Conv2dConfig>,
    reg_preds: Vec<Conv2dConfig>,
    obj_preds: Vec<Conv2dConfig>,
    num_classes: usize,
}

impl HeadConfig {
    /// Create a new instance of the YOLOX head [config](HeadConfig).
    pub fn new(num_classes: usize, width: f64, depthwise: bool) -> Self {
        let hidden_channels: usize = 256;
        // Initialize conv2d biases for classification and objectness heads
        let bias = -f64::ln((1.0 - PRIOR_PROB) / PRIOR_PROB);

        let (stems, cls_convs, reg_convs, cls_preds, reg_preds, obj_preds) =
            multiunzip(IN_CHANNELS.into_iter().map(|in_channels| {
                let stem = BaseConvConfig::new(
                    expand(in_channels, width),
                    expand(hidden_channels, width),
                    1,
                    1,
                    1,
                );

                let cls_conv =
                    ConvBlockConfig::new(expand(hidden_channels, width), 3, 1, depthwise);
                let reg_conv =
                    ConvBlockConfig::new(expand(hidden_channels, width), 3, 1, depthwise);

                let cls_pred =
                    Conv2dConfig::new([expand(hidden_channels, width), num_classes], [1, 1])
                        .with_padding(PaddingConfig2d::Explicit(0, 0, 0, 0))
                        .with_initializer(Initializer::Constant { value: bias });
                let reg_pred = Conv2dConfig::new([expand(hidden_channels, width), 4], [1, 1])
                    .with_padding(PaddingConfig2d::Explicit(0, 0, 0, 0));
                let obj_pred = Conv2dConfig::new([expand(hidden_channels, width), 1], [1, 1])
                    .with_padding(PaddingConfig2d::Explicit(0, 0, 0, 0))
                    .with_initializer(Initializer::Constant { value: bias });

                (stem, cls_conv, reg_conv, cls_pred, reg_pred, obj_pred)
            }));

        Self {
            stems,
            cls_convs,
            reg_convs,
            cls_preds,
            reg_preds,
            obj_preds,
            num_classes,
        }
    }

    /// Initialize a new [YOLOX head](Head) module.
    pub fn init(&self, device: &Device) -> Head {
        Head {
            stems: self.stems.iter().map(|m| m.init(device)).collect(),
            cls_convs: self.cls_convs.iter().map(|m| m.init(device)).collect(),
            reg_convs: self.reg_convs.iter().map(|m| m.init(device)).collect(),
            cls_preds: self.cls_preds.iter().map(|m| m.init(device)).collect(),
            reg_preds: self.reg_preds.iter().map(|m| m.init(device)).collect(),
            obj_preds: self.obj_preds.iter().map(|m| m.init(device)).collect(),
            num_classes: self.num_classes,
            decode: DecodeCache::default(),
        }
    }
}
