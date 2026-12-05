//! Class-agnostic centers on the YOLO26n stride-eight P3 map (body layers 0 through 16).
use super::{
    blocks::{Conv, ConvConfig},
    semantic::{Yolo26SemanticBodyNConfig, Yolo26SemanticBodySmall},
};
use burn::{
    module::Module,
    nn::conv::{Conv2d, Conv2dConfig},
    tensor::{Device, Tensor},
};

pub const POINT_STRIDE: usize = 8;
pub const POINT_MAX_DETECTIONS: usize = 300;

/// Raw stride-eight outputs in NCHW layout for training or peak decoding.
pub struct PointOutput {
    /// One center-presence logit per cell.
    pub heatmap: Tensor<4>,
    /// Continuous XY offsets relative to the cell origin, in cell units.
    pub offsets: Tensor<4>,
}

#[derive(Module, Debug)]
pub struct Yolo26NPoint {
    body: Yolo26SemanticBodySmall,
    tower: Conv,
    heatmap: Conv2d,
    offsets: Conv2d,
}

#[derive(Default, Debug)]
pub struct Yolo26NPointConfig;

impl Yolo26NPointConfig {
    pub fn init(&self, device: &Device) -> Yolo26NPoint {
        let mut heatmap = Conv2dConfig::new([64, 1], [1, 1]).init(device);
        // Initial center prior of 0.1 keeps background cells from dominating the first updates.
        heatmap.bias = heatmap.bias.map(|b| b.map(|t| t.zeros_like() - 2.19));
        Yolo26NPoint {
            body: Yolo26SemanticBodyNConfig.init(device),
            tower: ConvConfig::new(64, 64, 3, 1).init(device),
            heatmap,
            offsets: Conv2dConfig::new([64, 2], [1, 1]).init(device),
        }
    }

    pub fn init_with_classes(&self, classes: usize, device: &Device) -> Yolo26NPoint {
        assert_eq!(classes, 1, "point-detect is class-agnostic");
        self.init(device)
    }
}

impl Yolo26NPoint {
    pub fn forward(&self, input: Tensor<4>) -> PointOutput {
        let hidden = self.tower.forward(self.body.forward(input).p3);
        PointOutput {
            heatmap: self.heatmap.forward(hidden.clone()),
            offsets: self.offsets.forward(hidden),
        }
    }

    #[cfg(feature = "pretrained")]
    pub(crate) fn prepare_for_inference(&mut self, policy: crate::models::KernelPolicy) {
        use crate::models::PrepareForInference;
        self.body.prepare_for_inference(policy);
        self.tower.prepare_for_inference(policy);
    }
}
