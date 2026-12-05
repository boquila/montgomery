//! Class-agnostic centers on the YOLO26 stride-eight P3 map (body layers 0 through 16).
use super::{
    blocks::{Conv, ConvConfig},
    semantic::{
        Yolo26SemanticBodyLConfig, Yolo26SemanticBodyLarge, Yolo26SemanticBodyMConfig,
        Yolo26SemanticBodyNConfig, Yolo26SemanticBodySConfig, Yolo26SemanticBodySmall,
        Yolo26SemanticBodyXConfig,
    },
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

pub(crate) trait PointForward: Send + Sync {
    fn forward_points(&self, input: Tensor<4>) -> PointOutput;
}

macro_rules! point_model {
    ($model:ident, $config:ident, $body:ty, $body_config:ident, $channels:literal) => {
        #[derive(Module, Debug)]
        pub struct $model {
            pub(super) body: $body,
            tower: Conv,
            heatmap: Conv2d,
            offsets: Conv2d,
        }

        #[derive(Default, Debug)]
        pub struct $config;

        impl $config {
            pub fn init(&self, device: &Device) -> $model {
                let mut heatmap = Conv2dConfig::new([$channels, 1], [1, 1]).init(device);
                // Initial center prior of 0.1 keeps background cells from dominating the first updates.
                heatmap.bias = heatmap.bias.map(|b| b.map(|t| t.zeros_like() - 2.19));
                $model {
                    body: $body_config.init(device),
                    tower: ConvConfig::new($channels, $channels, 3, 1).init(device),
                    heatmap,
                    offsets: Conv2dConfig::new([$channels, 2], [1, 1]).init(device),
                }
            }

            pub fn init_with_classes(&self, classes: usize, device: &Device) -> $model {
                assert_eq!(classes, 1, "point-detect is class-agnostic");
                self.init(device)
            }
        }

        impl $model {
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

        impl PointForward for $model {
            fn forward_points(&self, image: Tensor<4>) -> PointOutput {
                self.forward(image)
            }
        }
    };
}

point_model!(
    Yolo26NPoint,
    Yolo26NPointConfig,
    Yolo26SemanticBodySmall,
    Yolo26SemanticBodyNConfig,
    64
);

point_model!(
    Yolo26SPoint,
    Yolo26SPointConfig,
    Yolo26SemanticBodySmall,
    Yolo26SemanticBodySConfig,
    128
);

point_model!(
    Yolo26MPoint,
    Yolo26MPointConfig,
    Yolo26SemanticBodyLarge,
    Yolo26SemanticBodyMConfig,
    256
);

point_model!(
    Yolo26LPoint,
    Yolo26LPointConfig,
    Yolo26SemanticBodyLarge,
    Yolo26SemanticBodyLConfig,
    256
);

point_model!(
    Yolo26XPoint,
    Yolo26XPointConfig,
    Yolo26SemanticBodyLarge,
    Yolo26SemanticBodyXConfig,
    384
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "builds all YOLO26 point scales"]
    fn point_head_for_every_scale() {
        std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(|| {
                let device = Device::flex();
                let input = Tensor::zeros([1, 3, 32, 64], &device);
                macro_rules! check {
                    ($config:expr) => {{
                        let model = $config.init(&device);
                        let count = model.num_params();
                        let output = model.forward(input.clone());
                        assert_eq!(output.heatmap.dims(), [1, 1, 4, 8]);
                        assert_eq!(output.offsets.dims(), [1, 2, 4, 8]);
                        count
                    }};
                }
                let sizes = [
                    check!(Yolo26NPointConfig),
                    check!(Yolo26SPointConfig),
                    check!(Yolo26MPointConfig),
                    check!(Yolo26LPointConfig),
                    check!(Yolo26XPointConfig),
                ];
                assert!(sizes.windows(2).all(|pair| pair[0] < pair[1]), "{sizes:?}");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
