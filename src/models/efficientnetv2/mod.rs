//! Native EfficientNetV2 classifiers. Graph inputs are NCHW RGB floats in [0, 1].
use super::conv::{BnFlavor, Conv, ConvConfig, silu};
use super::yolo26::classification::ClassificationOutput;
use burn::{
    module::Module,
    nn::{
        Dropout, DropoutConfig, Linear, LinearConfig, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{
        Device, Tensor,
        activation::{sigmoid, softmax},
        module::adaptive_avg_pool2d,
    },
};

#[cfg(feature = "pretrained")]
pub(crate) mod weights;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EfficientConfig {
    Small,
    Medium,
    Large,
    SpeciesCrop,
    SpeciesFull,
}

impl EfficientConfig {
    pub(crate) const fn species(self) -> bool {
        matches!(self, Self::SpeciesCrop | Self::SpeciesFull)
    }

    pub const fn input_size(self) -> usize {
        if matches!(self, Self::Small) {
            384
        } else {
            480
        }
    }

    pub fn init_with_classes(self, classes: usize, device: &Device) -> EfficientNet {
        // (output channels, repeats). The first three stages use fused MBConv.
        let stages: &[(usize, usize)] = match self {
            Self::Small => &[(24, 2), (48, 4), (64, 4), (128, 6), (160, 9), (256, 15)],
            Self::Large => &[
                (32, 4),
                (64, 7),
                (96, 7),
                (192, 10),
                (224, 19),
                (384, 25),
                (640, 7),
            ],
            _ => &[
                (24, 3),
                (48, 5),
                (80, 5),
                (160, 7),
                (176, 14),
                (304, 18),
                (512, 5),
            ],
        };
        let conv = |cin, cout, kernel, stride| {
            let config =
                ConvConfig::new(cin, cout, kernel, stride).with_bn_flavor(BnFlavor::EfficientNet);
            if self.species() && stride == 2 {
                config.with_padding(PaddingConfig2d::Explicit(0, 0, 1, 1))
            } else {
                config
            }
        };
        let mut channels = stages[0].0;
        let stem = conv(3, channels, 3, 2).init(device);
        let mut blocks = Vec::new();
        let count: usize = stages.iter().map(|s| s.1).sum();
        for (stage, &(out, repeats)) in stages.iter().enumerate() {
            for index in 0..repeats {
                let stride = if index == 0 && matches!(stage, 1 | 2 | 3 | 5) {
                    2
                } else {
                    1
                };
                let expanded = channels * [1, 4, 4, 4, 6, 6, 6][stage];
                let fused = stage < 3;
                let expand = (stage != 0).then(|| {
                    if fused {
                        conv(channels, expanded, 3, stride)
                    } else {
                        conv(channels, expanded, 1, 1)
                    }
                    .init(device)
                });
                let depthwise =
                    (!fused).then(|| conv(expanded, expanded, 3, stride).depthwise().init(device));
                let se = (!fused).then(|| SqueezeExcite::new(expanded, channels / 4, device));
                let project = if stage == 0 {
                    conv(channels, out, 3, stride)
                } else {
                    conv(expanded, out, 1, 1).without_act()
                }
                .init(device);
                let drop_rate = 0.2 * blocks.len() as f64 / count as f64;
                blocks.push(Block {
                    expand,
                    depthwise,
                    se,
                    project,
                    residual: channels == out && stride == 1,
                    drop_path: DropoutConfig::new(drop_rate).init(),
                });
                channels = out;
            }
        }
        let dropout = match self {
            Self::Small => 0.2,
            Self::Large => 0.4,
            _ => 0.3,
        };
        EfficientNet {
            stem,
            blocks,
            top: conv(channels, 1280, 1, 1).init(device),
            head: Head {
                linear: LinearConfig::new(1280, classes).init(device),
                dropout: DropoutConfig::new(dropout).init(),
            },
            species: self.species(),
            large: self == Self::Large,
        }
    }
}

#[derive(Module, Debug)]
struct SqueezeExcite {
    reduce: Conv2d,
    expand: Conv2d,
}
impl SqueezeExcite {
    fn new(channels: usize, hidden: usize, device: &Device) -> Self {
        Self {
            reduce: Conv2dConfig::new([channels, hidden], [1, 1]).init(device),
            expand: Conv2dConfig::new([hidden, channels], [1, 1]).init(device),
        }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let pooled = adaptive_avg_pool2d(x.clone(), [1, 1]);
        x * sigmoid(self.expand.forward(silu(self.reduce.forward(pooled))))
    }
}

#[derive(Module, Debug)]
struct Block {
    expand: Option<Conv>,
    depthwise: Option<Conv>,
    se: Option<SqueezeExcite>,
    project: Conv,
    residual: bool,
    drop_path: Dropout,
}
impl Block {
    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let mut x = input.clone();
        if let Some(conv) = &self.expand {
            x = conv.forward(x);
        }
        if let Some(conv) = &self.depthwise {
            x = conv.forward(x);
        }
        if let Some(se) = &self.se {
            x = se.forward(x);
        }
        x = self.project.forward(x);
        if self.residual {
            if self.drop_path.training.is_enabled()
                && x.device().is_autodiff()
                && self.drop_path.prob > 0.
            {
                // Stochastic depth drops the entire residual branch independently for each image.
                let ones = Tensor::<4>::ones([x.dims()[0], 1, 1, 1], &x.device());
                x = x * self.drop_path.forward(ones);
            }
            x = x + input;
        }
        x
    }
}
fold_children!(Block => [expand, depthwise, project]);

#[derive(Module, Debug)]
struct Head {
    linear: Linear,
    dropout: Dropout,
}

#[derive(Module, Debug)]
pub struct EfficientNet {
    stem: Conv,
    blocks: Vec<Block>,
    top: Conv,
    head: Head,
    species: bool,
    large: bool,
}
fold_children!(EfficientNet => [stem, blocks, top]);

impl EfficientNet {
    fn normalize(&self, rgb: Tensor<4>) -> Tensor<4> {
        if self.species {
            rgb * (255.0 / 128.0) - 1.0
        } else if self.large {
            rgb * 2.0 - 1.0
        } else {
            super::imagenet_normalize(rgb)
        }
    }

    pub fn forward_train(&self, rgb: Tensor<4>) -> Tensor<2> {
        let mut x = self.stem.forward(self.normalize(rgb));
        for block in &self.blocks {
            x = block.forward(x);
        }
        let pooled = adaptive_avg_pool2d(self.top.forward(x), [1, 1]).flatten(1, 3);
        self.head.linear.forward(self.head.dropout.forward(pooled))
    }
    pub fn forward(&self, rgb: Tensor<4>) -> ClassificationOutput {
        let logits = self.forward_train(rgb);
        ClassificationOutput {
            probs: softmax(logits.clone(), 1),
            logits,
        }
    }
}

#[cfg(all(test, feature = "pretrained"))]
mod tests;
