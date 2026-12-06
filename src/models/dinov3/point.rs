use super::{ConvNext, DinoScale, Encoder};
use crate::models::point::{PointForward, PointOutput, PointStride};
use burn::{
    module::Module,
    nn::{
        PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{
        Device, Tensor,
        activation::relu,
        module::interpolate,
        ops::{InterpolateMode, InterpolateOptions},
    },
};

fn conv(input: usize, output: usize, kernel: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([input, output], [kernel, kernel])
        .with_padding(PaddingConfig2d::Same)
        .init(device)
}

fn resize(x: Tensor<4>, size: [usize; 2]) -> Tensor<4> {
    if x.dims()[2..] == size {
        return x;
    }
    interpolate(
        x,
        InterpolateOptions::new(InterpolateMode::Bilinear)
            .with_align_corners(true)
            .with_output_size(size),
    )
}

/// Each tap learns an independent projection. Pixel shuffle gives the shallower taps
/// distinct weights at each sub-patch position before coarse-to-fine residual fusion.
#[derive(Module, Debug)]
struct Fusion {
    project: Conv2d,
    conv1: Conv2d,
    conv2: Conv2d,
    factor: usize,
}

impl Fusion {
    fn new(input: usize, channels: usize, factor: usize, device: &Device) -> Self {
        Self {
            project: conv(input, channels * factor * factor, 1, device),
            conv1: conv(channels, channels, 3, device),
            conv2: conv(channels, channels, 3, device),
            factor,
        }
    }

    fn forward(&self, tap: Tensor<4>, context: Option<Tensor<4>>, size: [usize; 2]) -> Tensor<4> {
        let [b, _, h, w] = tap.dims();
        let f = self.factor;
        let projected = self.project.forward(tap);
        let channels = projected.dims()[1] / (f * f);
        let x = projected
            .reshape([b, channels, f, f, h, w])
            .permute([0, 1, 4, 2, 5, 3])
            .reshape([b, channels, h * f, w * f]);
        let mut x = resize(x, size);
        if let Some(context) = context {
            x = x + resize(context, size);
        }
        x.clone() + self.conv2.forward(relu(self.conv1.forward(relu(x))))
    }
}

#[derive(Module, Debug)]
pub struct DinoPoint {
    body: Option<Encoder>,
    convnext: Option<ConvNext>,
    fusion: Vec<Fusion>,
    refine: Vec<Conv2d>,
    heatmap: Conv2d,
    offsets: Conv2d,
    #[module(skip)]
    stride: PointStride,
}

/// Encoder parameters updated by supervised point training. A ConvNeXt stage is one unit.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackboneTuning {
    #[default]
    Frozen,
    Last(usize),
    All,
}

impl std::str::FromStr for BackboneTuning {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "frozen" => Ok(Self::Frozen),
            "all" => Ok(Self::All),
            _ => s
                .parse::<usize>()
                .ok()
                .filter(|n| *n > 0)
                .map(Self::Last)
                .ok_or_else(|| {
                    "expected frozen, a positive number of trailing blocks, or all".into()
                }),
        }
    }
}

pub struct DinoPointConfig(pub DinoScale);
impl DinoPointConfig {
    pub fn init_with_stride(&self, stride: PointStride, device: &Device) -> DinoPoint {
        let s = stride.pixels();
        let mut width = self.0.decoder_channels();
        let mut refine = Vec::new();
        for resolution in [2, 1] {
            if s <= resolution {
                refine.push(conv(width, width / 2, 3, device));
                width /= 2;
            }
        }
        let mut heatmap = conv(width, 1, 1, device);
        heatmap.bias = heatmap.bias.map(|bias| bias.map(|x| x.zeros_like() - 2.19));
        DinoPoint {
            body: (!self.0.is_convnext()).then(|| Encoder::new(self.0, device).freeze()),
            convnext: self
                .0
                .is_convnext()
                .then(|| ConvNext::new(self.0, device).freeze()),
            fusion: [32usize, 16, 8, 4]
                .into_iter()
                .zip(self.0.tap_channels().into_iter().rev())
                .map(|(r, input)| {
                    let factor = if self.0.is_convnext() {
                        1
                    } else {
                        (16 / r.max(s)).max(1)
                    };
                    Fusion::new(input, self.0.decoder_channels(), factor, device)
                })
                .collect(),
            refine,
            heatmap,
            offsets: conv(width, 2, 1, device),
            stride,
        }
    }
}

impl DinoPoint {
    #[cfg(feature = "training")]
    pub(crate) fn tune(mut self, policy: BackboneTuning) -> Self {
        match policy {
            BackboneTuning::Frozen => {}
            BackboneTuning::All => {
                self.body = self.body.unfreeze();
                if let Some(body) = &mut self.body {
                    body.periods = body.periods.clone().freeze();
                }
                if let Some(body) = &mut self.convnext {
                    // The decoder consumes the native stage maps before the embedding LayerNorm.
                    body.downsample = body.downsample.clone().unfreeze();
                    body.stages = body.stages.clone().unfreeze();
                }
            }
            BackboneTuning::Last(n) => {
                if let Some(body) = &mut self.body {
                    for block in body.blocks.iter_mut().rev().take(n) {
                        *block = block.clone().unfreeze();
                    }
                    body.norm = body.norm.clone().unfreeze();
                }
                if let Some(body) = &mut self.convnext {
                    for (down, stage) in body
                        .downsample
                        .iter_mut()
                        .zip(&mut body.stages)
                        .rev()
                        .take(n)
                    {
                        *down = down.clone().unfreeze();
                        *stage = stage.clone().unfreeze();
                    }
                }
            }
        }
        self
    }
}

impl PointForward for DinoPoint {
    #[cfg(feature = "training")]
    fn frozen_encoder_ids(&self) -> Vec<burn::module::ParamId> {
        struct Frozen(Vec<burn::module::ParamId>);
        impl burn::module::ModuleVisitor for Frozen {
            fn visit_float<const D: usize>(&mut self, p: &burn::module::Param<Tensor<D>>) {
                if !p.val().is_require_grad() {
                    self.0.push(p.id);
                }
            }
        }
        let mut frozen = Frozen(Vec::new());
        self.body.visit(&mut frozen);
        self.convnext.visit(&mut frozen);
        frozen.0
    }
    fn point_stride(&self) -> PointStride {
        self.stride
    }
    fn forward_points(&self, input: Tensor<4>) -> PointOutput {
        self.forward(input)
    }
}

impl DinoPoint {
    pub fn forward(&self, input: Tensor<4>) -> PointOutput {
        let [_, _, h, w] = input.dims();
        let mut taps = Vec::with_capacity(4);
        if let Some(body) = &self.body {
            let interval = body.blocks.len() / 4;
            let _ = body.forward(input, |i, x, grid| {
                if (i + 1) % interval == 0 {
                    taps.push(Encoder::patch_grid(body.norm.forward(x.clone()), grid));
                }
            });
        } else if let Some(model) = &self.convnext {
            let _ = model.forward_stages(input, |x| taps.push(x.clone()));
        }
        let mut context = None;
        for ((stage, tap), r) in self
            .fusion
            .iter()
            .zip(taps.into_iter().rev())
            .zip([32, 16, 8, 4])
        {
            let stride = r.max(self.stride.pixels());
            context = Some(stage.forward(tap, context, [h.div_ceil(stride), w.div_ceil(stride)]));
        }
        let mut x = context.expect("four DINOv3 feature taps");
        for (conv, r) in self.refine.iter().zip([2, 1]) {
            x = relu(conv.forward(resize(x, [h / r, w / r])));
        }
        PointOutput {
            heatmap: self.heatmap.forward(x.clone()),
            offsets: self.offsets.forward(x),
            stride: self.stride,
        }
    }
}
