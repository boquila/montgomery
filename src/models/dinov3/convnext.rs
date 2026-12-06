use super::{DinoScale, normalize};
use burn::{
    module::{Module, Param},
    nn::{
        Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{Device, Tensor, activation::gelu},
};

fn norm(width: usize, device: &Device) -> LayerNorm {
    LayerNormConfig::new(width).with_epsilon(1e-6).init(device)
}

fn channel_norm(layer: &LayerNorm, x: Tensor<4>) -> Tensor<4> {
    layer.forward(x.permute([0, 2, 3, 1])).permute([0, 3, 1, 2])
}

#[derive(Module, Debug)]
pub(super) struct Downsample {
    conv: Conv2d,
    norm: LayerNorm,
    stem: bool,
}

impl Downsample {
    fn new(input: usize, output: usize, stem: bool, device: &Device) -> Self {
        let kernel = if stem { 4 } else { 2 };
        Self {
            conv: Conv2dConfig::new([input, output], [kernel; 2])
                .with_stride([kernel; 2])
                .init(device),
            norm: norm(if stem { output } else { input }, device),
            stem,
        }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        if self.stem {
            channel_norm(&self.norm, self.conv.forward(x))
        } else {
            self.conv.forward(channel_norm(&self.norm, x))
        }
    }
}

#[derive(Module, Debug)]
pub(super) struct ConvBlock {
    dwconv: Conv2d,
    norm: LayerNorm,
    pwconv1: Linear,
    pwconv2: Linear,
    gamma: Param<Tensor<1>>,
}

impl ConvBlock {
    fn new(dim: usize, device: &Device) -> Self {
        Self {
            dwconv: Conv2dConfig::new([dim, dim], [7; 2])
                .with_groups(dim)
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            norm: norm(dim, device),
            pwconv1: LinearConfig::new(dim, 4 * dim).init(device),
            pwconv2: LinearConfig::new(4 * dim, dim).init(device),
            gamma: Initializer::Constant { value: 1e-6 }.init([dim], device),
        }
    }
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let channels = x.dims()[1];
        let y = self
            .norm
            .forward(self.dwconv.forward(x.clone()).permute([0, 2, 3, 1]));
        let y = self.pwconv2.forward(gelu(self.pwconv1.forward(y)))
            * self.gamma.val().reshape([1, 1, 1, channels]);
        x + y.permute([0, 3, 1, 2])
    }
}

#[derive(Module, Debug)]
pub(super) struct ConvNext {
    pub(super) downsample: Vec<Downsample>,
    pub(super) stages: Vec<Vec<ConvBlock>>,
    pub(super) norm: LayerNorm,
}

impl ConvNext {
    pub(super) fn new(scale: DinoScale, device: &Device) -> Self {
        let widths = scale.tap_channels();
        let depths = [
            3,
            3,
            if scale == DinoScale::ConvNextTiny {
                9
            } else {
                27
            },
            3,
        ];
        let mut input = 3;
        let mut downsample = Vec::new();
        let mut stages = Vec::new();
        for (i, (width, depth)) in widths.into_iter().zip(depths).enumerate() {
            downsample.push(Downsample::new(input, width, i == 0, device));
            stages.push((0..depth).map(|_| ConvBlock::new(width, device)).collect());
            input = width;
        }
        Self {
            downsample,
            stages,
            norm: norm(scale.width(), device),
        }
    }

    pub(super) fn forward_stages(
        &self,
        rgb: Tensor<4>,
        mut capture: impl FnMut(&Tensor<4>),
    ) -> Tensor<4> {
        let mut x = normalize(rgb);
        for (down, blocks) in self.downsample.iter().zip(&self.stages) {
            x = down.forward(x);
            for block in blocks {
                x = block.forward(x);
            }
            capture(&x);
        }
        x
    }

    pub(super) fn embeddings(&self, rgb: Tensor<4>) -> (Tensor<2>, Tensor<4>) {
        let x = self.forward_stages(rgb, |_| {});
        let [b, c, h, w] = x.dims();
        let average = x.clone().reshape([b, c, h * w]).mean_dim(2).reshape([b, c]);
        (self.norm.forward(average), channel_norm(&self.norm, x))
    }
}
