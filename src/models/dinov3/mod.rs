//! DINOv3 vision transformers and ConvNeXt encoders. Both tasks consume NCHW RGB floats in [0, 1].
use burn::{
    module::{Module, Param},
    nn::{
        Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{
        Device, Tensor, TensorData,
        activation::{gelu, silu, softmax},
    },
};

mod point;
#[cfg(test)]
mod tests;
pub use point::{BackboneTuning, DinoPoint, DinoPointConfig};
#[cfg(feature = "pretrained")]
pub(crate) mod weights;

pub(crate) mod scale;
pub use scale::DinoScale;
mod convnext;
use convnext::ConvNext;

fn normalize(rgb: Tensor<4>) -> Tensor<4> {
    let device = rgb.device();
    let channel = |values: [f32; 3]| Tensor::<1>::from_data(values, &device).reshape([1, 3, 1, 1]);
    (rgb - channel([0.485, 0.456, 0.406])) / channel([0.229, 0.224, 0.225])
}

const PREFIX: usize = 5;

#[derive(Module, Debug)]
struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    scale1: Param<Tensor<1>>,
    norm2: LayerNorm,
    fc1: Linear,
    gate: Option<Linear>,
    fc2: Linear,
    scale2: Param<Tensor<1>>,
}

impl Block {
    fn new(scale: DinoScale, device: &Device) -> Self {
        let width = scale.width();
        let linear = |a, b| LinearConfig::new(a, b).init(device);
        let norm = || LayerNormConfig::new(width).init(device);
        let layer_scale = || Initializer::Constant { value: 1e-5 }.init([width], device);
        Self {
            norm1: norm(),
            qkv: LinearConfig::new(width, 3 * width)
                .with_bias(scale != DinoScale::SevenB)
                .init(device),
            proj: linear(width, width),
            scale1: layer_scale(),
            norm2: norm(),
            fc1: linear(width, scale.hidden()),
            gate: scale.gated().then(|| linear(width, scale.hidden())),
            fc2: linear(scale.hidden(), width),
            scale2: layer_scale(),
        }
    }

    fn forward(&self, x: Tensor<3>, rope: &Rotary) -> Tensor<3> {
        let [batch, tokens, width] = x.dims();
        let head_dim = rope.cos.dims()[3];
        let input = self.norm1.forward(x.clone());
        // Meta masks the key bias throughout training. Imported inference tensors already contain zeros.
        let qkv = match &self.qkv.bias {
            Some(bias) if bias.val().is_require_grad() => {
                let b = bias.val();
                let masked = Tensor::cat(
                    vec![
                        b.clone().slice_dim(0, 0..width),
                        Tensor::zeros([width], &x.device()),
                        b.slice_dim(0, 2 * width..3 * width),
                    ],
                    0,
                );
                burn::tensor::module::linear(input, self.qkv.weight.val(), Some(masked))
            }
            _ => self.qkv.forward(input),
        };
        let heads = |i| {
            qkv.clone()
                .slice_dim(2, i * width..(i + 1) * width)
                .reshape([batch, tokens, width / head_dim, head_dim])
                .swap_dims(1, 2)
        };
        let q = rope.apply(heads(0));
        let k = rope.apply(heads(1));
        let weights = softmax(q.matmul(k.transpose()) / (head_dim as f32).sqrt(), 3);
        let context = weights
            .matmul(heads(2))
            .swap_dims(1, 2)
            .reshape([batch, tokens, width]);
        let x = x + self.proj.forward(context) * self.scale1.val().reshape([1, 1, width]);
        let input = self.norm2.forward(x.clone());
        let projected = self.fc1.forward(input.clone());
        let hidden = match &self.gate {
            Some(gate) => silu(projected) * gate.forward(input),
            None => gelu(projected),
        };
        x + self.fc2.forward(hidden) * self.scale2.val().reshape([1, 1, width])
    }
}

/// Axial rotary angles use separate height and width scales even on rectangular inputs.
struct Rotary {
    sin: Tensor<4>,
    cos: Tensor<4>,
}

impl Rotary {
    fn new(height: usize, width: usize, periods: Tensor<1>) -> Self {
        let device = periods.device();
        let head_dim = periods.dims()[0] * 4;
        let mut coords = Vec::with_capacity(height * width * 2);
        for y in 0..height {
            for x in 0..width {
                coords.extend([
                    (y as f32 + 0.5) * 2.0 / height as f32 - 1.0,
                    (x as f32 + 0.5) * 2.0 / width as f32 - 1.0,
                ]);
            }
        }
        let coords =
            Tensor::<3>::from_data(TensorData::new(coords, [height * width, 2, 1]), &device);
        let angles = (coords * std::f32::consts::TAU / periods.reshape([1, 1, head_dim / 4]))
            .reshape([1, 1, height * width, head_dim / 2]);
        let angles = Tensor::cat(vec![angles.clone(), angles], 3);
        Self {
            sin: angles.clone().sin(),
            cos: angles.cos(),
        }
    }
    fn apply(&self, x: Tensor<4>) -> Tensor<4> {
        let [_, _, count, head_dim] = x.dims();
        let prefix = x.clone().slice_dim(2, 0..PREFIX);
        let patch = x.slice_dim(2, PREFIX..count);
        let rotated = Tensor::cat(
            vec![
                patch.clone().slice_dim(3, head_dim / 2..head_dim).neg(),
                patch.clone().slice_dim(3, 0..head_dim / 2),
            ],
            3,
        );
        Tensor::cat(
            vec![
                prefix,
                patch * self.cos.clone() + rotated * self.sin.clone(),
            ],
            2,
        )
    }
}

#[derive(Module, Debug)]
struct Encoder {
    patch_embed: Conv2d,
    cls_token: Param<Tensor<3>>,
    storage_tokens: Param<Tensor<3>>,
    periods: Param<Tensor<1>>,
    blocks: Vec<Block>,
    norm: LayerNorm,
}

impl Encoder {
    fn new(scale: DinoScale, device: &Device) -> Self {
        let width = scale.width();
        let head_dim = scale.head_dim();
        let periods: Vec<f32> = (0..head_dim / 4)
            .map(|i| 100f32.powf(i as f32 / (head_dim / 4) as f32))
            .collect();
        Self {
            patch_embed: Conv2dConfig::new([3, width], [16, 16])
                .with_stride([16, 16])
                .init(device),
            cls_token: Initializer::Zeros.init([1, 1, width], device),
            storage_tokens: Initializer::Zeros.init([1, PREFIX - 1, width], device),
            periods: Param::from_tensor(Tensor::from_data(
                TensorData::new(periods, [head_dim / 4]),
                device,
            )),
            blocks: (0..scale.depth())
                .map(|_| Block::new(scale, device))
                .collect(),
            norm: LayerNormConfig::new(width).init(device),
        }
    }

    fn forward(
        &self,
        rgb: Tensor<4>,
        mut capture: impl FnMut(usize, &Tensor<3>, [usize; 2]),
    ) -> Tensor<3> {
        let image = normalize(rgb);
        let patches = self.patch_embed.forward(image);
        let [batch, width, h, w] = patches.dims();
        let rope = Rotary::new(h, w, self.periods.val());
        let mut x = Tensor::cat(
            vec![
                self.cls_token.val().expand([batch, 1, width]),
                self.storage_tokens.val().expand([batch, PREFIX - 1, width]),
                patches.reshape([batch, width, h * w]).swap_dims(1, 2),
            ],
            1,
        );
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(x, &rope);
            capture(i, &x, [h, w]);
        }
        x
    }

    fn patch_grid(tokens: Tensor<3>, [h, w]: [usize; 2]) -> Tensor<4> {
        let [batch, _, width] = tokens.dims();
        tokens
            .slice_dim(1, PREFIX..PREFIX + h * w)
            .swap_dims(1, 2)
            .reshape([batch, width, h, w])
    }
}

#[derive(Module, Debug)]
pub struct DinoEmbeddings {
    body: Option<Encoder>,
    convnext: Option<ConvNext>,
}

impl DinoEmbeddings {
    pub fn new(scale: DinoScale, device: &Device) -> Self {
        Self {
            body: (!scale.is_convnext()).then(|| Encoder::new(scale, device)),
            convnext: scale.is_convnext().then(|| ConvNext::new(scale, device)),
        }
    }

    /// Final LayerNorm image vector and row-major spatial patch embeddings (NCHW).
    pub fn forward(&self, input: Tensor<4>) -> (Tensor<2>, Tensor<4>) {
        if let Some(model) = &self.convnext {
            return model.embeddings(input);
        }
        let body = self.body.as_ref().expect("transformer encoder");
        let [b, _, h, w] = input.dims();
        let x = body.norm.forward(body.forward(input, |_, _, _| {}));
        let width = x.dims()[2];
        (
            x.clone().slice_dim(1, 0..1).reshape([b, width]),
            Encoder::patch_grid(x, [h / 16, w / 16]),
        )
    }
}
