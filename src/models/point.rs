//! Output geometry and tensors shared by the point detection task.

use burn::{
    nn::{
        Initializer,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{Device, Tensor},
};

/// Default point stride, also used for artifacts created before stride was configurable.
pub const POINT_STRIDE: usize = 8;
pub const POINT_MAX_DETECTIONS: usize = 300;

/// Start with a low center probability while allowing training to update the prior.
pub(crate) fn heatmap_projection(channels: usize, device: &Device) -> Conv2d {
    let mut conv = Conv2dConfig::new([channels, 1], [1, 1])
        .with_bias(false)
        .init(device);
    conv.bias = Some(Initializer::Constant { value: -2.19 }.init([1], device));
    conv
}

impl PointOutput {
    pub(crate) fn project(
        stride: PointStride,
        heatmap: &Conv2d,
        offsets: &Conv2d,
        features: Tensor<4>,
    ) -> Self {
        let project = |conv: &Conv2d, input: Tensor<4>| {
            #[cfg(feature = "training")]
            if input.device().is_autodiff() {
                let [batch, _, h, w] = input.dims();
                return super::conv::pointwise_predictions(conv, input).reshape([
                    batch,
                    conv.weight.val().dims()[0],
                    h,
                    w,
                ]);
            }
            conv.forward(input)
        };
        Self {
            stride,
            heatmap: project(heatmap, features.clone()),
            offsets: project(offsets, features),
        }
    }
}

/// Native spacing between neighboring heatmap cells in model-input pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub struct PointStride(u8);

impl PointStride {
    pub fn new(value: u8) -> Result<Self, &'static str> {
        match value {
            1 | 2 | 4 | 8 | 16 => Ok(Self(value)),
            _ => Err("point stride must be 1, 2, 4, 8, or 16"),
        }
    }

    pub const fn pixels(self) -> usize {
        self.0 as usize
    }
}

impl Default for PointStride {
    fn default() -> Self {
        Self(POINT_STRIDE as u8)
    }
}

impl TryFrom<u8> for PointStride {
    type Error = &'static str;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<PointStride> for u8 {
    fn from(stride: PointStride) -> Self {
        stride.0
    }
}

impl std::str::FromStr for PointStride {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s.parse().unwrap_or(0))
    }
}

/// Raw point outputs in NCHW layout for training or peak decoding.
pub struct PointOutput {
    /// Spacing of adjacent output cells in model-input pixels.
    pub stride: PointStride,
    /// One center-presence logit per cell.
    pub heatmap: Tensor<4>,
    /// Continuous XY offsets relative to the cell origin, in cell units.
    pub offsets: Tensor<4>,
}

pub(crate) trait PointForward: Send + Sync {
    fn forward_points(&self, input: Tensor<4>) -> PointOutput;
    fn point_stride(&self) -> PointStride;
    #[cfg(feature = "training")]
    fn frozen_encoder_ids(&self) -> Vec<burn::module::ParamId> {
        Vec::new()
    }
}

#[cfg(all(test, feature = "training"))]
mod tests {
    use super::*;

    #[test]
    fn center_prior_receives_the_heatmap_gradient() {
        let device = Device::flex().autodiff();
        let head = heatmap_projection(2, &device);
        let output = head.forward(Tensor::zeros([1, 2, 2, 3], &device));
        assert_eq!(output.clone().try_into_vec_as::<f32>().unwrap(), [-2.19; 6]);
        let grads = output.sum().backward();
        let bias = head.bias.unwrap().val();
        assert_eq!(
            bias.grad(&grads).unwrap().try_into_vec_as::<f32>().unwrap(),
            [6.]
        );
    }
}
