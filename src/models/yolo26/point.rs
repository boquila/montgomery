//! Class-agnostic centers from the YOLO26 P3 neck and an output-stride-specific point decoder.
use super::{
    blocks::{Conv, ConvConfig, upsample_nearest_2x},
    semantic::{
        Yolo26SemanticBodyLConfig, Yolo26SemanticBodyLarge, Yolo26SemanticBodyMConfig,
        Yolo26SemanticBodyNConfig, Yolo26SemanticBodySConfig, Yolo26SemanticBodySmall,
        Yolo26SemanticBodyXConfig,
    },
};
use crate::models::point::PointForward;
pub use crate::models::point::{POINT_MAX_DETECTIONS, POINT_STRIDE, PointOutput, PointStride};
use burn::{
    module::Module,
    nn::conv::{Conv2d, Conv2dConfig},
    tensor::{Device, Tensor},
};

/// A learned 2x decoder stage. Project context before upsampling, then fuse with the
/// feature from the encoder at this resolution (source RGB for the full-resolution stage).
#[derive(Module, Debug)]
struct PointRefinement {
    project: Conv,
    fuse: Conv,
}

impl PointRefinement {
    fn new(input: usize, skip: usize, output: usize, device: &Device) -> Self {
        Self {
            project: ConvConfig::new(input, output, 1, 1).init(device),
            fuse: ConvConfig::new(output + skip, output, 3, 1).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>, lateral: Tensor<4>) -> Tensor<4> {
        let context = upsample_nearest_2x(self.project.forward(x));
        self.fuse.forward(Tensor::cat(vec![context, lateral], 1))
    }
}

#[cfg(feature = "pretrained")]
fold_children!(PointRefinement => [project, fuse]);

macro_rules! point_model {
    ($model:ident, $config:ident, $body:ty, $body_config:ident, $channels:literal) => {
        #[derive(Module, Debug)]
        pub struct $model {
            pub(super) body: $body,
            tower: Conv,
            heatmap: Conv2d,
            offsets: Conv2d,
            refinement: Vec<PointRefinement>,
            #[module(skip)]
            stride: PointStride,
        }

        #[derive(Default, Debug)]
        pub struct $config;

        impl $config {
            pub fn init(&self, device: &Device) -> $model {
                self.init_with_stride(PointStride::default(), device)
            }

            pub fn init_with_stride(&self, stride: PointStride, device: &Device) -> $model {
                let mut width = $channels;
                let mut refinement = Vec::new();
                // Layer 2 supplies the stride-4 lateral and layer 0 supplies stride 2.
                for (resolution, skip) in [(4, $channels), (2, $channels / 4), (1, 3)] {
                    if stride.pixels() <= resolution {
                        let next_width = width / 2;
                        refinement.push(PointRefinement::new(width, skip, next_width, device));
                        width = next_width;
                    }
                }
                let mut heatmap = Conv2dConfig::new([width, 1], [1, 1]).init(device);
                // Initial center prior of 0.1 keeps background cells from dominating the first updates.
                heatmap.bias = heatmap.bias.map(|b| b.map(|t| t.zeros_like() - 2.19));
                $model {
                    body: $body_config.init(device),
                    tower: ConvConfig::new(
                        $channels,
                        $channels,
                        3,
                        if stride.pixels() == 16 { 2 } else { 1 },
                    )
                    .init(device),
                    heatmap,
                    offsets: Conv2dConfig::new([width, 2], [1, 1]).init(device),
                    refinement,
                    stride,
                }
            }

            pub fn init_with_classes(&self, classes: usize, device: &Device) -> $model {
                assert_eq!(classes, 1, "point-detect is class-agnostic");
                self.init(device)
            }
        }

        impl $model {
            pub fn forward(&self, input: Tensor<4>) -> PointOutput {
                let mut skips = Vec::with_capacity(self.refinement.len());
                let features = self.body.forward_with_skips(input, |resolution, x| {
                    if resolution >= self.stride.pixels() {
                        skips.push(x.clone());
                    }
                });
                let mut hidden = self.tower.forward(features.p3);
                for (stage, skip) in self.refinement.iter().zip(skips.into_iter().rev()) {
                    hidden = stage.forward(hidden, skip);
                }
                PointOutput {
                    stride: self.stride,
                    heatmap: self.heatmap.forward(hidden.clone()),
                    offsets: self.offsets.forward(hidden),
                }
            }

            #[cfg(feature = "pretrained")]
            pub(crate) fn prepare_for_inference(&mut self, policy: crate::models::KernelPolicy) {
                use crate::models::PrepareForInference;
                self.body.prepare_for_inference(policy);
                self.tower.prepare_for_inference(policy);
                for stage in &mut self.refinement {
                    stage.prepare_for_inference(policy);
                }
            }
        }

        impl PointForward for $model {
            fn point_stride(&self) -> PointStride {
                self.stride
            }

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
                    ($config:expr, $stride:expr) => {{
                        let model = $config.init_with_stride($stride, &device);
                        let count = model.num_params();
                        let output = model.forward(input.clone());
                        let h = 32 / $stride.pixels();
                        let w = 64 / $stride.pixels();
                        assert_eq!(output.stride, $stride);
                        assert_eq!(output.heatmap.dims(), [1, 1, h, w]);
                        assert_eq!(output.offsets.dims(), [1, 2, h, w]);
                        count
                    }};
                }
                for pixels in [1, 2, 4, 8, 16] {
                    let stride = PointStride::new(pixels).unwrap();
                    let sizes = [
                        check!(Yolo26NPointConfig, stride),
                        check!(Yolo26SPointConfig, stride),
                        check!(Yolo26MPointConfig, stride),
                        check!(Yolo26LPointConfig, stride),
                        check!(Yolo26XPointConfig, stride),
                    ];
                    assert!(sizes.windows(2).all(|pair| pair[0] < pair[1]), "{sizes:?}");
                }
                let stride = PointStride::new(2).unwrap();
                let model = Yolo26NPointConfig.init_with_stride(stride, &device);
                let out = model.forward(Tensor::zeros([1, 3, 512, 512], &device));
                assert_eq!(out.heatmap.dims(), [1, 1, 256, 256]);
                assert_eq!(out.offsets.dims(), [1, 2, 256, 256]);
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
