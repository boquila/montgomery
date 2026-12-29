//! Native Burn implementation of the Ultralytics YOLO26-depth monocular depth-estimation
//! family (n/s/m/l/x).
//!
//! Depth estimation is a separate task from detection and segmentation: instead of boxes or
//! class maps it predicts one dense depth map in meters per image. There is deliberately no
//! sharing with the other heads beyond the backbone/neck vocabulary.
//!
//! The depth graph reuses the detect body layers 0-22 verbatim (backbone plus the full
//! feature pyramid, ending in P3/8, P4/16, P5/32) and Ultralytics' `Depth` head (`model.23`):
//! per-level 1x1 projections to a scale-independent 256-channel decoder, top-down fusion
//! with `align_corners = true` bilinear 2x steps, two refinement blocks, and a small tower
//! ending in a transposed convolution (stride-4 output), `exp(clamp(-4, 5))`, and the
//! log-affine calibration `depth^cal_a * exp(cal_b)`.
//!
//! Two checkpoint quirks are load-bearing. First, the released checkpoints carry a third
//! refinement block (`model.23.refine.2`) that the official forward never executes (only the
//! P4- and P3-level refinements run); it is dead weight and therefore absent from the
//! inference graph, like the one-to-many branches of default (non-training) detect builds.
//! Second, the calibration buffers are non-identity in the released checkpoints (e.g.
//! `cal_b = -0.1938` for n) and must be imported, not assumed.
//!
//! Inference returns calibrated positive depth at stride 4 (`[batch, 1, H/4, W/4]`); the
//! runtime upsamples it to the letterboxed canvas, inverts the letterbox geometry, and keeps
//! float meters, mirroring `DepthPredictor.postprocess`.

use burn::{
    module::{Module, Param},
    nn::conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig},
    tensor::{Device, Tensor},
};

use super::blocks::{Conv, ConvConfig};
use super::body::{Yolo26BodyLarge, Yolo26BodySmall, Yolo26Features};
#[cfg(feature = "pretrained")]
use crate::models::PrepareForInference;

/// Intermediate width of the depth fusion decoder. `parse_model` does not width-scale
/// Depth's `c_mid`, so every scale shares this width; only the projection inputs vary.
pub const DECODER_WIDTH: usize = 256;

/// Bilinear 2x upsample with corner-aligned centers, matching the in-graph fusion steps of
/// the official `Depth` forward (whose released weights bake `align_corners = true`).
fn bilinear_upsample_align_corners_2x(input: Tensor<4>) -> Tensor<4> {
    let [_, _, height, width] = input.dims();
    crate::models::resample::resize_bilinear_align_corners(input, [height * 2, width * 2])
}

/// YOLO26 depth-estimation model output: calibrated per-pixel depth in meters at stride 4.
pub struct DepthOutput {
    /// Positive depth, `[batch, 1, height / 4, width / 4]`.
    pub depth: Tensor<4>,
}

/// Ultralytics `Depth` inference head: per-level projections, top-down fusion with two
/// refinement blocks, and the dense depth tower.
///
/// Field names deliberately match the official `model.23.*` checkpoint keys after remapping
/// (`proj.i`, `refine.i.j`, `head.i`, `cal_a`/`cal_b`). The checkpoint's `refine.2` block is
/// never executed by the official forward and stays unmapped.
#[derive(Module, Debug)]
pub struct DepthHead {
    proj_0: Conv,
    proj_1: Conv,
    proj_2: Conv,
    refine_0_0: Conv,
    refine_0_1: Conv,
    refine_1_0: Conv,
    refine_1_1: Conv,
    head_0: Conv,
    head_1: ConvTranspose2d,
    head_2: Conv,
    head_3: Conv2d,
    cal_a: Param<Tensor<1>>,
    cal_b: Param<Tensor<1>>,
}

impl DepthHead {
    pub fn forward(&self, features: Yolo26Features) -> DepthOutput {
        let [batch, _, _, _] = features.p3.dims();
        let p3 = self.proj_0.forward(features.p3);
        let p4 = self.proj_1.forward(features.p4);
        let p5 = self.proj_2.forward(features.p5);

        // Fuse coarse-to-fine: P5 upsampled onto P4, refined, then upsampled onto P3 and
        // refined again. Only these two refinements execute upstream.
        let fused_p4 = self.refine_1_1.forward(
            self.refine_1_0
                .forward(bilinear_upsample_align_corners_2x(p5) + p4),
        );
        let fused_p3 = self.refine_0_1.forward(
            self.refine_0_0
                .forward(bilinear_upsample_align_corners_2x(fused_p4) + p3),
        );

        let out = self.head_0.forward(fused_p3);
        let out = self.head_1.forward(out);
        let out = self.head_3.forward(self.head_2.forward(out));
        // Apply the log-affine calibration in log space before exponentiating once.
        let cal_a = self.cal_a.val().reshape([1, 1, 1, 1]);
        let cal_b = self.cal_b.val().reshape([1, 1, 1, 1]);
        let calibrated = (out.clamp(-4.0, 5.0) * cal_a + cal_b).exp();
        debug_assert_eq!(calibrated.dims()[0], batch);
        debug_assert_eq!(calibrated.dims()[1], 1);
        DepthOutput { depth: calibrated }
    }

    #[cfg(feature = "pretrained")]
    fn prepare_for_inference(&mut self) {
        for conv in [
            &mut self.proj_0,
            &mut self.proj_1,
            &mut self.proj_2,
            &mut self.refine_0_0,
            &mut self.refine_0_1,
            &mut self.refine_1_0,
            &mut self.refine_1_1,
            &mut self.head_0,
            &mut self.head_2,
        ] {
            conv.prepare_dense_conv(true);
        }
    }
}

#[derive(Debug)]
pub struct DepthHeadConfig {
    p3_channels: usize,
    p4_channels: usize,
    p5_channels: usize,
}

impl DepthHeadConfig {
    /// Declare the head for one scale from its P3/P4/P5 input widths. The decoder width is
    /// scale-independent; only the 1x1 projections adapt to the inputs.
    pub fn new(p3_channels: usize, p4_channels: usize, p5_channels: usize) -> Self {
        Self {
            p3_channels,
            p4_channels,
            p5_channels,
        }
    }

    pub fn init(&self, device: &Device) -> DepthHead {
        DepthHead {
            proj_0: ConvConfig::new(self.p3_channels, DECODER_WIDTH, 1, 1).init(device),
            proj_1: ConvConfig::new(self.p4_channels, DECODER_WIDTH, 1, 1).init(device),
            proj_2: ConvConfig::new(self.p5_channels, DECODER_WIDTH, 1, 1).init(device),
            refine_0_0: ConvConfig::new(DECODER_WIDTH, DECODER_WIDTH, 3, 1).init(device),
            refine_0_1: ConvConfig::new(DECODER_WIDTH, DECODER_WIDTH, 3, 1).init(device),
            refine_1_0: ConvConfig::new(DECODER_WIDTH, DECODER_WIDTH, 3, 1).init(device),
            refine_1_1: ConvConfig::new(DECODER_WIDTH, DECODER_WIDTH, 3, 1).init(device),
            head_0: ConvConfig::new(DECODER_WIDTH, DECODER_WIDTH / 2, 3, 1).init(device),
            head_1: ConvTranspose2dConfig::new([DECODER_WIDTH / 2, DECODER_WIDTH / 2], [2, 2])
                .with_stride([2, 2])
                .init(device),
            head_2: ConvConfig::new(DECODER_WIDTH / 2, DECODER_WIDTH / 4, 3, 1).init(device),
            head_3: Conv2dConfig::new([DECODER_WIDTH / 4, 1], [1, 1])
                .with_bias(true)
                .init(device),
            cal_a: Param::from_tensor(Tensor::ones([1], device)),
            cal_b: Param::from_tensor(Tensor::zeros([1], device)),
        }
    }
}

macro_rules! depth_model {
    ($model:ident, $config:ident, $body_struct:ident, $body_config:path, $p3:expr, $p4:expr, $p5:expr, $doc:expr) => {
        #[doc = $doc]
        #[derive(Module, Debug)]
        pub struct $model {
            body: $body_struct,
            head: DepthHead,
        }

        impl $model {
            #[cfg(feature = "pretrained")]
            pub(crate) fn prepare_for_inference(&mut self, policy: crate::models::KernelPolicy) {
                self.body.prepare_for_inference(policy);
                self.head.prepare_for_inference();
            }

            pub fn forward(&self, input: Tensor<4>) -> DepthOutput {
                self.head.forward(self.body.forward(input))
            }
        }

        yolo_weights!($model, $config);

        impl crate::runtime::Dense for $model {
            fn predict_map(&self, input: Tensor<4>) -> Tensor<4> {
                self.forward(input).depth
            }
        }

        #[derive(Debug, Default)]
        pub struct $config;

        impl $config {
            pub fn init(&self, device: &Device) -> $model {
                self.init_with_classes(1, device)
            }

            /// Depth has exactly one output channel; the class count only flows through so
            /// the shared artifact loader can construct the graph from the class table.
            pub fn init_with_classes(&self, num_classes: usize, device: &Device) -> $model {
                assert_eq!(
                    num_classes, 1,
                    "depth models predict a single depth channel"
                );
                $model {
                    body: $body_config.init(device),
                    head: DepthHeadConfig::new($p3, $p4, $p5).init(device),
                }
            }
        }
    };
}

depth_model!(
    Yolo26DepthN,
    Yolo26DepthNConfig,
    Yolo26BodySmall,
    super::body::Yolo26BodyNConfig,
    64,
    128,
    256,
    "Native Burn YOLO26n-depth monocular depth-estimation model."
);
depth_model!(
    Yolo26DepthS,
    Yolo26DepthSConfig,
    Yolo26BodySmall,
    super::body::Yolo26BodySConfig,
    128,
    256,
    512,
    "Native Burn YOLO26s-depth monocular depth-estimation model."
);
depth_model!(
    Yolo26DepthM,
    Yolo26DepthMConfig,
    Yolo26BodyLarge,
    super::body::Yolo26BodyMConfig,
    256,
    512,
    512,
    "Native Burn YOLO26m-depth monocular depth-estimation model."
);
depth_model!(
    Yolo26DepthL,
    Yolo26DepthLConfig,
    Yolo26BodyLarge,
    super::body::Yolo26BodyLConfig,
    256,
    512,
    512,
    "Native Burn YOLO26l-depth monocular depth-estimation model."
);
depth_model!(
    Yolo26DepthX,
    Yolo26DepthXConfig,
    Yolo26BodyLarge,
    super::body::Yolo26BodyXConfig,
    384,
    768,
    768,
    "Native Burn YOLO26x-depth monocular depth-estimation model."
);

#[cfg(test)]
mod tests {
    use super::*;

    // Random-initialising N to X takes tens of seconds at opt-level 0, and
    // tests/integration.rs already runs N. CI runs this with `-- --ignored every_scale`.
    #[test]
    #[ignore = "slow: builds every depth scale"]
    fn depth_models_decode_stride_4_depth_for_every_scale() {
        let worker = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(|| {
                let device = Device::flex();
                let input = Tensor::zeros([1, 3, 64, 64], &device);
                // A 64 px input yields a single-channel 16x16 map; depth is positive by
                // construction (exp of the clamped tower output, scaled by calibration).
                for output in [
                    Yolo26DepthNConfig.init(&device).forward(input.clone()),
                    Yolo26DepthSConfig.init(&device).forward(input.clone()),
                    Yolo26DepthMConfig.init(&device).forward(input.clone()),
                    Yolo26DepthLConfig.init(&device).forward(input.clone()),
                    Yolo26DepthXConfig.init(&device).forward(input),
                ] {
                    assert_eq!(output.depth.dims(), [1, 1, 16, 16]);
                }
            })
            .expect("shape-test worker should start");
        worker.join().expect("shape-test worker should not panic");
    }
}

#[cfg(all(test, feature = "pretrained"))]
mod parity_tests {
    use super::*;
    use crate::models::golden::GoldenFixture;
    use crate::models::ultralytics::parity;

    fn assert_parity_tensors(features: Yolo26Features, head: &DepthHead, fixture: &GoldenFixture) {
        let p3 = features.p3.clone();
        let p4 = features.p4.clone();
        let p5 = features.p5.clone();
        let output = head.forward(features);

        fixture.check("body_p3", p3);
        fixture.check("body_p4", p4);
        fixture.check("body_p5", p5);
        fixture.check("depth", output.depth);
    }

    parity::model_tests!(
        "yolo26n-depth",
        Yolo26DepthNConfig,
        assert_parity_tensors,
        yolo26n_depth_imports_official_checkpoint_and_runs_forward,
        yolo26n_depth_matches_ultralytics_golden_tensors,
        yolo26n_depth_measures_single_inference_latency,
        yolo26n_depth_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26s-depth",
        Yolo26DepthSConfig,
        assert_parity_tensors,
        yolo26s_depth_imports_official_checkpoint_and_runs_forward,
        yolo26s_depth_matches_ultralytics_golden_tensors,
        yolo26s_depth_measures_single_inference_latency,
        yolo26s_depth_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26m-depth",
        Yolo26DepthMConfig,
        assert_parity_tensors,
        yolo26m_depth_imports_official_checkpoint_and_runs_forward,
        yolo26m_depth_matches_ultralytics_golden_tensors,
        yolo26m_depth_measures_single_inference_latency,
        yolo26m_depth_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26l-depth",
        Yolo26DepthLConfig,
        assert_parity_tensors,
        yolo26l_depth_imports_official_checkpoint_and_runs_forward,
        yolo26l_depth_matches_ultralytics_golden_tensors,
        yolo26l_depth_measures_single_inference_latency,
        yolo26l_depth_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26x-depth",
        Yolo26DepthXConfig,
        assert_parity_tensors,
        yolo26x_depth_imports_official_checkpoint_and_runs_forward,
        yolo26x_depth_matches_ultralytics_golden_tensors,
        yolo26x_depth_measures_single_inference_latency,
        yolo26x_depth_measures_single_inference_latency_gpu,
    );
}
