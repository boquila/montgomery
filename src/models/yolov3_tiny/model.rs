use burn::{
    module::Module,
    tensor::{Device, Tensor},
};

use super::{
    body::{Yolov3TinyBody, Yolov3TinyBodyConfig},
    head::{DecodedPredictions, DetectHead, DetectHeadConfig, RawPredictions},
};

/// Native Burn YOLOv3-Tiny-Ultralytics model.
#[derive(Module, Debug)]
pub struct Yolov3Tiny {
    body: Yolov3TinyBody,
    head: DetectHead,
}

impl Yolov3Tiny {
    pub fn forward(&self, input: Tensor<4>) -> DecodedPredictions {
        self.head.forward(self.body.forward(input))
    }

    pub fn forward_train(&self, input: Tensor<4>) -> RawPredictions {
        self.head.forward_raw(self.body.forward(input))
    }
}

yolo_weights!(Yolov3Tiny, Yolov3TinyConfig);

#[derive(Debug, Default)]
pub struct Yolov3TinyConfig;

impl Yolov3TinyConfig {
    pub fn init(&self, device: &Device) -> Yolov3Tiny {
        self.init_with_classes(80, device)
    }

    pub fn init_with_classes(&self, num_classes: usize, device: &Device) -> Yolov3Tiny {
        assert!(num_classes > 0, "class count must be positive");
        Yolov3Tiny {
            body: Yolov3TinyBodyConfig.init(device),
            head: DetectHeadConfig::new(num_classes).init(device),
        }
    }
}

fold_children!(Yolov3Tiny => [body, head]);

#[cfg(all(test, feature = "pretrained"))]
mod tests {
    use super::*;
    use crate::models::golden::{self, GoldenFixture};
    use crate::models::yolov3_tiny::body::Yolov3TinyFeatures;

    /// Run manually after converting the official checkpoint. Kept ignored in CI because the
    /// source checkpoint is an external AGPL asset.
    #[test]
    #[ignore]
    fn imports_official_checkpoint_and_runs_forward() {
        let checkpoint = golden::state("yolov3-tinyu");
        assert!(
            checkpoint.exists(),
            "convert yolov3-tinyu.pt with tools/export_checkpoint_state.py first"
        );
        let worker = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(move || {
                let device = Device::flex();
                let mut model = Yolov3TinyConfig.init(&device);
                model.load_pytorch_weights(checkpoint).unwrap();
                let output = model.forward(Tensor::zeros([1, 3, 64, 64], &device));
                assert_eq!(output.boxes.dims(), [1, 20, 4]);
                assert_eq!(output.scores.dims(), [1, 20, 80]);
            })
            .unwrap();
        worker.join().unwrap();
    }

    #[test]
    #[ignore]
    fn matches_ultralytics_golden_tensors() {
        let checkpoint = golden::burnpack("yolov3-tinyu");
        let fixture = GoldenFixture::load("yolov3-tinyu");

        let worker = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(move || {
                let device = Device::flex();
                let mut model = Yolov3TinyConfig.init(&device);
                model.load_burnpack_weights(checkpoint).unwrap();
                let input = fixture.input(&device);
                let features = model.body.forward(input);
                let p4 = features.p4.clone();
                let p5 = features.p5.clone();
                let raw = model.head.forward_raw(Yolov3TinyFeatures {
                    p4: features.p4.clone(),
                    p5: features.p5.clone(),
                });
                let decoded = model.head.forward(features);

                fixture.check("body_p4", p4);
                fixture.check("body_p5", p5);
                fixture.check("raw_boxes", raw.boxes);
                fixture.check("raw_scores", raw.scores);
                fixture.check("decoded_boxes_xyxy", decoded.boxes);
                fixture.check("decoded_scores", decoded.scores);
            })
            .unwrap();
        worker.join().unwrap();
    }
}
