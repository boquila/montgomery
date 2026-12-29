//! One set of checkpoint, golden and single-image timing tests per concrete YOLO scale.

use burn::tensor::{Device, Tensor};
use serde::Deserialize;

use crate::models::{
    golden::{self, GoldenFixture},
    yolo11,
    yolo26::{self, classification, depth, segmentation, semantic},
    yolov8, yolov10,
};

pub(crate) fn on_worker(run: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(run)
        .unwrap()
        .join()
        .unwrap();
}

/// Import checks use a 64 px input. Latency retains the historical input and sync points.
pub(crate) trait TestOutput {
    const SIDE: usize = 640;
    fn check_shape(&self);
    fn sync(self);
}

macro_rules! detector_output {
    ($($output:ty),+) => { $(
        impl TestOutput for $output {
            fn check_shape(&self) {
                assert_eq!(self.boxes.dims(), [1, 84, 4]);
                assert_eq!(self.scores.dims(), [1, 84, 80]);
            }

            fn sync(self) {
                let _ = self.boxes.sum().into_data();
                let _ = self.scores.sum().into_data();
            }
        }
    )+ };
}

detector_output!(
    yolov8::head::DecodedPredictions,
    yolov10::head::DecodedPredictions,
    yolo11::head::DecodedPredictions,
    yolo26::head::DecodedPredictions
);

impl TestOutput for yolo11::SegmentOutput {
    fn check_shape(&self) {
        assert_eq!(self.boxes.dims(), [1, 84, 4]);
        assert_eq!(self.scores.dims(), [1, 84, 80]);
        assert_eq!(self.coefficients.dims(), [1, 32, 84]);
        assert_eq!(self.prototypes.dims(), [1, 32, 16, 16]);
    }

    fn sync(self) {
        let _ = self.boxes.sum().into_data();
        let _ = self.scores.sum().into_data();
        let _ = self.coefficients.sum().into_data();
        let _ = self.prototypes.sum().into_data();
    }
}

impl TestOutput for segmentation::SegmentOutput {
    fn check_shape(&self) {
        self.decoded.check_shape();
        assert_eq!(self.coefficients.dims()[..2], [1, segmentation::NUM_MASKS]);
        assert_eq!(self.prototypes.dims()[..2], [1, segmentation::NUM_MASKS]);
    }

    fn sync(self) {
        let _ = self.decoded.scores.sum().into_data();
    }
}

impl TestOutput for classification::ClassificationOutput {
    const SIDE: usize = 224;
    fn check_shape(&self) {
        assert_eq!(self.probs.dims(), [1, classification::NUM_CLASSES]);
    }
    fn sync(self) {
        let _ = self.probs.sum().into_data();
    }
}

impl TestOutput for semantic::SemanticOutput {
    fn check_shape(&self) {
        assert_eq!(self.logits.dims(), [1, semantic::NUM_CLASSES, 8, 8]);
    }
    fn sync(self) {
        let _ = self.logits.sum().into_data();
    }
}

impl TestOutput for depth::DepthOutput {
    const SIDE: usize = 768;
    fn check_shape(&self) {
        assert_eq!(self.depth.dims(), [1, 1, 16, 16]);
    }
    fn sync(self) {
        let _ = self.depth.sum().into_data();
    }
}

pub(crate) fn measure<T: TestOutput>(
    id: &str,
    device: &Device,
    backend: &str,
    forward: impl Fn(Tensor<4>) -> T,
) {
    const WARMUP: usize = 3;
    const RUNS: usize = 10;
    let side = T::SIDE;
    let input = Tensor::zeros([1, 3, side, side], device);
    for _ in 0..WARMUP {
        forward(input.clone()).sync();
    }
    let mut samples = [0.0; RUNS];
    for sample in &mut samples {
        let start = std::time::Instant::now();
        forward(input.clone()).sync();
        *sample = start.elapsed().as_secs_f64() * 1e3;
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{id:>width$}: {:>7.1} ms median, {:>7.1} ms min  (single image, batch 1, {side} px, {RUNS} runs{backend})",
        samples[RUNS / 2],
        samples[0],
        width = if side == 224 { 11 } else { 9 },
    );
}

pub(crate) fn classification_tensors(
    backbone: Tensor<4>,
    head: &classification::ClassifyHead,
    fixture: &GoldenFixture,
) {
    let output = head.forward(backbone.clone());
    fixture.check("backbone_p5", backbone);
    fixture.check("logits", output.logits);
    fixture.check("probs", output.probs);
}

pub(crate) fn classification_e2e(id: &str) {
    let expected_path = golden::path(format!("{id}-e2e-expected.json"));
    #[derive(Deserialize)]
    struct Expected {
        top5: Vec<ExpectedClass>,
    }
    #[derive(Deserialize)]
    struct ExpectedClass {
        class_id: usize,
        name: String,
        confidence: f32,
    }

    let expected: Expected =
        serde_json::from_slice(&std::fs::read(&expected_path).unwrap()).unwrap();
    let checkpoint = golden::burnpack(id);
    let predictor =
        crate::Predictor::from_checkpoint(id.parse().unwrap(), checkpoint, Default::default())
            .unwrap();
    let (_, classifications) = predictor
        .predict_classification_path("docs/dog_bike_man.jpg")
        .unwrap();
    assert_eq!(
        classifications.len(),
        expected.top5.len(),
        "top-5 count differs from Ultralytics"
    );
    // PIL and Rust resize rounding can swap adjacent ranks in a near tie.
    let mut expected_ids: Vec<usize> = expected.top5.iter().map(|entry| entry.class_id).collect();
    expected_ids.sort_unstable();
    let mut actual_ids: Vec<usize> = classifications.iter().map(|entry| entry.class_id).collect();
    actual_ids.sort_unstable();
    assert_eq!(
        actual_ids, expected_ids,
        "top-5 class set differs from Ultralytics"
    );
    for actual in &classifications {
        let expected = expected
            .top5
            .iter()
            .find(|entry| entry.class_id == actual.class_id)
            .unwrap();
        assert_eq!(actual.class_name, expected.name, "class name table");
        let delta = (actual.confidence - expected.confidence).abs();
        assert!(
            delta <= 4.5e-2,
            "{} confidence: {} vs {}",
            actual.class_name,
            actual.confidence,
            expected.confidence
        );
    }
}

// Keep explicit test names for CI filters and benchmark scripts.
macro_rules! model_tests {
    ($id:literal, $config:ident $(=> $point:ident)?, $check:path,
     $import:ident, $golden:ident, $cpu:ident, $gpu:ident $(, $e2e:ident)? $(,)?) => {
        impl $config {
            pub(crate) const fn fixture_name(&self) -> &'static str { $id }
        }
        $(
            impl $crate::models::yolo26::$point {
                pub(crate) const fn fixture_name(&self) -> &'static str { concat!($id, "-point") }
            }
        )?

        #[test]
        #[ignore]
        fn $import() {
            use $crate::models::{golden, ultralytics::parity::{self, TestOutput}};
            parity::on_worker(|| {
                let device = burn::tensor::Device::flex();
                let mut model = $config.init(&device);
                model.load_pytorch_weights(golden::state($id)).unwrap();
                model.forward(burn::tensor::Tensor::zeros([1, 3, 64, 64], &device)).check_shape();
            });
        }

        #[test]
        #[ignore]
        fn $golden() {
            use $crate::models::{golden, ultralytics::parity};
            parity::on_worker(|| {
                let fixture = golden::GoldenFixture::load($id);
                let device = burn::tensor::Device::flex();
                let mut model = $config.init(&device);
                let checkpoint = golden::burnpack($id);
                model.load_burnpack_weights(&checkpoint).unwrap();
                let input = fixture.input(&device);
                $check(model.body.forward(input.clone()), &model.head, &fixture);
                $(
                    #[cfg(feature = "training")]
                    {
                        drop(model);
                        let mut point = $crate::models::yolo26::$point.init(&device);
                        $crate::training::runtime::load_point_body(
                            &mut point,
                            burn_store::BurnpackStore::from_file(checkpoint),
                        ).unwrap();
                        fixture.check("body_p3", point.body.forward(input).p3);
                    }
                )?
            });
        }

        #[test]
        #[ignore]
        fn $cpu() {
            $crate::models::ultralytics::parity::model_tests!(@time $id, $config, burn::tensor::Device::flex(), "");
        }

        #[cfg(feature = "gpu")]
        #[test]
        #[ignore]
        fn $gpu() {
            $crate::models::ultralytics::parity::model_tests!(@time $id, $config, {
                let (device, adapter) = $crate::default_wgpu_device();
                println!("GPU adapter: {adapter}");
                device
            }, ", Wgpu GPU");
        }

        $(
            #[test]
            #[ignore]
            fn $e2e() {
                $crate::models::ultralytics::parity::classification_e2e($id);
            }
        )?
    };
    (@time $id:literal, $config:ident, $device:expr, $backend:literal) => {
        use $crate::models::{golden, ultralytics::parity};
        parity::on_worker(|| {
            let device = $device;
            let mut model = $config.init(&device);
            model.load_burnpack_weights(golden::burnpack($id)).unwrap();
            parity::measure($id, &device, $backend, |input| model.forward(input));
        });
    };
}

pub(crate) use model_tests;
