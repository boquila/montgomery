use super::*;
use crate::{ModelId, PredictOptions, Predictor, image_to_tensor};
use std::path::PathBuf;

#[test]
fn small_classifier_accepts_a_dataset_sized_head() {
    let device = Device::flex();
    let model = EfficientConfig::Small.init_with_classes(3, &device);
    let output = model.forward(Tensor::zeros([1, 3, 32, 32], &device));
    assert_eq!(output.logits.dims(), [1, 3]);
    let data = output.probs.into_data();
    let sum: f32 = data.as_slice::<f32>().unwrap().iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);
}

#[derive(serde::Deserialize)]
struct Reference {
    stem: Vec<f32>,
    stage3: Vec<f32>,
    top: Vec<f32>,
    pooled: Vec<f32>,
    logits: Vec<f32>,
    classes: Vec<Class>,
}

#[derive(serde::Deserialize)]
struct Class {
    class_id: usize,
    class_name: String,
    confidence: f32,
}

fn check<const D: usize>(label: &str, actual: Tensor<D>, expected: &[f32], sample: bool) {
    let data = actual.into_data();
    let values = data.as_slice::<f32>().unwrap();
    if !sample {
        assert_eq!(values.len(), expected.len());
    }
    for (i, &want) in expected.iter().enumerate() {
        let got = values[if sample {
            i * (values.len() - 1) / (expected.len() - 1)
        } else {
            i
        }];
        assert!(
            (got - want).abs() <= 2e-4 * (1.0 + want.abs()),
            "{label}[{i}] {got} vs {want}"
        );
    }
}

fn parity(config: EfficientConfig) {
    let id = ModelId::EfficientNet(config);
    let path = |suffix: &str| PathBuf::from(format!("target/{id}{suffix}"));
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(path("-reference.json")).unwrap()).unwrap();
    let device = Device::flex();
    let pixels = image::open(path("-input.png")).unwrap();
    let input = image_to_tensor(pixels, &device).unsqueeze::<4>() / 255.0;
    let mut model = config.init_with_classes(reference.logits.len(), &device);
    weights::load_state(&mut model, &path("-state.pt")).unwrap();
    let mut x = model.stem.forward(model.normalize(input));
    check("stem", x.clone(), &reference.stem, true);
    let stage3 = match config {
        EfficientConfig::Small => 10,
        EfficientConfig::Large => 18,
        _ => 13,
    };
    for (i, block) in model.blocks.iter().enumerate() {
        x = block.forward(x);
        if i + 1 == stage3 {
            check("stage3", x.clone(), &reference.stage3, true);
        }
    }
    let top = model.top.forward(x);
    check("top", top.clone(), &reference.top, true);
    let pooled: Tensor<2> = adaptive_avg_pool2d(top, [1, 1]).flatten(1, 3);
    check("pooled", pooled.clone(), &reference.pooled, true);
    check(
        "logits",
        model.head.linear.forward(pooled),
        &reference.logits,
        false,
    );
    drop(model);
    let predictor =
        Predictor::from_checkpoint(id, id.artifact_filename(), PredictOptions::default()).unwrap();
    let predictions = predictor
        .predict_classification_path(path("-source.png"))
        .unwrap()
        .1;
    assert_eq!(predictions.len(), reference.classes.len());
    for class in reference.classes {
        let actual = predictions
            .iter()
            .find(|p| p.class_id == class.class_id)
            .unwrap();
        assert_eq!(actual.class_name, class.class_name);
        assert!(
            (actual.confidence - class.confidence).abs() < 0.02,
            "{}: {} vs {}",
            actual.class_name,
            actual.confidence,
            class.confidence
        );
    }
}

macro_rules! reference_test {
    ($name:ident, $config:ident) => {
        #[test]
        #[ignore = "requires official checkpoint, converted state, Burnpack and exported fixtures"]
        fn $name() {
            parity(EfficientConfig::$config);
        }
    };
}
reference_test!(efficientnetv2_s_parity, Small);
reference_test!(efficientnetv2_m_parity, Medium);
reference_test!(efficientnetv2_l_parity, Large);
reference_test!(speciesnet_crop_parity, SpeciesCrop);
reference_test!(speciesnet_full_parity, SpeciesFull);
