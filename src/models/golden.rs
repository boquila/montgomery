//! Parity fixtures produced by tools/export_*_fixtures.py.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use burn::tensor::{Device, Tensor};
use serde::Deserialize;

use crate::{ModelFamily, ModelId};

pub(crate) fn path(file: impl AsRef<Path>) -> PathBuf {
    Path::new(".montgomery-local").join(file)
}

pub(crate) fn burnpack(id: &str) -> PathBuf {
    path(super::weights::artifact_filename(id))
}

pub(super) fn state(id: &str) -> PathBuf {
    path(format!("{id}-state.pt"))
}

#[derive(Deserialize)]
pub(crate) struct GoldenFixture {
    format: String,
    model: String,
    tensors: BTreeMap<String, GoldenTensor>,
}

#[derive(Deserialize)]
struct GoldenTensor {
    shape: Vec<usize>,
    mean: f64,
    rms: f64,
    min: f64,
    max: f64,
    samples: Vec<(usize, f64)>,
}

impl GoldenFixture {
    pub(super) fn load(id: &str) -> Self {
        let file = path(format!("{id}-golden-v1.json"));
        let bytes = std::fs::read(&file).unwrap_or_else(|err| panic!("{}: {err}", file.display()));
        let fixture: Self = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(fixture.model, id);
        let format = if fixture.is_yolox() {
            "montgomery-yolox-golden-v1"
        } else {
            "montgomery-ultralytics-golden-v1"
        };
        assert_eq!(fixture.format, format);
        fixture
    }

    fn is_yolox(&self) -> bool {
        self.model.parse::<ModelId>().unwrap().family() == ModelFamily::Yolox
    }

    pub(super) fn input(&self, device: &Device) -> Tensor<4> {
        let file = path(format!("{}-preprocessed-reference.png", self.model));
        let input = crate::image_to_tensor(image::open(file).unwrap(), device).unsqueeze::<4>();
        if self.is_yolox() {
            input
        } else {
            input / 255.0
        }
    }

    pub(super) fn check<const D: usize>(&self, name: &str, actual: Tensor<D>) {
        let expected = &self.tensors[name];
        assert_eq!(actual.dims().to_vec(), expected.shape, "{name} shape");
        let values: Vec<f64> = actual.into_data().iter::<f32>().map(f64::from).collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let rms =
            (values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64).sqrt();
        let min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let close =
            |actual: f64, expected: f64| (actual - expected).abs() <= 2e-4 + expected.abs() * 2e-4;

        for (stat, value, target) in [
            ("mean", mean, expected.mean),
            ("rms", rms, expected.rms),
            ("min", min, expected.min),
            ("max", max, expected.max),
        ] {
            assert!(close(value, target), "{name} {stat}: {value} != {target}");
        }
        for &(index, expected_value) in &expected.samples {
            let actual_value = values[index];
            assert!(
                close(actual_value, expected_value),
                "{name}[{index}]: {actual_value} != {expected_value}"
            );
        }
    }
}
