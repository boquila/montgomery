use std::collections::BTreeMap;

use super::average_precision::AveragePrecision;

use serde::{Deserialize, Serialize};

use crate::training::geometry::{BoxXyxy, iou::iou};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricPrediction {
    pub image_id: String,
    pub class_id: usize,
    pub confidence: f32,
    pub bbox: BoxXyxy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricTarget {
    pub image_id: String,
    pub class_id: usize,
    pub bbox: BoxXyxy,
    pub crowd: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectionMetrics {
    #[serde(default)]
    pub precision: f32,
    #[serde(default)]
    pub recall: f32,
    pub map_50_95: f32,
    pub map_50: f32,
    pub per_class_support: BTreeMap<usize, usize>,
}

pub fn evaluate(predictions: &[MetricPrediction], targets: &[MetricTarget]) -> DetectionMetrics {
    let mut evaluator = AveragePrecision::default();
    evaluator.update(
        predictions
            .iter()
            .map(|p| (p.image_id.as_str(), p.class_id, p.confidence, p.bbox)),
        targets
            .iter()
            .map(|t| (t.image_id.as_str(), t.class_id, t.crowd, t.bbox)),
        iou,
    );
    evaluator.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn average_precision_reads_the_precision_envelope() {
        // One class, two ground truths, one hit and one miss. The PR curve has a single recall
        // value (0.5) at two precisions (1.0 then 0.5); the envelope keeps 1.0 for every threshold
        // up to 0.5 and drops to 0 beyond, so exactly 51 of the 101 points contribute.
        let hit = BoxXyxy::new([0.0, 0.0, 10.0, 10.0]).unwrap();
        let targets = [
            MetricTarget {
                image_id: "a".into(),
                class_id: 0,
                bbox: hit,
                crowd: false,
            },
            MetricTarget {
                image_id: "a".into(),
                class_id: 0,
                bbox: BoxXyxy::new([20.0, 20.0, 30.0, 30.0]).unwrap(),
                crowd: false,
            },
        ];
        let predictions = [
            MetricPrediction {
                image_id: "a".into(),
                class_id: 0,
                confidence: 0.9,
                bbox: hit,
            },
            MetricPrediction {
                image_id: "a".into(),
                class_id: 0,
                confidence: 0.5,
                bbox: BoxXyxy::new([50.0, 50.0, 60.0, 60.0]).unwrap(),
            },
        ];
        let ap = evaluate(&predictions, &targets).map_50;
        assert!((ap - 51.0 / 101.0).abs() < 1e-5, "{ap}");
    }

    #[test]
    fn perfect_prediction_has_unit_map() {
        let bbox = BoxXyxy::new([0.0, 0.0, 10.0, 10.0]).unwrap();
        let metrics = evaluate(
            &[MetricPrediction {
                image_id: "a".into(),
                class_id: 2,
                confidence: 0.9,
                bbox,
            }],
            &[MetricTarget {
                image_id: "a".into(),
                class_id: 2,
                bbox,
                crowd: false,
            }],
        );
        assert!((metrics.map_50_95 - 1.0).abs() < 1e-6);
        assert_eq!((metrics.precision, metrics.recall), (1.0, 1.0));
    }
}
