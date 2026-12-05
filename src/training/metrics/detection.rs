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
    evaluate_rows(
        predictions
            .iter()
            .map(|p| (p.image_id.as_str(), p.class_id, p.confidence, p.bbox)),
        targets
            .iter()
            .map(|t| (t.image_id.as_str(), t.class_id, t.crowd, t.bbox)),
    )
}

fn evaluate_rows<'a>(
    predictions: impl Iterator<Item = (&'a str, usize, f32, BoxXyxy)>,
    targets: impl Iterator<Item = (&'a str, usize, bool, BoxXyxy)>,
) -> DetectionMetrics {
    let mut evaluator = AveragePrecision::default();
    evaluator.update(predictions, targets, iou);
    evaluator.finish()
}

/// Validation retains one image ID for all of its boxes. Resolve the labels at evaluation
/// so repeated IDs and equal-confidence ordering match the public metric exactly.
#[derive(Default)]
pub(crate) struct ValidationBoxes {
    images: Vec<String>,
    predictions: Vec<(usize, usize, f32, BoxXyxy)>,
    targets: Vec<(usize, usize, bool, BoxXyxy)>,
}

impl ValidationBoxes {
    pub(crate) fn add_image(
        &mut self,
        id: &str,
        predictions: impl Iterator<Item = (usize, f32, BoxXyxy)>,
        targets: impl Iterator<Item = (usize, bool, BoxXyxy)>,
    ) {
        let index = self.images.len();
        self.images.push(id.to_owned());
        self.predictions
            .extend(predictions.map(|(class, score, bbox)| (index, class, score, bbox)));
        self.targets
            .extend(targets.map(|(class, crowd, bbox)| (index, class, crowd, bbox)));
    }

    pub(crate) fn finish(self) -> DetectionMetrics {
        evaluate_rows(
            self.predictions
                .into_iter()
                .map(|(i, c, s, b)| (self.images[i].as_str(), c, s, b)),
            self.targets
                .into_iter()
                .map(|(i, c, t, b)| (self.images[i].as_str(), c, t, b)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_groups_repeated_image_ids_like_public_metrics() {
        let bbox = BoxXyxy::new([0., 0., 4., 4.]).unwrap();
        let mut boxes = ValidationBoxes::default();
        boxes.add_image("b", [(0, 0.9, bbox)].into_iter(), std::iter::empty());
        boxes.add_image("a", [(0, 0.9, bbox)].into_iter(), std::iter::empty());
        boxes.add_image("b", std::iter::empty(), [(0, false, bbox)].into_iter());
        let predictions = ["b", "a"].map(|id| MetricPrediction {
            image_id: id.into(),
            class_id: 0,
            confidence: 0.9,
            bbox,
        });
        let targets = [MetricTarget {
            image_id: "b".into(),
            class_id: 0,
            bbox,
            crowd: false,
        }];
        assert_eq!(boxes.finish(), evaluate(&predictions, &targets));
    }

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
