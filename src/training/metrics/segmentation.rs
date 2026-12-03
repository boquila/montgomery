use std::collections::BTreeMap;

use super::average_precision::AveragePrecision;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct MetricMaskPrediction {
    pub image_id: String,
    pub class_id: usize,
    pub confidence: f32,
    pub mask: Vec<bool>,
}

#[derive(Debug, Clone)]
pub struct MetricMaskTarget {
    pub image_id: String,
    pub class_id: usize,
    pub mask: Vec<bool>,
    pub crowd: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentationMetrics {
    #[serde(default)]
    pub precision: f32,
    #[serde(default)]
    pub recall: f32,
    pub map_50_95: f32,
    pub map_50: f32,
    pub per_class_support: BTreeMap<usize, usize>,
}

/// Accumulates confidence and matching decisions, releasing mask pixels after each update.
#[derive(Debug, Default)]
pub struct SegmentationEvaluator {
    scores: AveragePrecision,
}

impl SegmentationEvaluator {
    /// Supply all predictions and targets of an image in the same update.
    pub fn update(&mut self, predictions: &[MetricMaskPrediction], targets: &[MetricMaskTarget]) {
        self.scores.update(
            predictions.iter().map(|p| {
                (
                    p.image_id.as_str(),
                    p.class_id,
                    p.confidence,
                    p.mask.as_slice(),
                )
            }),
            targets
                .iter()
                .map(|t| (t.image_id.as_str(), t.class_id, t.crowd, t.mask.as_slice())),
            mask_iou,
        );
    }

    pub fn finish(self) -> SegmentationMetrics {
        let metrics = self.scores.finish();
        SegmentationMetrics {
            precision: metrics.precision,
            recall: metrics.recall,
            map_50_95: metrics.map_50_95,
            map_50: metrics.map_50,
            per_class_support: metrics.per_class_support,
        }
    }
}

pub fn evaluate(
    predictions: &[MetricMaskPrediction],
    targets: &[MetricMaskTarget],
) -> SegmentationMetrics {
    let mut evaluator = SegmentationEvaluator::default();
    evaluator.update(predictions, targets);
    evaluator.finish()
}

fn mask_iou(left: &[bool], right: &[bool]) -> f32 {
    if left.len() != right.len() || left.is_empty() {
        return 0.0;
    }
    let mut intersection = 0_usize;
    let mut union = 0_usize;
    for (left, right) in left.iter().zip(right) {
        intersection += usize::from(*left && *right);
        union += usize::from(*left || *right);
    }
    if union == 0 {
        0.0
    } else {
        intersection as f32 / union as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_mask_prediction_has_unit_map() {
        let mask = vec![false, true, true, false];
        let metrics = evaluate(
            &[MetricMaskPrediction {
                image_id: "a".into(),
                class_id: 1,
                confidence: 0.9,
                mask: mask.clone(),
            }],
            &[MetricMaskTarget {
                image_id: "a".into(),
                class_id: 1,
                mask,
                crowd: false,
            }],
        );
        assert!((metrics.map_50_95 - 1.0).abs() < 1e-6);
        assert_eq!((metrics.precision, metrics.recall), (1.0, 1.0));
    }

    #[test]
    fn streaming_evaluator_matches_dataset_evaluation() {
        let predictions = vec![
            MetricMaskPrediction {
                image_id: "a".into(),
                class_id: 1,
                confidence: 0.95,
                mask: vec![true, true, false, false],
            },
            MetricMaskPrediction {
                image_id: "a".into(),
                class_id: 1,
                confidence: 0.75,
                mask: vec![false, false, true, true],
            },
            MetricMaskPrediction {
                image_id: "b".into(),
                class_id: 2,
                confidence: 0.85,
                mask: vec![true, false, true, false],
            },
            MetricMaskPrediction {
                image_id: "b".into(),
                class_id: 2,
                confidence: 0.65,
                mask: vec![false, true, false, true],
            },
        ];
        let targets = vec![
            MetricMaskTarget {
                image_id: "a".into(),
                class_id: 1,
                mask: vec![true, true, false, false],
                crowd: false,
            },
            MetricMaskTarget {
                image_id: "a".into(),
                class_id: 1,
                mask: vec![false, false, true, true],
                crowd: true,
            },
            MetricMaskTarget {
                image_id: "b".into(),
                class_id: 2,
                mask: vec![true, false, true, false],
                crowd: false,
            },
        ];

        let expected = evaluate(&predictions, &targets);
        let mut streaming = SegmentationEvaluator::default();
        streaming.update(&predictions[..2], &targets[..2]);
        streaming.update(&predictions[2..], &targets[2..]);
        let actual = streaming.finish();

        assert_eq!(actual.per_class_support, expected.per_class_support);
        assert!((actual.precision - expected.precision).abs() < 1e-6);
        assert!((actual.recall - expected.recall).abs() < 1e-6);
        assert!((actual.map_50 - expected.map_50).abs() < 1e-6);
        assert!((actual.map_50_95 - expected.map_50_95).abs() < 1e-6);
    }
}
