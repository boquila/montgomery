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
        let masks: Vec<_> = predictions
            .iter()
            .map(|p| MetricMask::from_dense(&p.mask))
            .collect();
        let truth: Vec<_> = targets
            .iter()
            .map(|t| MetricMask::from_dense(&t.mask))
            .collect();
        self.update_masks(
            predictions
                .iter()
                .zip(&masks)
                .map(|(p, mask)| (p.image_id.as_str(), p.class_id, p.confidence, mask)),
            targets
                .iter()
                .zip(&truth)
                .map(|(t, mask)| (t.image_id.as_str(), t.class_id, t.crowd, mask)),
        );
    }

    pub(crate) fn update_masks<'a>(
        &mut self,
        predictions: impl Iterator<Item = (&'a str, usize, f32, &'a MetricMask)>,
        targets: impl Iterator<Item = (&'a str, usize, bool, &'a MetricMask)>,
    ) {
        self.scores.update(predictions, targets, MetricMask::iou);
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

/// Nonempty 64-pixel words in full-image row-major order. Areas include foreground pixels
/// outside the other mask's bounds. Even alternating single-pixel patterns stay compact.
#[derive(Debug, PartialEq)]
pub(crate) struct MetricMask {
    pixels: usize,
    area: usize,
    words: Vec<(usize, u64)>,
}

impl MetricMask {
    pub(crate) fn new(pixels: usize) -> Self {
        Self {
            pixels,
            area: 0,
            words: Vec::new(),
        }
    }

    pub(crate) fn from_dense(mask: &[bool]) -> Self {
        let mut packed = Self::new(mask.len());
        packed.push_row(0, mask.iter().copied());
        packed
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub(crate) fn push_row(&mut self, start: usize, pixels: impl Iterator<Item = bool>) {
        let mut position = start;
        let mut bits = 0;
        for foreground in pixels {
            bits |= u64::from(foreground) << (position % 64);
            position += 1;
            if position.is_multiple_of(64) {
                self.push_word((position - 1) / 64, bits);
                bits = 0;
            }
        }
        self.push_word(position / 64, bits);
    }

    fn push_word(&mut self, index: usize, bits: u64) {
        if bits == 0 {
            return;
        }
        self.area += bits.count_ones() as usize;
        if let Some((last, value)) = self.words.last_mut()
            && *last == index
        {
            *value |= bits;
        } else {
            self.words.push((index, bits));
        }
    }

    fn iou(&self, other: &Self) -> f32 {
        if self.pixels != other.pixels {
            return 0.0;
        }
        let (Some(&(a, _)), Some(&(b, _))) = (self.words.first(), other.words.first()) else {
            return 0.0;
        };
        let first = a.max(b);
        if first
            > self
                .words
                .last()
                .unwrap()
                .0
                .min(other.words.last().unwrap().0)
        {
            return 0.0;
        }
        let mut i = self.words.partition_point(|&(index, _)| index < first);
        let mut j = other.words.partition_point(|&(index, _)| index < first);
        let mut intersection = 0;
        while let (Some(&(a, x)), Some(&(b, y))) = (self.words.get(i), other.words.get(j)) {
            match a.cmp(&b) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    intersection += (x & y).count_ones() as usize;
                    i += 1;
                    j += 1;
                }
            }
        }
        if intersection == 0 {
            return 0.0;
        }
        intersection as f32 / (self.area - intersection + other.area) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_iou_matches_full_image_union_for_overhangs_gaps_and_empty_masks() {
        let cases = [0u32, 0x303, 0x10707, 0x40004, u32::MAX, 0x5555_5555];
        for a in cases {
            for b in cases {
                let runs = |bits: u32| {
                    let mut r = MetricMask::new(32);
                    for y in 0..4 {
                        r.push_row(y * 8, (0..8).map(|x| bits & (1 << (y * 8 + x)) != 0));
                    }
                    r
                };
                let expected = (a & b).count_ones() as f32 / (a | b).count_ones().max(1) as f32;
                assert_eq!(runs(a).iou(&runs(b)), expected);
            }
        }
        let mut a = MetricMask::new(385);
        a.push_row(62, [true; 9].into_iter());
        a.push_row(318, [true; 10].into_iter());
        let mut b = MetricMask::new(385);
        b.push_row(70, [true; 4].into_iter());
        b.push_row(322, [true; 10].into_iter());
        assert_eq!(a.iou(&b), 7.0 / (19.0 + 14.0 - 7.0));
        assert_eq!(
            MetricMask::from_dense(&[true]).iou(&MetricMask::from_dense(&[true, false])),
            0.0
        );
    }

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
