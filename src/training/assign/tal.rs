use crate::training::geometry::{AnchorPoint, BoxXyxy, iou::iou};

#[derive(Debug, Clone)]
pub struct TalGroundTruth {
    pub class_id: usize,
    pub bbox: BoxXyxy,
}

#[derive(Debug, Clone, Copy)]
pub struct TalPredictions<'a> {
    boxes: &'a [f32],
    class_scores: &'a [f32],
    class_count: usize,
}

impl<'a> TalPredictions<'a> {
    pub fn new(
        boxes: &'a [f32],
        class_scores: &'a [f32],
        class_count: usize,
    ) -> Result<Self, &'static str> {
        if class_count == 0 {
            return Err("prediction class count must be positive");
        }
        if !boxes.len().is_multiple_of(4) {
            return Err("prediction boxes are not packed XYXY values");
        }
        if class_scores.len() != boxes.len() / 4 * class_count {
            return Err("prediction score and box counts differ");
        }
        if boxes.iter().any(|value| !value.is_finite()) {
            return Err("decoded box edges are not finite");
        }
        Ok(Self {
            boxes,
            class_scores,
            class_count,
        })
    }

    fn len(self) -> usize {
        self.boxes.len() / 4
    }

    fn bbox(self, index: usize) -> BoxXyxy {
        let offset = index * 4;
        BoxXyxy {
            xmin: self.boxes[offset],
            ymin: self.boxes[offset + 1],
            xmax: self.boxes[offset + 2],
            ymax: self.boxes[offset + 3],
        }
    }

    fn class_score(self, index: usize, class_id: usize) -> f32 {
        self.class_scores[index * self.class_count + class_id]
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TalMatch {
    pub anchor_index: usize,
    pub gt_index: usize,
    pub target_score: f32,
    pub overlap: f32,
}

/// Deterministic host-side Task-Aligned Assigner used by the Ultralytics-family detection and
/// segmentation losses.
pub fn assign(
    ground_truth: &[TalGroundTruth],
    predictions: TalPredictions<'_>,
    anchors: &[AnchorPoint],
    top_k: usize,
) -> Result<Vec<TalMatch>, &'static str> {
    if predictions.len() != anchors.len() {
        return Err("prediction and anchor counts differ");
    }
    if top_k == 0 {
        return Err("top_k must be positive");
    }
    let mut matches = Vec::with_capacity(ground_truth.len().saturating_mul(top_k));
    let mut candidates = Vec::with_capacity(top_k);
    for (gt_index, gt) in ground_truth.iter().enumerate() {
        if gt.class_id >= predictions.class_count {
            return Err("ground-truth class outside prediction channels");
        }
        candidates.clear();
        for (anchor_index, anchor) in anchors.iter().enumerate() {
            let point = [
                anchor.grid_xy[0] * anchor.stride,
                anchor.grid_xy[1] * anchor.stride,
            ];
            if point[0] <= gt.bbox.xmin
                || point[0] >= gt.bbox.xmax
                || point[1] <= gt.bbox.ymin
                || point[1] >= gt.bbox.ymax
            {
                continue;
            }
            let overlap = iou(gt.bbox, predictions.bbox(anchor_index));
            let alignment = predictions
                .class_score(anchor_index, gt.class_id)
                .max(0.0)
                .powf(0.5)
                * overlap.max(0.0).powf(6.0);
            let candidate = (anchor_index, alignment, overlap);
            let position = candidates
                .partition_point(|existing| candidate_order(existing, &candidate).is_lt());
            if position < top_k {
                if candidates.len() == top_k {
                    candidates.pop();
                }
                candidates.insert(position, candidate);
            }
        }
        candidates.retain(|candidate| candidate.1 > 0.0);
        let Some(&(_, max_alignment, _)) = candidates.first() else {
            continue;
        };
        // Normalize against this GT's top-k before resolving ownership across GTs.
        let max_overlap = candidates
            .iter()
            .map(|candidate| candidate.2)
            .fold(0.0, f32::max);
        for &(anchor_index, alignment, overlap) in &candidates {
            matches.push(TalMatch {
                anchor_index,
                gt_index,
                target_score: alignment * max_overlap / (max_alignment + 1e-9),
                overlap,
            });
        }
    }

    // Resolve conflicts by overlap, with GT index as the stable secondary key.
    matches.sort_unstable_by(|a, b| {
        a.anchor_index
            .cmp(&b.anchor_index)
            .then_with(|| b.overlap.total_cmp(&a.overlap))
            .then_with(|| a.gt_index.cmp(&b.gt_index))
    });
    matches.dedup_by_key(|matched| matched.anchor_index);
    Ok(matches)
}

fn candidate_order(a: &(usize, f32, f32), b: &(usize, f32, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_scores_at_top_k_cutoff_retain_lower_anchor() {
        let scores = [0.2, 0.9, 0.5, 0.9, 0.95];
        let anchors = crate::training::geometry::make_anchors(&[
            crate::training::geometry::FeatureLevelLayout {
                height: 1,
                width: scores.len(),
                stride: 1,
            },
        ]);
        let bbox = [0.0, 0.0, 5.0, 1.0];
        let boxes = bbox.repeat(scores.len());
        let predictions = TalPredictions::new(&boxes, &scores, 1).unwrap();
        let truth = [TalGroundTruth {
            class_id: 0,
            bbox: BoxXyxy::new(bbox).unwrap(),
        }];
        let matches = assign(&truth, predictions, &anchors, 2).unwrap();
        assert_eq!(
            matches.iter().map(|m| m.anchor_index).collect::<Vec<_>>(),
            [1, 4]
        );
    }

    #[test]
    fn conflict_loser_keeps_its_original_normalization() {
        let anchors = crate::training::geometry::make_anchors(&[
            crate::training::geometry::FeatureLevelLayout {
                height: 1,
                width: 2,
                stride: 16,
            },
        ]);
        let ground_truth = |edge| TalGroundTruth {
            class_id: 0,
            bbox: BoxXyxy::new([0.0, 0.0, edge, edge]).unwrap(),
        };
        let truth = [ground_truth(20.0), ground_truth(30.0), ground_truth(20.0)];
        let boxes = [0.0, 0.0, 20.0, 20.0, 0.0, 0.0, 15.0, 15.0];
        let predictions = TalPredictions::new(&boxes, &[1.0, 1.0], 1).unwrap();
        let before_conflict = assign(&truth[1..2], predictions, &anchors, 2).unwrap();
        let matches = assign(&truth, predictions, &anchors, 2).unwrap();
        assert_eq!(matches.len(), 2);
        assert_eq!((matches[0].anchor_index, matches[0].gt_index), (0, 0));
        assert_eq!((matches[1].anchor_index, matches[1].gt_index), (1, 1));
        assert!(before_conflict[1].target_score < before_conflict[1].overlap);
        assert_eq!(matches[1].target_score, before_conflict[1].target_score);
    }

    #[test]
    fn accepts_two_level_arbitrary_class_count() {
        let anchors = crate::training::geometry::make_anchors(&[
            crate::training::geometry::FeatureLevelLayout {
                height: 1,
                width: 1,
                stride: 16,
            },
            crate::training::geometry::FeatureLevelLayout {
                height: 1,
                width: 1,
                stride: 32,
            },
        ]);
        let boxes = [0.0, 0.0, 20.0, 20.0, 0.0, 0.0, 40.0, 40.0];
        let scores = [0.1, 0.8, 0.1, 0.1, 0.7, 0.2];
        let predictions = TalPredictions::new(&boxes, &scores, 3).unwrap();
        let truth = [TalGroundTruth {
            class_id: 1,
            bbox: BoxXyxy::new([0.0, 0.0, 30.0, 30.0]).unwrap(),
        }];
        assert_eq!(assign(&truth, predictions, &anchors, 10).unwrap().len(), 2);
    }
}
