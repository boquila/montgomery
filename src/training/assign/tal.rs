use crate::training::geometry::{AnchorPoint, BoxXyxy, FeatureLevelLayout, iou::CiouTarget};

pub use super::GroundTruth as TalGroundTruth;

#[derive(Debug, Clone, Copy)]
pub struct TalPredictions<'a> {
    boxes: &'a [f32],
    class_scores: &'a [f32],
    layout: ScoreLayout<'a>,
}

#[derive(Debug, Clone, Copy)]
enum ScoreLayout<'a> {
    AnchorMajor(usize),
    ClassMajor(&'a [usize]),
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
        Self::from_packed(boxes, class_scores, ScoreLayout::AnchorMajor(class_count))
    }

    /// Scores for the sorted target class IDs, with contiguous anchors for each class.
    pub(crate) fn for_target_classes(
        boxes: &'a [f32],
        class_scores: &'a [f32],
        class_ids: &'a [usize],
    ) -> Result<Self, &'static str> {
        Self::from_packed(boxes, class_scores, ScoreLayout::ClassMajor(class_ids))
    }

    fn from_packed(
        boxes: &'a [f32],
        class_scores: &'a [f32],
        layout: ScoreLayout<'a>,
    ) -> Result<Self, &'static str> {
        if !boxes.len().is_multiple_of(4) {
            return Err("prediction boxes are not packed XYXY values");
        }
        let class_count = match layout {
            ScoreLayout::AnchorMajor(count) => count,
            ScoreLayout::ClassMajor(ids) => ids.len(),
        };
        if class_scores.len() != boxes.len() / 4 * class_count {
            return Err("prediction score and box counts differ");
        }
        if boxes.iter().any(|value| !value.is_finite()) {
            return Err("decoded box edges are not finite");
        }
        Ok(Self {
            boxes,
            class_scores,
            layout,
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

    fn class_offset_stride(self, class_id: usize) -> Result<(usize, usize), &'static str> {
        match self.layout {
            ScoreLayout::AnchorMajor(count) if class_id < count => Ok((class_id, count)),
            ScoreLayout::ClassMajor(ids) => ids
                .binary_search(&class_id)
                .map(|column| (column * self.len(), 1))
                .map_err(|_| "ground-truth class outside prediction channels"),
            _ => Err("ground-truth class outside prediction channels"),
        }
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
    assign_inner(ground_truth, predictions, anchors, None, top_k, false)
}

/// Select one aligned anchor per target after overlapping targets resolve ownership.
#[cfg(test)]
fn assign_one_to_one(
    ground_truth: &[TalGroundTruth],
    predictions: TalPredictions<'_>,
    anchors: &[AnchorPoint],
    top_k: usize,
) -> Result<Vec<TalMatch>, &'static str> {
    assign_inner(ground_truth, predictions, anchors, None, top_k, true)
}

struct TargetRegion {
    truth: CiouTarget,
    region: BoxXyxy,
    score_offset: usize,
    score_stride: usize,
}

impl TargetRegion {
    fn contains(&self, anchor: AnchorPoint) -> bool {
        let [x, y] = anchor.center_xy();
        x - self.region.xmin > 1e-9
            && y - self.region.ymin > 1e-9
            && self.region.xmax - x > 1e-9
            && self.region.ymax - y > 1e-9
    }

    /// Outside the target, only the first k indices can win a zero-score tie.
    /// Keep their global order, then visit the interior of each regular grid row.
    fn visit_candidates(
        &self,
        anchors: &[AnchorPoint],
        levels: Option<&[FeatureLevelLayout]>,
        k: usize,
        mut visit: impl FnMut(usize, bool),
    ) {
        for (index, &anchor) in anchors[..k].iter().enumerate() {
            visit(index, self.contains(anchor));
        }
        let Some(levels) = levels else {
            for (index, &anchor) in anchors.iter().enumerate().skip(k) {
                if self.contains(anchor) {
                    visit(index, true);
                }
            }
            return;
        };
        let mut offset = 0;
        for level in levels.iter().filter(|l| l.height > 0 && l.width > 0) {
            let width = level.width;
            let end = offset + width * level.height;
            let first_row = &anchors[offset..offset + width];
            let after_left = |p: &AnchorPoint| p.grid_xy[0] * p.stride - self.region.xmin > 1e-9;
            let left = first_row.partition_point(|p| !after_left(p));
            let right =
                first_row.partition_point(|p| self.region.xmax - p.grid_xy[0] * p.stride > 1e-9);
            if left < right {
                for (y, row) in anchors[offset..end].chunks_exact(width).enumerate() {
                    let center_y = row[0].grid_xy[1] * row[0].stride;
                    if center_y - self.region.ymin > 1e-9 && self.region.ymax - center_y > 1e-9 {
                        let start = offset + y * width;
                        for index in (start + left).max(k)..start + right {
                            visit(index, true);
                        }
                    }
                }
            }
            offset = end;
        }
    }

    fn alignment(&self, predictions: TalPredictions<'_>, index: usize, overlap: f32) -> f32 {
        predictions.class_scores[self.score_offset + index * self.score_stride]
            .max(0.0)
            .sqrt()
            * overlap.powi(6)
    }
}

pub(crate) fn assign_inner(
    ground_truth: &[TalGroundTruth],
    predictions: TalPredictions<'_>,
    anchors: &[AnchorPoint],
    levels: Option<&[FeatureLevelLayout]>,
    top_k: usize,
    one_to_one: bool,
) -> Result<Vec<TalMatch>, &'static str> {
    if predictions.len() != anchors.len() {
        return Err("prediction and anchor counts differ");
    }
    if top_k == 0 {
        return Err("top_k must be positive");
    }
    if ground_truth.is_empty() {
        return Ok(Vec::new());
    }
    let top_k = top_k.min(anchors.len());
    let first_stride = anchors.first().map_or(0.0, |anchor| anchor.stride);
    let small_extent = anchors
        .iter()
        .find(|anchor| anchor.level != 0)
        .map_or(first_stride, |anchor| anchor.stride);
    let mut regions = Vec::with_capacity(ground_truth.len());
    let mut matches =
        Vec::with_capacity(ground_truth.len().saturating_mul(top_k).min(anchors.len()));
    let mut candidates = Vec::<TalMatch>::with_capacity(top_k);
    for (gt_index, gt) in ground_truth.iter().enumerate() {
        let (score_offset, score_stride) = predictions.class_offset_stride(gt.class_id)?;
        let mut region = gt.bbox.to_xywh();
        if region.width < first_stride {
            region.width = small_extent;
        }
        if region.height < first_stride {
            region.height = small_extent;
        }
        let target = TargetRegion {
            truth: CiouTarget::new(gt.bbox),
            region: region.to_xyxy(),
            score_offset,
            score_stride,
        };
        candidates.clear();
        target.visit_candidates(anchors, levels, top_k, |anchor_index, inside| {
            let overlap = if inside {
                target.truth.ciou(predictions.bbox(anchor_index)).max(0.0)
            } else {
                0.0
            };
            let alignment = target.alignment(predictions, anchor_index, overlap);
            let position =
                candidates.partition_point(|existing| existing.target_score >= alignment);
            if position < top_k {
                if candidates.len() == top_k {
                    candidates.pop();
                }
                candidates.insert(
                    position,
                    TalMatch {
                        anchor_index,
                        gt_index,
                        target_score: alignment,
                        overlap,
                    },
                );
            }
        });
        matches.extend(
            candidates
                .iter()
                .filter(|m| target.contains(anchors[m.anchor_index]))
                .copied(),
        );
        regions.push(target);
    }
    // At a conflict, Ultralytics searches every GT, including those whose top k excluded
    // this anchor. Recompute just the contested overlaps to keep scratch storage sparse.
    matches.sort_unstable_by_key(|m| m.anchor_index);
    for tied in matches.chunk_by_mut(|a, b| a.anchor_index == b.anchor_index) {
        if tied.len() > 1 {
            let winner = &mut tied[0];
            let index = winner.anchor_index;
            let mut best = (0, 0.0);
            for (gt_index, target) in regions.iter().enumerate() {
                if target.contains(anchors[index]) {
                    let overlap = target.truth.ciou(predictions.bbox(index)).max(0.0);
                    if overlap > best.1 {
                        best = (gt_index, overlap);
                    }
                }
            }
            winner.gt_index = best.0;
            winner.overlap = best.1;
            winner.target_score = regions[best.0].alignment(predictions, index, best.1);
        }
    }
    matches.dedup_by_key(|matched| matched.anchor_index);
    if one_to_one && top_k > 1 {
        // A missing anchor has metric zero; ties resolve to the lowest anchor index.
        let mut best = vec![(0.0, 0); regions.len()];
        for m in &matches {
            if m.target_score > best[m.gt_index].0 {
                best[m.gt_index] = (m.target_score, m.anchor_index);
            }
        }
        matches.retain(|m| m.anchor_index == best[m.gt_index].1);
    }
    let mut maxima = vec![(0.0_f32, 0.0_f32); regions.len()];
    for m in &matches {
        let (alignment, overlap) = &mut maxima[m.gt_index];
        *alignment = alignment.max(m.target_score);
        *overlap = overlap.max(m.overlap);
    }
    for m in &mut matches {
        let (alignment, overlap) = maxima[m.gt_index];
        m.target_score = m.target_score * overlap / (alignment + 1e-9);
    }
    Ok(matches)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_grid_visits_preserve_dense_matches_and_ties() {
        use crate::training::geometry::make_anchors;
        let levels = [
            FeatureLevelLayout {
                height: 7,
                width: 13,
                stride: 8,
            },
            FeatureLevelLayout {
                height: 3,
                width: 6,
                stride: 16,
            },
            FeatureLevelLayout {
                height: 1,
                width: 3,
                stride: 32,
            },
        ];
        let anchors = make_anchors(&levels);
        let mut boxes = Vec::new();
        let mut scores = Vec::new();
        for (i, p) in anchors.iter().enumerate() {
            let [x, y] = p.center_xy();
            boxes.extend([x - 9., y - 7., x + 9., y + 7.]);
            scores.extend([if i % 3 == 0 { 0.5 } else { 0. }, (i % 7) as f32 / 7.]);
        }
        let predictions = TalPredictions::new(&boxes, &scores, 2).unwrap();
        for x in [-40., 0., 4., 7.99, 12., 70., 120.] {
            for width in [1., 8., 28., 140.] {
                let targets = [
                    TalGroundTruth {
                        class_id: 0,
                        bbox: BoxXyxy::new([x, 4., x + width, 28.]).unwrap(),
                    },
                    TalGroundTruth {
                        class_id: 1,
                        bbox: BoxXyxy::new([5., 8., 33., 36.]).unwrap(),
                    },
                ];
                for k in [1, 7, 10, 200] {
                    for one in [false, true] {
                        assert_eq!(
                            assign_inner(&targets, predictions, &anchors, Some(&levels), k, one)
                                .unwrap(),
                            assign_inner(&targets, predictions, &anchors, None, k, one).unwrap()
                        );
                    }
                }
            }
        }
    }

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
    fn normalizes_only_anchors_retained_after_conflicts() {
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
        let matches = assign(&truth, predictions, &anchors, 2).unwrap();
        assert_eq!(matches.len(), 2);
        assert_eq!((matches[0].anchor_index, matches[0].gt_index), (0, 0));
        assert_eq!((matches[1].anchor_index, matches[1].gt_index), (1, 1));
        assert_eq!(matches[0].target_score, 1.0);
        assert!((matches[1].target_score - 0.18749568).abs() < 1e-6);
        // Using top_k=1 up front would lose GT 1 because both prefer anchor 0.
        assert_eq!(
            assign_one_to_one(&truth, predictions, &anchors, 2).unwrap(),
            matches
        );
    }

    #[test]
    fn conflict_can_be_won_by_a_gt_that_did_not_nominate_the_anchor() {
        let anchors = crate::training::geometry::make_anchors(&[
            crate::training::geometry::FeatureLevelLayout {
                height: 2,
                width: 2,
                stride: 8,
            },
        ]);
        let anchors = &anchors[..3];
        let truth = [12.0, 13.0, 16.0]
            .into_iter()
            .enumerate()
            .map(|(class_id, edge)| TalGroundTruth {
                class_id,
                bbox: BoxXyxy::new([0.0, 0.0, edge, edge]).unwrap(),
            })
            .collect::<Vec<_>>();
        let boxes = [0., 0., 16., 16., 0., 0., 16., 16., 3., 3., 14., 14.];
        let scores = [0.99, 0.98, 0.2, 0.4, 0.4, 0.99, 0.4, 0.4, 0.9];
        let predictions = TalPredictions::new(&boxes, &scores, 3).unwrap();
        let matches = assign(&truth, predictions, anchors, 1).unwrap();
        assert_eq!(
            matches
                .iter()
                .map(|m| (m.anchor_index, m.gt_index))
                .collect::<Vec<_>>(),
            [(0, 2), (1, 2)]
        );
        assert!((matches[0].target_score - 0.44946662).abs() < 1e-6);
        assert_eq!(matches[1].target_score, 1.0);
    }

    #[test]
    fn expands_only_the_small_dimension_and_uses_original_box_for_ciou() {
        use crate::training::geometry::{FeatureLevelLayout, make_anchors};
        let anchors = make_anchors(&[
            FeatureLevelLayout {
                height: 1,
                width: 2,
                stride: 8,
            },
            FeatureLevelLayout {
                height: 1,
                width: 1,
                stride: 16,
            },
        ]);
        let truth = [TalGroundTruth {
            class_id: 0,
            bbox: BoxXyxy::new([6., 1., 7., 12.]).unwrap(),
        }];
        let boxes = [6., 1., 7., 12., 5., 1., 7., 12., 6., 1., 7., 12.];
        let predictions = TalPredictions::new(&boxes, &[1., 0.81, 0.4], 1).unwrap();
        // Expected scores generated by TaskAlignedAssigner at Ultralytics 461196cf.
        let matches = assign(&truth, predictions, &anchors, 3).unwrap();
        assert_eq!(matches.len(), 3);
        for (m, expected) in matches.iter().zip([1., 0.01372494, 0.6324555]) {
            assert!((m.target_score - expected).abs() < 1e-6);
        }
        assert_eq!(
            assign_one_to_one(&truth, predictions, &anchors, 3).unwrap(),
            matches[..1]
        );
    }

    #[test]
    fn tied_zero_metrics_are_ranked_before_the_inside_mask() {
        use crate::training::geometry::{FeatureLevelLayout, make_anchors};
        let anchors = make_anchors(&[FeatureLevelLayout {
            height: 1,
            width: 4,
            stride: 8,
        }]);
        let truth = [TalGroundTruth {
            class_id: 0,
            bbox: BoxXyxy::new([8., 0., 32., 9.]).unwrap(),
        }];
        let boxes = [50., 50., 60., 60.].repeat(4);
        let predictions = TalPredictions::new(&boxes, &[0.5; 4], 1).unwrap();
        // The native tie rule picks 0 and 1; only anchor 1 lies inside the GT.
        let matches = assign(&truth, predictions, &anchors, 2).unwrap();
        assert_eq!(
            matches,
            [TalMatch {
                anchor_index: 1,
                gt_index: 0,
                target_score: 0.0,
                overlap: 0.0
            }]
        );
        assert!(
            assign_one_to_one(&truth, predictions, &anchors, 2)
                .unwrap()
                .is_empty()
        );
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
        let matches = assign(&truth, predictions, &anchors, 10).unwrap();
        assert_eq!(matches.len(), 2);
        assert_eq!(
            assign(&truth, predictions, &anchors, usize::MAX).unwrap(),
            matches
        );
    }
}
