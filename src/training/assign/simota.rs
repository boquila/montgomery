use crate::training::{
    geometry::{BoxXywh, BoxXyxy, iou::iou},
    loss::common::{bce_with_logits, sigmoid},
};

#[derive(Debug, Clone)]
pub struct GroundTruth {
    pub class_id: usize,
    pub bbox: BoxXyxy,
}

#[derive(Debug, Clone)]
pub struct AnchorPrediction {
    pub box_xywh: BoxXywh,
    pub raw_box: [f32; 4],
    pub objectness_logit: f32,
    pub class_logits: Vec<f32>,
    pub center_xy: [f32; 2],
    pub stride: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match {
    pub anchor_index: usize,
    pub gt_index: usize,
    pub overlap: f32,
}

/// Deterministic host oracle for official YOLOX SimOTA assignment.
///
/// Assignment is intentionally detached from autodiff; tensor loss code gathers the selected
/// differentiable predictions by the returned anchor indices.
pub fn assign(ground_truth: &[GroundTruth], predictions: &[AnchorPrediction]) -> Vec<Match> {
    assign_candidates(
        ground_truth,
        predictions.iter().map(|p| AssignmentAnchor {
            bbox: p.box_xywh.to_xyxy(),
            objectness_logit: p.objectness_logit,
            class_logits: &p.class_logits,
            center_xy: p.center_xy,
            stride: p.stride,
        }),
    )
}

pub(crate) struct AssignmentAnchor<'a> {
    pub bbox: BoxXyxy,
    pub objectness_logit: f32,
    pub class_logits: &'a [f32],
    pub center_xy: [f32; 2],
    pub stride: f32,
}

pub(crate) fn assign_candidates<'a>(
    ground_truth: &[GroundTruth],
    predictions: impl Iterator<Item = AssignmentAnchor<'a>>,
) -> Vec<Match> {
    if ground_truth.is_empty() {
        return Vec::new();
    }
    let candidates: Vec<_> = predictions
        .enumerate()
        .filter(|(_, prediction)| {
            ground_truth
                .iter()
                .any(|gt| in_box(gt.bbox, prediction.center_xy) || in_center(gt.bbox, prediction))
        })
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }

    // BCE probabilities depend on the anchor, and the one-hot target depends only on
    // the class. Preserve the FP32 summation order for every distinct target class.
    let mut classes: Vec<_> = ground_truth.iter().map(|gt| gt.class_id).collect();
    classes.sort_unstable();
    classes.dedup();
    let mut costs = vec![0.0; candidates.len() * classes.len()];
    for ((_, prediction), row) in candidates.iter().zip(costs.chunks_exact_mut(classes.len())) {
        let objectness = sigmoid(prediction.objectness_logit);
        for (c, logit) in prediction.class_logits.iter().enumerate() {
            let probability = (sigmoid(*logit) * objectness)
                .sqrt()
                .clamp(1e-7, 1.0 - 1e-7);
            let logit = (probability / (1.0 - probability)).ln();
            let negative = bce_with_logits(logit, 0.0);
            let positive = bce_with_logits(logit, 1.0);
            for (sum, &class) in row.iter_mut().zip(&classes) {
                *sum += if class == c { positive } else { negative };
            }
        }
    }

    let mut selected = Vec::<(usize, usize, f32, f32)>::new();
    for (gt_index, gt) in ground_truth.iter().enumerate() {
        let column = classes
            .binary_search(&gt.class_id)
            .expect("target class was collected");
        let mut ranked: Vec<_> = candidates
            .iter()
            .zip(costs.chunks_exact(classes.len()))
            .map(|((anchor_index, prediction), row)| {
                let overlap = iou(gt.bbox, prediction.bbox);
                let class_cost = row[column];
                let valid = in_box(gt.bbox, prediction.center_xy) && in_center(gt.bbox, prediction);
                let cost =
                    class_cost - 3.0 * (overlap + 1e-8).ln() + if valid { 0.0 } else { 100_000.0 };
                (*anchor_index, overlap, cost)
            })
            .collect();
        let mut overlaps: Vec<f32> = ranked.iter().map(|item| item.1).collect();
        if overlaps.len() > 10 {
            overlaps.select_nth_unstable_by(10, |a, b| b.total_cmp(a));
            overlaps.truncate(10);
        }
        overlaps.sort_unstable_by(|a, b| b.total_cmp(a));
        let dynamic_k = overlaps.iter().sum::<f32>().floor().max(1.0) as usize;
        if ranked.len() > dynamic_k {
            ranked.select_nth_unstable_by(dynamic_k, |a, b| {
                a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0))
            });
            ranked.truncate(dynamic_k);
        }
        selected.extend(
            ranked
                .into_iter()
                .map(|(anchor, overlap, cost)| (anchor, gt_index, overlap, cost)),
        );
    }

    // One anchor may be proposed by multiple GTs; official SimOTA retains the lowest-cost GT.
    selected.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.3.total_cmp(&b.3))
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut result = Vec::new();
    for (anchor, gt, overlap, _) in selected {
        if result
            .last()
            .is_some_and(|item: &Match| item.anchor_index == anchor)
        {
            continue;
        }
        result.push(Match {
            anchor_index: anchor,
            gt_index: gt,
            overlap,
        });
    }
    result
}

fn in_box(bbox: BoxXyxy, point: [f32; 2]) -> bool {
    point[0] > bbox.xmin && point[0] < bbox.xmax && point[1] > bbox.ymin && point[1] < bbox.ymax
}

fn in_center(gt: BoxXyxy, prediction: &AssignmentAnchor<'_>) -> bool {
    let [cx, cy] = gt.center();
    let radius = 2.5 * prediction.stride;
    prediction.center_xy[0] > cx - radius
        && prediction.center_xy[0] < cx + radius
        && prediction.center_xy[1] > cy - radius
        && prediction.center_xy[1] < cy + radius
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_targets_have_no_positive_anchors() {
        assert!(assign(&[], &[]).is_empty());
    }

    #[test]
    fn repeated_target_classes_and_cutoff_ties_preserve_anchor_order() {
        let bbox = BoxXyxy::new([2., 2., 18., 18.]).unwrap();
        let truth = [1, 0, 1].map(|class_id| GroundTruth { class_id, bbox });
        let predictions: Vec<_> = (0..24)
            .map(|i| AnchorPrediction {
                box_xywh: bbox.to_xywh(),
                raw_box: [0.; 4],
                objectness_logit: 2.,
                class_logits: if i % 2 == 0 {
                    vec![-4., 4.]
                } else {
                    vec![4., -4.]
                },
                center_xy: bbox.center(),
                stride: 8.,
            })
            .collect();
        let matches = assign(&truth, &predictions);
        assert_eq!(matches.len(), 20);
        for (i, matched) in matches.iter().enumerate() {
            assert_eq!(matched.anchor_index, i);
            assert_eq!(matched.gt_index, i % 2);
            assert_eq!(matched.overlap, 1.0);
        }
    }

    #[test]
    fn conflict_has_one_deterministic_owner() {
        let prediction = AnchorPrediction {
            box_xywh: BoxXywh {
                cx: 10.0,
                cy: 10.0,
                width: 10.0,
                height: 10.0,
            },
            raw_box: [0.0; 4],
            objectness_logit: 2.0,
            class_logits: vec![2.0, 2.0],
            center_xy: [10.0, 10.0],
            stride: 8.0,
        };
        let gt = vec![
            GroundTruth {
                class_id: 0,
                bbox: BoxXyxy::new([5.0, 5.0, 15.0, 15.0]).unwrap(),
            },
            GroundTruth {
                class_id: 1,
                bbox: BoxXyxy::new([6.0, 6.0, 16.0, 16.0]).unwrap(),
            },
        ];
        let matches = assign(&gt, &[prediction]);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].anchor_index, 0);
        assert_eq!(matches[0].gt_index, 0);
    }
}
