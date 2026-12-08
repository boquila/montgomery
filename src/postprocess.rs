//! Shared detection post-processing primitives.

pub(crate) mod points;
pub(crate) mod scores;

use alloc::vec::Vec;
use burn::tensor::{Tensor, TensorData, Transaction};

pub struct BoundingBox {
    pub xmin: f32,
    pub ymin: f32,
    pub xmax: f32,
    pub ymax: f32,
    pub confidence: f32,
}

/// Non-maximum suppression (NMS) filters overlapping bounding boxes that have an intersection-over-
/// union (IoU) greater than the specified `iou_threshold` with previously selected boxes.
///
/// Boxes are filtered based on `score_threshold` and ranked based on their score. As such, lower
/// scoring boxes are removed when overlapping with another (higher scoring) box.
///
/// # Arguments
///
/// * `boxes`: Bounding box coordinates. Shape: `[batch_size, num_boxes, 4]`.
/// * `scores` - Classification scores for each box. Shape: `[batch_size, num_boxes, num_classes]`.
/// * `iou_threshold` - Scalar threshold for IoU.
/// * `score_threshold` - Scalar threshold for scores.
///
/// # Returns
///
/// Vector of bounding boxes grouped by class for each batch. The boxes are sorted in decreasing
/// order of scores for each class.
pub fn nms(
    boxes: Tensor<3>,
    scores: Tensor<3>,
    iou_threshold: f32,
    score_threshold: f32,
) -> Vec<Vec<Vec<BoundingBox>>> {
    let [batch_size, num_boxes, num_classes] = scores.dims();
    let (best_scores, best_classes) = scores.max_dim_with_indices(2);
    let [boxes, best_scores, best_classes]: [TensorData; 3] = Transaction::default()
        .register(boxes)
        .register(best_scores)
        .register(best_classes)
        .execute()
        .try_into()
        .expect("three detection outputs");
    let boxes = into_floats(boxes);
    let best_scores = into_floats(best_scores);
    let best_classes = best_classes
        .try_into_vec_as::<i64>()
        .expect("integer classes");

    (0..batch_size)
        .map(|batch| {
            let mut per_class: Vec<Vec<BoundingBox>> =
                (0..num_classes).map(|_| Vec::new()).collect();
            for index in batch * num_boxes..(batch + 1) * num_boxes {
                let score = best_scores[index];
                let class = best_classes[index] as usize;
                if score < score_threshold || class >= num_classes {
                    continue;
                }
                per_class[class].push(center_box(&boxes[4 * index..4 * index + 4], score));
            }
            non_maximum_suppression(&mut per_class, iou_threshold);
            per_class
        })
        .collect()
}

pub(crate) fn into_floats(tensor: TensorData) -> Vec<f32> {
    tensor.try_into_vec_as().expect("f32 head output")
}

pub(crate) fn center_box(bbox: &[f32], confidence: f32) -> BoundingBox {
    BoundingBox {
        xmin: bbox[0] - bbox[2] / 2.0,
        ymin: bbox[1] - bbox[3] / 2.0,
        xmax: bbox[0] + bbox[2] / 2.0,
        ymax: bbox[1] + bbox[3] / 2.0,
        confidence,
    }
}

/// Intersection over union of two bounding boxes.
///
/// Retained as the shared definition (unit tests, segmentation path reference); the NMS hot
/// loop inlines the same math with precomputed areas and an AABB early-reject.
#[allow(dead_code)]
pub fn iou(b1: &BoundingBox, b2: &BoundingBox) -> f32 {
    let b1_area = (b1.xmax - b1.xmin).max(0.) * (b1.ymax - b1.ymin).max(0.);
    let b2_area = (b2.xmax - b2.xmin).max(0.) * (b2.ymax - b2.ymin).max(0.);
    let i_xmin = b1.xmin.max(b2.xmin);
    let i_xmax = b1.xmax.min(b2.xmax);
    let i_ymin = b1.ymin.max(b2.ymin);
    let i_ymax = b1.ymax.min(b2.ymax);
    let i_area = (i_xmax - i_xmin).max(0.) * (i_ymax - i_ymin).max(0.);
    i_area / (b1_area + b2_area - i_area)
}

/// Perform non-maximum suppression over boxes of the same class.
pub fn non_maximum_suppression(bboxes: &mut [Vec<BoundingBox>], threshold: f32) {
    for class in bboxes {
        suppress_class(class, threshold, |bbox| bbox);
    }
}

pub(crate) fn suppress_class<T>(
    bboxes_for_class: &mut Vec<T>,
    threshold: f32,
    bbox: impl Fn(&T) -> &BoundingBox,
) {
    if bboxes_for_class.len() < 2 {
        return;
    }
    bboxes_for_class.sort_unstable_by(|a, b| bbox(b).confidence.total_cmp(&bbox(a).confidence));
    let len = bboxes_for_class.len();
    let mut areas = Vec::with_capacity(len);
    for item in bboxes_for_class.iter() {
        let bbox = bbox(item);
        areas.push((bbox.xmax - bbox.xmin).max(0.) * (bbox.ymax - bbox.ymin).max(0.));
    }
    let mut current_index = 0;
    for index in 0..len {
        let (xmin, ymin, xmax, ymax) = {
            let current = bbox(&bboxes_for_class[index]);
            (current.xmin, current.ymin, current.xmax, current.ymax)
        };
        let mut drop = false;
        for prev_index in 0..current_index {
            let kept = bbox(&bboxes_for_class[prev_index]);
            // AABB early-reject before the full IoU.
            if kept.xmax <= xmin || kept.xmin >= xmax || kept.ymax <= ymin || kept.ymin >= ymax {
                continue;
            }
            let i_xmin = kept.xmin.max(xmin);
            let i_xmax = kept.xmax.min(xmax);
            let i_ymin = kept.ymin.max(ymin);
            let i_ymax = kept.ymax.min(ymax);
            let i_area = (i_xmax - i_xmin).max(0.) * (i_ymax - i_ymin).max(0.);
            if i_area == 0.0 {
                continue;
            }
            let union = areas[prev_index] + areas[index] - i_area;
            if union > 0.0 && i_area / union > threshold {
                drop = true;
                break;
            }
        }
        if !drop {
            if current_index != index {
                bboxes_for_class.swap(current_index, index);
                areas.swap(current_index, index);
            }
            current_index += 1;
        }
    }
    bboxes_for_class.truncate(current_index);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bbox(xmin: f32, ymin: f32, xmax: f32, ymax: f32) -> BoundingBox {
        BoundingBox {
            xmin,
            ymin,
            xmax,
            ymax,
            confidence: 1.0,
        }
    }

    #[test]
    fn iou_uses_continuous_xyxy_box_edges() {
        let first = bbox(0.0, 0.0, 10.0, 10.0);
        let second = bbox(5.0, 0.0, 15.0, 10.0);

        assert!((iou(&first, &second) - 1.0 / 3.0).abs() < 1e-6);
        assert_eq!(iou(&first, &bbox(10.0, 0.0, 20.0, 10.0)), 0.0);
    }

    #[test]
    fn batched_nms_preserves_per_image_argmax_on_ties() {
        let device = burn::tensor::Device::flex();
        let scores = Tensor::from_data(
            [
                [[0.7, 0.7, 0.4], [0.1, 0.9, 0.1]],
                [[0.3, 0.3, 0.3], [0.8, 0.1, 0.8]],
            ],
            &device,
        );
        let expected = scores
            .clone()
            .iter_dim(0)
            .map(|row| {
                let (_, classes) = row.squeeze_dim::<2>(0).max_dim_with_indices(1);
                classes.into_data().try_into_vec_as::<i64>().unwrap()
            })
            .collect::<Vec<_>>();
        let boxes = Tensor::from_data([[[1.0, 1.0, 2.0, 2.0], [5.0, 5.0, 2.0, 2.0]]; 2], &device);
        let actual = nms(boxes, scores, 0.5, 0.3);
        for (classes, detections) in expected.iter().zip(actual) {
            for (anchor, &class) in classes.iter().enumerate() {
                assert!(
                    detections[class as usize]
                        .iter()
                        .any(|b| b.xmin == 4.0 * anchor as f32)
                );
            }
        }
    }
}
