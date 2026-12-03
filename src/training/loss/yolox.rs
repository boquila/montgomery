use std::collections::BTreeMap;

use burn::tensor::{Int, Tensor, TensorData};

use crate::{
    models::yolox::RawPredictions,
    training::{
        assign::simota::{
            AnchorPrediction, AssignmentAnchor, GroundTruth, assign, assign_candidates,
        },
        geometry::{BoxXywh, iou::iou},
    },
};

use super::common::{
    DeferredScalar, LossOutput, bce_with_logits, bce_with_logits_tensor, connected_zero,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YoloxLoss {
    pub iou: f32,
    pub objectness: f32,
    pub classification: f32,
    pub l1: f32,
    pub total: f32,
    pub foreground: usize,
    pub ground_truth: usize,
}

/// Detached scalar YOLOX reference loss.
///
/// The production tensor path follows the same equations; this host implementation is kept as a
/// deterministic assignment/loss oracle and powers the small exact fixtures.
pub fn loss(
    ground_truth: &[GroundTruth],
    predictions: &[AnchorPrediction],
    use_l1: bool,
) -> Result<YoloxLoss, &'static str> {
    if predictions
        .iter()
        .any(|prediction| prediction.class_logits.is_empty())
    {
        return Err("YOLOX predictions require at least one class");
    }
    let matches = assign(ground_truth, predictions);
    let owners: BTreeMap<usize, _> = matches
        .iter()
        .map(|matched| (matched.anchor_index, matched))
        .collect();
    let normalizer = matches.len().max(1) as f32;
    let objectness = predictions
        .iter()
        .enumerate()
        .map(|(anchor, prediction)| {
            bce_with_logits(
                prediction.objectness_logit,
                f32::from(owners.contains_key(&anchor)),
            )
        })
        .sum::<f32>()
        / normalizer;

    let mut iou_loss = 0.0;
    let mut classification = 0.0;
    let mut l1 = 0.0;
    for matched in &matches {
        let prediction = &predictions[matched.anchor_index];
        let truth = &ground_truth[matched.gt_index];
        let overlap = iou(prediction.box_xywh.to_xyxy(), truth.bbox);
        iou_loss += 1.0 - overlap * overlap;
        for (class, logit) in prediction.class_logits.iter().enumerate() {
            let target = if class == truth.class_id {
                matched.overlap
            } else {
                0.0
            };
            classification += bce_with_logits(*logit, target);
        }
        if use_l1 {
            let encoded = encode_l1(truth, prediction.center_xy, prediction.stride);
            l1 += prediction
                .raw_box
                .iter()
                .zip(encoded)
                .map(|(actual, target)| (*actual - target).abs())
                .sum::<f32>();
        }
    }
    iou_loss /= normalizer;
    classification /= normalizer;
    l1 /= normalizer;
    let total = 5.0 * iou_loss + objectness + classification + l1;
    Ok(YoloxLoss {
        iou: iou_loss,
        objectness,
        classification,
        l1,
        total,
        foreground: matches.len(),
        ground_truth: ground_truth.len(),
    })
}

fn encode_l1(gt: &GroundTruth, center_xy: [f32; 2], stride: f32) -> [f32; 4] {
    let xywh = gt.bbox.to_xywh();
    [
        xywh.cx / stride - (center_xy[0] / stride - 0.5),
        xywh.cy / stride - (center_xy[1] / stride - 0.5),
        (xywh.width / stride).max(1e-8).ln(),
        (xywh.height / stride).max(1e-8).ln(),
    ]
}

/// Differentiable YOLOX criterion with deterministic detached SimOTA assignment.
///
/// Assignment uses detached host values; loss terms stay on the original differentiable graph.
pub fn tensor_loss(
    output: RawPredictions,
    targets: &[Vec<GroundTruth>],
    use_l1: bool,
) -> Result<LossOutput, &'static str> {
    let [batch, anchors, classes] = output.class_logits.dims();
    if targets.len() != batch || classes == 0 {
        return Err("YOLOX target batch or class count does not match predictions");
    }
    if output.regression.dtype() != burn::tensor::DType::F32 {
        return Err("YOLOX deltas are not f32");
    }
    if output.regression.dims() != [batch, anchors, 4]
        || output.decoded_boxes.dims() != [batch, anchors, 4]
        || output.objectness_logits.dims() != [batch, anchors, 1]
    {
        return Err("YOLOX prediction shapes do not match");
    }
    let [decoded_host, objectness_host, classes_host] = burn::tensor::Transaction::default()
        .register(output.decoded_boxes.clone().detach())
        .register(output.objectness_logits.clone().detach())
        .register(output.class_logits.clone().detach())
        .execute()
        .try_into()
        .expect("YOLOX assignment transaction must preserve three tensors");
    let decoded = decoded_host
        .as_slice::<f32>()
        .map_err(|_| "YOLOX boxes are not f32")?;
    let objectness = objectness_host
        .as_slice::<f32>()
        .map_err(|_| "YOLOX objectness is not f32")?;
    let class_logits = classes_host
        .as_slice::<f32>()
        .map_err(|_| "YOLOX classes are not f32")?;

    if !class_logits.iter().all(|x| x.is_finite()) {
        return Err("YOLOX class logits must be finite");
    }
    let mut positive_indices = Vec::new();
    let mut class_targets = Vec::new();
    let mut box_indices = Vec::new();
    let mut box_targets = Vec::new();
    let mut raw_targets = use_l1.then(Vec::new);
    let mut foreground = vec![0.0_f32; batch * anchors];
    let mut gt_count = 0;
    let mut centers = Vec::with_capacity(anchors);
    for level in output.levels {
        for y in 0..level.height {
            for x in 0..level.width {
                centers.push([
                    (x as f32 + 0.5) * level.stride as f32,
                    (y as f32 + 0.5) * level.stride as f32,
                    level.stride as f32,
                ]);
            }
        }
    }
    if centers.len() != anchors {
        return Err("YOLOX feature layouts do not match anchor count");
    }
    for image in 0..batch {
        gt_count += targets[image].len();
        let predictions = (0..anchors).map(|anchor| {
            let box_offset = (image * anchors + anchor) * 4;
            let class_offset = (image * anchors + anchor) * classes;
            AssignmentAnchor {
                bbox: BoxXywh {
                    cx: decoded[box_offset],
                    cy: decoded[box_offset + 1],
                    width: decoded[box_offset + 2],
                    height: decoded[box_offset + 3],
                }
                .to_xyxy(),
                objectness_logit: objectness[image * anchors + anchor],
                class_logits: &class_logits[class_offset..class_offset + classes],
                center_xy: [centers[anchor][0], centers[anchor][1]],
                stride: centers[anchor][2],
            }
        });
        for matched in assign_candidates(&targets[image], predictions) {
            let truth = &targets[image][matched.gt_index];
            if truth.class_id >= classes {
                return Err("YOLOX target class is outside model channels");
            }
            let flat = image * anchors + matched.anchor_index;
            foreground[flat] = 1.0;
            let [x, y, stride] = centers[matched.anchor_index];
            // A match with zero IoU contributes one to the loss and has zero gradient.
            if matched.overlap > 0.0 {
                box_indices.push(flat as i64);
                box_targets.extend([
                    truth.bbox.xmin,
                    truth.bbox.ymin,
                    truth.bbox.xmax,
                    truth.bbox.ymax,
                    x / stride - 0.5,
                    y / stride - 0.5,
                    stride,
                ]);
            }
            if let Some(raw) = &mut raw_targets {
                raw.extend(encode_l1(truth, [x, y], stride));
            }
            positive_indices.push(flat as i64);
            let start = class_targets.len();
            class_targets.resize(start + classes, 0.0_f32);
            class_targets[start + truth.class_id] = matched.overlap;
        }
    }

    let device = output.class_logits.device();
    let fg = Tensor::from_data(TensorData::new(foreground, [batch, anchors, 1]), &device);
    let foreground_count = positive_indices.len();
    let normalizer = foreground_count.max(1) as f64;
    let objectness_loss = bce_with_logits_tensor(output.objectness_logits, fg).sum() / normalizer;
    let regression = output.regression.reshape([batch * anchors, 4]);
    let iou_loss = if box_indices.is_empty() {
        connected_zero(regression.clone()) + f64::from(foreground_count != 0)
    } else {
        let count = box_indices.len();
        let indices = Tensor::<1, Int>::from_data(TensorData::new(box_indices, [count]), &device);
        let targets = Tensor::from_data(TensorData::new(box_targets, [count, 7]), &device);
        // Select before exp() so an overflowing background width cannot contaminate backward.
        let predicted = crate::models::yolox::decode_boxes(
            regression.clone().select(0, indices),
            targets.clone().slice_dim(1, 4..6),
            targets.clone().slice_dim(1, 6..7),
        );
        let overlap = matched_iou(predicted, targets.slice_dim(1, 0..4));
        (((overlap.clone() * overlap).neg() + 1.0).sum() + (foreground_count - count) as f64)
            / normalizer
    };
    let (classification_loss, l1_loss) = if positive_indices.is_empty() {
        (
            connected_zero(output.class_logits),
            Tensor::zeros([1], &device),
        )
    } else {
        let indices = Tensor::<1, Int>::from_data(
            TensorData::new(positive_indices, [foreground_count]),
            &device,
        );
        let logits = output
            .class_logits
            .reshape([batch * anchors, classes])
            .select(0, indices.clone());
        let targets = Tensor::from_data(
            TensorData::new(class_targets, [foreground_count, classes]),
            &device,
        );
        let classification = bce_with_logits_tensor(logits, targets).sum() / normalizer;
        let l1 = if let Some(raw) = raw_targets {
            let target = Tensor::from_data(TensorData::new(raw, [foreground_count, 4]), &device);
            (regression.select(0, indices) - target).abs().sum() / normalizer
        } else {
            Tensor::zeros([1], &device)
        };
        (classification, l1)
    };
    let total = iou_loss.clone() * 5.0
        + objectness_loss.clone()
        + classification_loss.clone()
        + l1_loss.clone();
    let deferred = vec![
        DeferredScalar::component("iou_loss", iou_loss),
        DeferredScalar::component("objectness_loss", objectness_loss),
        DeferredScalar::component("classification_loss", classification_loss),
        DeferredScalar::component("l1_loss", l1_loss),
        DeferredScalar::total(total.clone()),
    ];
    Ok(LossOutput {
        backward_multiplier: None,
        total,
        total_value: 0.0,
        deferred,
        components: BTreeMap::new(),
        targets: gt_count,
        foreground: foreground_count,
        finite: true,
    })
}

fn matched_iou(predicted: Tensor<2>, target: Tensor<2>) -> Tensor<2> {
    let center = predicted.clone().slice_dim(1, 0..2);
    let half_size = predicted.slice_dim(1, 2..4) * 0.5;
    let pred_lt = center.clone() - half_size.clone();
    let pred_rb = center + half_size;
    let target_lt = target.clone().slice_dim(1, 0..2);
    let target_rb = target.slice_dim(1, 2..4);
    let intersection = (pred_rb.clone().min_pair(target_rb.clone())
        - pred_lt.clone().max_pair(target_lt.clone()))
    .clamp_min(0.0);
    let area = |size: Tensor<2>| size.clone().slice_dim(1, 0..1) * size.slice_dim(1, 1..2);
    let intersection = area(intersection);
    intersection.clone()
        / (area(pred_rb - pred_lt) + area(target_rb - target_lt) - intersection + 1e-7)
}

#[cfg(test)]
mod tests {
    use crate::training::geometry::BoxXywh;

    use super::*;

    #[test]
    fn regression_skips_overflowed_background_and_preserves_matched_gradients() {
        use crate::models::yolox::{FeatureLevelShape, decode_boxes};
        use crate::training::geometry::BoxXyxy;
        use burn::tensor::{Device, Tolerance};

        let device = Device::flex().autodiff();
        let levels = [(2, 8), (1, 16), (1, 32)].map(|(width, stride)| FeatureLevelShape {
            height: 1,
            width,
            stride,
        });
        let grid = Tensor::from_data([[[0., 0.], [1., 0.], [0., 0.], [0., 0.]]], &device);
        let strides = Tensor::from_data([[[8.], [8.], [16.], [32.]]], &device);
        // A collapsed width and an overflowing height have zero overlap with every target.
        let background = [0.5_f32, 0.5, -1000., 1000.];
        let truth = GroundTruth {
            class_id: 0,
            bbox: BoxXyxy::new([8., 0., 16., 8.]).unwrap(),
        };
        for (has_target, has_overlap, use_l1) in [
            (true, true, false),
            (true, true, true),
            (true, false, false),
            (false, false, true),
        ] {
            let mut offsets = [[background; 4]; 2];
            if has_overlap {
                offsets[1][1] = [0.5, 0.5, 0.5_f32.ln(), 0.75_f32.ln()];
            }
            let raw = Tensor::<3>::from_data(offsets, &device).require_grad();
            let predictions = RawPredictions {
                decoded_boxes: decode_boxes(raw.clone(), grid.clone(), strides.clone()),
                regression: raw.clone(),
                objectness_logits: Tensor::zeros([2, 4, 1], &device),
                class_logits: Tensor::zeros([2, 4, 1], &device),
                levels,
            };
            let targets = if has_target {
                vec![truth.clone()]
            } else {
                vec![]
            };
            let loss = tensor_loss(predictions, &[vec![], targets], use_l1).unwrap();
            assert_eq!(loss.foreground, usize::from(has_target));
            let overlap = if has_overlap { 24.0_f32 / 64.0 } else { 0.0 };
            let expected = f32::from(has_target) - overlap * overlap;
            let iou = loss
                .deferred
                .iter()
                .find(|c| c.component.as_deref() == Some("iou_loss"))
                .unwrap();
            assert!((iou.value.clone().into_scalar::<f32>() - expected).abs() < 1e-6);
            assert!(loss.total.clone().into_scalar::<f32>().is_finite());
            let mut gradients = [[[0.0; 4]; 4]; 2];
            if has_overlap {
                let size_grad = -10.0 * overlap * overlap - f32::from(use_l1);
                gradients[1][1] = [0., 0., size_grad, size_grad];
            }
            raw.grad(&loss.total.backward())
                .unwrap()
                .to_data()
                .assert_approx_eq::<f32>(
                    &Tensor::<3>::from_data(gradients, &device).to_data(),
                    Tolerance::default(),
                );
        }
    }

    #[test]
    fn foreground_class_loss_matches_dense_masked_values_and_gradients() {
        use crate::models::yolox::FeatureLevelShape;
        use burn::tensor::{Device, Tolerance};

        let device = Device::flex().autodiff();
        let class_values = [[[0.5, 1.0], [1.5, -2.0], [-4.0, 3.0]]];
        let boxes = [[[4., 4., 6., 6.], [60., 60., 4., 4.], [70., 70., 4., 4.]]];
        let truth = GroundTruth {
            class_id: 1,
            bbox: crate::training::geometry::BoxXyxy::new([0., 0., 8., 8.]).unwrap(),
        };
        for targets in [vec![truth], vec![]] {
            let logits = Tensor::<3>::from_data(class_values, &device).require_grad();
            let reference = Tensor::<3>::from_data(class_values, &device).require_grad();
            let output = RawPredictions {
                regression: Tensor::zeros([1, 3, 4], &device),
                objectness_logits: Tensor::zeros([1, 3, 1], &device),
                class_logits: logits.clone(),
                decoded_boxes: Tensor::from_data(boxes, &device),
                levels: [8, 16, 32].map(|stride| FeatureLevelShape {
                    height: 1,
                    width: 1,
                    stride,
                }),
            };
            let active = !targets.is_empty();
            let loss = tensor_loss(output, &[targets], false).unwrap();
            assert_eq!(loss.foreground, usize::from(active));
            let one_hot = Tensor::from_data([[[0., 36. / 64.], [0., 0.], [0., 0.]]], &device);
            let gate = Tensor::from_data([[[f32::from(active)], [0.], [0.]]], &device);
            let dense = (bce_with_logits_tensor(reference.clone(), one_hot) * gate).sum();
            let component = loss
                .deferred
                .iter()
                .find(|x| x.component.as_deref() == Some("classification_loss"))
                .unwrap();
            component
                .value
                .to_data()
                .assert_approx_eq::<f32>(&dense.to_data(), Tolerance::default());
            logits
                .grad(&loss.total.backward())
                .unwrap()
                .to_data()
                .assert_approx_eq::<f32>(
                    &reference.grad(&dense.backward()).unwrap().to_data(),
                    Tolerance::default(),
                );
        }
    }

    #[test]
    fn empty_batch_has_only_finite_background_objectness() {
        let predictions = vec![AnchorPrediction {
            box_xywh: BoxXywh {
                cx: 4.0,
                cy: 4.0,
                width: 8.0,
                height: 8.0,
            },
            raw_box: [0.0; 4],
            objectness_logit: 100.0,
            class_logits: vec![-100.0, 100.0, 0.0],
            center_xy: [4.0, 4.0],
            stride: 8.0,
        }];
        let value = loss(&[], &predictions, false).unwrap();
        assert_eq!(value.iou, 0.0);
        assert_eq!(value.classification, 0.0);
        assert!(value.total.is_finite());
        assert!(value.objectness > 99.0);
    }
}
