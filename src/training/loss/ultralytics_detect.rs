use std::{collections::BTreeMap, sync::Arc};

use burn::tensor::{Device, Int, Tensor, TensorData, Transaction, activation};

use crate::training::{
    assign::tal::{TalGroundTruth, TalPredictions, assign},
    geometry::{AnchorPoint, FeatureLevelLayout, make_anchors},
};

use super::common::{DeferredScalar, LossOutput, log_softmax};

pub type DetectionLossWithMatches = (
    LossOutput,
    Vec<crate::training::loss::segmentation::MaskMatch>,
);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectionLossConfig {
    pub reg_max: usize,
    pub top_k: usize,
    pub box_gain: f32,
    pub class_gain: f32,
    pub regression_gain: f32,
    pub image_size: [usize; 2],
}

impl DetectionLossConfig {
    pub fn dfl(image_size: [usize; 2], top_k: usize) -> Self {
        Self {
            reg_max: 16,
            top_k,
            box_gain: 7.5,
            class_gain: 0.5,
            regression_gain: 1.5,
            image_size,
        }
    }

    pub fn direct(image_size: [usize; 2], top_k: usize) -> Self {
        Self {
            reg_max: 1,
            top_k,
            box_gain: 7.5,
            class_gain: 0.5,
            regression_gain: 1.5,
            image_size,
        }
    }
}

/// Encode one non-negative side distance as the two DFL bins and interpolation weights.
pub fn dfl_target(distance: f32, reg_max: usize) -> Result<(usize, usize, f32, f32), &'static str> {
    if reg_max < 2 || !distance.is_finite() || distance < 0.0 {
        return Err("DFL requires a finite non-negative distance and reg_max >= 2");
    }
    let target = distance.min(reg_max as f32 - 1.0 - 0.01);
    let left = target.floor() as usize;
    let right = left + 1;
    let right_weight = target - left as f32;
    Ok((left, right, 1.0 - right_weight, right_weight))
}

pub fn dfl_loss(logits: &[f32], distance: f32) -> Result<f32, &'static str> {
    let (left, right, left_weight, right_weight) = dfl_target(distance, logits.len())?;
    let log_prob = log_softmax(logits);
    Ok(-log_prob[left] * left_weight - log_prob[right] * right_weight)
}

struct AnchorGeometry {
    anchors: Arc<[AnchorPoint]>,
    anchor_tensor: Tensor<3>,
    stride_tensor: Tensor<3>,
}

struct PreparedDetectionLoss {
    raw_boxes: Tensor<3>,
    raw_scores: Tensor<3>,
    distances: Tensor<3>,
    decoded: Tensor<3>,
    anchors: Arc<[AnchorPoint]>,
    anchor_tensor: Tensor<3>,
    stride_tensor: Tensor<3>,
    device: Device,
    batch: usize,
    classes: usize,
    anchor_count: usize,
    config: DetectionLossConfig,
    profile_started: Option<std::time::Instant>,
}

fn prepare_detection_loss(
    raw_boxes: Tensor<3>,
    raw_scores: Tensor<3>,
    levels: &[FeatureLevelLayout],
    target_batch: usize,
    config: DetectionLossConfig,
    shared_geometry: Option<AnchorGeometry>,
) -> Result<PreparedDetectionLoss, &'static str> {
    let profile_started =
        std::env::var_os("MONTGOMERY_PROFILE_TAL").map(|_| std::time::Instant::now());
    let [batch, box_channels, anchor_count] = raw_boxes.dims();
    let [score_batch, classes, score_anchors] = raw_scores.dims();
    if score_batch != batch
        || score_anchors != anchor_count
        || target_batch != batch
        || box_channels != 4 * config.reg_max
        || config.reg_max == 0
        || config.top_k == 0
    {
        return Err("invalid modern detection prediction/configuration shapes");
    }
    let device = raw_boxes.device();
    let geometry = if let Some(shared) = shared_geometry {
        if shared.anchors.len() != anchor_count {
            return Err("shared feature-level geometry does not match prediction anchors");
        }
        shared
    } else {
        let anchors = Arc::<[AnchorPoint]>::from(make_anchors(levels));
        if anchors.len() != anchor_count {
            return Err("feature-level layout does not match prediction anchors");
        }
        let mut anchor_xy = Vec::with_capacity(anchor_count * 2);
        let mut stride_values = Vec::with_capacity(anchor_count);
        for anchor in anchors.iter() {
            anchor_xy.extend(anchor.grid_xy);
            stride_values.push(anchor.stride);
        }
        let anchor_tensor =
            Tensor::<2>::from_data(TensorData::new(anchor_xy, [anchor_count, 2]), &device)
                .unsqueeze::<3>();
        let stride_tensor =
            Tensor::<2>::from_data(TensorData::new(stride_values, [anchor_count, 1]), &device)
                .unsqueeze::<3>();
        AnchorGeometry {
            anchors,
            anchor_tensor,
            stride_tensor,
        }
    };
    let AnchorGeometry {
        anchors,
        anchor_tensor,
        stride_tensor,
    } = geometry;
    let distances = if config.reg_max > 1 {
        let projection = Tensor::<4>::from_data(
            TensorData::new(
                (0..config.reg_max).map(|value| value as f32).collect(),
                [1, 1, config.reg_max, 1],
            ),
            &device,
        );
        (activation::softmax(
            raw_boxes
                .clone()
                .reshape([batch, 4, config.reg_max, anchor_count]),
            2,
        ) * projection)
            .sum_dim(2)
            .squeeze_dim::<3>(2)
            .swap_dims(1, 2)
    } else {
        raw_boxes.clone().swap_dims(1, 2)
    };
    let left_top = distances.clone().slice([0..batch, 0..anchor_count, 0..2]);
    let right_bottom = distances.clone().slice([0..batch, 0..anchor_count, 2..4]);
    let decoded = Tensor::cat(
        vec![
            anchor_tensor.clone() - left_top,
            anchor_tensor.clone() + right_bottom,
        ],
        2,
    ) * stride_tensor.clone();
    Ok(PreparedDetectionLoss {
        raw_boxes,
        raw_scores,
        distances,
        decoded,
        anchors,
        anchor_tensor,
        stride_tensor,
        device,
        batch,
        classes,
        anchor_count,
        config,
        profile_started,
    })
}

/// Differentiable TAL/CIoU/DFL (or direct-side L1) criterion.
///
/// TAL uses detached host values to make discrete matches deterministic. Dense target tensors are
/// uploaded once and all numeric losses are evaluated against the connected model outputs.
pub fn tensor_loss(
    raw_boxes: Tensor<3>,
    raw_scores: Tensor<3>,
    levels: &[FeatureLevelLayout],
    targets: &[Vec<TalGroundTruth>],
    config: DetectionLossConfig,
) -> Result<LossOutput, &'static str> {
    Ok(tensor_loss_with_matches(raw_boxes, raw_scores, levels, targets, config)?.0)
}

/// Evaluate two independent detection heads with one detached assignment readback transaction.
pub fn tensor_dual_loss(
    many: (Tensor<3>, Tensor<3>, DetectionLossConfig),
    one: (Tensor<3>, Tensor<3>, DetectionLossConfig),
    levels: &[FeatureLevelLayout],
    targets: &[Vec<TalGroundTruth>],
) -> Result<(LossOutput, LossOutput), &'static str> {
    let (many, one) = tensor_dual_loss_with_matches(many, one, levels, targets)?;
    Ok((many.0, one.0))
}

/// Dual-head detection criterion retaining both positive anchor/target mappings.
pub fn tensor_dual_loss_with_matches(
    many: (Tensor<3>, Tensor<3>, DetectionLossConfig),
    one: (Tensor<3>, Tensor<3>, DetectionLossConfig),
    levels: &[FeatureLevelLayout],
    targets: &[Vec<TalGroundTruth>],
) -> Result<(DetectionLossWithMatches, DetectionLossWithMatches), &'static str> {
    let (many_boxes, many_scores, many_config) = many;
    let (one_boxes, one_scores, one_config) = one;
    let many = prepare_detection_loss(
        many_boxes,
        many_scores,
        levels,
        targets.len(),
        many_config,
        None,
    )?;
    let shared_geometry = AnchorGeometry {
        anchors: many.anchors.clone(),
        anchor_tensor: many.anchor_tensor.clone(),
        stride_tensor: many.stride_tensor.clone(),
    };
    let one = prepare_detection_loss(
        one_boxes,
        one_scores,
        levels,
        targets.len(),
        one_config,
        Some(shared_geometry),
    )?;
    let profile_started = many.profile_started;
    let [many_decoded, many_score, one_decoded, one_score] = Transaction::default()
        .register(many.decoded.clone().detach())
        .register(activation::sigmoid(
            many.raw_scores.clone().detach().swap_dims(1, 2),
        ))
        .register(one.decoded.clone().detach())
        .register(activation::sigmoid(
            one.raw_scores.clone().detach().swap_dims(1, 2),
        ))
        .execute()
        .try_into()
        .expect("dual assignment transaction must preserve all tensors");
    let readback_elapsed = profile_started.map(|started| started.elapsed());
    let many =
        finish_prepared_detection_loss(many, targets, many_decoded, many_score, readback_elapsed)?;
    let one =
        finish_prepared_detection_loss(one, targets, one_decoded, one_score, readback_elapsed)?;
    Ok((many, one))
}

/// Detection criterion plus the positive anchor/target mapping consumed by prototype-mask loss.
pub fn tensor_loss_with_matches(
    raw_boxes: Tensor<3>,
    raw_scores: Tensor<3>,
    levels: &[FeatureLevelLayout],
    targets: &[Vec<TalGroundTruth>],
    config: DetectionLossConfig,
) -> Result<DetectionLossWithMatches, &'static str> {
    let prepared =
        prepare_detection_loss(raw_boxes, raw_scores, levels, targets.len(), config, None)?;
    let profile_started = prepared.profile_started;
    let [decoded_data, score_data] = Transaction::default()
        .register(prepared.decoded.clone().detach())
        .register(activation::sigmoid(
            prepared.raw_scores.clone().detach().swap_dims(1, 2),
        ))
        .execute()
        .try_into()
        .expect("assignment transaction must preserve both tensors");
    let readback_elapsed = profile_started.map(|started| started.elapsed());
    finish_prepared_detection_loss(
        prepared,
        targets,
        decoded_data,
        score_data,
        readback_elapsed,
    )
}

fn finish_prepared_detection_loss(
    prepared: PreparedDetectionLoss,
    targets: &[Vec<TalGroundTruth>],
    decoded_data: TensorData,
    score_data: TensorData,
    readback_elapsed: Option<std::time::Duration>,
) -> Result<DetectionLossWithMatches, &'static str> {
    let PreparedDetectionLoss {
        raw_boxes,
        raw_scores,
        distances,
        decoded,
        anchors,
        anchor_tensor,
        stride_tensor,
        device,
        batch,
        classes,
        anchor_count,
        config,
        profile_started,
    } = prepared;
    let host_started = profile_started.map(|_| std::time::Instant::now());
    let decoded_host = decoded_data
        .as_slice::<f32>()
        .map_err(|_| "decoded boxes are not f32")?;
    let score_host = score_data
        .as_slice::<f32>()
        .map_err(|_| "scores are not f32")?;
    let mut dense_boxes = vec![0_f32; batch * anchor_count * 4];
    let mut positive_score_indices = Vec::new();
    let mut positive_scores = Vec::new();
    let mut dense_weights = vec![0_f32; batch * anchor_count];
    let mut dense_distribution = if config.reg_max > 1 {
        vec![0_f32; batch * anchor_count * 4 * config.reg_max]
    } else {
        Vec::new()
    };
    let mut target_count = 0;
    let mut mask_matches = Vec::new();
    for (image, image_targets) in targets.iter().enumerate().take(batch) {
        target_count += image_targets.len();
        let box_start = image * anchor_count * 4;
        let score_start = image * anchor_count * classes;
        // DFL-free YOLO26 distances are raw signed outputs. Early in fine-tuning they can decode
        // to inverted edges; those predictions have zero overlap and remain valid candidates.
        let predictions = TalPredictions::new(
            &decoded_host[box_start..box_start + anchor_count * 4],
            &score_host[score_start..score_start + anchor_count * classes],
            classes,
        )?;
        for matched in assign(image_targets, predictions, &anchors, config.top_k)? {
            let truth = &image_targets[matched.gt_index];
            if truth.class_id >= classes {
                return Err("target class is outside prediction channels");
            }
            let flat = image * anchor_count + matched.anchor_index;
            dense_boxes[flat * 4..flat * 4 + 4].copy_from_slice(&[
                truth.bbox.xmin,
                truth.bbox.ymin,
                truth.bbox.xmax,
                truth.bbox.ymax,
            ]);
            positive_score_indices.push((flat * classes + truth.class_id) as i64);
            positive_scores.push(matched.target_score);
            dense_weights[flat] = matched.target_score;
            mask_matches.push(crate::training::loss::segmentation::MaskMatch {
                batch_index: image,
                anchor_index: matched.anchor_index,
                target_index: matched.gt_index,
                normalized_box: crate::training::geometry::BoxXyxy::new([
                    truth.bbox.xmin / config.image_size[1] as f32,
                    truth.bbox.ymin / config.image_size[0] as f32,
                    truth.bbox.xmax / config.image_size[1] as f32,
                    truth.bbox.ymax / config.image_size[0] as f32,
                ])?,
            });
            if config.reg_max > 1 {
                let anchor = anchors[matched.anchor_index];
                let distances = [
                    anchor.grid_xy[0] - truth.bbox.xmin / anchor.stride,
                    anchor.grid_xy[1] - truth.bbox.ymin / anchor.stride,
                    truth.bbox.xmax / anchor.stride - anchor.grid_xy[0],
                    truth.bbox.ymax / anchor.stride - anchor.grid_xy[1],
                ];
                for (side, distance) in distances.into_iter().enumerate() {
                    let (left, right, left_weight, right_weight) =
                        dfl_target(distance.max(0.0), config.reg_max)?;
                    let offset = (flat * 4 + side) * config.reg_max;
                    dense_distribution[offset + left] = left_weight;
                    dense_distribution[offset + right] = right_weight;
                }
            }
        }
    }
    let foreground = mask_matches.len();
    let host_elapsed = host_started.map(|started| started.elapsed());
    let loss_started = profile_started.map(|_| std::time::Instant::now());
    let target_boxes = Tensor::from_data(
        TensorData::new(dense_boxes, [batch, anchor_count, 4]),
        &device,
    );
    let score_sum = positive_scores.iter().copied().sum::<f32>().max(1.0) as f64;
    let target_weights = Tensor::from_data(
        TensorData::new(dense_weights, [batch, anchor_count, 1]),
        &device,
    );
    let class_loss = sparse_classification_loss(
        raw_scores,
        positive_score_indices,
        positive_scores,
        score_sum,
        &device,
    );
    let ciou = ciou_tensor(decoded, target_boxes.clone());
    let box_loss = ((ciou.neg() + 1.0) * target_weights.clone()).sum() / score_sum;
    let regression_loss = if config.reg_max > 1 {
        let target_distribution = Tensor::from_data(
            TensorData::new(dense_distribution, [batch, anchor_count, 4, config.reg_max]),
            &device,
        );
        let logits = raw_boxes
            .reshape([batch, 4, config.reg_max, anchor_count])
            .permute([0, 3, 1, 2]);
        let per_side = -(activation::log_softmax(logits, 3) * target_distribution)
            .sum_dim(3)
            .squeeze_dim::<3>(3);
        (per_side * target_weights).sum() / score_sum
    } else {
        let width = config.image_size[1] as f64;
        let height = config.image_size[0] as f64;
        let target_left_top = anchor_tensor.clone()
            - target_boxes
                .clone()
                .slice([0..batch, 0..anchor_count, 0..2])
                / stride_tensor.clone();
        let target_right_bottom =
            target_boxes.slice([0..batch, 0..anchor_count, 2..4]) / stride_tensor - anchor_tensor;
        let target_distances = Tensor::cat(vec![target_left_top, target_right_bottom], 2);
        let normalization = Tensor::<3>::from_data(
            TensorData::new(
                vec![
                    1.0 / width as f32,
                    1.0 / height as f32,
                    1.0 / width as f32,
                    1.0 / height as f32,
                ],
                [1, 1, 4],
            ),
            &device,
        );
        ((distances - target_distances).abs() * normalization * target_weights).sum()
            / (score_sum * 4.0)
    };
    let total = box_loss.clone() * config.box_gain as f64
        + class_loss.clone() * config.class_gain as f64
        + regression_loss.clone() * config.regression_gain as f64;
    if let (Some(readback), Some(host), Some(loss_started)) =
        (readback_elapsed, host_elapsed, loss_started)
    {
        eprintln!(
            "tal-profile top_k={} anchors={} foreground={} readback_ms={:.3} host_ms={:.3} loss_enqueue_ms={:.3}",
            config.top_k,
            anchor_count,
            foreground,
            readback.as_secs_f64() * 1e3,
            host.as_secs_f64() * 1e3,
            loss_started.elapsed().as_secs_f64() * 1e3,
        );
    }
    let deferred = vec![
        DeferredScalar::component("box_loss", box_loss),
        DeferredScalar::component("classification_loss", class_loss),
        DeferredScalar::component(
            if config.reg_max > 1 {
                "dfl_loss"
            } else {
                "l1_loss"
            },
            regression_loss,
        ),
        DeferredScalar::total(total.clone()),
    ];
    Ok((
        LossOutput {
            total,
            total_value: 0.0,
            deferred,
            components: BTreeMap::new(),
            targets: target_count,
            foreground,
            finite: true,
        },
        mask_matches,
    ))
}

fn sparse_classification_loss(
    raw_scores: Tensor<3>,
    positive_indices: Vec<i64>,
    positive_scores: Vec<f32>,
    normalization: f64,
    device: &Device,
) -> Tensor<1> {
    let [batch, classes, anchors] = raw_scores.dims();
    let logits = raw_scores
        .swap_dims(1, 2)
        .reshape([batch * anchors * classes]);
    let zero_target_loss = (logits.clone() - activation::log_sigmoid(logits.clone())).sum();
    if positive_indices.is_empty() {
        return zero_target_loss / normalization;
    }
    debug_assert_eq!(positive_indices.len(), positive_scores.len());
    let count = positive_indices.len();
    let indices = Tensor::<1, Int>::from_data(TensorData::new(positive_indices, [count]), device);
    let scores = Tensor::<1>::from_data(TensorData::new(positive_scores, [count]), device);
    (zero_target_loss - (logits.select(0, indices) * scores).sum()) / normalization
}

fn ciou_tensor(predicted: Tensor<3>, target: Tensor<3>) -> Tensor<3> {
    let [batch, anchors, _] = predicted.dims();
    let pred_lt = predicted.clone().slice([0..batch, 0..anchors, 0..2]);
    let pred_rb = predicted.clone().slice([0..batch, 0..anchors, 2..4]);
    let target_lt = target.clone().slice([0..batch, 0..anchors, 0..2]);
    let target_rb = target.clone().slice([0..batch, 0..anchors, 2..4]);
    let intersection_size = (pred_rb.clone().min_pair(target_rb.clone())
        - pred_lt.clone().max_pair(target_lt.clone()))
    .clamp_min(0.0);
    let intersection = intersection_size
        .clone()
        .slice([0..batch, 0..anchors, 0..1])
        * intersection_size.slice([0..batch, 0..anchors, 1..2]);
    let pred_size = (pred_rb.clone() - pred_lt.clone()).clamp_min(0.0);
    let target_size = (target_rb.clone() - target_lt.clone()).clamp_min(0.0);
    let pred_area = pred_size.clone().slice([0..batch, 0..anchors, 0..1])
        * pred_size.clone().slice([0..batch, 0..anchors, 1..2]);
    let target_area = target_size.clone().slice([0..batch, 0..anchors, 0..1])
        * target_size.clone().slice([0..batch, 0..anchors, 1..2]);
    let overlap = intersection.clone() / (pred_area + target_area - intersection + 1e-7);
    let pred_center = (pred_lt.clone() + pred_rb.clone()) * 0.5;
    let target_center = (target_lt.clone() + target_rb.clone()) * 0.5;
    let center_delta = pred_center - target_center;
    let center_distance = center_delta
        .clone()
        .slice([0..batch, 0..anchors, 0..1])
        .powi_scalar(2)
        + center_delta
            .slice([0..batch, 0..anchors, 1..2])
            .powi_scalar(2);
    let enclosing = target_rb.max_pair(pred_rb) - target_lt.min_pair(pred_lt);
    let diagonal = enclosing
        .clone()
        .slice([0..batch, 0..anchors, 0..1])
        .powi_scalar(2)
        + enclosing.slice([0..batch, 0..anchors, 1..2]).powi_scalar(2)
        + 1e-7;
    let pred_angle = ciou_aspect_angle(
        pred_size.clone().slice([0..batch, 0..anchors, 0..1]),
        pred_size.slice([0..batch, 0..anchors, 1..2]),
    );
    let target_angle = ciou_aspect_angle(
        target_size.clone().slice([0..batch, 0..anchors, 0..1]),
        target_size.slice([0..batch, 0..anchors, 1..2]),
    );
    let v = (target_angle - pred_angle).powi_scalar(2) * (4.0 / std::f64::consts::PI.powi(2));
    let alpha = v.clone() / ((overlap.clone().neg() + 1.0) + v.clone() + 1e-7);
    overlap - center_distance / diagonal - alpha * v
}

// A zero-sized box has no aspect direction. Define its angle and angular gradient
// as zero. Replace both inputs before atan2: masking the output or weighting the
// loss by zero still leaves atan2(0, 0)'s undefined derivative in the graph.
fn ciou_aspect_angle(width: Tensor<3>, height: Tensor<3>) -> Tensor<3> {
    let origin = width
        .clone()
        .equal_elem(0.0)
        .bool_and(height.clone().equal_elem(0.0));
    width
        .mask_fill(origin.clone(), 0.0)
        .atan2(height.mask_fill(origin, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dfl_clamps_upper_bin() {
        let (left, right, lw, rw) = dfl_target(100.0, 16).unwrap();
        assert_eq!((left, right), (14, 15));
        assert!((lw + rw - 1.0).abs() < 1e-6);
        assert!(dfl_loss(&[0.0; 16], 100.0).unwrap().is_finite());
    }

    #[test]
    fn sparse_classification_matches_dense_bce() {
        use burn::tensor::Tensor;

        let device = burn::tensor::Device::flex();
        let raw_scores = Tensor::<3>::from_data(
            TensorData::new(vec![-2.0, 0.5, 1.2, 3.0, -0.7, 0.1], [1, 2, 3]),
            &device,
        );
        let dense_targets = Tensor::<3>::from_data(
            TensorData::new(vec![0.0, 0.0, 0.75, 0.0, 0.4, 0.0], [1, 3, 2]),
            &device,
        );
        let dense = super::super::common::bce_with_logits_tensor(
            raw_scores.clone().swap_dims(1, 2),
            dense_targets,
        )
        .sum()
            / 1.15;
        let sparse =
            sparse_classification_loss(raw_scores, vec![2, 4], vec![0.75, 0.4], 1.15, &device);
        let dense = super::super::common::scalar_value(dense);
        let sparse = super::super::common::scalar_value(sparse);
        assert!(
            (dense - sparse).abs() < 1e-6,
            "dense={dense} sparse={sparse}"
        );
    }

    #[test]
    fn sparse_classification_matches_dense_bce_gradients_at_detection_shape() {
        use burn::tensor::{Device, Tensor};
        const BATCH: usize = 2;
        const CLASSES: usize = 80;
        const ANCHORS: usize = 840;

        let device = Device::flex().autodiff();
        let count = BATCH * CLASSES * ANCHORS;
        let logits = (0..count)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) / 17.0)
            .collect::<Vec<_>>();
        let positive_indices = (0..count)
            .step_by(997)
            .map(|index| index as i64)
            .collect::<Vec<_>>();
        let positive_scores = positive_indices
            .iter()
            .enumerate()
            .map(|(index, _)| 0.2 + (index % 7) as f32 * 0.1)
            .collect::<Vec<_>>();
        let normalization = positive_scores.iter().copied().sum::<f32>().max(1.0) as f64;
        let mut targets = vec![0.0; count];
        for (&index, &score) in positive_indices.iter().zip(&positive_scores) {
            targets[index as usize] = score;
        }

        let dense_logits = Tensor::<3>::from_data(
            TensorData::new(logits.clone(), [BATCH, CLASSES, ANCHORS]),
            &device,
        )
        .require_grad();
        let dense_targets =
            Tensor::<3>::from_data(TensorData::new(targets, [BATCH, ANCHORS, CLASSES]), &device);
        let dense_loss = super::super::common::bce_with_logits_tensor(
            dense_logits.clone().swap_dims(1, 2),
            dense_targets,
        )
        .sum()
            / normalization;
        let dense_gradient = dense_logits
            .grad(&dense_loss.backward())
            .unwrap()
            .into_data();

        let sparse_logits =
            Tensor::<3>::from_data(TensorData::new(logits, [BATCH, CLASSES, ANCHORS]), &device)
                .require_grad();
        let sparse_loss = sparse_classification_loss(
            sparse_logits.clone(),
            positive_indices,
            positive_scores,
            normalization,
            &device,
        );
        let sparse_gradient = sparse_logits
            .grad(&sparse_loss.backward())
            .unwrap()
            .into_data();

        for (dense, sparse) in dense_gradient
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(sparse_gradient.as_slice::<f32>().unwrap())
        {
            assert!(
                (dense - sparse).abs() < 2e-6,
                "dense={dense} sparse={sparse}"
            );
        }
    }

    #[test]
    fn direct_loss_treats_inverted_early_predictions_as_zero_overlap() {
        use burn::tensor::Tensor;

        let device = burn::tensor::Device::flex();
        let raw_boxes = Tensor::<3>::from_floats([[[-1.0], [-1.0], [-1.0], [-1.0]]], &device);
        let raw_scores = Tensor::<3>::zeros([1, 1, 1], &device);
        let targets = vec![vec![TalGroundTruth {
            class_id: 0,
            bbox: crate::training::geometry::BoxXyxy::new([0.0, 0.0, 8.0, 8.0]).unwrap(),
        }]];
        let loss = tensor_loss(
            raw_boxes,
            raw_scores,
            &[FeatureLevelLayout {
                height: 1,
                width: 1,
                stride: 8,
            }],
            &targets,
            DetectionLossConfig::direct([8, 8], 1),
        )
        .unwrap();
        assert!(loss.finite);
        assert_eq!(loss.targets, 1);
        assert_eq!(loss.foreground, 0);
    }

    #[test]
    fn ciou_aspect_angle_preserves_non_origin_values_and_gradients() {
        let device = Device::flex().autodiff();
        for (width, height) in [
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (2.0, 3.0),
            (1e-4, 1e-4),
        ] {
            let w = Tensor::<3>::full([1, 1, 1], width, &device).require_grad();
            let h = Tensor::<3>::full([1, 1, 1], height, &device).require_grad();
            let angle = ciou_aspect_angle(w.clone(), h.clone()).sum();
            let value = angle.clone().into_scalar::<f32>();
            let grads = angle.backward();
            let dw = w.grad(&grads).unwrap().into_scalar::<f32>();
            let dh = h.grad(&grads).unwrap().into_scalar::<f32>();
            assert!(
                value.is_finite() && dw.is_finite() && dh.is_finite(),
                "width={width}, height={height}, angle={value}, dw={dw}, dh={dh}"
            );
            if width == 0.0 && height == 0.0 {
                assert_eq!((value, dw, dh), (0.0, 0.0, 0.0));
            } else {
                let w = Tensor::<3>::full([1, 1, 1], width, &device).require_grad();
                let h = Tensor::<3>::full([1, 1, 1], height, &device).require_grad();
                let original = w.clone().atan2(h.clone()).sum();
                assert_eq!(
                    value,
                    original.clone().into_scalar::<f32>(),
                    "width={width}, height={height}"
                );
                let grads = original.backward();
                assert_eq!(
                    dw,
                    w.grad(&grads).unwrap().into_scalar::<f32>(),
                    "width={width}, height={height}, width gradient"
                );
                assert_eq!(
                    dh,
                    h.grad(&grads).unwrap().into_scalar::<f32>(),
                    "width={width}, height={height}, height gradient"
                );
            }
        }
    }

    #[test]
    fn ciou_backward_is_finite_for_degenerate_and_zero_weight_boxes() {
        let device = Device::flex().autodiff();
        let boxes = [
            [1., 2., 7., 6.], // Valid, non-perfect match with a nonzero gradient.
            [4., 4., 4., 4.], // Point.
            [5., 5., 3., 3.], // Inverted.
            [4., 0., 4., 8.], // Zero width.
            [0., 4., 8., 4.], // Zero height.
        ]
        .concat();
        for weights in [vec![1.; 5], vec![1., 0., 0., 0., 0.]] {
            let zero_weight_degenerate_boxes = weights[1] == 0.0;
            let predicted =
                Tensor::<3>::from_data(TensorData::new(boxes.clone(), [1, 5, 4]), &device)
                    .require_grad();
            let target = Tensor::<3>::from_data(
                TensorData::new([0., 0., 8., 8.].repeat(5), [1, 5, 4]),
                &device,
            );
            let weights = Tensor::<3>::from_data(TensorData::new(weights, [1, 5, 1]), &device);
            let loss = ((ciou_tensor(predicted.clone(), target).neg() + 1.) * weights).sum();
            assert!(
                loss.clone().into_scalar::<f32>().is_finite(),
                "zero_weight_degenerate_boxes={zero_weight_degenerate_boxes}"
            );
            let gradient = predicted.grad(&loss.backward()).unwrap().into_data();
            let gradient = gradient.as_slice::<f32>().unwrap();
            assert!(
                gradient.iter().all(|v| v.is_finite()),
                "zero_weight_degenerate_boxes={zero_weight_degenerate_boxes}, gradient={gradient:?}"
            );
            assert!(
                gradient[..4].iter().any(|v| *v != 0.0),
                "valid non-perfect match must retain a gradient: {gradient:?}"
            );
            if zero_weight_degenerate_boxes {
                assert!(
                    gradient[4..].iter().all(|v| *v == 0.0),
                    "zero-weight box gradients={:?}",
                    &gradient[4..]
                );
            }
        }
    }

    #[test]
    fn direct_loss_backward_is_finite_for_unmatched_zero_boxes() {
        let device = Device::flex().autodiff();
        for has_target in [false, true] {
            let raw_boxes = Tensor::<3>::zeros([1, 4, 1], &device).require_grad();
            let raw_scores = Tensor::<3>::zeros([1, 1, 1], &device).require_grad();
            let targets = vec![if has_target {
                vec![TalGroundTruth {
                    class_id: 0,
                    bbox: crate::training::geometry::BoxXyxy::new([0., 0., 8., 8.]).unwrap(),
                }]
            } else {
                vec![]
            }];
            let loss = tensor_loss(
                raw_boxes.clone(),
                raw_scores.clone(),
                &[FeatureLevelLayout {
                    height: 1,
                    width: 1,
                    stride: 8,
                }],
                &targets,
                DetectionLossConfig::direct([8, 8], 1),
            )
            .unwrap();
            assert_eq!(loss.foreground, 0);
            assert!(loss.total.clone().into_scalar::<f32>().is_finite());
            let gradients = loss.total.backward();
            let box_gradient = raw_boxes.grad(&gradients).unwrap().into_data();
            let box_gradient = box_gradient.as_slice::<f32>().unwrap();
            assert!(
                box_gradient.iter().all(|v| v.is_finite()),
                "has_target={has_target}, box gradient={box_gradient:?}"
            );
            assert!(box_gradient.iter().all(|v| *v == 0.));
            let score_gradient = raw_scores.grad(&gradients).unwrap().into_data();
            assert!(
                score_gradient
                    .as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite())
            );
        }
    }

    #[test]
    fn dual_loss_matches_two_independent_dfl_losses() {
        use burn::tensor::Tensor;

        let device = burn::tensor::Device::flex();
        let levels = [FeatureLevelLayout {
            height: 2,
            width: 2,
            stride: 8,
        }];
        let config_many = DetectionLossConfig::dfl([16, 16], 4);
        let config_one = DetectionLossConfig::dfl([16, 16], 1);
        let many_boxes = Tensor::<3>::from_data(
            TensorData::new(
                (0..256)
                    .map(|index| (index % 17) as f32 * 0.03 - 0.2)
                    .collect(),
                [1, 64, 4],
            ),
            &device,
        );
        let one_boxes = Tensor::<3>::from_data(
            TensorData::new(
                (0..256)
                    .map(|index| (index % 13) as f32 * 0.025 - 0.1)
                    .collect(),
                [1, 64, 4],
            ),
            &device,
        );
        let many_scores = Tensor::<3>::from_data(
            TensorData::new(vec![0.2, 1.1, -0.4, 0.7, -0.3, 0.6, 0.9, 0.1], [1, 2, 4]),
            &device,
        );
        let one_scores = Tensor::<3>::from_data(
            TensorData::new(vec![0.8, -0.2, 0.5, 1.2, 0.4, 0.7, -0.5, 0.3], [1, 2, 4]),
            &device,
        );
        let targets = vec![vec![TalGroundTruth {
            class_id: 1,
            bbox: crate::training::geometry::BoxXyxy::new([1.0, 1.0, 15.0, 15.0]).unwrap(),
        }]];

        let expected_many = tensor_loss_with_matches(
            many_boxes.clone(),
            many_scores.clone(),
            &levels,
            &targets,
            config_many,
        )
        .unwrap();
        let expected_one = tensor_loss_with_matches(
            one_boxes.clone(),
            one_scores.clone(),
            &levels,
            &targets,
            config_one,
        )
        .unwrap();
        let (actual_many, actual_one) = tensor_dual_loss_with_matches(
            (many_boxes, many_scores, config_many),
            (one_boxes, one_scores, config_one),
            &levels,
            &targets,
        )
        .unwrap();

        let expected_totals = super::super::common::scalar_values([
            expected_many.0.total.clone(),
            expected_one.0.total.clone(),
        ]);
        let actual_totals = super::super::common::scalar_values([
            actual_many.0.total.clone(),
            actual_one.0.total.clone(),
        ]);
        for (expected, actual) in expected_totals.into_iter().zip(actual_totals) {
            assert!(
                (expected - actual).abs() < 1e-5,
                "independent={expected} dual={actual}"
            );
        }
        assert_eq!(expected_many.1, actual_many.1);
        assert_eq!(expected_one.1, actual_one.1);
        assert_eq!(expected_many.0.foreground, actual_many.0.foreground);
        assert_eq!(expected_one.0.foreground, actual_one.0.foreground);
    }
}
