use burn::tensor::{Int, Tensor, TensorData, activation};

use super::common::{bce_with_logits_tensor, connected_zero};
use crate::training::geometry::BoxXyxy;

/// Ultralytics' box gain is also applied to both instance-mask and semantic-mask terms.
pub const SEGMENTATION_GAIN: f64 = 7.5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaskMatch {
    pub batch_index: usize,
    pub anchor_index: usize,
    pub target_index: usize,
    /// Target box normalized to the training canvas.
    pub normalized_box: BoxXyxy,
}

pub(crate) trait InstanceMaskTargets {
    fn loss(
        &self,
        coefficients: Tensor<3>,
        prototypes: Tensor<4>,
        matches: &[MaskMatch],
    ) -> Result<Tensor<1>, &'static str>;
}

impl InstanceMaskTargets for Tensor<4> {
    fn loss(
        &self,
        coefficients: Tensor<3>,
        prototypes: Tensor<4>,
        matches: &[MaskMatch],
    ) -> Result<Tensor<1>, &'static str> {
        instance_mask_loss(coefficients, prototypes, self.clone(), matches)
    }
}

impl InstanceMaskTargets for crate::training::data::batch::PackedMaskTargets {
    fn loss(
        &self,
        coefficients: Tensor<3>,
        prototypes: Tensor<4>,
        matches: &[MaskMatch],
    ) -> Result<Tensor<1>, &'static str> {
        mask_loss_rows(
            coefficients,
            prototypes,
            self.rows.clone(),
            &self.offsets,
            matches,
        )
    }
}

/// Cropped prototype-mask BCE used by YOLOv8/YOLO11/YOLO26 segmentation.
pub fn instance_mask_loss(
    coefficients: Tensor<3>,
    prototypes: Tensor<4>,
    target_masks: Tensor<4>,
    matches: &[MaskMatch],
) -> Result<Tensor<1>, &'static str> {
    let [batch, count, height, width] = target_masks.dims();
    let offsets: Vec<_> = (0..=batch).map(|image| image * count).collect();
    mask_loss_rows(
        coefficients,
        prototypes,
        target_masks.reshape([batch * count, height, width]),
        &offsets,
        matches,
    )
}

fn mask_loss_rows(
    coefficients: Tensor<3>,
    prototypes: Tensor<4>,
    target_masks: Tensor<3>,
    offsets: &[usize],
    matches: &[MaskMatch],
) -> Result<Tensor<1>, &'static str> {
    let [batch, masks, anchors] = coefficients.dims();
    let [proto_batch, proto_masks, height, width] = prototypes.dims();
    let [_, target_height, target_width] = target_masks.dims();
    if proto_batch != batch
        || offsets.len() != batch + 1
        || proto_masks != masks
        || target_height != height
        || target_width != width
    {
        return Err("segmentation coefficient/prototype/target shapes disagree");
    }
    if matches.is_empty() {
        return Ok(connected_zero(coefficients) + connected_zero(prototypes));
    }
    let device = prototypes.device();
    let matched_count = matches.len();
    let mut matches_by_batch = vec![Vec::new(); batch];
    for matched in matches {
        if matched.batch_index >= batch
            || matched.anchor_index >= anchors
            || matched.target_index
                >= offsets[matched.batch_index + 1] - offsets[matched.batch_index]
        {
            return Err("segmentation match index is outside tensors");
        }
        matches_by_batch[matched.batch_index].push(matched);
    }
    let matches_per_batch = matches_by_batch
        .iter()
        .map(Vec::len)
        .max()
        .expect("non-empty matches have a batch")
        .max(1);
    let slot_count = batch * matches_per_batch;
    let mut coefficient_indices = vec![0_i64; slot_count];
    let mut target_indices = Vec::with_capacity(matched_count);
    let mut valid_indices = Vec::with_capacity(matched_count);
    let mut crop_x = vec![0_f32; matched_count * width];
    let mut crop_y = vec![0_f32; matched_count * height];
    let mut normalizers = Vec::with_capacity(matched_count);
    for (b, image_matches) in matches_by_batch.into_iter().enumerate() {
        for (slot, matched) in image_matches.into_iter().enumerate() {
            let a = matched.anchor_index;
            let t = matched.target_index;
            let box_value = matched.normalized_box;
            let xmin = (box_value.xmin * width as f32)
                .ceil()
                .clamp(0.0, width as f32) as usize;
            let ymin = (box_value.ymin * height as f32)
                .ceil()
                .clamp(0.0, height as f32) as usize;
            let xmax = (box_value.xmax * width as f32)
                .ceil()
                .clamp(0.0, width as f32) as usize;
            let ymax = (box_value.ymax * height as f32)
                .ceil()
                .clamp(0.0, height as f32) as usize;
            let flat_slot = b * matches_per_batch + slot;
            let normalized_area = box_value.area();
            if normalized_area <= 0.0 || !normalized_area.is_finite() {
                return Err("segmentation match has an invalid normalized box");
            }
            let i = target_indices.len();
            crop_x[i * width + xmin..i * width + xmax].fill(1.0);
            crop_y[i * height + ymin..i * height + ymax].fill(1.0);
            coefficient_indices[flat_slot] = (b * anchors + a) as i64;
            target_indices.push((offsets[b] + t) as i64);
            valid_indices.push(flat_slot as i64);
            normalizers.push((1.0 / ((height * width) as f64 * normalized_area as f64)) as f32);
        }
    }

    // Pad only the positive coefficients per image, then multiply each image's coefficient matrix
    // by its prototype matrix once. This mirrors Ultralytics' per-image einsum without duplicating
    // a full `[masks, height, width]` prototype for every positive anchor. Only real matches
    // need target masks, crop coordinates and a pixelwise loss.
    let coefficient_indices =
        Tensor::<1, Int>::from_data(TensorData::new(coefficient_indices, [slot_count]), &device);
    let target_indices =
        Tensor::<1, Int>::from_data(TensorData::new(target_indices, [matched_count]), &device);
    let coefficients = coefficients
        .swap_dims(1, 2)
        .reshape([batch * anchors, masks])
        .select(0, coefficient_indices)
        .reshape([batch, matches_per_batch, masks]);
    let prototypes = prototypes.reshape([batch, masks, height * width]);
    let logits = coefficients
        .matmul(prototypes)
        .reshape([slot_count, 1, height, width]);
    let logits = if slot_count == matched_count {
        logits
    } else {
        logits.select(
            0,
            Tensor::from_data(TensorData::new(valid_indices, [matched_count]), &device),
        )
    };
    let targets = target_masks.select(0, target_indices).unsqueeze_dim::<4>(1);
    let crop_x = Tensor::<4>::from_data(
        TensorData::new(crop_x, [matched_count, 1, 1, width]),
        &device,
    );
    let crop_y = Tensor::<4>::from_data(
        TensorData::new(crop_y, [matched_count, 1, height, 1]),
        &device,
    );
    let normalizers =
        Tensor::<2>::from_data(TensorData::new(normalizers, [matched_count, 1]), &device);
    let per_match = (bce_with_logits_tensor(logits, targets) * crop_x * crop_y)
        .reshape([matched_count, height * width])
        .sum_dim(1);
    Ok((per_match * normalizers).mean())
}

/// YOLO26 semantic BCE/Dice loss. A label of -1 gives an all-zero background target.
pub fn semantic_bce_dice_loss(
    logits: Tensor<4>,
    labels: Tensor<3, Int>,
) -> Result<Tensor<1>, &'static str> {
    let [batch, classes, height, width] = logits.dims();
    let target_shape = labels.dims();
    if target_shape[0] != batch
        || target_shape.contains(&0)
        || [classes, height, width].contains(&0)
    {
        return Err("semantic logits and target shapes disagree");
    }

    // Resize the indexed targets before expanding class channels. PyTorch nearest samples
    // floor(output_index * input_size / output_size), including for non-integral ratios.
    let device = logits.device();
    let mut labels = labels;
    for (axis, output) in [(1, height), (2, width)] {
        let input = target_shape[axis];
        if input != output {
            let indices = (0..output).map(|i| (i * input / output) as i64).collect();
            labels = labels.select(
                axis,
                Tensor::from_data(TensorData::new(indices, [output]), &device),
            );
        }
    }
    let class_ids =
        Tensor::<1, Int>::arange(0..classes as i64, &device).reshape([1, classes, 1, 1]);
    let target = labels.unsqueeze_dim::<4>(1).equal(class_ids).float();
    let bce = bce_with_logits_tensor(logits.clone(), target.clone()).mean();
    let probabilities = activation::sigmoid(logits).reshape([batch, classes, height * width]);
    let target = target.reshape([batch, classes, height * width]);
    let intersection = (probabilities.clone() * target.clone()).sum_dim(2);
    let dice = (intersection * 2.0 + 1.0) / (probabilities.sum_dim(2) + target.sum_dim(2) + 1.0);
    Ok(bce * 0.5 + (dice.neg() + 1.0).mean() * 0.5)
}

/// The two branches share semantic logits, but each requires its own positive assignment.
/// The one-to-one view of the semantic tower is detached.
pub fn dual_semantic_bce_dice_loss(
    logits: Tensor<4>,
    labels: Tensor<3, Int>,
    [has_many, has_one]: [bool; 2],
) -> Result<(Tensor<1>, Tensor<1>), &'static str> {
    if !has_many && !has_one {
        let zero = connected_zero(logits);
        return Ok((zero.clone(), zero.detach()));
    }

    let device = logits.device();
    let input = if has_many {
        logits.clone()
    } else {
        logits.clone().detach()
    };
    let loss = semantic_bce_dice_loss(input, labels)?;
    let one = if has_one {
        loss.clone().detach()
    } else {
        Tensor::zeros([1], &device)
    };
    let many = if has_many {
        loss
    } else {
        connected_zero(logits)
    };
    Ok((many, one))
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Int, Tensor, TensorData};

    use super::{
        MaskMatch, dual_semantic_bce_dice_loss, instance_mask_loss, semantic_bce_dice_loss,
    };
    use crate::training::{geometry::BoxXyxy, loss::common::bce_with_logits};

    #[test]
    fn single_class_semantic_target_distinguishes_class_zero_from_background() {
        let device = burn::tensor::Device::flex();
        let logits = Tensor::<4>::zeros([1, 1, 2, 2], &device);
        let labels = Tensor::<3, Int>::from_ints([[[0, -1], [-1, 0]]], &device);
        let loss = semantic_bce_dice_loss(logits, labels).unwrap().into_data();
        let value = loss.as_slice::<f32>().unwrap()[0];
        assert!((value - (0.5 * std::f32::consts::LN_2 + 0.2)).abs() < 1e-6);
    }

    #[test]
    fn resized_semantic_loss_and_branch_gradients_match_ultralytics() {
        let device = burn::tensor::Device::flex().autodiff();
        let labels = Tensor::<3, Int>::from_ints(
            [
                [[2, 0, 0, 1, 1], [1; 5], [2; 5]],
                [[-1, 2, 2, 0, 0], [1; 5], [0; 5]],
            ],
            &device,
        );
        // Pinned Ultralytics BCEDiceLoss with a one-hot 3x5 target and 1x2 logits.
        let expected = 0.6161529;
        let gradients = [
            0.02953827,
            -0.03877997,
            0.02227487,
            0.03650895,
            -0.02066506,
            0.02067388,
            0.01609237,
            0.0295413,
            0.03850496,
            0.01711368,
            0.02072054,
            -0.01757265,
        ];
        for has_many in [false, true] {
            for has_one in [false, true] {
                let logits = Tensor::<4>::from_data(
                    TensorData::new(
                        vec![
                            0.5_f32, -1.0, -0.25, 1.5, 0.75, -0.5, -1.0, 0.25, 2.0, -0.75, -0.5,
                            1.0,
                        ],
                        [2, 3, 1, 2],
                    ),
                    &device,
                )
                .require_grad();
                let (many, one) = dual_semantic_bce_dice_loss(
                    logits.clone(),
                    labels.clone(),
                    [has_many, has_one],
                )
                .unwrap();
                for (value, present) in [(many.clone(), has_many), (one.clone(), has_one)] {
                    let actual = value.into_scalar::<f32>();
                    let reference = if present { expected } else { 0.0 };
                    assert!((actual - reference).abs() < 1e-6, "{actual} != {reference}");
                }
                let actual = logits.grad(&(many + one).backward()).unwrap().into_data();
                for (&value, gradient) in actual.as_slice::<f32>().unwrap().iter().zip(gradients) {
                    let reference = if has_many { gradient } else { 0.0 };
                    assert!((value - reference).abs() < 1e-6, "{value} != {reference}");
                }
            }
        }
    }

    #[test]
    fn packed_masks_match_dense_loss_and_gradients_across_an_empty_image() {
        use super::InstanceMaskTargets;
        use crate::training::data::batch::PackedMaskTargets;

        let device = burn::tensor::Device::flex().autodiff();
        let coefficients = Tensor::<3>::from_data(
            TensorData::new(vec![0.2f32, 0.4, 0.1, 0.3, -0.5, 0.8], [3, 1, 2]),
            &device,
        );
        let prototypes = Tensor::<4>::from_data(
            TensorData::new(vec![1.0f32, -0.5, 2.0], [3, 1, 1, 1]),
            &device,
        );
        let bbox = BoxXyxy::new([0.0, 0.0, 1.0, 1.0]).unwrap();
        let make_match = |batch_index, anchor_index, target_index| MaskMatch {
            batch_index,
            anchor_index,
            target_index,
            normalized_box: bbox,
        };
        let matches = [
            make_match(0, 0, 0),
            make_match(2, 0, 1),
            make_match(2, 1, 0),
        ];
        let dense = Tensor::<4>::from_data(
            TensorData::new(vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0], [3, 2, 1, 1]),
            &device,
        );
        let packed = PackedMaskTargets {
            rows: Tensor::<3>::from_data(
                TensorData::new(vec![1.0f32, 0.0, 1.0], [3, 1, 1]),
                &device,
            ),
            offsets: vec![0, 1, 1, 3],
        };
        let evaluate = |targets: &dyn InstanceMaskTargets| {
            let coefficients = coefficients.clone().detach().require_grad();
            let prototypes = prototypes.clone().detach().require_grad();
            let loss = targets
                .loss(coefficients.clone(), prototypes.clone(), &matches)
                .unwrap();
            let value = loss.clone().into_data();
            let grads = loss.backward();
            (
                value,
                coefficients.grad(&grads).unwrap().into_data(),
                prototypes.grad(&grads).unwrap().into_data(),
            )
        };
        assert_eq!(evaluate(&packed), evaluate(&dense));
        assert!(
            packed
                .loss(coefficients, prototypes, &[make_match(1, 0, 0)])
                .is_err()
        );
    }

    #[test]
    fn batched_instance_masks_match_scalar_reference_and_backpropagate() {
        let device = burn::tensor::Device::flex().autodiff();
        let coefficients_data = vec![
            0.1, 0.2, 0.3, // batch 0, prototype channel 0
            0.4, 0.5, 0.6, // batch 0, prototype channel 1
            -0.1, -0.2, -0.3, // batch 1, prototype channel 0
            0.7, 0.8, 0.9, // batch 1, prototype channel 1
        ];
        let prototypes_data = vec![
            0.1, 0.2, 0.3, 0.4, // batch 0, channel 0
            0.5, 0.6, 0.7, 0.8, // batch 0, channel 1
            -0.1, 0.2, -0.3, 0.4, // batch 1, channel 0
            0.6, -0.5, 0.4, -0.3, // batch 1, channel 1
        ];
        let targets_data = vec![
            1.0, 0.0, 1.0, 0.0, // batch 0, target 0
            0.0, 1.0, 0.0, 1.0, // batch 0, target 1
            1.0, 1.0, 0.0, 0.0, // batch 1, target 0
            0.0, 0.0, 1.0, 1.0, // batch 1, target 1
        ];
        let matches = [
            MaskMatch {
                batch_index: 0,
                anchor_index: 1,
                target_index: 0,
                // Fractional lower and upper edges exercise Ultralytics' `r >= x1 && r < x2`
                // crop geometry: only the bottom-right pixel is inside this box.
                normalized_box: BoxXyxy::new([0.1, 0.2, 0.9, 1.0]).unwrap(),
            },
            MaskMatch {
                batch_index: 0,
                anchor_index: 1,
                target_index: 1,
                normalized_box: BoxXyxy::new([0.5, 0.0, 1.0, 1.0]).unwrap(),
            },
            MaskMatch {
                batch_index: 1,
                anchor_index: 2,
                target_index: 0,
                normalized_box: BoxXyxy::new([0.0, 0.0, 1.0, 1.0]).unwrap(),
            },
        ];
        let coefficients = Tensor::<3>::from_data(
            TensorData::new(coefficients_data.clone(), [2, 2, 3]),
            &device,
        )
        .require_grad();
        let prototypes = Tensor::<4>::from_data(
            TensorData::new(prototypes_data.clone(), [2, 2, 2, 2]),
            &device,
        )
        .require_grad();
        let targets =
            Tensor::<4>::from_data(TensorData::new(targets_data.clone(), [2, 2, 2, 2]), &device);

        let loss = instance_mask_loss(coefficients.clone(), prototypes.clone(), targets, &matches)
            .unwrap();
        let actual = loss.clone().into_data().as_slice::<f32>().unwrap()[0];

        let mut expected = 0.0;
        let mut coefficient_grad = vec![0.0; coefficients_data.len()];
        let mut prototype_grad = vec![0.0; prototypes_data.len()];
        for matched in matches {
            let area = (matched.normalized_box.xmax - matched.normalized_box.xmin)
                * (matched.normalized_box.ymax - matched.normalized_box.ymin);
            let xmin = (matched.normalized_box.xmin * 2.0).ceil() as usize;
            let xmax = (matched.normalized_box.xmax * 2.0).ceil() as usize;
            let ymin = (matched.normalized_box.ymin * 2.0).ceil() as usize;
            let ymax = (matched.normalized_box.ymax * 2.0).ceil() as usize;
            let mut matched_loss = 0.0;
            for y in ymin..ymax {
                for x in xmin..xmax {
                    let pixel = y * 2 + x;
                    let logit = (0..2)
                        .map(|channel| {
                            coefficients_data
                                [(matched.batch_index * 2 + channel) * 3 + matched.anchor_index]
                                * prototypes_data[(matched.batch_index * 2 + channel) * 4 + pixel]
                        })
                        .sum::<f32>();
                    let target =
                        targets_data[(matched.batch_index * 2 + matched.target_index) * 4 + pixel];
                    matched_loss += bce_with_logits(logit, target);
                    let derivative = (1.0 / (1.0 + (-logit).exp()) - target)
                        / (4.0 * area * matches.len() as f32);
                    for channel in 0..2 {
                        let coeff = (matched.batch_index * 2 + channel) * 3 + matched.anchor_index;
                        let proto = (matched.batch_index * 2 + channel) * 4 + pixel;
                        coefficient_grad[coeff] += derivative * prototypes_data[proto];
                        prototype_grad[proto] += derivative * coefficients_data[coeff];
                    }
                }
            }
            expected += matched_loss / (4.0 * area);
        }
        expected /= matches.len() as f32;
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");

        let gradients = loss.backward();
        for (gradient, expected) in [
            (
                coefficients.grad(&gradients).unwrap().into_data(),
                coefficient_grad,
            ),
            (
                prototypes.grad(&gradients).unwrap().into_data(),
                prototype_grad,
            ),
        ] {
            for (&actual, expected) in gradient.as_slice::<f32>().unwrap().iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
            }
        }
    }
}
