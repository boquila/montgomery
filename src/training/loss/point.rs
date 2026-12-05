use super::common::{DeferredScalar, LossOutput};
use crate::models::point::PointOutput;
use burn::tensor::{
    Tensor, TensorData,
    activation::{log_sigmoid, sigmoid},
};

/// Modified focal loss with a radius-one Gaussian around each center. A cell shared by
/// multiple objects has one offset; the first annotation wins and the rest are counted.
pub fn point_loss(output: PointOutput, points: &[Vec<[f32; 2]>]) -> Result<LossOutput, String> {
    let [batch, channels, height, width] = output.heatmap.dims();
    if channels != 1
        || height == 0
        || width == 0
        || points.len() != batch
        || output.offsets.dims() != [batch, 2, height, width]
    {
        return Err("point head and target shapes differ".into());
    }
    let stride = output.stride.pixels() as f32;
    let area = height * width;
    let mut peaks = vec![0f32; batch * area];
    let mut gaussian = peaks.clone();
    let mut offsets = vec![0f32; batch * area * 2];
    let mut targets = 0;
    let mut foreground = 0;
    for (image, labels) in points.iter().enumerate() {
        for &[x, y] in labels {
            let gx = x / stride;
            let gy = y / stride;
            if !(0.0..=width as f32).contains(&gx) || !(0.0..=height as f32).contains(&gy) {
                return Err("point target outside training canvas".into());
            }
            let col = (gx as usize).min(width - 1);
            let row = (gy as usize).min(height - 1);
            let cell = row * width + col;
            targets += 1;
            if peaks[image * area + cell] == 1.0 {
                continue;
            }
            foreground += 1;
            peaks[image * area + cell] = 1.;
            offsets[image * 2 * area + cell] = gx - col as f32;
            offsets[(image * 2 + 1) * area + cell] = gy - row as f32;
            for r in row.saturating_sub(1)..=(row + 1).min(height - 1) {
                for c in col.saturating_sub(1)..=(col + 1).min(width - 1) {
                    let d2 = r.abs_diff(row).pow(2) + c.abs_diff(col).pow(2);
                    let value = (-2.0 * d2 as f32).exp();
                    let at = &mut gaussian[image * area + r * width + c];
                    *at = at.max(value);
                }
            }
        }
    }
    let device = output.heatmap.device();
    let shape = [batch, 1, height, width];
    let mask = Tensor::<4>::from_data(TensorData::new(peaks, shape), &device);
    let gaussian = Tensor::<4>::from_data(TensorData::new(gaussian, shape), &device);
    let offset_target =
        Tensor::<4>::from_data(TensorData::new(offsets, [batch, 2, height, width]), &device);
    let logits = output.heatmap;
    let prob = sigmoid(logits.clone());
    let positives =
        mask.clone() * (prob.clone().neg() + 1.).powf_scalar(2.) * log_sigmoid(logits.clone());
    let negatives =
        (gaussian.neg() + 1.).powf_scalar(4.) * prob.powf_scalar(2.) * log_sigmoid(logits.neg());
    let norm = foreground.max(1) as f32;
    let heat = (positives + negatives).sum().neg() / norm;
    let offset = ((output.offsets - offset_target).abs() * mask).sum() / norm;
    let total = heat.clone() + offset.clone();
    Ok(LossOutput {
        deferred: vec![
            DeferredScalar::total(total.clone()),
            DeferredScalar::component("heatmap_loss", heat),
            DeferredScalar::component("offset_loss", offset),
        ],
        total,
        total_value: 0.,
        components: [("point_collisions".into(), (targets - foreground) as f32)].into(),
        backward_multiplier: None,
        targets,
        foreground,
        finite: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;
    #[test]
    fn separate_centers_can_share_a_coarse_cell() {
        let device = Device::flex();
        for (pixels, expected) in [(2, 2), (8, 1)] {
            let stride = crate::PointStride::new(pixels).unwrap();
            let cells = 16 / stride.pixels();
            let output = PointOutput {
                stride,
                heatmap: Tensor::zeros([1, 1, cells, cells], &device),
                offsets: Tensor::zeros([1, 2, cells, cells], &device),
            };
            let loss = point_loss(output, &[vec![[1., 1.], [6., 1.]]]).unwrap();
            assert_eq!(loss.foreground, expected);
            assert_eq!(loss.components["point_collisions"], (2 - expected) as f32);
        }
    }

    #[test]
    fn background_and_edge_collisions_keep_gradients_finite() {
        for labels in [vec![], vec![[16., 8.], [15.5, 7.5]]] {
            let device = Device::flex().autodiff();
            let heatmap = Tensor::zeros([1, 1, 1, 2], &device).require_grad();
            let offsets = Tensor::zeros([1, 2, 1, 2], &device).require_grad();
            let output = PointOutput {
                stride: Default::default(),
                heatmap: heatmap.clone(),
                offsets: offsets.clone(),
            };
            let n = labels.len();
            let loss = point_loss(output, &[labels]).unwrap();
            assert_eq!(loss.foreground, n.min(1));
            assert_eq!(
                loss.components["point_collisions"],
                n.saturating_sub(1) as f32
            );
            let grads = loss.total.backward();
            let heat = heatmap.grad(&grads).unwrap().into_data();
            assert!(
                heat.as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite() && *v != 0.)
            );
            let off = offsets.grad(&grads).unwrap().into_data();
            assert_eq!(
                off.as_slice::<f32>().unwrap().iter().any(|v| *v != 0.),
                n > 0
            );
        }
    }
}
