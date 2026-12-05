use std::collections::BTreeMap;

use burn::{
    nn::loss::CrossEntropyLossConfig,
    tensor::{Int, Tensor, TensorData},
};

use super::common::{DeferredScalar, LossOutput, cross_entropy};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassificationMetrics {
    pub mean_loss: f32,
    pub top1_correct: usize,
    pub top5_correct: usize,
    pub count: usize,
}

pub fn classification_loss(
    logits: &[Vec<f32>],
    classes: &[usize],
) -> Result<ClassificationMetrics, &'static str> {
    classification_metrics(logits.iter().map(Vec::as_slice), classes.iter().copied())
}

pub(crate) fn classification_metrics<'a, T: TryInto<usize>>(
    logits: impl ExactSizeIterator<Item = &'a [f32]>,
    classes: impl ExactSizeIterator<Item = T>,
) -> Result<ClassificationMetrics, &'static str> {
    let count = logits.len();
    if count != classes.len() {
        return Err("logit and target batch sizes differ");
    }
    let mut loss = 0.0;
    let mut top1 = 0;
    let mut top5 = 0;
    for (row, class) in logits.zip(classes) {
        let class = class.try_into().map_err(|_| "class index outside logits")?;
        loss += cross_entropy(row, class)?;
        // Equal scores rank the lower class index first.
        let ahead = (0..row.len())
            .filter(|&i| {
                row[i]
                    .total_cmp(&row[class])
                    .then_with(|| class.cmp(&i))
                    .is_gt()
            })
            .take(5)
            .count();
        top1 += usize::from(ahead == 0);
        top5 += usize::from(ahead < 5);
    }
    Ok(ClassificationMetrics {
        mean_loss: loss / count.max(1) as f32,
        top1_correct: top1,
        top5_correct: top5,
        count,
    })
}

/// Mean differentiable cross entropy from raw classifier logits.
pub fn tensor_loss(logits: Tensor<2>, classes: Tensor<1, Int>) -> Result<LossOutput, &'static str> {
    let [batch, num_classes] = logits.dims();
    if batch == 0 || num_classes == 0 || classes.dims() != [batch] {
        return Err("classification logits/classes have invalid shapes");
    }
    // Gather needs in-bounds indices. One-hot targets also accepted indices from the end.
    let labels = classes.to_data();
    let count = num_classes as i64;
    let first = if labels.dtype().is_uint() { 0 } else { -count };
    let mut has_negative = false;
    for label in labels.iter::<i64>() {
        if !(first..count).contains(&label) {
            return Err("class index outside logits");
        }
        has_negative |= label < 0;
    }
    let classes = if has_negative {
        let indices = labels
            .iter::<i64>()
            .map(|id| id.rem_euclid(count))
            .collect();
        Tensor::from_data(TensorData::new(indices, [batch]), &classes.device())
    } else {
        classes
    };
    let total = CrossEntropyLossConfig::new()
        .init(&logits.device())
        .forward(logits, classes);
    Ok(LossOutput {
        backward_multiplier: Some(1),
        deferred: vec![DeferredScalar::total_and_component(
            "classification_loss",
            total.clone(),
        )],
        total,
        total_value: 0.0,
        components: BTreeMap::new(),
        targets: batch,
        foreground: batch,
        finite: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Tolerance, activation};

    #[test]
    fn indexed_targets_preserve_loss_and_gradient() {
        let device = Device::flex().autodiff();
        for classes in [1, 7] {
            let data = TensorData::new(
                (0..3 * classes).map(|i| (i % 5) as f32 - 2.).collect(),
                [3, classes],
            );
            let ids = [classes - 1, 0, classes - 1];
            let labels = Tensor::<1, Int>::from_data([-1, 0, classes as i32 - 1], &device);
            let x = Tensor::<2>::from_data(data.clone(), &device).require_grad();
            let reference = Tensor::<2>::from_data(data, &device).require_grad();
            let actual = tensor_loss(x.clone(), labels).unwrap().total;
            let mut dense = vec![0.0_f32; 3 * classes];
            for (row, column) in ids.into_iter().enumerate() {
                dense[row * classes + column] = 1.0;
            }
            let targets = Tensor::from_data(TensorData::new(dense, [3, classes]), &device);
            let expected = -(activation::log_softmax(reference.clone(), 1) * targets).sum() / 3.;
            actual
                .to_data()
                .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
            x.grad(&actual.backward())
                .unwrap()
                .into_data()
                .assert_approx_eq::<f32>(
                    &reference.grad(&expected.backward()).unwrap().into_data(),
                    Tolerance::default(),
                );
        }
    }

    #[test]
    fn out_of_range_labels_are_rejected() {
        let device = Device::flex();
        for id in [-4, 3] {
            let logits = Tensor::zeros([1, 3], &device);
            let labels = Tensor::<1, Int>::from_data([id], &device);
            assert!(matches!(
                tensor_loss(logits, labels),
                Err("class index outside logits")
            ));
        }
    }

    #[test]
    fn top5_uses_available_classes() {
        let metrics = classification_loss(&[vec![0.0, 2.0, 1.0]], &[2]).unwrap();
        assert_eq!(metrics.top1_correct, 0);
        assert_eq!(metrics.top5_correct, 1);
    }

    #[test]
    fn topk_matches_sorted_scores_at_ties_and_rank_boundaries() {
        let row = vec![
            2.,
            2.,
            -0.,
            0.,
            f32::INFINITY,
            f32::NEG_INFINITY,
            2.,
            f32::NAN,
        ];
        let mut order: Vec<_> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
        for (rank, class) in order.into_iter().enumerate() {
            let metrics = classification_loss(std::slice::from_ref(&row), &[class]).unwrap();
            assert_eq!(metrics.top1_correct, usize::from(rank == 0));
            assert_eq!(metrics.top5_correct, usize::from(rank < 5));
        }
        assert_eq!(classification_loss(&[], &[]).unwrap().mean_loss, 0.);
    }
}
