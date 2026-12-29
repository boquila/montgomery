//! Native model implementations owned and versioned by Montgomery.

use burn::tensor::Tensor;

/// Scaled dot-product attention for YOLO's [batch, head, channel, token] views.
fn attend(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, scale: f32) -> Tensor<4> {
    let scores = (q * scale).swap_dims(2, 3).matmul(k);
    let probabilities = burn::tensor::activation::softmax(scores, 3);
    // Let the GPU produce contiguous value channels for the following projection.
    // The transposed result is a view, including when area attention rejoins strips.
    #[cfg(feature = "gpu")]
    if !v.device().is_autodiff()
        && matches!(
            v.device().as_dispatch(),
            burn::backend::DispatchDevice::Cube(_)
        )
    {
        return probabilities.matmul(v.swap_dims(2, 3)).swap_dims(2, 3);
    }
    v.matmul(probabilities.swap_dims(2, 3))
}

/// C2f and C3k2 keep both channel halves of the projection. Only the second half
/// enters the chain, so the concatenation can retain the original projection directly.
fn c2f_features<M>(
    projected: Tensor<4>,
    blocks: &[M],
    forward: impl Fn(&M, Tensor<4>) -> Tensor<4>,
) -> Tensor<4> {
    if blocks.is_empty() {
        return projected;
    }
    let channels = projected.dims()[1];
    let mut hidden = projected.clone().slice_dim(1, channels / 2..channels);
    let mut outputs = Vec::with_capacity(blocks.len() + 1);
    outputs.push(projected);
    for block in blocks {
        hidden = forward(block, hidden);
        outputs.push(hidden.clone());
    }
    Tensor::cat(outputs, 1)
}

// Prepare only layers executed by prediction. Training-only heads keep their original parameters.
macro_rules! fold_children {
    ($($model:ty),+ => $fields:tt) => { $(fold_children!(@impl $model, $fields);)+ };
    (@impl $model:ty, [$($child:ident),+]) => {
        #[cfg(feature = "pretrained")]
        impl $crate::models::PrepareForInference for $model {
            fn prepare_for_inference(&mut self, policy: $crate::models::KernelPolicy) {
                $($crate::models::PrepareForInference::prepare_for_inference(&mut self.$child, policy);)+
            }
        }
    };
}

#[macro_use]
pub(crate) mod ultralytics;
mod conv;
pub(crate) mod decode;
#[cfg(all(test, feature = "pretrained"))]
pub(crate) mod golden;
#[cfg(feature = "training")]
pub(crate) mod inversion;
pub mod point;
pub(crate) mod weights;
pub use decode::FeatureLevelLayout;
mod resample;
#[cfg(feature = "pretrained")]
pub(crate) use conv::inference::{KernelPolicy, PrepareForInference};
pub mod dinov3;
pub mod efficientnetv2;
pub mod yolo11;
pub mod yolo12;
pub mod yolo26;
pub mod yolov10;
pub mod yolov3_tiny;
pub mod yolov8;
pub mod yolox;

#[cfg(all(test, feature = "training"))]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_attention_matches_flex_for_area_and_spatial_heads() {
        let gpu = crate::default_wgpu_device().0;
        for (batch, value_channels) in [(4, 32), (1, 64)] {
            let run = |device: &Device| {
                let samples = |channels, prime: usize| {
                    let shape = [batch, 49, 2, channels];
                    let values = (0..shape.iter().product())
                        .map(|i| (i * prime % 251) as f32 / 128. - 1.)
                        .collect();
                    Tensor::<4>::from_data(TensorData::new(values, shape), device)
                        .permute([0, 2, 3, 1])
                };
                attend(
                    samples(32, 13),
                    samples(32, 19),
                    samples(value_channels, 31),
                    32_f32.sqrt().recip(),
                )
                .into_data()
            };
            run(&gpu).assert_approx_eq::<f32>(
                &run(&Device::flex()),
                burn::tensor::Tolerance::rel_abs(1e-4, 1e-4),
            );
        }
    }

    #[test]
    fn c2f_keeps_split_feature_order_and_backward_paths() {
        let device = Device::flex().autodiff();
        let input = Tensor::<4>::from_data(
            TensorData::new((0..24).map(|i| i as f32 - 10.).collect(), [1, 4, 2, 3]),
            &device,
        );
        for blocks in [&[][..], &[2., -3.][..]] {
            let x = input.clone().require_grad();
            let reference = input.clone().require_grad();
            let output = c2f_features(x.clone(), blocks, |factor, x| x * *factor);
            let mut hidden = reference.clone().slice_dim(1, 2..4);
            let mut pieces = vec![reference.clone().slice_dim(1, 0..2), hidden.clone()];
            for factor in blocks {
                hidden = hidden * *factor;
                pieces.push(hidden.clone());
            }
            let expected = Tensor::cat(pieces, 1);
            assert_eq!(output.to_data(), expected.to_data());
            let actual_grad = output.square().sum().backward();
            let expected_grad = expected.square().sum().backward();
            assert_eq!(
                x.grad(&actual_grad).unwrap().to_data(),
                reference.grad(&expected_grad).unwrap().to_data()
            );
        }
    }
}

pub(super) fn imagenet_normalize(rgb: Tensor<4>) -> Tensor<4> {
    let device = rgb.device();
    let channel = |values: [f32; 3]| {
        #[cfg(feature = "training")]
        if rgb.is_tracked() {
            // Graph capture cannot record host uploads during inversion.
            return Tensor::cat(values.map(|v| Tensor::full([1; 4], v, &device)).into(), 1);
        }
        Tensor::<1>::from_data(values, &device).reshape([1, 3, 1, 1])
    };
    let mean = channel([0.485, 0.456, 0.406]);
    let std = channel([0.229, 0.224, 0.225]);
    (rgb - mean) / std
}
