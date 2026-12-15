//! Add the DeepInversion feature gradient during one frozen teacher forward.
//! An optimized layer adds it in its own backward kernel. Other layers use an
//! explicit scalar loss. Both paths use the same coefficient for a unit seed.
use std::cell::RefCell;

use burn::{nn::BatchNorm, tensor::Tensor};
mod wgpu;
pub(super) const WEIGHT: f32 = 0.01;

// Graph construction is synchronous on the calling thread, even when GPU execution is deferred.
// Scope the accumulator to that thread so unrelated models never retain activation graphs.
thread_local! {
    static FEATURES: RefCell<Option<Features>> = const { RefCell::new(None) };
}

#[derive(Default)]
struct Features {
    explicit: Vec<Tensor<1>>,
    fused: bool,
}

pub(crate) fn with_feature_gradient<T>(forward: impl FnOnce() -> T) -> (T, Option<Tensor<1>>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FEATURES.take();
        }
    }
    FEATURES.with_borrow_mut(|slot| {
        assert!(slot.is_none(), "nested inversion forward");
        *slot = Some(Features::default());
    });
    let _reset = Reset;
    let output = forward();
    let Features {
        explicit: losses,
        fused,
    } = FEATURES.take().unwrap();
    assert!(
        fused || !losses.is_empty(),
        "inversion requires unfused BatchNorm layers"
    );
    (
        output,
        (!losses.is_empty()).then(|| Tensor::cat(losses, 0).sum() * WEIGHT),
    )
}

pub(super) use wgpu::normalize;

pub(super) fn observe(bn: &BatchNorm, input: &Tensor<4>) {
    FEATURES.with_borrow_mut(|slot| {
        let Some(losses) = slot else { return };
        // Reduce N,H,W as a single axis. CubeCL's fused multi-axis reduction
        // can fail to compile on 1x1 feature maps.
        let channels = input.clone().swap_dims(0, 1).flatten::<2>(1, 3);
        let mean = channels.clone().mean_dim(1);
        let variance = (channels - mean.clone()).square().mean_dim(1);
        let distance = |moment: Tensor<2>, reference: Tensor<1>| {
            let delta = moment.squeeze_dim::<1>(1) - reference.to_device(&input.device());
            // Smooth the norm at a perfect match to keep its gradient finite.
            (delta.square().sum() + 1e-12).sqrt()
        };
        losses.explicit.push(
            distance(mean, bn.running_mean.value()) + distance(variance, bn.running_var.value()),
        );
    });
}

#[cfg(test)]
#[test]
fn matching_uses_channel_population_moments_and_reaches_pixels() {
    let d = burn::tensor::Device::flex().autodiff();
    let bn = burn::nn::BatchNormConfig::new(2).init(&d);
    let x = Tensor::from_floats([[[[1.]], [[-2.]]], [[[3.]], [[2.]]]], &d).require_grad();
    // Mean [2, 0] and variance [1, 4], against running [0, 0] and [1, 1].
    let (_, loss) = with_feature_gradient(|| observe(&bn, &x));
    let loss = loss.unwrap() / WEIGHT;
    assert!((loss.clone().into_scalar::<f32>() - 5.).abs() < 1e-5);
    let grad = x.grad(&loss.backward()).unwrap().into_data();
    assert_eq!(grad.as_slice::<f32>().unwrap(), &[0.5, -2., 0.5, 2.]);
}

#[cfg(test)]
#[test]
#[ignore = "requires a WGPU device with FP64"]
fn wgpu_feature_gradient_matches_flex() {
    use burn::tensor::{DType, Device, TensorData, Tolerance};

    let gpu = crate::default_wgpu_device().0.autodiff();
    if !gpu.supports_dtype(DType::F64) {
        return;
    }
    let cpu = Device::flex().autodiff();
    let tolerance = Tolerance::rel_abs(1e-4, 1e-5);
    for [channels, h, w] in [[4, 32, 16], [5, 7, 7], [8, 1, 1], [256, 2, 2]] {
        let shape = [2, h, w, channels];
        let data = TensorData::new(
            (0..shape.iter().product())
                .map(|i: usize| (i % 37) as f32 * 0.2 - 3.1)
                .collect(),
            shape,
        );
        let nhwc = Tensor::<4>::from_data(data, &gpu).permute([0, 3, 1, 2]);
        let nchw = Tensor::from_data(nhwc.to_data(), &gpu);
        for sample in [nchw, nhwc, Tensor::zeros([2, channels, h, w], &gpu)] {
            let x = sample.require_grad();
            let x_ref = Tensor::from_data(x.to_data(), &cpu).require_grad();
            let bn = burn::nn::BatchNormConfig::new(channels);
            let layer = burn::module::Module::freeze(bn.init(&gpu));
            let (y, actual) = with_feature_gradient(|| {
                super::conv::training::activation::frozen::forward(&layer, &x, true).unwrap()
            });
            assert!(actual.is_none());
            let (_, reference) = with_feature_gradient(|| observe(&bn.init(&cpu), &x_ref));
            // A zero upstream gradient isolates the feature term in the fused backward.
            x.grad(&(y * 0.).sum().backward())
                .unwrap()
                .to_data()
                .assert_approx_eq::<f32>(
                    &x_ref
                        .grad(&reference.unwrap().backward())
                        .unwrap()
                        .to_data(),
                    tolerance,
                );
        }
    }
}
