//! Collect the differentiable DeepInversion feature loss during one frozen forward pass.
use std::cell::RefCell;

use burn::{nn::BatchNorm, tensor::Tensor};

// Graph construction is synchronous on the calling thread, even when GPU execution is deferred.
// Scope the accumulator to that thread so unrelated models never retain activation graphs.
thread_local! {
    static FEATURES: RefCell<Option<Vec<Tensor<1>>>> = const { RefCell::new(None) };
}

pub(crate) fn with_feature_loss<T>(forward: impl FnOnce() -> T) -> (T, Tensor<1>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FEATURES.take();
        }
    }
    FEATURES.with_borrow_mut(|slot| {
        assert!(slot.is_none(), "nested inversion forward");
        *slot = Some(Vec::new());
    });
    let _reset = Reset;
    let output = forward();
    let losses = FEATURES.take().unwrap();
    assert!(
        !losses.is_empty(),
        "inversion requires unfused BatchNorm layers"
    );
    (output, Tensor::cat(losses, 0).sum())
}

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
        losses.push(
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
    let (_, loss) = with_feature_loss(|| observe(&bn, &x));
    assert!((loss.clone().into_scalar::<f32>() - 5.).abs() < 1e-5);
    let grad = x.grad(&loss.backward()).unwrap().into_data();
    assert_eq!(grad.as_slice::<f32>().unwrap(), &[0.5, -2., 0.5, 2.]);
}
