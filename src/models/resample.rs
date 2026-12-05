use burn::tensor::{
    Tensor,
    module::interpolate,
    ops::{InterpolateMode, InterpolateOptions},
};

pub(super) fn upsample_nearest(input: Tensor<4>, scale: usize) -> Tensor<4> {
    let [_, _, height, width] = input.dims();
    interpolate(
        input,
        InterpolateOptions::new(InterpolateMode::Nearest)
            .with_output_size([height * scale, width * scale]),
    )
}

/// Double each spatial dimension with nearest-neighbor sampling.
pub fn upsample_nearest_2x(input: Tensor<4>) -> Tensor<4> {
    upsample_nearest(input, 2)
}

#[cfg(all(test, feature = "training"))]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    #[test]
    fn fourfold_resize_matches_two_doublings_and_their_gradients() {
        check_fourfold_resize(Device::flex().autodiff());
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_fourfold_resize_matches_two_doublings_and_their_gradients() {
        check_fourfold_resize(crate::default_wgpu_device().0.autodiff());
    }

    fn check_fourfold_resize(device: Device) {
        let x = Tensor::<4>::from_data(
            TensorData::new((0..30).map(|i| i as f32 - 7.).collect(), [1, 3, 5, 2]),
            &device,
        )
        .permute([0, 3, 1, 2])
        .require_grad();
        let direct = upsample_nearest(x.clone(), 4);
        let repeated = upsample_nearest_2x(upsample_nearest_2x(x.clone()));
        assert_eq!(direct.to_data(), repeated.to_data());
        let dy = Tensor::<4>::from_data(
            TensorData::new(
                (0..480).map(|i| (i % 19) as f32 - 9.).collect(),
                [1, 2, 12, 20],
            ),
            &device,
        );
        let grad = (direct * dy.clone()).sum().backward();
        let reference = (repeated * dy).sum().backward();
        assert_eq!(
            x.grad(&grad).unwrap().to_data(),
            x.grad(&reference).unwrap().to_data()
        );
    }
}
