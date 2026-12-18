use burn::tensor::{
    Tensor,
    module::interpolate,
    ops::{CoordinateTransformMode, InterpolateMode, InterpolateOptions},
};

pub(super) fn resize_bilinear_align_corners(x: Tensor<4>, size: [usize; 2]) -> Tensor<4> {
    if x.dims()[2..] == size {
        return x;
    }
    interpolate(
        x,
        InterpolateOptions::new(InterpolateMode::Bilinear {
            coordinate_transform: CoordinateTransformMode::AlignCorners,
        })
        .with_output_size(size),
    )
}

pub(super) fn upsample_nearest(input: Tensor<4>, scale: usize) -> Tensor<4> {
    let [_, _, height, width] = input.dims();
    // Expanding singleton axes gives each source pixel an explicit scale-by-scale
    // sum in backward, even for strided gradients from a channel split.
    #[cfg(feature = "training")]
    if input.device().is_autodiff() {
        let [b, c, h, w] = input.dims();
        return input
            .reshape([b, c, h, 1, w, 1])
            .expand([b, c, h, scale, w, scale])
            .reshape([b, c, h * scale, w * scale]);
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    #[test]
    fn bilinear_resize_interpolates_between_corner_centers() {
        let x = Tensor::<4>::from_data([[[[0., 3.], [6., 9.]]]], &Device::flex());
        let resized = resize_bilinear_align_corners(x, [3, 4]);
        assert_eq!(
            resized.to_data(),
            TensorData::from([[[[0_f32, 1., 2., 3.], [3., 4., 5., 6.], [6., 7., 8., 9.]]]])
        );
    }

    #[cfg(feature = "training")]
    #[test]
    fn fourfold_resize_matches_two_doublings_and_their_gradients() {
        check_fourfold_resize(Device::flex().autodiff());
    }

    #[cfg(feature = "training")]
    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_fourfold_resize_matches_two_doublings_and_their_gradients() {
        check_fourfold_resize(crate::default_wgpu_device().0.autodiff());
    }

    #[cfg(feature = "training")]
    fn check_fourfold_resize(device: Device) {
        let x = Tensor::<4>::from_data(
            TensorData::new((0..30).map(|i| i as f32 - 7.).collect(), [1, 3, 5, 2]),
            &device,
        )
        .permute([0, 3, 1, 2])
        .require_grad();
        let direct = upsample_nearest(x.clone(), 4);
        let expected = interpolate(
            x.clone(),
            InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([12, 20]),
        );
        assert_eq!(direct.to_data(), expected.to_data());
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
        // Test a split like the P4 skip in a 416 px feature pyramid, with
        // independent contributions from the lateral and upsampled branches.
        let input = Tensor::<4>::ones([4, 64, 26, 26], &device).require_grad();
        let up = upsample_nearest_2x(input.clone());
        let other = Tensor::<4>::zeros_like(&up);
        let joined = Tensor::cat(vec![up, other], 1);
        let loss = joined.sum() + input.clone().sum();
        let grad = input.grad(&loss.backward()).unwrap().into_data();
        assert_eq!(grad.as_slice::<f32>().unwrap(), vec![5.0; 4 * 64 * 26 * 26]);
    }
}
