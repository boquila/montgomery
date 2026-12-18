//! Lower padded 3x3 filters to a Flex pointwise convolution on a single image.
use burn::tensor::{DType, TensorData, module::conv2d, ops::ConvOptions};
use burn::{
    nn::{PaddingConfig2d, conv::Conv2d},
    tensor::Tensor,
};
use burn_flex::Flex;
use rayon::prelude::*;

pub(super) fn convolution(conv: &Conv2d, input: &Tensor<4>) -> Option<Tensor<4>> {
    let [batch, channels, h, w] = input.dims();
    let [stride, sx] = conv.stride;
    if batch != 1
        || channels == 0
        || conv.kernel_size != [3, 3]
        || conv.groups != 1
        || !matches!(conv.padding, PaddingConfig2d::Explicit(1, 1, 1, 1))
        || conv.dilation != [1, 1]
        || !matches!(stride, 1 | 2)
        || stride != sx
        || h < 3
        || w < 3
        || input.dtype() != DType::F32
        || input.device().is_autodiff()
    {
        return None;
    }
    let oh = h.div_ceil(stride);
    let ow = w.div_ceil(stride);
    let size = oh * ow;
    let rows = channels * 9;
    if size > (4 << 20) / rows {
        return None;
    }
    let x = input.clone().try_into_primitive::<Flex>().ok()?;
    let (start, end) = x.layout().contiguous_offsets()?;
    let data = &x.storage::<f32>()[start..end];
    let mut col = vec![0.; rows * size];
    col.par_chunks_mut(size)
        .with_min_len((8192 / size).max(1))
        .enumerate()
        .for_each(|(i, patch)| {
            let c = i / 9;
            let ky = i / 3 % 3;
            let kx = i % 3;
            let plane = &data[c * h * w..][..h * w];
            if stride == 1 {
                // Copy complete planes, then zero any pixels that crossed a row boundary.
                let n = (h - ky.abs_diff(1)) * w;
                let source = &plane[ky.saturating_sub(1) * w..][..n];
                let dest = &mut patch[1usize.saturating_sub(ky) * w..][..n];
                match kx {
                    0 => {
                        dest[1..].copy_from_slice(&source[..n - 1]);
                        for r in dest.chunks_exact_mut(w) {
                            r[0] = 0.;
                        }
                    }
                    1 => dest.copy_from_slice(source),
                    _ => {
                        dest[..n - 1].copy_from_slice(&source[1..]);
                        for r in dest.chunks_exact_mut(w) {
                            r[w - 1] = 0.;
                        }
                    }
                }
            } else {
                for (y, r) in patch.chunks_exact_mut(ow).enumerate() {
                    let sy = (2 * y + ky).wrapping_sub(1);
                    if sy >= h {
                        continue;
                    }
                    let line = &plane[sy * w..][..w];
                    let src = &line[kx.abs_diff(1)..];
                    let dst = &mut r[usize::from(kx == 0)..];
                    for (out, &pixel) in dst.iter_mut().zip(src.iter().step_by(2)) {
                        *out = pixel;
                    }
                }
            }
        });
    let patches = Tensor::from_data(TensorData::new(col, [1, rows, oh, ow]), &input.device());
    let weight = conv.weight.val();
    let outputs = weight.dims()[0];
    Some(conv2d(
        patches,
        weight.reshape([outputs, rows, 1, 1]),
        conv.bias.as_ref().map(|b| b.val()),
        ConvOptions::new([1, 1], [0, 0], [1, 1], 1),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{
        nn::conv::Conv2dConfig,
        tensor::{Device, Tolerance},
    };
    #[test]
    fn padded_filters_match_native_on_rectangles_and_offset_views() {
        let device = Device::flex();
        for [c, h, w] in [[3, 7, 9], [8, 6, 9], [16, 7, 8], [16, 20, 24]] {
            let input = Tensor::<4>::from_data(
                TensorData::new(
                    (0..2 * c * h * w)
                        .map(|i| (i % 113) as f32 / 64. - 1.)
                        .collect(),
                    [2, c, h, w],
                ),
                &device,
            );
            for stride in [1, 2] {
                let conv = Conv2dConfig::new([c, 16], [3, 3])
                    .with_stride([stride; 2])
                    .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                    .init(&device);
                assert!(convolution(&conv, &input).is_none());
                let x = input.clone().slice_dim(0, 1..2);
                assert!(convolution(&conv, &x.clone().swap_dims(2, 3)).is_none());
                let actual = convolution(&conv, &x).unwrap();
                actual.into_data().assert_approx_eq::<f32>(
                    &conv.forward(x).into_data(),
                    Tolerance::rel_abs(1e-5, 1e-5),
                );
            }
        }
    }
}
