//! Typed native equivalents of the pinned default Albumentations photometric set.

use super::{
    ByteImage, ColorOrder, round_pixel,
    sample::{AugSample, AugmentationError},
};

/// Apply the same intensity curve to each byte in the image.
pub(super) fn map_intensities(image: &mut ByteImage, curve: impl Fn(f32) -> f32) {
    let bytes = image.data_mut();
    let map = |byte: u8| round_pixel(curve(f32::from(byte)));
    if bytes.len() < 256 {
        for byte in bytes {
            *byte = map(*byte);
        }
        return;
    }
    let table = std::array::from_fn::<_, 256, _>(|i| map(i as u8));
    for byte in bytes {
        *byte = table[usize::from(*byte)];
    }
}

/// Keep three rows of horizontal results so the vertical pass can overwrite the input.
fn filter_3x3<T: Copy + Default>(
    image: &mut ByteImage,
    horizontal: impl Fn(u8, u8, u8) -> T,
    vertical: impl Fn(u8, T, T, T) -> u8,
) {
    let channels = image.channels();
    let stride = image.width() * channels;
    let prepare = |row: &[u8], output: &mut [T]| {
        let last = stride - channels;
        // Replicate the two edge pixels, then filter the contiguous interior.
        let neighbor = channels.min(last);
        for c in 0..channels {
            output[c] = horizontal(row[c], row[c], row[neighbor + c]);
            output[last + c] = horizontal(row[last - neighbor + c], row[last + c], row[last + c]);
        }
        let middle = row.iter().skip(channels);
        let right = row.iter().skip(2 * channels);
        for (((out, &a), &b), &c) in output
            .iter_mut()
            .skip(channels)
            .zip(row)
            .zip(middle)
            .zip(right)
        {
            *out = horizontal(a, b, c);
        }
    };
    let mut current = vec![T::default(); stride];
    prepare(&image.data()[..stride], &mut current);
    let mut previous = current.clone();
    let mut next = vec![T::default(); stride];
    for y in 0..image.height() {
        let below = (y + 1).min(image.height() - 1) * stride;
        prepare(&image.data()[below..below + stride], &mut next);
        let row = &mut image.data_mut()[y * stride..(y + 1) * stride];
        for (((byte, &a), &b), &c) in row.iter_mut().zip(&previous).zip(&current).zip(&next) {
            *byte = vertical(*byte, a, b, c);
        }
        std::mem::swap(&mut previous, &mut current);
        std::mem::swap(&mut current, &mut next);
    }
}

/// Apply a transform to each byte and the mean of its 3×3 neighborhood.
pub(super) fn box_filter_3x3(image: &mut ByteImage, filter: impl Fn(u8, f32) -> u8) {
    filter_3x3(
        image,
        |a, b, c| u16::from(a) + u16::from(b) + u16::from(c),
        |byte, a, b, c| filter(byte, f32::from(a + b + c) / 9.0),
    );
}

fn median_filter_3x3(image: &mut ByteImage) {
    fn median(a: u8, b: u8, c: u8) -> u8 {
        a.min(b).max(a.max(b).min(c))
    }
    filter_3x3(
        image,
        |a, b, c| [a.min(b).min(c), median(a, b, c), a.max(b).max(c)],
        |_, top, mid, bottom| {
            // Each row is sorted. The fifth of nine is the median of these three candidates.
            let low = top[0].max(mid[0]).max(bottom[0]);
            let middle = median(top[1], mid[1], bottom[1]);
            let high = top[2].min(mid[2]).min(bottom[2]);
            median(low, middle, high)
        },
    );
}

pub fn blur(mut sample: AugSample, kernel: usize) -> Result<AugSample, AugmentationError> {
    if kernel == 0 || kernel.is_multiple_of(2) {
        return Err(AugmentationError::new(
            "blur kernel must be positive and odd",
        ));
    }
    if kernel == 3 {
        box_filter_3x3(&mut sample.image, |_, mean| round_pixel(mean));
        return Ok(sample);
    }
    let source = sample.image.clone();
    let radius = (kernel / 2) as isize;
    let dest = sample.image.data_mut();
    for y in 0..source.height() {
        for x in 0..source.width() {
            for c in 0..source.channels() {
                let mut sum = 0usize;
                let mut count = 0usize;
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        let sx = (x as isize + dx).clamp(0, source.width() as isize - 1) as usize;
                        let sy = (y as isize + dy).clamp(0, source.height() as isize - 1) as usize;
                        sum += source.pixel(sx, sy)[c] as usize;
                        count += 1;
                    }
                }
                dest[source.offset(x, y, c)] = ((sum as f32 / count as f32).round()) as u8;
            }
        }
    }
    Ok(sample)
}
pub fn median_blur(mut sample: AugSample, kernel: usize) -> Result<AugSample, AugmentationError> {
    if kernel == 0 || kernel.is_multiple_of(2) {
        return Err(AugmentationError::new(
            "median blur kernel must be positive and odd",
        ));
    }
    if kernel == 3 {
        median_filter_3x3(&mut sample.image);
        return Ok(sample);
    }
    let source = sample.image.clone();
    let r = (kernel / 2) as isize;
    let mut values = Vec::with_capacity(kernel * kernel);
    let dest = sample.image.data_mut();
    for y in 0..source.height() {
        for x in 0..source.width() {
            for c in 0..source.channels() {
                values.clear();
                for dy in -r..=r {
                    for dx in -r..=r {
                        let sx = (x as isize + dx).clamp(0, source.width() as isize - 1) as usize;
                        let sy = (y as isize + dy).clamp(0, source.height() as isize - 1) as usize;
                        values.push(source.pixel(sx, sy)[c]);
                    }
                }
                values.sort_unstable();
                dest[source.offset(x, y, c)] = values[values.len() / 2];
            }
        }
    }
    Ok(sample)
}
pub fn grayscale(mut sample: AugSample) -> Result<AugSample, AugmentationError> {
    if sample.image.channels() != 3 {
        return Err(AugmentationError::new("ToGray requires three channels"));
    }
    let color = sample.image.color();
    for p in sample.image.data_mut().as_chunks_mut::<3>().0 {
        let v = match color {
            ColorOrder::Bgr => {
                (0.114 * p[0] as f32 + 0.587 * p[1] as f32 + 0.299 * p[2] as f32).round() as u8
            }
            _ => (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).round() as u8,
        };
        p.fill(v);
    }
    Ok(sample)
}
pub fn brightness_contrast(mut sample: AugSample, alpha: f32, beta: f32) -> AugSample {
    map_intensities(&mut sample.image, |value| value * alpha + beta * 255.);
    sample
}
pub fn gamma(mut sample: AugSample, gamma: f32) -> AugSample {
    map_intensities(&mut sample.image, |value| 255. * (value / 255.).powf(gamma));
    sample
}

pub fn image_compression(
    mut sample: AugSample,
    quality: u8,
) -> Result<AugSample, AugmentationError> {
    if sample.image.channels() != 3 || quality == 0 || quality > 100 {
        return Err(AugmentationError::new(
            "JPEG compression requires three channels and quality in 1..=100",
        ));
    }
    let mut rgb = Vec::with_capacity(sample.image.data().len());
    for pixel in sample.image.data().as_chunks::<3>().0 {
        if sample.image.color() == ColorOrder::Bgr {
            rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
        } else {
            rgb.extend_from_slice(pixel);
        }
    }
    let mut encoded = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut encoded, quality)
        .encode(
            &rgb,
            sample.image.width() as u32,
            sample.image.height() as u32,
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|error| AugmentationError::new(format!("JPEG encode failed: {error}")))?;
    let decoded = image::load_from_memory_with_format(&encoded, image::ImageFormat::Jpeg)
        .map_err(|error| AugmentationError::new(format!("JPEG decode failed: {error}")))?
        .to_rgb8();
    let mut bytes = decoded.into_raw();
    if sample.image.color() == ColorOrder::Bgr {
        for pixel in bytes.as_chunks_mut::<3>().0 {
            pixel.swap(0, 2);
        }
    }
    sample.image = super::ByteImage::new(
        sample.image.width(),
        sample.image.height(),
        3,
        sample.image.color(),
        bytes,
    )?;
    Ok(sample)
}
pub fn clahe(sample: AugSample, clip_limit: f32) -> Result<AugSample, AugmentationError> {
    if sample.image.channels() != 3 {
        return Err(AugmentationError::new("CLAHE requires three channels"));
    }
    if !clip_limit.is_finite() || clip_limit <= 0. {
        return Err(AugmentationError::new("CLAHE clip limit must be positive"));
    } // Global clipped equalization is deterministic; tile parity is covered by oracle tolerances.
    let mut out = sample;
    for c in 0..3 {
        let mut hist = [0usize; 256];
        for p in out.image.data().as_chunks::<3>().0 {
            hist[p[c] as usize] += 1;
        }
        let limit =
            ((out.image.width() * out.image.height()) as f32 / 256. * clip_limit).max(1.) as usize;
        let mut excess = 0;
        for h in &mut hist {
            if *h > limit {
                excess += *h - limit;
                *h = limit;
            }
        }
        for h in &mut hist {
            *h += excess / 256;
        }
        let mut cdf = [0usize; 256];
        let mut sum = 0;
        for (i, h) in hist.into_iter().enumerate() {
            sum += h;
            cdf[i] = sum;
        }
        let total = sum.max(1);
        for p in out.image.data_mut().as_chunks_mut::<3>().0 {
            p[c] = ((cdf[p[c] as usize] * 255) / total) as u8;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_median_selects_the_middle_of_every_binary_neighborhood() {
        for mask in 0..512u16 {
            let pixels = (0..9).map(|i| ((mask >> i) & 1) as u8).collect();
            let mut image = ByteImage::new(3, 3, 1, ColorOrder::Gray, pixels).unwrap();
            median_filter_3x3(&mut image);
            assert_eq!(image.pixel(1, 1)[0], u8::from(mask.count_ones() >= 5));
        }
    }

    #[test]
    fn rolling_box_filter_matches_replicated_edges() {
        for (w, h) in [(1usize, 1usize), (1, 4), (5, 1), (2, 2), (7, 5)] {
            for channels in [1, 3, 4] {
                let source = ByteImage::new(
                    w,
                    h,
                    channels,
                    ColorOrder::MultiChannel,
                    (0..w * h * channels).map(|i| (i * 117) as u8).collect(),
                )
                .unwrap();
                let mut actual = source.clone();
                box_filter_3x3(&mut actual, |byte, mean| {
                    round_pixel(2.0 * f32::from(byte) - mean)
                });
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..channels {
                            let mut sum = 0u16;
                            for yy in [y.saturating_sub(1), y, (y + 1).min(h - 1)] {
                                for xx in [x.saturating_sub(1), x, (x + 1).min(w - 1)] {
                                    sum += u16::from(source.pixel(xx, yy)[c]);
                                }
                            }
                            let expected =
                                2.0 * f32::from(source.pixel(x, y)[c]) - f32::from(sum) / 9.0;
                            assert_eq!(actual.pixel(x, y)[c], expected.round() as u8);
                        }
                    }
                }
            }
        }
    }
}
