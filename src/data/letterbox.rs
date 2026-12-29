use std::borrow::Cow;

use burn::tensor::{Device, Tensor, TensorData};
use fast_image_resize as fir;
#[cfg(test)]
use image::ImageBuffer;
use image::{DynamicImage, Rgb, RgbImage, imageops};
use rayon::prelude::*;

#[cfg(feature = "gpu")]
mod gpu;

fn rgb8(source: &DynamicImage) -> Cow<'_, RgbImage> {
    match source.as_rgb8() {
        Some(image) => Cow::Borrowed(image),
        None => Cow::Owned(source.to_rgb8()),
    }
}

#[cfg(any(feature = "gpu", test))]
fn dense_gpu_buffers_fit(source: [u32; 2], canvas: [u32; 2], max_page_bytes: u64) -> bool {
    let limit = max_page_bytes.min(u64::from(u32::MAX));
    let pixels = |[w, h]: [u32; 2]| u64::from(w) * u64::from(h);
    !source.contains(&0)
        && !canvas.contains(&0)
        && pixels(source) <= limit / 3
        && pixels(canvas) <= limit / size_of::<[f32; 3]>() as u64
        // The shader computes the half-pixel source coordinate with a 32-bit numerator.
        && source.into_iter().zip(canvas).all(|(input, output)| {
            2 * u64::from(output) - 1 <= u64::from(u32::MAX) / u64::from(input)
        })
}

#[cfg(any(feature = "gpu", test))]
fn resize_opencv_linear(source: &DynamicImage, width: u32, height: u32) -> RgbImage {
    let mut image = RgbImage::new(width, height);
    if width != 0 {
        let sampler = LinearResize::new(source, width, height);
        image
            .as_mut()
            .par_chunks_exact_mut(width as usize * 3)
            .with_min_len(32)
            .enumerate()
            .for_each(|(y, row)| {
                sampler.row(y, |x, rgb| row[3 * x..3 * x + 3].copy_from_slice(&rgb));
            });
    }
    image
}

/// The RGB upload and the planar CPU tensor use exactly the same f64 sampling grid.
struct LinearResize<'a> {
    source: Cow<'a, RgbImage>,
    columns: Vec<(usize, usize, f64)>,
    scale_y: f64,
}

impl<'a> LinearResize<'a> {
    fn new(source: &'a DynamicImage, width: u32, height: u32) -> Self {
        let source = rgb8(source);
        let (sw, sh) = source.dimensions();
        let scale_x = sw as f64 / width as f64;
        let columns = if (sw, sh) == (width, height) {
            Vec::new()
        } else {
            (0..width)
                .map(|x| {
                    let pos = ((x as f64 + 0.5) * scale_x - 0.5).clamp(0.0, sw as f64 - 1.0);
                    let lo = pos as usize;
                    (lo * 3, (lo + 1).min(sw as usize - 1) * 3, pos - lo as f64)
                })
                .collect()
        };
        Self {
            source,
            columns,
            scale_y: sh as f64 / height as f64,
        }
    }

    fn row(&self, y: usize, write: impl FnMut(usize, [u8; 3])) {
        self.row_quantized(y, |v| v.round() as u8, write);
    }

    fn row_quantized(
        &self,
        y: usize,
        quantize: impl Fn(f64) -> u8,
        mut write: impl FnMut(usize, [u8; 3]),
    ) {
        let stride = self.source.width() as usize * 3;
        let bytes = self.source.as_raw();
        if self.columns.is_empty() {
            for (x, &rgb) in bytes[y * stride..][..stride]
                .as_chunks::<3>()
                .0
                .iter()
                .enumerate()
            {
                write(x, rgb);
            }
            return;
        }
        let last = self.source.height() as usize - 1;
        let pos = ((y as f64 + 0.5) * self.scale_y - 0.5).clamp(0.0, last as f64);
        let lo = pos as usize;
        let fy = pos - lo as f64;
        let top = &bytes[lo * stride..][..stride];
        let bottom = &bytes[(lo + 1).min(last) * stride..][..stride];
        for (x, &(a, b, fx)) in self.columns.iter().enumerate() {
            write(
                x,
                std::array::from_fn(|c| {
                    let t = f64::from(top[a + c]) * (1.0 - fx) + f64::from(top[b + c]) * fx;
                    let b = f64::from(bottom[a + c]) * (1.0 - fx) + f64::from(bottom[b + c]) * fx;
                    quantize(t * (1.0 - fy) + b * fy)
                }),
            );
        }
    }
}

/// Resize an RGB8 image with the `fast_image_resize` crate (runtime-dispatched SIMD kernels).
fn resize_fir(
    source: &DynamicImage,
    width: u32,
    height: u32,
    algorithm: fir::ResizeAlg,
) -> RgbImage {
    let mut destination = RgbImage::new(width, height);
    resize_fir_into(source, &mut destination, algorithm);
    destination
}

fn resize_fir_into(
    source: &DynamicImage,
    destination: &mut impl fir::IntoImageViewMut,
    algorithm: fir::ResizeAlg,
) {
    let source = rgb8(source);
    let mut resizer = fir::Resizer::new();
    let options = fir::ResizeOptions::new()
        .resize_alg(algorithm)
        .use_alpha(false);
    resizer
        .resize(source.as_ref(), destination, &options)
        .expect("fir resize of an rgb8 image into a matching buffer");
}

/// An image fitted into the model input canvas without changing its aspect ratio.
pub(crate) struct LetterboxedImage {
    image: DynamicImage,
    scale: f32,
    pad_x: u32,
    pad_y: u32,
    source_width: u32,
    source_height: u32,
}

impl LetterboxedImage {
    /// Match YOLOX's inference transform: resize to fit, anchor at the top-left, and fill unused
    /// pixels with 114. The geometry is retained for mapping detections back to the source image.
    ///
    /// Resizes with `fast_image_resize`'s adaptive-kernel bilinear convolution (runtime-dispatched
    /// SIMD), the counterpart of the `imageops::Triangle` resampling this used before: both apply
    /// an anti-aliased triangle kernel stretched by the downscale factor, and their outputs agree
    /// within +/-1 per channel. Source pixels are converted to RGB8 before resizing, matching the
    /// Ultralytics transform below.
    pub(crate) fn yolox(source: &DynamicImage, size: usize) -> Self {
        let source_width = source.width();
        let source_height = source.height();
        let scale = (size as f32 / source_width as f32).min(size as f32 / source_height as f32);
        let resized_width = (source_width as f32 * scale) as u32;
        let resized_height = (source_height as f32 * scale) as u32;
        let side = size as u32;
        let mut canvas = RgbImage::from_pixel(side, side, Rgb([114; 3]));
        let mut content =
            fir::images::CroppedImageMut::new(&mut canvas, 0, 0, resized_width, resized_height)
                .expect("YOLOX content fits the letterbox");
        resize_fir_into(
            source,
            &mut content,
            fir::ResizeAlg::Convolution(fir::FilterType::Bilinear),
        );

        Self {
            image: DynamicImage::ImageRgb8(canvas),
            scale,
            pad_x: 0,
            pad_y: 0,
            source_width,
            source_height,
        }
    }

    /// Match Ultralytics' single-image rectangular inference letterbox: round the resized
    /// dimensions, reduce padding to the configured stride, center the image, and fill with 114.
    ///
    /// The resize deliberately stays on the hand-rolled cv2-equivalent bilinear sampler:
    /// `fast_image_resize`'s U8 kernels quantize weights more coarsely than cv2 and fall outside
    /// the preprocessing-parity budget of `measures_ultralytics_preprocessing_fixture_parity`,
    /// while its parity-preserving U16 pipeline is slower than this loop.
    #[cfg(test)]
    pub(crate) fn ultralytics(source: &DynamicImage, size: usize, stride: usize) -> Self {
        let (mut prepared, [width, height], [canvas_w, canvas_h]) =
            Self::ultralytics_geometry(source, size, stride);
        let resized = resize_opencv_linear(source, width, height);
        let canvas = if [width, height] == [canvas_w, canvas_h] {
            resized
        } else {
            let mut canvas = ImageBuffer::from_pixel(canvas_w, canvas_h, Rgb([114, 114, 114]));
            imageops::replace(
                &mut canvas,
                &resized,
                prepared.pad_x.into(),
                prepared.pad_y.into(),
            );
            canvas
        };
        prepared.image = DynamicImage::ImageRgb8(canvas);
        prepared
    }

    /// Write rounded RGB samples straight to the NCHW upload and retain the inverse geometry.
    pub(crate) fn ultralytics_tensor(
        source: &DynamicImage,
        size: usize,
        stride: usize,
        device: &Device,
    ) -> (Self, Tensor<4>) {
        Self::prepare_tensor(source, size, stride, device, true)
    }

    /// Preserve the reference resize rounding used by box and mask confidence thresholds.
    pub(crate) fn detection_tensor(
        source: &DynamicImage,
        size: usize,
        device: &Device,
    ) -> (Self, Tensor<4>) {
        Self::prepare_tensor(source, size, 32, device, false)
    }

    fn prepare_tensor(
        source: &DynamicImage,
        size: usize,
        stride: usize,
        device: &Device,
        allow_gpu_resize: bool,
    ) -> (Self, Tensor<4>) {
        let (prepared, [width, height], [canvas_w, canvas_h]) =
            Self::ultralytics_geometry(source, size, stride);
        #[cfg(feature = "gpu")]
        if let Some(input) = gpu::prepare(
            source,
            [width, height],
            [canvas_w, canvas_h],
            [prepared.pad_x, prepared.pad_y],
            device,
            allow_gpu_resize,
        ) {
            return (prepared, input);
        }
        #[cfg(not(feature = "gpu"))]
        let _ = allow_gpu_resize;
        let (canvas_w, canvas_h) = (canvas_w as usize, canvas_h as usize);
        let plane = canvas_w * canvas_h;
        let normalize = matches!(device.as_dispatch(), burn::backend::DispatchDevice::Flex(_))
            && device.settings().float_dtype == burn::tensor::FloatDType::F32;
        // Other backend and dtype combinations must keep their own division rounding.
        static RAW: [f32; 256] = super::rgb_values(1.0);
        let table = if normalize { &super::UNIT_RGB } else { &RAW };
        let mut chw = vec![0.0; 3 * plane];
        if plane != 0 {
            let sampler = LinearResize::new(source, width, height);
            let (left, top) = (prepared.pad_x as usize, prepared.pad_y as usize);
            let end = left + width as usize;
            let (red, rest) = chw.split_at_mut(plane);
            let (green, blue) = rest.split_at_mut(plane);
            (
                red.par_chunks_exact_mut(canvas_w),
                green.par_chunks_exact_mut(canvas_w),
                blue.par_chunks_exact_mut(canvas_w),
            )
                .into_par_iter()
                .with_min_len(32)
                .enumerate()
                .for_each(|(y, (r, g, b))| {
                    if !(top..top + height as usize).contains(&y) {
                        for row in [r, g, b] {
                            row.fill(table[114]);
                        }
                        return;
                    }
                    for row in [&mut *r, &mut *g, &mut *b] {
                        row[..left].fill(table[114]);
                        row[end..].fill(table[114]);
                    }
                    sampler.row(y - top, |x, [rv, gv, bv]| {
                        r[left + x] = table[usize::from(rv)];
                        g[left + x] = table[usize::from(gv)];
                        b[left + x] = table[usize::from(bv)];
                    });
                });
        }
        let input = Tensor::from_data(TensorData::new(chw, [1, 3, canvas_h, canvas_w]), device);
        (prepared, if normalize { input } else { input / 255.0 })
    }

    fn ultralytics_geometry(
        source: &DynamicImage,
        size: usize,
        stride: usize,
    ) -> (Self, [u32; 2], [u32; 2]) {
        let source_width = source.width();
        let source_height = source.height();
        let scale = (size as f32 / source_width as f32).min(size as f32 / source_height as f32);
        // Even a subpixel-wide source needs one sampled column (or row) before padding.
        let fit = |extent: u32| {
            ((extent as f32 * scale).round() as u32)
                .max(u32::from(extent != 0))
                .min(size as u32)
        };
        let [resized_width, resized_height] = [source_width, source_height].map(fit);
        let total_pad_x = (size as u32 - resized_width) % stride as u32;
        let total_pad_y = (size as u32 - resized_height) % stride as u32;
        let pad_x = total_pad_x / 2;
        let pad_y = total_pad_y / 2;
        let canvas_width = resized_width + total_pad_x;
        let canvas_height = resized_height + total_pad_y;

        (
            Self {
                image: DynamicImage::new_rgb8(0, 0),
                scale,
                pad_x,
                pad_y,
                source_width,
                source_height,
            },
            [resized_width, resized_height],
            [canvas_width, canvas_height],
        )
    }

    #[cfg(test)]
    pub(crate) fn image(&self) -> &DynamicImage {
        &self.image
    }

    /// Move the prepared pixels into the backend tensor while retaining source geometry for
    /// postprocessing. The empty replacement does not allocate.
    pub(crate) fn take_image(&mut self) -> DynamicImage {
        std::mem::replace(&mut self.image, DynamicImage::new_rgb8(0, 0))
    }

    /// The letterbox scale (model-input pixels per source pixel) and padding offsets.
    pub(crate) fn letterbox_geometry(&self) -> (f32, f32, f32) {
        (self.scale, self.pad_x as f32, self.pad_y as f32)
    }

    /// The original source-image dimensions.
    pub(crate) fn source_dimensions(&self) -> (u32, u32) {
        (self.source_width, self.source_height)
    }

    pub(crate) fn to_source_box(&self, bbox: [f32; 4]) -> [f32; 4] {
        let map_x = |value: f32| {
            ((value - self.pad_x as f32) / self.scale).clamp(0.0, self.source_width as f32)
        };
        let map_y = |value: f32| {
            ((value - self.pad_y as f32) / self.scale).clamp(0.0, self.source_height as f32)
        };
        [
            map_x(bbox[0]),
            map_y(bbox[1]),
            map_x(bbox[2]),
            map_y(bbox[3]),
        ]
    }
}

/// Prepare RGB bytes with the classifier's training-time image geometry. Graphs consume unit RGB.
pub(crate) fn classify_transform(
    source: &DynamicImage,
    size: usize,
    model: crate::ModelId,
) -> DynamicImage {
    use crate::models::efficientnetv2::EfficientConfig;
    if let crate::ModelId::EfficientNet(config) = model {
        if config.species() {
            let cropped;
            let source = if config == EfficientConfig::SpeciesFull {
                let h = source.height();
                let keep = ((f64::from(h) * 0.7) as u32)
                    .max(h.saturating_sub(400))
                    .max(1);
                let top = (f64::from(h - keep) / 2.0).round_ties_even() as u32;
                cropped = source.crop_imm(0, top, source.width(), keep);
                &cropped
            } else {
                source
            };
            // TorchVision resizes a float tensor without antialiasing, then converts it back to u8.
            let sampler = LinearResize::new(source, size as u32, size as u32);
            let mut out = RgbImage::new(size as u32, size as u32);
            for (y, row) in out.as_mut().chunks_exact_mut(size * 3).enumerate() {
                sampler.row_quantized(
                    y,
                    |v| (v * (255.999 / 255.0)) as u8,
                    |x, rgb| row[x * 3..x * 3 + 3].copy_from_slice(&rgb),
                );
            }
            return DynamicImage::ImageRgb8(out);
        }
        let filter = if config == EfficientConfig::Large {
            fir::FilterType::CatmullRom
        } else {
            fir::FilterType::Bilinear
        };
        return center_crop_transform(source, size, size, filter, true);
    }
    center_crop_transform(source, size, size, fir::FilterType::Bilinear, false)
}

pub(crate) fn embedding_transform(source: &DynamicImage, size: usize) -> DynamicImage {
    center_crop_transform(
        source,
        size * 256 / 224,
        size,
        fir::FilterType::CatmullRom,
        true,
    )
}

fn center_crop_transform(
    source: &DynamicImage,
    resize: usize,
    size: usize,
    filter: fir::FilterType,
    round_center: bool,
) -> DynamicImage {
    let source_width = source.width();
    let source_height = source.height();
    let short = source_width.min(source_height);
    let long = source_width.max(source_height);
    let new_long = (resize as f64 * long as f64 / short as f64) as u32;
    let (resized_width, resized_height) = if source_width <= source_height {
        (resize as u32, new_long)
    } else {
        (new_long, resize as u32)
    };
    let crop = size as u32;
    let center = |n: u32| {
        if round_center {
            (n as f64 * 0.5).round_ties_even() as u32
        } else {
            n / 2
        }
    };
    let left = center(resized_width - crop);
    let top = center(resized_height - crop);
    // A fractional source window can change FIR's coefficient rounding by one byte.
    // Keep its full resize grid and compact the center rows in the same allocation.
    if (source_width, source_height) == (resized_width, resized_height) {
        return DynamicImage::ImageRgb8(
            imageops::crop_imm(rgb8(source).as_ref(), left, top, crop, crop).to_image(),
        );
    }
    let resized = resize_fir(
        source,
        resized_width,
        resized_height,
        fir::ResizeAlg::Convolution(filter),
    );
    if resized_width == crop && resized_height == crop {
        return DynamicImage::ImageRgb8(resized);
    }
    let mut bytes = resized.into_raw();
    let row = crop as usize * 3;
    for y in 0..crop as usize {
        let start = ((y + top as usize) * resized_width as usize + left as usize) * 3;
        bytes.copy_within(start..start + row, y * row);
    }
    bytes.truncate(row * crop as usize);
    DynamicImage::ImageRgb8(
        RgbImage::from_raw(crop, crop, bytes).expect("center crop has three channels"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn speciesnet_crop_and_full_image_use_different_vertical_windows() {
        use crate::{ModelId, models::efficientnetv2::EfficientConfig};
        // 10 -> 7 rows. Python rounds the centered crop offset of 1.5 to 2.
        let image =
            DynamicImage::ImageRgb8(RgbImage::from_fn(4, 10, |_, y| Rgb([20 * y as u8; 3])));
        let project =
            |config| classify_transform(&image, 2, ModelId::EfficientNet(config)).into_rgb8();
        let crop = project(EfficientConfig::SpeciesCrop);
        let full = project(EfficientConfig::SpeciesFull);
        assert_eq!([crop[(0, 0)][0], crop[(1, 1)][0]], [40, 140]);
        assert_eq!([full[(0, 0)][0], full[(1, 1)][0]], [65, 135]);
    }

    #[test]
    fn classification_crop_matches_full_resize() {
        for (w, h) in [
            (665, 26),
            (211, 84),
            (640, 427),
            (107, 193),
            (113, 113),
            (224, 400),
            (1, 21),
            (83, 16),
        ] {
            let image = DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
                Rgb([
                    (x * 17 + y * 3) as u8,
                    (x * 7 + y * 13) as u8,
                    (x ^ y) as u8,
                ])
            }));
            for size in [9_u32, 32, 224] {
                let long = (f64::from(size) * f64::from(w.max(h)) / f64::from(w.min(h))) as u32;
                let (rw, rh) = if w <= h { (size, long) } else { (long, size) };
                let full = resize_fir(
                    &image,
                    rw,
                    rh,
                    fir::ResizeAlg::Convolution(fir::FilterType::Bilinear),
                );
                let expected =
                    imageops::crop_imm(&full, (rw - size) / 2, (rh - size) / 2, size, size)
                        .to_image();
                let actual = classify_transform(&image, size as usize, crate::ModelId::Yolo26NCls)
                    .into_rgb8();
                assert!(expected == actual, "crop differs at {w}x{h} -> {size}");
            }
        }
    }

    #[test]
    fn preserves_aspect_ratio_and_pads_with_yolox_value() {
        let source = DynamicImage::new_rgb8(100, 50);
        let prepared = LetterboxedImage::yolox(&source, 640);
        let image = prepared.image().to_rgb8();

        assert_eq!(image.dimensions(), (640, 640));
        assert_eq!(*image.get_pixel(10, 10), Rgb([0, 0, 0]));
        assert_eq!(*image.get_pixel(10, 500), Rgb([114, 114, 114]));
    }

    #[test]
    fn portrait_yolox_content_respects_the_canvas_row_stride() {
        let source = DynamicImage::ImageRgb8(RgbImage::from_fn(7, 11, |x, y| {
            Rgb([x as u8 * 19, y as u8 * 13, (x + y) as u8])
        }));
        // The existing FP32 scale for 7x11 in a 13px canvas truncates to 8x12.
        let resized = resize_fir(
            &source,
            8,
            12,
            fir::ResizeAlg::Convolution(fir::FilterType::Bilinear),
        );
        let mut expected = RgbImage::from_pixel(13, 13, Rgb([114; 3]));
        imageops::replace(&mut expected, &resized, 0, 0);
        assert_eq!(
            LetterboxedImage::yolox(&source, 13)
                .take_image()
                .into_rgb8(),
            expected
        );
    }

    #[test]
    fn maps_model_boxes_back_to_source_coordinates() {
        let source = DynamicImage::new_rgb8(100, 50);
        let prepared = LetterboxedImage::yolox(&source, 640);
        assert_eq!(
            prepared.to_source_box([64.0, 32.0, 320.0, 256.0]),
            [10.0, 5.0, 50.0, 40.0]
        );
        assert_eq!(
            prepared.to_source_box([0.0, 0.0, 640.0, 640.0]),
            [0.0, 0.0, 100.0, 50.0]
        );
    }

    #[test]
    fn centers_ultralytics_letterbox_and_tracks_padding() {
        let source = DynamicImage::new_rgb8(100, 50);
        let prepared = LetterboxedImage::ultralytics(&source, 640, 32);
        let image = prepared.image().to_rgb8();

        assert_eq!(image.dimensions(), (640, 320));
        assert_eq!(*image.get_pixel(10, 10), Rgb([0, 0, 0]));
        assert_eq!(
            prepared.to_source_box([64.0, 32.0, 320.0, 256.0]),
            [10.0, 5.0, 50.0, 40.0]
        );
    }

    #[test]
    fn dense_gpu_buffer_limit_includes_source_and_padded_canvas() {
        assert!(dense_gpu_buffers_fit([4, 3], [3, 4], 144));
        assert!(dense_gpu_buffers_fit([4, 3], [1, 1], 36));
        assert!(!dense_gpu_buffers_fit([4, 3], [1, 1], 35));
        assert!(!dense_gpu_buffers_fit([2, 2], [4, 3], 143));
        assert!(!dense_gpu_buffers_fit([0, 3], [2, 2], 144));
        assert!(!dense_gpu_buffers_fit([2, 2], [3, 0], 144));
        assert!(dense_gpu_buffers_fit([6000, 4000], [768, 512], 256 << 20));
        assert!(!dense_gpu_buffers_fit([10000; 2], [768; 2], 256 << 20));
        assert!(!dense_gpu_buffers_fit([u32::MAX; 2], [1, 1], u64::MAX));
        assert!(!dense_gpu_buffers_fit([1 << 22, 1], [1024, 1], u64::MAX));
    }

    #[test]
    fn dense_input_matches_letterboxed_rgb_and_source_geometry() {
        let device = Device::flex();
        for (width, height, size) in [
            (31, 17, 40),
            (17, 31, 16),
            (32, 24, 32),
            (32, 32, 32),
            (1, 257, 33),
            (257, 1, 33),
            (1, 257, 32),
            (257, 1, 32),
        ] {
            let source = DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
                Rgb([
                    (3 * x + 7 * y) as u8,
                    (11 * x + y) as u8,
                    (x + 17 * y) as u8,
                ])
            }));
            for image in [&source, &source.grayscale()] {
                let mut expected = LetterboxedImage::ultralytics(image, size, 8);
                let (actual, input) = LetterboxedImage::ultralytics_tensor(image, size, 8, &device);
                assert!(input.dims()[2..].iter().all(|&dimension| dimension > 0));
                assert_eq!(actual.letterbox_geometry(), expected.letterbox_geometry());
                assert_eq!(actual.source_dimensions(), expected.source_dimensions());
                let reference =
                    crate::image_to_tensor(expected.take_image(), &device).unsqueeze::<4>() / 255.0;
                assert_eq!(input.into_data(), reference.into_data());
            }
        }
    }

    #[test]
    fn keeps_one_source_pixel_across_an_extremely_thin_letterbox() {
        let color = Rgb([33, 66, 99]);
        for (width, height) in [(1, 257), (257, 1)] {
            let source = DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, color));
            let prepared = LetterboxedImage::ultralytics(&source, 32, 32);
            let canvas = prepared.image().as_rgb8().unwrap();
            assert_eq!(canvas.dimensions(), (32, 32));
            assert_eq!(canvas.pixels().filter(|pixel| **pixel == color).count(), 32);
        }
    }

    #[test]
    fn identity_resize_ignores_trailing_image_storage() {
        let visible = vec![51; 2 * 3 * 3];
        let mut backing = visible.clone();
        backing.extend_from_slice(&[199; 2 * 3]);
        let image = DynamicImage::ImageRgb8(RgbImage::from_raw(2, 3, backing).unwrap());
        assert_eq!(resize_opencv_linear(&image, 2, 3).into_raw(), visible);
        let (_, actual) = LetterboxedImage::detection_tensor(&image, 3, &Device::flex());
        let packed = DynamicImage::ImageRgb8(RgbImage::from_raw(2, 3, visible).unwrap());
        let (_, expected) = LetterboxedImage::detection_tensor(&packed, 3, &Device::flex());
        assert_eq!(actual.into_data(), expected.into_data());
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a WGPU adapter"]
    fn wgpu_detection_input_matches_original_normalization() {
        let device = crate::default_wgpu_device().0;
        for (w, h, size) in [(31, 32, 32), (32, 31, 32), (37, 21, 64)] {
            let image = DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
                let v = (y * w + x) as u8;
                Rgb([v, v.wrapping_mul(3), 255 - v])
            }));
            let mut reference = LetterboxedImage::ultralytics(&image, size, 32);
            let expected =
                crate::image_to_tensor(reference.take_image(), &device).unsqueeze::<4>() / 255.0;
            let (_, actual) = LetterboxedImage::detection_tensor(&image, size, &device);
            assert_eq!(actual.dims(), expected.dims());
            let actual = actual.into_data().try_into_vec::<f32>().unwrap();
            let expected = expected.into_data().try_into_vec::<f32>().unwrap();
            if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                panic!(
                    "{w}x{h} at {size}, channel offset {i}: expected {:08x}, got {:08x}",
                    expected[i].to_bits(),
                    actual[i].to_bits()
                );
            }
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a WGPU adapter"]
    fn wgpu_dense_input_pixel_parity() {
        let (device, adapter) = crate::default_wgpu_device();
        let check = |source: &DynamicImage, size| {
            let mut reference = LetterboxedImage::ultralytics(source, size, 32);
            let expected = reference.take_image().into_rgb8();
            let (geometry, input) = LetterboxedImage::ultralytics_tensor(source, size, 32, &device);
            assert_eq!(
                geometry.letterbox_geometry(),
                reference.letterbox_geometry()
            );
            assert_eq!(
                input.dims(),
                [1, 3, expected.height() as usize, expected.width() as usize]
            );
            let actual = input.into_data();
            let values = actual.as_slice::<f32>().unwrap();
            let plane = expected.width() as usize * expected.height() as usize;
            let mut differing = 0;
            for (i, pixel) in expected.pixels().enumerate() {
                for (channel, &byte) in pixel.0.iter().enumerate() {
                    let value = values[channel * plane + i];
                    assert!((0.0..=1.0).contains(&value));
                    let diff = ((value * 255.0).round() as u8).abs_diff(byte);
                    assert!(diff <= 1, "pixel {i} channel {channel}: error {diff}");
                    differing += usize::from(diff != 0);
                }
            }
            eprintln!(
                "{adapter} {}x{} at {size}: {differing}/{} channel values differ",
                source.width(),
                source.height(),
                values.len()
            );
        };
        for (width, height) in [(47, 81), (81, 47), (32, 32), (1, 257), (257, 1)] {
            let source = DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
                Rgb([
                    (17 * x + 7 * y) as u8,
                    (11 * x + 19 * y) as u8,
                    (31 * x + 5 * y) as u8,
                ])
            }));
            for size in [32, 33, 128] {
                check(&source, size);
            }
            if (width, height) == (47, 81) {
                check(&source.grayscale(), 32);
                check(&DynamicImage::ImageRgba8(source.to_rgba8()), 33);
            }
        }
        if let Some(dir) = std::env::var_os("MONTGOMERY_DENSE_PARITY_IMAGES") {
            let mut count = 0;
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
                {
                    let source = image::open(path).unwrap();
                    for size in [768, 1024] {
                        check(&source, size);
                    }
                    count += 1;
                }
            }
            assert!(count > 0, "no PNG images in MONTGOMERY_DENSE_PARITY_IMAGES");
        }
    }

    #[test]
    #[ignore]
    fn measures_ultralytics_preprocessing_fixture_parity() {
        let source = image::open("docs/dog_bike_man.jpg").unwrap();
        let expected_source = image::open(".montgomery-local/yolov3-tinyu-source-reference.png")
            .expect("generate the reference with tools/export_ultralytics_fixtures.py")
            .to_rgb8();
        let actual_source = source.to_rgb8();
        let source_total_error: u64 = actual_source
            .as_raw()
            .iter()
            .zip(expected_source.as_raw())
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        let source_mean_error = source_total_error as f64 / actual_source.as_raw().len() as f64;
        eprintln!("source decoder parity: mean_abs_error={source_mean_error:.6}");
        assert!(source_mean_error <= 0.01);
        let actual = LetterboxedImage::ultralytics(&source, 640, 32)
            .image()
            .to_rgb8();
        actual
            .save("target/yolov3-tinyu-preprocessed-rust.png")
            .unwrap();
        let expected = image::open(".montgomery-local/yolov3-tinyu-preprocessed-reference.png")
            .expect("generate the reference with tools/export_ultralytics_fixtures.py")
            .to_rgb8();
        assert_eq!(actual.dimensions(), expected.dimensions());

        let (total_error, max_error, differing) = actual
            .as_raw()
            .iter()
            .zip(expected.as_raw())
            .fold((0_u64, 0_u8, 0_usize), |(sum, max, count), (a, b)| {
                let error = a.abs_diff(*b);
                (
                    sum + u64::from(error),
                    max.max(error),
                    count + usize::from(error != 0),
                )
            });
        let values = actual.as_raw().len();
        let mean_error = total_error as f64 / values as f64;
        eprintln!(
            "preprocessing parity: mean_abs_error={mean_error:.6}, max_abs_error={max_error}, differing={differing}/{values}"
        );
        assert!(mean_error <= 0.11);
        assert!(max_error <= 2);
    }

    /// Ignored microbenchmark for the letterbox preprocessing cost (release mode):
    /// `cargo test --release measures_letterbox_resize_cost -- --ignored --nocapture`
    ///
    /// Times JPEG decoding, both letterbox constructors, and the raw scalers on the reference
    /// image plus two generated synthetic images under `target/`. It keeps the scaler candidates
    /// measurable: the Ultralytics transform stays on the hand-rolled cv2-linear sampler while the
    /// YOLOX transform uses `fast_image_resize`, so the bench times the production constructors,
    /// the rejected fir candidates, and the previous imageops Triangle scaler, diffs their
    /// canvases, and writes the reference-image canvases to `target/` for cv2.resize comparison.
    #[test]
    #[ignore]
    fn measures_letterbox_resize_cost() {
        write_synthetic_bench_image("target/letterbox-bench-1920x1080.jpg", 1920, 1080);
        write_synthetic_bench_image("target/letterbox-bench-3840x2160.jpg", 3840, 2160);
        let sources = [
            "docs/dog_bike_man.jpg",
            "target/letterbox-bench-1920x1080.jpg",
            "target/letterbox-bench-3840x2160.jpg",
        ];

        for path in sources {
            let decode_ms = median_ms(|| image::open(path).unwrap(), 3, 10);
            let source = image::open(path).unwrap();
            let (scale, resized_width, resized_height) = ultralytics_geometry(&source, 640);
            eprintln!(
                "{path}: {}x{} -> ultralytics {resized_width}x{resized_height} (scale {scale:.4})",
                source.width(),
                source.height()
            );
            eprintln!("  decode: {decode_ms:.3} ms");

            let ultralytics_ms =
                median_ms(|| LetterboxedImage::ultralytics(&source, 640, 32), 3, 10);
            let ultralytics_fir_ms = median_ms(|| fir_ultralytics_canvas(&source, 640, 32), 3, 10);
            let yolox_ms = median_ms(|| LetterboxedImage::yolox(&source, 640), 3, 10);
            let yolox_triangle_ms = median_ms(|| triangle_yolox_canvas(&source, 640), 3, 10);
            let ultralytics_fir_u16_ms =
                median_ms(|| fir_u16_ultralytics_canvas(&source, 640, 32), 3, 10);

            let opencv_linear_ms = median_ms(
                || resize_opencv_linear(&source, resized_width, resized_height),
                3,
                10,
            );
            let fir_interpolation_ms = median_ms(
                || {
                    resize_fir(
                        &source,
                        resized_width,
                        resized_height,
                        fir::ResizeAlg::Interpolation(fir::FilterType::Bilinear),
                    )
                },
                3,
                10,
            );
            let triangle_dimensions = yolox_scaled_dimensions(&source, 640);
            let triangle_ms = median_ms(
                || {
                    source.resize_exact(
                        triangle_dimensions.0,
                        triangle_dimensions.1,
                        imageops::FilterType::Triangle,
                    )
                },
                3,
                10,
            );
            let fir_convolution_ms = median_ms(
                || {
                    let (width, height) = yolox_scaled_dimensions(&source, 640);
                    resize_fir(
                        &source,
                        width,
                        height,
                        fir::ResizeAlg::Convolution(fir::FilterType::Bilinear),
                    )
                },
                3,
                10,
            );

            eprintln!(
                "  ultralytics letterbox: current {ultralytics_ms:.3} ms, fir {ultralytics_fir_ms:.3} ms, fir-u16 {ultralytics_fir_u16_ms:.3} ms"
            );
            eprintln!(
                "  yolox letterbox:       fir {yolox_ms:.3} ms, previous-triangle {yolox_triangle_ms:.3} ms"
            );
            eprintln!(
                "  resize only:           opencv-linear {opencv_linear_ms:.3} ms, fir-interp {fir_interpolation_ms:.3} ms, triangle {triangle_ms:.3} ms, fir-conv {fir_convolution_ms:.3} ms"
            );

            let current = LetterboxedImage::ultralytics(&source, 640, 32)
                .image()
                .to_rgb8();
            let fir_canvas = fir_ultralytics_canvas(&source, 640, 32);
            let (max, mean, fraction) = diff_stats(&fir_canvas, &current);
            eprintln!(
                "  fir vs current ultralytics canvas: max={max} mean={mean:.4} differing={fraction:.5}"
            );
            let current_yolox = LetterboxedImage::yolox(&source, 640).image().to_rgb8();
            let triangle_canvas_yolox = triangle_yolox_canvas(&source, 640);
            let (max, mean, fraction) = diff_stats(&current_yolox, &triangle_canvas_yolox);
            eprintln!(
                "  fir vs previous-triangle yolox canvas: max={max} mean={mean:.4} differing={fraction:.5}"
            );

            if path == "docs/dog_bike_man.jpg" {
                source
                    .to_rgb8()
                    .save("target/letterbox-bench-source.png")
                    .unwrap();
                current
                    .save("target/letterbox-bench-ultralytics-current.png")
                    .unwrap();
                fir_canvas
                    .save("target/letterbox-bench-ultralytics-fir.png")
                    .unwrap();
                current_yolox
                    .save("target/letterbox-bench-yolox-current.png")
                    .unwrap();
                triangle_canvas_yolox
                    .save("target/letterbox-bench-yolox-fir.png")
                    .unwrap();

                let fir_u16_canvas = fir_u16_ultralytics_canvas(&source, 640, 32);
                let (max, mean, fraction) = diff_stats(&fir_u16_canvas, &current);
                eprintln!(
                    "  fir-u16 vs current ultralytics canvas: max={max} mean={mean:.4} differing={fraction:.5}"
                );

                let fixture_path = ".montgomery-local/yolov3-tinyu-preprocessed-reference.png";
                if std::path::Path::new(fixture_path).exists() {
                    let fixture = image::open(fixture_path).unwrap().to_rgb8();
                    for (name, canvas) in [
                        ("current", &current),
                        ("fir-u8", &fir_canvas),
                        ("fir-u16", &fir_u16_canvas),
                    ] {
                        let (max, mean, fraction) = diff_stats(canvas, &fixture);
                        eprintln!(
                            "  fixture parity {name}: max={max} mean={mean:.4} differing={fraction:.5}"
                        );
                    }
                }
            }
        }
    }

    /// Evaluation candidate: resize through fir's U16x3 pixel type for higher fixed-point
    /// precision, widening u8 components by *257 and narrowing with round(value / 257).
    fn resize_fir_u16(
        source: &DynamicImage,
        width: u32,
        height: u32,
        algorithm: fir::ResizeAlg,
    ) -> RgbImage {
        let source = source.to_rgb8();
        let widened: Vec<u16> = source
            .as_raw()
            .iter()
            .map(|&byte| u16::from(byte) * 257)
            .collect();
        // A native-endian view of the u16 buffer is what fir's byte-slice constructors expect.
        let widened_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(widened.as_ptr().cast::<u8>(), widened.len() * 2) };
        let source_image = fir::images::ImageRef::new(
            source.width(),
            source.height(),
            widened_bytes,
            fir::PixelType::U16x3,
        )
        .expect("widened rgb8 buffer matches U16x3");
        let mut destination = fir::images::Image::new(width, height, fir::PixelType::U16x3);
        let mut resizer = fir::Resizer::new();
        let options = fir::ResizeOptions::new()
            .resize_alg(algorithm)
            .use_alpha(false);
        resizer
            .resize(&source_image, &mut destination, &options)
            .expect("fir u16 resize into a matching buffer");
        let wide_bytes = destination.into_vec();
        let narrowed: Vec<u8> = wide_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let value = u16::from_ne_bytes([pair[0], pair[1]]);
                ((((value as u32 * 2 + 257) / 514) as usize).min(255)) as u8
            })
            .collect();
        ImageBuffer::from_raw(width, height, narrowed).expect("narrowed fir destination buffer")
    }

    fn write_synthetic_bench_image(path: &str, width: u32, height: u32) {
        if std::path::Path::new(path).exists() {
            return;
        }
        let image = ImageBuffer::from_fn(width, height, |x, y| {
            let fx = x as f32 / width as f32;
            let fy = y as f32 / height as f32;
            let wave = ((fx * 60.0).sin() * (fy * 45.0).cos() * 0.5 + 0.5) * 255.0;
            let checker = if (x / 16 + y / 16) % 2 == 0 {
                45.0
            } else {
                210.0
            };
            Rgb([
                (fx * 255.0) as u8,
                wave as u8,
                ((wave * 0.5 + checker * 0.5).min(255.0)) as u8,
            ])
        });
        image.save(path).unwrap();
    }

    fn median_ms<T>(mut operation: impl FnMut() -> T, warmups: usize, iterations: usize) -> f64 {
        for _ in 0..warmups {
            operation();
        }
        let mut samples = Vec::with_capacity(iterations);
        for _ in 0..iterations {
            let started = Instant::now();
            operation();
            samples.push(started.elapsed().as_secs_f64() * 1e3);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[iterations / 2]
    }

    fn diff_stats(actual: &RgbImage, expected: &RgbImage) -> (u8, f64, f64) {
        assert_eq!(actual.dimensions(), expected.dimensions());
        let (total, max, differing) = actual.as_raw().iter().zip(expected.as_raw()).fold(
            (0_u64, 0_u8, 0_usize),
            |(sum, max, count), (a, b)| {
                let error = a.abs_diff(*b);
                (
                    sum + u64::from(error),
                    max.max(error),
                    count + usize::from(error != 0),
                )
            },
        );
        let values = actual.as_raw().len() as f64;
        (max, total as f64 / values, differing as f64 / values)
    }

    fn ultralytics_geometry(source: &DynamicImage, size: usize) -> (f32, u32, u32) {
        let scale = (size as f32 / source.width() as f32).min(size as f32 / source.height() as f32);
        (
            scale,
            (source.width() as f32 * scale).round() as u32,
            (source.height() as f32 * scale).round() as u32,
        )
    }

    fn yolox_scaled_dimensions(source: &DynamicImage, size: usize) -> (u32, u32) {
        let scale = (size as f32 / source.width() as f32).min(size as f32 / source.height() as f32);
        (
            (source.width() as f32 * scale) as u32,
            (source.height() as f32 * scale) as u32,
        )
    }

    /// The ultralytics letterbox implemented on top of `fast_image_resize` with the fixed-kernel
    /// (OpenCV-like) bilinear algorithm; identical stride geometry and 114 fill.
    fn fir_ultralytics_canvas(source: &DynamicImage, size: usize, stride: usize) -> RgbImage {
        let (_, resized_width, resized_height) = ultralytics_geometry(source, size);
        let resized = resize_fir(
            source,
            resized_width,
            resized_height,
            fir::ResizeAlg::Interpolation(fir::FilterType::Bilinear),
        );
        let total_pad_x = (size as u32 - resized_width) % stride as u32;
        let total_pad_y = (size as u32 - resized_height) % stride as u32;
        let mut canvas = ImageBuffer::from_pixel(
            resized_width + total_pad_x,
            resized_height + total_pad_y,
            Rgb([114, 114, 114]),
        );
        imageops::replace(
            &mut canvas,
            &resized,
            (total_pad_x / 2).into(),
            (total_pad_y / 2).into(),
        );
        canvas
    }

    /// The ultralytics letterbox on top of fir's higher-precision U16x3 pipeline; identical
    /// stride geometry and 114 fill.
    fn fir_u16_ultralytics_canvas(source: &DynamicImage, size: usize, stride: usize) -> RgbImage {
        let (_, resized_width, resized_height) = ultralytics_geometry(source, size);
        let resized = resize_fir_u16(
            source,
            resized_width,
            resized_height,
            fir::ResizeAlg::Interpolation(fir::FilterType::Bilinear),
        );
        let total_pad_x = (size as u32 - resized_width) % stride as u32;
        let total_pad_y = (size as u32 - resized_height) % stride as u32;
        let mut canvas = ImageBuffer::from_pixel(
            resized_width + total_pad_x,
            resized_height + total_pad_y,
            Rgb([114, 114, 114]),
        );
        imageops::replace(
            &mut canvas,
            &resized,
            (total_pad_x / 2).into(),
            (total_pad_y / 2).into(),
        );
        canvas
    }

    /// The previous yolox letterbox (the `image` crate's anti-aliased Triangle resampling), kept
    /// as the A/B reference for the adopted `fast_image_resize` implementation.
    fn triangle_yolox_canvas(source: &DynamicImage, size: usize) -> RgbImage {
        let (resized_width, resized_height) = yolox_scaled_dimensions(source, size);
        let resized = source.resize_exact(
            resized_width,
            resized_height,
            imageops::FilterType::Triangle,
        );
        let mut canvas = ImageBuffer::from_pixel(size as u32, size as u32, Rgb([114, 114, 114]));
        imageops::replace(&mut canvas, &resized.to_rgb8(), 0, 0);
        canvas
    }
}
