use serde::{Deserialize, Serialize};
use std::{error::Error, fmt, sync::Arc};

use super::Instances;
use super::{BBox, BoxFormat, Interpolation, resize};
use crate::training::data::{SegmentationSource, VisionSample};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ColorOrder {
    Bgr,
    Rgb,
    Gray,
    MultiChannel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByteImage {
    width: usize,
    height: usize,
    channels: usize,
    color: ColorOrder,
    data: Arc<Vec<u8>>,
}

impl ByteImage {
    pub fn new(
        width: usize,
        height: usize,
        channels: usize,
        color: ColorOrder,
        data: Vec<u8>,
    ) -> Result<Self, AugmentationError> {
        if width == 0 || height == 0 || channels == 0 {
            return Err(AugmentationError::new(
                "image dimensions and channels must be positive",
            ));
        }
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(channels))
            .ok_or_else(|| AugmentationError::new("image dimensions overflow"))?;
        if data.len() != expected {
            return Err(AugmentationError::new(format!(
                "image buffer has {} bytes, expected {expected}",
                data.len()
            )));
        }
        if matches!(color, ColorOrder::Bgr | ColorOrder::Rgb) && channels != 3 {
            return Err(AugmentationError::new(
                "BGR/RGB images must have three channels",
            ));
        }
        if color == ColorOrder::Gray && channels != 1 {
            return Err(AugmentationError::new("gray images must have one channel"));
        }
        Ok(Self {
            width,
            height,
            channels,
            color,
            data: Arc::new(data),
        })
    }

    pub fn filled(
        width: usize,
        height: usize,
        channels: usize,
        color: ColorOrder,
        value: u8,
    ) -> Self {
        Self::new(
            width,
            height,
            channels,
            color,
            vec![value; width * height * channels],
        )
        .expect("positive internal image shape")
    }

    pub fn width(&self) -> usize {
        self.width
    }
    pub fn height(&self) -> usize {
        self.height
    }
    pub fn channels(&self) -> usize {
        self.channels
    }
    pub fn color(&self) -> ColorOrder {
        self.color
    }
    pub fn set_color(&mut self, color: ColorOrder) {
        self.color = color;
    }
    pub fn data(&self) -> &[u8] {
        &self.data
    }
    pub fn data_mut(&mut self) -> &mut [u8] {
        Arc::make_mut(&mut self.data).as_mut_slice()
    }
    pub(super) fn into_data(self) -> Vec<u8> {
        Arc::unwrap_or_clone(self.data)
    }
    pub fn offset(&self, x: usize, y: usize, channel: usize) -> usize {
        (y * self.width + x) * self.channels + channel
    }
    pub fn pixel(&self, x: usize, y: usize) -> &[u8] {
        let start = self.offset(x, y, 0);
        &self.data[start..start + self.channels]
    }
    pub fn pixel_mut(&mut self, x: usize, y: usize) -> &mut [u8] {
        let start = self.offset(x, y, 0);
        let end = start + self.channels;
        &mut self.data_mut()[start..end]
    }

    pub(super) fn flip_horizontal(&mut self) {
        let channels = self.channels;
        let width = self.width;
        for row in self.data_mut().chunks_exact_mut(width * channels) {
            match channels {
                1 => row.reverse(),
                3 => row.as_chunks_mut::<3>().0.reverse(),
                channels => {
                    let (left, right) = row.split_at_mut(width / 2 * channels);
                    for (a, b) in left
                        .chunks_exact_mut(channels)
                        .zip(right.rchunks_exact_mut(channels))
                    {
                        a.swap_with_slice(b);
                    }
                }
            }
        }
    }

    pub(super) fn flip_vertical(&mut self) {
        let stride = self.width * self.channels;
        let height = self.height;
        let pixels = self.data_mut();
        let (top, bottom) = pixels.split_at_mut(height / 2 * stride);
        for (a, b) in top
            .chunks_exact_mut(stride)
            .zip(bottom.rchunks_exact_mut(stride))
        {
            a.swap_with_slice(b);
        }
    }

    /// Copy the part of a rectangle that fits in both HWC images.
    pub(super) fn copy_rect_from(
        &mut self,
        source: &Self,
        [sx, sy]: [usize; 2],
        [dx, dy]: [usize; 2],
        [width, height]: [usize; 2],
    ) {
        let width = width
            .min(source.width.saturating_sub(sx))
            .min(self.width.saturating_sub(dx));
        let height = height
            .min(source.height.saturating_sub(sy))
            .min(self.height.saturating_sub(dy));
        if width == 0 || height == 0 {
            return;
        }
        assert_eq!(self.channels, source.channels);
        let bytes = width * self.channels;
        let start = self.offset(dx, dy, 0);
        let stride = self.width * self.channels;
        let pixels = self.data_mut();
        for row in 0..height {
            let from = source.offset(sx, sy + row, 0);
            let to = start + row * stride;
            pixels[to..to + bytes].copy_from_slice(&source.data[from..from + bytes]);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceMetadata {
    pub primary_id: String,
    pub primary_index: usize,
    pub mixed_indexes: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeometryMetadata {
    pub original_shape: [usize; 2],
    pub current_shape: [usize; 2],
    pub ratio: [f32; 2],
    pub pad: [f32; 2],
    pub reversible: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AugSample {
    pub image: ByteImage,
    pub classes: Vec<u32>,
    pub instances: Instances,
    pub source: SourceMetadata,
    pub geometry: GeometryMetadata,
}

impl AugSample {
    /// Decode the training dataset contract into immutable-loader-compatible HWC BGR bytes.
    pub fn from_vision(
        sample: VisionSample,
        source_index: usize,
        imgsz: usize,
        stretch: bool,
    ) -> Result<Self, AugmentationError> {
        if imgsz == 0 {
            return Err(AugmentationError::new("loader image size must be positive"));
        }
        let rgb = sample.image.into_rgb8();
        let original = [rgb.height() as usize, rgb.width() as usize];
        let mut bgr = rgb.into_raw();
        // ImageBuffer permits trailing storage outside its pixel extent.
        bgr.truncate(original[0] * original[1] * 3);
        for pixel in bgr.as_chunks_mut::<3>().0 {
            pixel.swap(0, 2);
        }
        let source_image = ByteImage::new(original[1], original[0], 3, ColorOrder::Bgr, bgr)?;
        let (width, height, ratio) = if stretch {
            (
                imgsz,
                imgsz,
                [
                    imgsz as f32 / original[1] as f32,
                    imgsz as f32 / original[0] as f32,
                ],
            )
        } else {
            let scale = (imgsz as f32 / original[0].max(original[1]) as f32).min(1.0);
            let width = ((original[1] as f32 * scale).ceil() as usize).clamp(1, imgsz);
            let height = ((original[0] as f32 * scale).ceil() as usize).clamp(1, imgsz);
            (
                width,
                height,
                [
                    width as f32 / original[1] as f32,
                    height as f32 / original[0] as f32,
                ],
            )
        };
        let image = if [height, width] == original {
            source_image
        } else {
            resize::resize(&source_image, width, height, Interpolation::Bilinear)?
        };
        let mut boxes = Vec::with_capacity(sample.targets.len());
        let mut classes = Vec::with_capacity(sample.targets.len());
        let has_segments = sample
            .targets
            .iter()
            .any(|target| target.segmentation.is_some());
        if has_segments
            && sample
                .targets
                .iter()
                .any(|target| target.segmentation.is_none())
        {
            return Err(AugmentationError::new(
                "a segmentation sample must carry one polygon set per instance",
            ));
        }
        let mut segments = has_segments.then(Vec::new);
        for target in sample.targets {
            boxes.push(BBox([
                target.bbox.xmin * ratio[0],
                target.bbox.ymin * ratio[1],
                target.bbox.xmax * ratio[0],
                target.bbox.ymax * ratio[1],
            ]));
            classes.push(u32::try_from(target.class_id).map_err(|_| {
                AugmentationError::new("class ID does not fit the augmentation contract")
            })?);
            if let Some(destination) = &mut segments {
                let polygons = match target.segmentation.expect("presence checked above") {
                    SegmentationSource::Polygons(polygons) => polygons,
                    SegmentationSource::UncompressedRle { .. }
                    | SegmentationSource::CompressedRle { .. } => {
                        return Err(AugmentationError::new(
                            "RLE segmentation must be converted to polygons before augmentation",
                        ));
                    }
                };
                // Ultralytics carries one outline per instance. Multiple COCO rings are joined in
                // source order; dataset-specific hole semantics require an explicit conversion.
                destination.push(
                    polygons
                        .into_iter()
                        .flatten()
                        .map(|point| [point[0] * ratio[0], point[1] * ratio[1]])
                        .collect(),
                );
            }
        }
        let instances = Instances::new(boxes, BoxFormat::Xyxy, false, segments)?;
        let result = Self {
            image,
            classes,
            instances,
            source: SourceMetadata {
                primary_id: sample.image_id,
                primary_index: source_index,
                mixed_indexes: vec![],
            },
            geometry: GeometryMetadata {
                original_shape: original,
                current_shape: [height, width],
                ratio,
                pad: [0.0, 0.0],
                reversible: true,
            },
        };
        result.validate()?;
        Ok(result)
    }

    pub fn validate(&self) -> Result<(), AugmentationError> {
        if self.classes.len() != self.instances.len() {
            return Err(AugmentationError::new(format!(
                "sample {} has {} classes but {} instances",
                self.source.primary_id,
                self.classes.len(),
                self.instances.len()
            )));
        }
        self.instances.validate()?;
        if self.geometry.current_shape != [self.image.height(), self.image.width()] {
            return Err(AugmentationError::new(
                "geometry current shape does not match image",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AugmentationError {
    message: String,
    trace: Option<Box<super::trace::AugmentationTrace>>,
}

impl AugmentationError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            trace: None,
        }
    }
    pub fn with_trace(mut self, trace: super::trace::AugmentationTrace) -> Self {
        self.trace = Some(Box::new(trace));
        self
    }
    pub fn trace(&self) -> Option<&super::trace::AugmentationTrace> {
        self.trace.as_deref()
    }
    pub fn context(self, transform: &str, sample: &AugSample) -> Self {
        Self {
            message: format!(
                "{transform} failed for {} ({}x{}x{}, {} instances): {}",
                sample.source.primary_id,
                sample.image.width(),
                sample.image.height(),
                sample.image.channels(),
                sample.instances.len(),
                self.message
            ),
            trace: self.trace,
        }
    }
}

impl fmt::Display for AugmentationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for AugmentationError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_pixels_are_shared_until_mutated() {
        let image = ByteImage::filled(2, 1, 3, ColorOrder::Bgr, 17);
        let mut partner = image.clone();
        assert_eq!(image.data().as_ptr(), partner.data().as_ptr());
        partner.data_mut()[0] = 23;
        assert_eq!(image.data()[0], 17);
        assert_eq!(partner.data()[0], 23);
        let unique = partner.data().as_ptr();
        let owned = partner.into_data();
        assert_eq!(owned.as_ptr(), unique);
    }

    #[test]
    fn rectangle_copy_clips_both_images_and_preserves_every_channel() {
        let source = ByteImage::new(4, 3, 2, ColorOrder::MultiChannel, (0..24).collect()).unwrap();
        for (src, dst, size) in [
            ([1, 0], [1, 1], [4, 4]),
            ([3, 2], [0, 0], [2, 2]),
            ([0, 3], [0, 0], [4, 1]),
            ([0, 0], [4, 0], [1, 1]),
        ] {
            let mut actual = ByteImage::filled(3, 3, 2, ColorOrder::MultiChannel, 255);
            let mut expected = actual.clone();
            for y in 0..size[1] {
                for x in 0..size[0] {
                    if src[0] + x < source.width
                        && src[1] + y < source.height
                        && dst[0] + x < expected.width
                        && dst[1] + y < expected.height
                    {
                        expected
                            .pixel_mut(dst[0] + x, dst[1] + y)
                            .copy_from_slice(source.pixel(src[0] + x, src[1] + y));
                    }
                }
            }
            actual.copy_rect_from(&source, src, dst, size);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn loader_reuses_rgb_storage_at_the_requested_size() {
        let pixels = vec![1, 2, 3, 4, 5, 6, 99];
        let storage = pixels.as_ptr();
        let rgb = image::RgbImage::from_raw(2, 1, pixels).unwrap();
        let sample = VisionSample {
            image: image::DynamicImage::ImageRgb8(rgb),
            targets: vec![],
            source_size: [2, 1],
            image_id: "rgb".into(),
        };
        let sample = AugSample::from_vision(sample, 0, 2, false).unwrap();
        assert_eq!(sample.image.data(), [3, 2, 1, 6, 5, 4]);
        assert_eq!(sample.image.color(), ColorOrder::Bgr);
        assert_eq!(sample.image.data().as_ptr(), storage);
        assert_eq!(sample.geometry.ratio, [1.0; 2]);
    }
}
