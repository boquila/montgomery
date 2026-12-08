use crate::training::dispatch::PixelRange;
use burn::tensor::{DType, Device, Int, Tensor, TensorData};

use super::sample::ImageMeta;
use crate::data::augmentation::AugRng;
use crate::data::augmentation::{FormattedClassificationSample, FormattedDetectionSample};
use crate::training::{assign::GroundTruth, geometry::BoxXyxy};

#[derive(Debug, Clone, PartialEq)]
pub struct FormattedDetectionBatch {
    pub images_nchw_u8: Vec<u8>,
    pub image_shape: [usize; 4],
    pub batch_indexes: Vec<usize>,
    pub classes: Vec<u32>,
    pub boxes_xywh_normalized: Vec<[f32; 4]>,
}

impl FormattedDetectionBatch {
    pub fn collate(samples: &[FormattedDetectionSample]) -> Result<Self, String> {
        let mut pixels =
            Vec::with_capacity(samples.iter().map(|sample| sample.image_chw_u8.len()).sum());
        for sample in samples {
            pixels.extend_from_slice(&sample.image_chw_u8);
        }
        Self::with_pixels(samples, pixels)
    }

    pub(crate) fn with_pixels<P>(
        samples: &[FormattedDetectionSample<P>],
        pixels: Vec<u8>,
    ) -> Result<Self, String> {
        let first = samples
            .first()
            .ok_or_else(|| "cannot collate an empty batch".to_string())?;
        if samples.iter().any(|s| s.image_shape != first.image_shape) {
            return Err("formatted images have incompatible shapes".into());
        }
        let [channels, height, width] = first.image_shape;
        let mut batch_indexes = Vec::new();
        let mut classes = Vec::new();
        let mut boxes = Vec::new();
        for (batch_index, sample) in samples.iter().enumerate() {
            batch_indexes.extend(std::iter::repeat_n(batch_index, sample.classes.len()));
            classes.extend_from_slice(&sample.classes);
            boxes.extend_from_slice(&sample.boxes_xywh_normalized);
        }
        Ok(Self {
            images_nchw_u8: pixels,
            image_shape: [samples.len(), channels, height, width],
            batch_indexes,
            classes,
            boxes_xywh_normalized: boxes,
        })
    }

    pub fn images_f32(&self) -> Vec<f32> {
        self.images_nchw_u8
            .iter()
            .map(|v| *v as f32 / 255.0)
            .collect()
    }

    /// CPU compatibility fallback for trainer-side multi-scale bilinear resize.
    /// Normalized targets and batch indexes are deliberately not modified.
    pub fn images_f32_multi_scale(
        &self,
        sampled_side: usize,
        stride: usize,
    ) -> Result<(Vec<f32>, [usize; 4]), String> {
        let [batch, channels, height, width] = self.image_shape;
        let [new_height, new_width] = multi_scale_shape([height, width], sampled_side, stride)?;
        let input = self.images_f32();
        if [new_height, new_width] == [height, width] {
            return Ok((input, self.image_shape));
        }
        let mut output = vec![0.0; batch * channels * new_height * new_width];
        for n in 0..batch {
            for c in 0..channels {
                for y in 0..new_height {
                    let source_y = (y as f32 + 0.5) * height as f32 / new_height as f32 - 0.5;
                    let y0 = source_y.floor().clamp(0.0, (height - 1) as f32) as usize;
                    let y1 = (y0 + 1).min(height - 1);
                    let wy = (source_y - y0 as f32).clamp(0.0, 1.0);
                    for x in 0..new_width {
                        let source_x = (x as f32 + 0.5) * width as f32 / new_width as f32 - 0.5;
                        let x0 = source_x.floor().clamp(0.0, (width - 1) as f32) as usize;
                        let x1 = (x0 + 1).min(width - 1);
                        let wx = (source_x - x0 as f32).clamp(0.0, 1.0);
                        let at = |yy: usize, xx: usize| {
                            input[((n * channels + c) * height + yy) * width + xx]
                        };
                        let top = at(y0, x0) * (1.0 - wx) + at(y0, x1) * wx;
                        let bottom = at(y1, x0) * (1.0 - wx) + at(y1, x1) * wx;
                        output[((n * channels + c) * new_height + y) * new_width + x] =
                            top * (1.0 - wy) + bottom * wy;
                    }
                }
            }
        }
        Ok((output, [batch, channels, new_height, new_width]))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FormattedClassificationBatch {
    pub images_nchw_f32: Vec<f32>,
    pub image_shape: [usize; 4],
    pub classes: Vec<u32>,
}

impl FormattedClassificationBatch {
    pub fn collate(samples: &[FormattedClassificationSample]) -> Result<Self, String> {
        let first = samples
            .first()
            .ok_or_else(|| "cannot collate an empty batch".to_string())?;
        if samples.iter().any(|s| s.image_shape != first.image_shape) {
            return Err("formatted classification images have incompatible shapes".into());
        }
        let mut images = Vec::with_capacity(samples.len() * first.image_chw_f32.len());
        let mut classes = Vec::with_capacity(samples.len());
        for sample in samples {
            images.extend_from_slice(&sample.image_chw_f32);
            classes.push(sample.class_id);
        }
        Ok(Self {
            images_nchw_f32: images,
            image_shape: [
                samples.len(),
                first.image_shape[0],
                first.image_shape[1],
                first.image_shape[2],
            ],
            classes,
        })
    }
}

/// Reproduce trainer-side stride rounding for a sampled multi-scale side.
pub fn multi_scale_shape(
    shape: [usize; 2],
    sampled_side: usize,
    stride: usize,
) -> Result<[usize; 2], String> {
    if stride == 0 || sampled_side == 0 || shape.contains(&0) {
        return Err("multi-scale dimensions and stride must be positive".into());
    }
    let target = sampled_side / stride * stride;
    if target == 0 {
        return Err("sampled multi-scale side is smaller than model stride".into());
    }
    let scale = target as f32 / shape[0].max(shape[1]) as f32;
    Ok(shape.map(|dimension| {
        (((dimension as f32 * scale / stride as f32).ceil() as usize) * stride).max(stride)
    }))
}

pub fn sample_multi_scale_side(
    imgsz: usize,
    variation: f32,
    stride: usize,
    rng: &mut AugRng,
) -> Result<usize, String> {
    if imgsz == 0 || stride == 0 || !variation.is_finite() || !(0.0..=1.0).contains(&variation) {
        return Err("invalid multi-scale configuration".into());
    }
    if variation == 0.0 {
        return Ok(imgsz / stride * stride);
    }
    let minimum = ((imgsz as f32 * (1.0 - variation)) as usize).max(stride);
    let maximum = ((imgsz as f32 * (1.0 + variation)) as usize).max(minimum);
    let sampled = rng.uniform_inclusive_i32(minimum as i32, maximum as i32) as usize;
    Ok(sampled / stride * stride)
}

pub struct DetectionBatch {
    /// NCHW RGB pixels in the detector's [training input range](crate::training::dispatch::TrainingRecipe::pixel_range).
    pub images: Tensor<4>,
    /// Assignment targets retained on the host.
    ///
    /// Formatting already owns these values before the image is uploaded. Keeping them here
    /// avoids immediately downloading three padded target tensors on every training step.
    pub targets: Vec<Vec<GroundTruth>>,
    pub metadata: Vec<ImageMeta>,
}

pub struct SegmentationBatch<M = Tensor<4>> {
    pub detection: DetectionBatch,
    pub masks: M,
    /// Semantic class per pixel for the auxiliary head. Background is -1.
    pub semantic_labels: Option<Tensor<3, Int>>,
}

pub(crate) struct PackedMaskTargets {
    pub(crate) rows: Tensor<3>,
    pub(crate) offsets: Vec<usize>,
}
pub(crate) type PackedSegmentationBatch = SegmentationBatch<PackedMaskTargets>;

pub struct ClassificationBatch {
    pub images: Tensor<4>,
    pub classes: Tensor<1, Int>,
    pub metadata: Vec<ImageMeta>,
}

/// Keep the next training batch in bytes until its forward pass is ready.
pub(crate) struct PreparedDetectionBatch {
    images: BatchPixels,
    targets: Vec<Vec<GroundTruth>>,
    metadata: Vec<ImageMeta>,
    range: PixelRange,
}

enum BatchPixels {
    Host(TensorData),
    Uploaded(Tensor<4, Int>),
}

impl PreparedDetectionBatch {
    pub(crate) fn into_device(self, device: &Device) -> DetectionBatch {
        let images = match self.images {
            BatchPixels::Host(data) => rgb_tensor(data, device, self.range),
            BatchPixels::Uploaded(bytes) => normalize_pixels(bytes, self.range),
        };
        DetectionBatch {
            images,
            targets: self.targets,
            metadata: self.metadata,
        }
    }
}

impl FormattedDetectionBatch {
    /// Upload images in the model's input range and retain assignment targets on the host.
    pub fn into_device(
        self,
        metadata: Vec<ImageMeta>,
        device: &Device,
        pixel_range: PixelRange,
    ) -> Result<DetectionBatch, String> {
        Ok(self
            .prepare(metadata, pixel_range, None)?
            .into_device(device))
    }

    pub(crate) fn prepare(
        self,
        metadata: Vec<ImageMeta>,
        range: PixelRange,
        upload: Option<&Device>,
    ) -> Result<PreparedDetectionBatch, String> {
        let [batch, channels, height, width] = self.image_shape;
        if metadata.len() != batch || channels != 3 {
            return Err("detection metadata/image batch shape mismatch".into());
        }
        if self.classes.len() != self.batch_indexes.len()
            || self.classes.len() != self.boxes_xywh_normalized.len()
            || self.batch_indexes.iter().any(|index| *index >= batch)
        {
            return Err("formatted detection target arrays are inconsistent".into());
        }
        let mut targets = vec![Vec::new(); batch];
        for ((batch_index, class), xywh) in self
            .batch_indexes
            .into_iter()
            .zip(self.classes)
            .zip(self.boxes_xywh_normalized)
        {
            let [cx, cy, w, h] = xywh;
            let edges = [
                (cx - w * 0.5) * width as f32,
                (cy - h * 0.5) * height as f32,
                (cx + w * 0.5) * width as f32,
                (cy + h * 0.5) * height as f32,
            ];
            // Format normally removes degenerate boxes. Retain the old detached-target behavior
            // of ignoring a malformed row instead of letting it enter assignment.
            if let Ok(bbox) = BoxXyxy::new(edges) {
                targets[batch_index].push(GroundTruth {
                    class_id: class as usize,
                    bbox,
                });
            }
        }
        let data = TensorData::new(self.images_nchw_u8, self.image_shape);
        let images = match upload {
            Some(device) => {
                let bytes = Tensor::from_data(data, (device, DType::U8));
                // Submit the copy on the producer stream before handing its tensor to the trainer.
                device.flush().map_err(|error| error.to_string())?;
                BatchPixels::Uploaded(bytes)
            }
            None => BatchPixels::Host(data),
        };
        Ok(PreparedDetectionBatch {
            images,
            targets,
            metadata,
            range,
        })
    }
}

fn normalize_pixels(pixels: Tensor<4, Int>, range: PixelRange) -> Tensor<4> {
    if range == PixelRange::Raw255 {
        return pixels.float();
    }
    let shape = pixels.dims();
    let device = pixels.device();
    let indices = pixels.flatten::<1>(0, 3);
    // A lookup preserves the exact host FP32 values even on GPUs that approximate division.
    Tensor::<1>::from_data(crate::data::UNIT_RGB, &device)
        .select(0, indices)
        .reshape(shape)
}

pub(crate) fn rgb_tensor(data: TensorData, device: &Device, range: PixelRange) -> Tensor<4> {
    let shape = data.shape().dims::<4>();
    if device.supports_dtype(DType::U8) {
        normalize_pixels(Tensor::from_data(data, (device, DType::U8)), range)
    } else {
        if range == PixelRange::Raw255 {
            return Tensor::from_data(data.convert::<f32>(), device);
        }
        let values = data
            .as_bytes()
            .iter()
            .map(|&v| f32::from(v) / 255.0)
            .collect();
        Tensor::from_data(TensorData::new(values, shape), device)
    }
}

/// Each nonzero overlap ID already identifies the one instance that owns the pixel.
fn unpack_overlap<T: Copy + Into<usize>>(
    ids: &[T],
    classes: &[u32],
    masks: &mut [u8],
    mut labels: Option<&mut [i64]>,
    pixels: usize,
) -> Result<(), String> {
    if classes.is_empty() {
        return Ok(());
    }
    if ids.len() != pixels {
        return Err("instance mask buffer has invalid length".into());
    }
    for (pixel, &id) in ids.iter().enumerate() {
        let id = id.into();
        if id > 0 && id <= classes.len() {
            masks[(id - 1) * pixels + pixel] = 1;
            if let Some(labels) = labels.as_deref_mut() {
                labels[pixel] = i64::from(classes[id - 1]);
            }
        }
    }
    Ok(())
}

/// Collate explicit instance masks and the YOLO26 smallest-area-wins semantic map.
pub fn segmentation_into_device(
    samples: &[FormattedDetectionSample],
    metadata: Vec<ImageMeta>,
    device: &Device,
) -> Result<SegmentationBatch, String> {
    FormattedSegmentationBatch::collate(samples)?.into_device(metadata, device)
}

pub(crate) struct FormattedSegmentationBatch {
    pub(crate) detection: FormattedDetectionBatch,
    pub(crate) mask_shape: [usize; 3],
    pub(crate) mask_offsets: Vec<usize>,
    pub(crate) masks: Vec<u8>,
    labels: Option<Vec<i64>>,
}

impl FormattedSegmentationBatch {
    pub(crate) fn collate(samples: &[FormattedDetectionSample]) -> Result<Self, String> {
        Self::with_detection(samples, FormattedDetectionBatch::collate(samples)?, true)
    }

    pub(crate) fn with_detection<P>(
        samples: &[FormattedDetectionSample<P>],
        formatted: FormattedDetectionBatch,
        semantic: bool,
    ) -> Result<Self, String> {
        use crate::data::augmentation::MaskTargets;

        let batch = samples.len();
        let mut mask_offsets = Vec::with_capacity(batch + 1);
        mask_offsets.push(0);
        for sample in samples {
            mask_offsets.push(mask_offsets.last().unwrap() + sample.classes.len());
        }
        let total = mask_offsets[batch];
        let mask_shape = |masks: &MaskTargets| match masks {
            MaskTargets::OverlapU8 { shape, .. }
            | MaskTargets::OverlapU16 { shape, .. }
            | MaskTargets::Separate { shape, .. } => *shape,
        };
        let shape = samples
            .iter()
            .find_map(|sample| sample.masks.as_ref().map(mask_shape))
            .ok_or_else(|| "segmentation batch contains no mask targets".to_string())?;
        let [mask_height, mask_width] = shape;
        let pixels = mask_height * mask_width;
        let mut masks = vec![0_u8; total * pixels];
        let mut labels = semantic.then(|| vec![-1_i64; batch * pixels]);
        for (image, sample) in samples.iter().enumerate() {
            let Some(mask_targets) = &sample.masks else {
                return Err("segmentation sample is missing masks".into());
            };
            if mask_shape(mask_targets) != shape {
                return Err("segmentation mask shape mismatch".into());
            }
            let masks = &mut masks[mask_offsets[image] * pixels..mask_offsets[image + 1] * pixels];
            let labels = labels
                .as_mut()
                .map(|map| &mut map[image * pixels..(image + 1) * pixels]);
            let separate = match mask_targets {
                MaskTargets::OverlapU8 { data, .. } => {
                    unpack_overlap(data, &sample.classes, masks, labels, pixels)?;
                    continue;
                }
                MaskTargets::OverlapU16 { data, .. } => {
                    unpack_overlap(data, &sample.classes, masks, labels, pixels)?;
                    continue;
                }
                MaskTargets::Separate { data, .. } => data,
            };
            if separate.len() != sample.classes.len() {
                return Err("separate mask shape/count mismatch".into());
            }
            for (object, mask) in separate.iter().enumerate() {
                if mask.len() != pixels {
                    return Err("instance mask buffer has invalid length".into());
                }
                let start = object * pixels;
                for (destination, value) in masks[start..start + mask.len()].iter_mut().zip(mask) {
                    *destination = u8::from(*value != 0);
                }
            }
            let Some(labels) = labels else { continue };
            let mut by_area = (0..separate.len()).collect::<Vec<_>>();
            by_area.sort_by_cached_key(|index| {
                separate[*index]
                    .iter()
                    .map(|v| usize::from(*v != 0))
                    .sum::<usize>()
            });
            // Iterate large to small so the smallest covering instance is written last.
            for object in by_area.into_iter().rev() {
                for (pixel, value) in separate[object].iter().enumerate() {
                    if *value != 0 {
                        labels[pixel] = i64::from(sample.classes[object]);
                    }
                }
            }
        }
        Ok(Self {
            detection: formatted,
            mask_shape: [total, mask_height, mask_width],
            mask_offsets,
            masks,
            labels,
        })
    }

    pub(crate) fn into_device(
        mut self,
        metadata: Vec<ImageMeta>,
        device: &Device,
    ) -> Result<SegmentationBatch, String> {
        // Public callers receive [batch, max_objects, height, width]. Expand backwards in the
        // existing byte allocation; native training and validation keep the compact rows.
        let [total, height, width] = self.mask_shape;
        let batch = self.mask_offsets.len() - 1;
        let max_objects = self
            .mask_offsets
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0)
            .max(1);
        let rows = batch * max_objects;
        if rows != total {
            let pixels = height * width;
            self.masks.resize(rows * pixels, 0);
            for (image, span) in self.mask_offsets.windows(2).enumerate().rev() {
                let start = image * max_objects * pixels;
                let used = (span[1] - span[0]) * pixels;
                self.masks
                    .copy_within(span[0] * pixels..span[1] * pixels, start);
                self.masks[start + used..start + max_objects * pixels].fill(0);
            }
            self.mask_shape[0] = rows;
            for (image, offset) in self.mask_offsets.iter_mut().enumerate() {
                *offset = image * max_objects;
            }
        }
        let packed = self.into_packed_device(metadata, device)?;
        Ok(SegmentationBatch {
            detection: packed.detection,
            masks: packed
                .masks
                .rows
                .reshape([batch, max_objects, height, width]),
            semantic_labels: packed.semantic_labels,
        })
    }

    pub(crate) fn into_packed_device(
        self,
        metadata: Vec<ImageMeta>,
        device: &Device,
    ) -> Result<PackedSegmentationBatch, String> {
        let detection = self
            .detection
            .into_device(metadata, device, PixelRange::Unit)?;
        let [total, height, width] = self.mask_shape;
        let batch = self.mask_offsets.len() - 1;
        // A single unused row keeps empty batches valid on backends without zero-sized buffers.
        let rows = if total == 0 {
            Tensor::zeros([1, height, width], device)
        } else {
            let masks = TensorData::new(self.masks, self.mask_shape);
            if device.supports_dtype(DType::U8) {
                Tensor::<3, Int>::from_data(masks, (device, DType::U8)).float()
            } else {
                Tensor::from_data(masks.convert::<f32>(), device)
            }
        };
        Ok(SegmentationBatch {
            detection,
            masks: PackedMaskTargets {
                rows,
                offsets: self.mask_offsets,
            },
            semantic_labels: self.labels.map(|labels| {
                Tensor::from_data(TensorData::new(labels, [batch, height, width]), device)
            }),
        })
    }
}

impl FormattedClassificationBatch {
    pub fn into_device(
        self,
        metadata: Vec<ImageMeta>,
        device: &Device,
    ) -> Result<ClassificationBatch, String> {
        if self
            .image_shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            != Some(self.images_nchw_f32.len())
        {
            return Err("classification image buffer does not match its shape".into());
        }
        ClassificationBatch::from_data(
            TensorData::new(self.images_nchw_f32, self.image_shape),
            self.classes,
            metadata,
            device,
        )
    }
}

impl ClassificationBatch {
    pub(crate) fn from_data(
        images: TensorData,
        classes: Vec<u32>,
        metadata: Vec<ImageMeta>,
        device: &Device,
    ) -> Result<Self, String> {
        let batch = images.shape()[0];
        if metadata.len() != batch || classes.len() != batch {
            return Err("classification metadata/target batch mismatch".into());
        }
        let images = if images.dtype() == DType::U8 {
            rgb_tensor(images, device, PixelRange::Unit)
        } else {
            Tensor::from_data(images, device)
        };
        Ok(Self {
            images,
            classes: Tensor::from_data(
                TensorData::new(classes.into_iter().map(i64::from).collect(), [batch]),
                device,
            ),
            metadata,
        })
    }
}

#[cfg(test)]
mod formatted_tests {
    use super::*;

    #[test]
    fn overlap_ids_match_explicit_masks_and_separate_masks_resolve_ties() {
        use crate::data::augmentation::{GeometryMetadata, MaskTargets};

        let shape = [2, 3];
        let ids8 = vec![2_u8, 0, 3, 1, 2, 4];
        let ids16 = vec![0_u16, 256, 1, 255, 257, 256];
        let mut classes16 = vec![0; 256];
        classes16[255] = 9;
        let make_sample = |classes: Vec<u32>, masks| FormattedDetectionSample {
            image_chw_u8: vec![0; 18],
            image_shape: [3, 2, 3],
            boxes_xywh_normalized: vec![[0.5, 0.5, 1.0, 1.0]; classes.len()],
            classes,
            masks: Some(masks),
            geometry: GeometryMetadata {
                original_shape: shape,
                current_shape: shape,
                ratio: [1.0; 2],
                pad: [0.0; 2],
                reversible: true,
            },
        };
        let indexed = [
            make_sample(
                vec![0, 7, 7],
                MaskTargets::OverlapU8 {
                    data: ids8.clone(),
                    shape,
                },
            ),
            make_sample(
                classes16,
                MaskTargets::OverlapU16 {
                    data: ids16.clone(),
                    shape,
                },
            ),
            make_sample(
                vec![],
                MaskTargets::OverlapU8 {
                    data: vec![0; 6],
                    shape,
                },
            ),
            make_sample(
                vec![4, 7, 9],
                MaskTargets::Separate {
                    data: vec![
                        vec![1, 1, 0, 0, 0, 0],
                        vec![1, 0, 1, 0, 0, 0],
                        vec![1, 1, 1, 1, 0, 0],
                    ],
                    shape,
                },
            ),
        ];
        let ids = [ids8.into_iter().map(u16::from).collect(), ids16, vec![0; 6]];
        let mut explicit = indexed.clone();
        for (sample, ids) in explicit.iter_mut().zip(ids) {
            sample.masks = Some(MaskTargets::Separate {
                data: (1..=sample.classes.len())
                    .map(|object| {
                        ids.iter()
                            .map(|&id| u8::from(usize::from(id) == object))
                            .collect()
                    })
                    .collect(),
                shape,
            });
        }
        let metadata = vec![
            ImageMeta {
                image_id: String::new(),
                source_size: [3, 2],
                canvas_size: [3, 2],
                scale: [1.0; 2],
                pad: [0.0; 2],
                crowd: vec![],
            };
            indexed.len()
        ];
        let device = Device::flex();
        let packed = FormattedSegmentationBatch::collate(&indexed).unwrap();
        assert_eq!(packed.mask_offsets, [0, 3, 259, 259, 262]);
        assert_eq!(packed.mask_shape, [262, 2, 3]);
        assert_eq!(packed.masks.len(), 262 * 6);
        let actual = segmentation_into_device(&indexed, metadata.clone(), &device).unwrap();
        let instances_only = FormattedSegmentationBatch::with_detection(
            &indexed,
            FormattedDetectionBatch::collate(&indexed).unwrap(),
            false,
        )
        .unwrap()
        .into_device(metadata.clone(), &device)
        .unwrap();
        assert!(instances_only.semantic_labels.is_none());
        assert_eq!(
            instances_only.masks.into_data(),
            actual.masks.clone().into_data()
        );
        let expected = segmentation_into_device(&explicit, metadata, &device).unwrap();
        // The smaller masks win over class 9; where their areas tie, the first object wins.
        let actual_labels = actual.semantic_labels.unwrap();
        let tie = actual_labels.clone().slice([3..4, 0..2, 0..3]);
        let tie_expected = Tensor::<3, Int>::from_data([[[4_i64, 4, 7], [9, -1, -1]]], &device);
        assert_eq!(tie.into_data(), tie_expected.into_data());
        assert_eq!(
            actual_labels.clone().slice([0..1, 0..2, 0..3]).into_data(),
            Tensor::<3, Int>::from_ints([[[7, -1, 7], [0, 7, -1]]], &device).into_data()
        );
        assert_eq!(actual.masks.into_data(), expected.masks.into_data());
        assert_eq!(
            actual_labels.into_data(),
            expected.semantic_labels.unwrap().into_data()
        );
    }

    #[test]
    fn multi_scale_rounds_each_dimension_up_to_stride() {
        assert_eq!(multi_scale_shape([320, 640], 608, 32).unwrap(), [320, 608]);
    }

    #[test]
    fn multi_scale_resizes_images_but_not_targets() {
        let batch = FormattedDetectionBatch {
            images_nchw_u8: vec![0, 255, 255, 0],
            image_shape: [1, 1, 2, 2],
            batch_indexes: vec![0],
            classes: vec![3],
            boxes_xywh_normalized: vec![[0.5, 0.5, 1.0, 1.0]],
        };
        let (images, shape) = batch.images_f32_multi_scale(4, 1).unwrap();
        assert_eq!(shape, [1, 1, 4, 4]);
        assert_eq!(images.len(), 16);
        assert_eq!(batch.boxes_xywh_normalized, [[0.5, 0.5, 1.0, 1.0]]);
    }

    #[test]
    fn device_batch_retains_exact_host_assignment_targets() {
        assert_device_batch(Device::flex().autodiff(), false);
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn wgpu_byte_batch_matches_host_normalization() {
        let device = crate::default_wgpu_device().0.autodiff();
        assert_device_batch(device.clone(), false);
        if device.supports_dtype(DType::U8) {
            assert_device_batch(device, true);
        }
    }

    fn assert_device_batch(device: Device, preupload: bool) {
        let upload = |batch: FormattedDetectionBatch, metadata, range| {
            if preupload {
                let staged = std::thread::scope(|scope| {
                    scope
                        .spawn(|| batch.prepare(metadata, range, Some(&device)))
                        .join()
                        .unwrap()
                        .unwrap()
                });
                staged.into_device(&device)
            } else {
                batch.into_device(metadata, &device, range).unwrap()
            }
        };
        let formatted = FormattedDetectionBatch {
            images_nchw_u8: (0..=u8::MAX).cycle().take(2 * 3 * 8 * 12).collect(),
            image_shape: [2, 3, 8, 12],
            batch_indexes: vec![0, 1],
            classes: vec![3, 7],
            boxes_xywh_normalized: vec![[0.5, 0.5, 0.5, 0.5], [0.25, 0.75, 0.25, 0.25]],
        };
        let metadata: Vec<_> = (0..2)
            .map(|index| ImageMeta {
                image_id: index.to_string(),
                source_size: [12, 8],
                canvas_size: [12, 8],
                scale: [1.0, 1.0],
                pad: [0.0, 0.0],
                crowd: Vec::new(),
            })
            .collect();
        let expected = formatted.images_f32();
        let shape = formatted.image_shape;
        let raw = upload(formatted.clone(), metadata.clone(), PixelRange::Raw255);
        assert_eq!(raw.images.dims(), shape);
        assert_eq!(
            raw.images.into_data().as_slice::<f32>().unwrap(),
            formatted
                .images_nchw_u8
                .iter()
                .copied()
                .map(f32::from)
                .collect::<Vec<_>>(),
        );
        let batch = upload(formatted, metadata, PixelRange::Unit);

        assert_eq!(
            batch.images.into_data().as_bytes(),
            TensorData::new(expected, shape).as_bytes()
        );
        assert_eq!(batch.targets.len(), 2);
        assert_eq!(batch.targets[0][0].class_id, 3);
        assert_eq!(
            batch.targets[0][0].bbox,
            BoxXyxy::new([3.0, 2.0, 9.0, 6.0]).unwrap()
        );
        assert_eq!(batch.targets[1][0].class_id, 7);
        assert_eq!(
            batch.targets[1][0].bbox,
            BoxXyxy::new([1.5, 5.0, 4.5, 7.0]).unwrap()
        );
    }
}
