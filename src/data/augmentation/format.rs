use super::{
    mask::{self, IndexedMask},
    sample::{AugSample, AugmentationError, ColorOrder, GeometryMetadata},
};

#[derive(Debug, Clone, PartialEq)]
pub enum MaskTargets {
    OverlapU8 {
        data: Vec<u8>,
        shape: [usize; 2],
    },
    OverlapU16 {
        data: Vec<u16>,
        shape: [usize; 2],
    },
    Separate {
        data: Vec<Vec<u8>>,
        shape: [usize; 2],
    },
}
#[derive(Debug, Clone, PartialEq)]
pub struct FormattedDetectionSample<P = Vec<u8>> {
    pub image_chw_u8: P,
    pub image_shape: [usize; 3],
    pub classes: Vec<u32>,
    pub boxes_xywh_normalized: Vec<[f32; 4]>,
    pub masks: Option<MaskTargets>,
    /// Reversible source-to-canvas transform retained for validation and mask projection.
    pub geometry: GeometryMetadata,
}

pub(super) fn apply<P>(
    mut sample: AugSample,
    mask_ratio: usize,
    mask_overlap: bool,
    segment: bool,
    retain_bgr: bool,
    format: impl FnOnce(super::ByteImage, bool) -> Result<P, AugmentationError>,
) -> Result<FormattedDetectionSample<P>, AugmentationError> {
    sample.validate()?;
    let geometry = sample.geometry.clone();
    let w = sample.image.width();
    let h = sample.image.height();
    sample.instances.denormalize(w as f32, h as f32);
    // Clipping/mixed-image transforms can collapse a box exactly onto a canvas edge. Filter it at
    // the final shared boundary so classes, polygons, and generated masks remain aligned and the
    // loss never receives a valid target with zero area.
    let keep = sample.instances.remove_zero_area();
    sample.classes = keep.iter().map(|&index| sample.classes[index]).collect();
    let masks = if segment {
        if mask_overlap {
            match mask::overlap(&mut sample.instances, &mut sample.classes, w, h, mask_ratio)? {
                IndexedMask::U8 {
                    data,
                    width,
                    height,
                } => Some(MaskTargets::OverlapU8 {
                    data,
                    shape: [height, width],
                }),
                IndexedMask::U16 {
                    data,
                    width,
                    height,
                } => Some(MaskTargets::OverlapU16 {
                    data,
                    shape: [height, width],
                }),
            }
        } else {
            let (data, mw, mh) = mask::separate(&sample.instances, w, h, mask_ratio)?;
            Some(MaskTargets::Separate {
                data,
                shape: [mh, mw],
            })
        }
    } else {
        None
    };
    sample.instances.convert(super::BoxFormat::Xywh);
    sample.instances.normalize(w as f32, h as f32);
    sample.instances.convert(super::BoxFormat::Xywh);
    let boxes = sample.instances.boxes().iter().map(|b| b.0).collect();
    let c = sample.image.channels();
    Ok(FormattedDetectionSample {
        image_chw_u8: format(sample.image, retain_bgr)?,
        image_shape: [c, h, w],
        classes: sample.classes,
        boxes_xywh_normalized: boxes,
        masks,
        geometry,
    })
}

impl super::ByteImage {
    pub(crate) fn into_chw(self, retain_bgr: bool) -> Vec<u8> {
        let channels = self.channels();
        if channels == 1 {
            return self.into_data();
        }
        let mut chw = vec![0; self.data().len()];
        self.write_chw(retain_bgr, &mut chw)
            .expect("image-sized destination");
        chw
    }

    pub(crate) fn write_chw(
        &self,
        retain_bgr: bool,
        dest: &mut [u8],
    ) -> Result<(), AugmentationError> {
        if dest.len() != self.data().len() {
            return Err(AugmentationError::new("batch slot and image sizes differ"));
        }
        let channels = self.channels();
        let plane = self.width() * self.height();
        if channels == 3 {
            let order = if !retain_bgr && self.color() == ColorOrder::Bgr {
                [2, 1, 0]
            } else {
                [0, 1, 2]
            };
            let pixels = self.data().as_chunks::<3>().0;
            for (out, channel) in dest.chunks_exact_mut(plane).zip(order) {
                for (dst, pixel) in out.iter_mut().zip(pixels) {
                    *dst = pixel[channel];
                }
            }
        } else {
            for (channel, out) in dest.chunks_exact_mut(plane).enumerate() {
                for (dst, pixel) in out.iter_mut().zip(self.data().chunks_exact(channels)) {
                    *dst = pixel[channel];
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        BBox, BoxFormat, ByteImage, ColorOrder, GeometryMetadata, Instances, SourceMetadata,
    };
    use super::*;
    #[test]
    fn pixels_are_contiguous_in_each_output_plane() {
        for (c, color, retain, expected) in [
            (1, ColorOrder::Gray, false, vec![0, 1]),
            (3, ColorOrder::Bgr, false, vec![2, 5, 1, 4, 0, 3]),
            (3, ColorOrder::Bgr, true, vec![0, 3, 1, 4, 2, 5]),
            (3, ColorOrder::Rgb, false, vec![0, 3, 1, 4, 2, 5]),
            (
                4,
                ColorOrder::MultiChannel,
                false,
                vec![0, 4, 1, 5, 2, 6, 3, 7],
            ),
        ] {
            let image = ByteImage::new(2, 1, c, color, (0..2 * c as u8).collect()).unwrap();
            assert_eq!(image.into_chw(retain), expected);
        }
    }

    #[test]
    fn bgr_to_rgb_chw_and_normalized_box() {
        let s = AugSample {
            image: ByteImage::new(1, 1, 3, ColorOrder::Bgr, vec![1, 2, 3]).unwrap(),
            classes: vec![7],
            instances: Instances::new(vec![BBox([0., 0., 1., 1.])], BoxFormat::Xyxy, false, None)
                .unwrap(),
            source: SourceMetadata {
                primary_id: "x".into(),
                primary_index: 0,
                mixed_indexes: vec![],
            },
            geometry: GeometryMetadata {
                original_shape: [1, 1],
                current_shape: [1, 1],
                ratio: [1., 1.],
                pad: [0., 0.],
                reversible: true,
            },
        };
        let o = apply(s, 1, true, false, false, |image, bgr| {
            Ok(image.into_chw(bgr))
        })
        .unwrap();
        assert_eq!(o.image_chw_u8, [3, 2, 1]);
        assert_eq!(o.boxes_xywh_normalized, [[0.5, 0.5, 1., 1.]]);
    }

    #[test]
    fn format_discards_collapsed_boxes_and_keeps_classes_aligned() {
        let s = AugSample {
            image: ByteImage::filled(10, 10, 3, ColorOrder::Bgr, 0),
            classes: vec![3, 7],
            instances: Instances::new(
                vec![BBox([10., 2., 10., 8.]), BBox([1., 1., 9., 9.])],
                BoxFormat::Xyxy,
                false,
                None,
            )
            .unwrap(),
            source: SourceMetadata {
                primary_id: "collapsed".into(),
                primary_index: 0,
                mixed_indexes: vec![],
            },
            geometry: GeometryMetadata {
                original_shape: [10, 10],
                current_shape: [10, 10],
                ratio: [1., 1.],
                pad: [0., 0.],
                reversible: true,
            },
        };

        let formatted = apply(s, 1, true, false, false, |image, bgr| {
            Ok(image.into_chw(bgr))
        })
        .unwrap();
        assert_eq!(formatted.classes, [7]);
        let box_xywh = formatted.boxes_xywh_normalized[0];
        for (actual, expected) in box_xywh.into_iter().zip([0.5, 0.5, 0.8, 0.8]) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }
}
