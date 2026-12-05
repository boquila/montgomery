use super::sample::{AugSample, AugmentationError};

pub fn horizontal(mut sample: AugSample) -> Result<AugSample, AugmentationError> {
    let w = sample.image.width();
    sample.image.flip_horizontal();
    let extent = if sample.instances.normalized() {
        1.0
    } else {
        w as f32
    };
    sample.instances.flip_horizontal(extent);
    sample.validate()?;
    Ok(sample)
}
pub fn vertical(mut sample: AugSample) -> Result<AugSample, AugmentationError> {
    let h = sample.image.height();
    sample.image.flip_vertical();
    let extent = if sample.instances.normalized() {
        1.0
    } else {
        h as f32
    };
    sample.instances.flip_vertical(extent);
    sample.validate()?;
    Ok(sample)
}

#[cfg(test)]
mod tests {
    use super::super::{
        BBox, BoxFormat, ByteImage, ColorOrder, GeometryMetadata, Instances, SourceMetadata,
    };
    use super::*;
    fn sample() -> AugSample {
        AugSample {
            image: ByteImage::new(2, 1, 1, ColorOrder::Gray, vec![1, 2]).unwrap(),
            classes: vec![0],
            instances: Instances::new(vec![BBox([0., 0., 1., 1.])], BoxFormat::Xyxy, false, None)
                .unwrap(),
            source: SourceMetadata {
                primary_id: "x".into(),
                primary_index: 0,
                mixed_indexes: vec![],
            },
            geometry: GeometryMetadata {
                original_shape: [1, 2],
                current_shape: [1, 2],
                ratio: [1., 1.],
                pad: [0., 0.],
                reversible: true,
            },
        }
    }
    #[test]
    fn flip_image_and_edges() {
        let s = horizontal(sample()).unwrap();
        assert_eq!(s.image.data(), [2, 1]);
        assert_eq!(
            s.instances.boxes()[0].xyxy(s.instances.format()),
            [1., 0., 2., 1.]
        );
    }

    #[test]
    fn flips_preserve_channels_and_odd_middle_pixels() {
        for (w, h) in [(1, 1), (4, 2), (5, 3)] {
            for channels in [1, 2, 3, 4] {
                let bytes = (0..w * h * channels).map(|v| v as u8).collect();
                let source =
                    ByteImage::new(w, h, channels, ColorOrder::MultiChannel, bytes).unwrap();
                let mut flipped = source.clone();
                flipped.flip_horizontal();
                for y in 0..h {
                    for x in 0..w {
                        assert_eq!(flipped.pixel(x, y), source.pixel(w - 1 - x, y));
                    }
                }
                flipped.flip_vertical();
                for y in 0..h {
                    for x in 0..w {
                        assert_eq!(flipped.pixel(x, y), source.pixel(w - 1 - x, h - 1 - y));
                    }
                }
            }
        }
    }
}
