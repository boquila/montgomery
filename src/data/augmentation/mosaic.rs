//! Modified Rust adaptation of Ultralytics Mosaic-4 and Mosaic-9 placement.

use super::{
    Instances, MosaicGrid,
    sample::{AugSample, AugmentationError, ByteImage},
};

pub fn apply(
    primary: AugSample,
    partners: Vec<AugSample>,
    side: usize,
    grid: MosaicGrid,
    center: [i32; 2],
) -> Result<AugSample, AugmentationError> {
    match grid {
        MosaicGrid::Four => four(primary, partners, side, center),
        MosaicGrid::Nine => nine(primary, partners, side, center),
    }
}

fn paste(canvas: &mut ByteImage, image: &ByteImage, origin: [i32; 2]) {
    canvas.copy_rect_from(
        image,
        origin.map(|v| v.saturating_neg().max(0) as usize),
        origin.map(|v| v.max(0) as usize),
        [image.width(), image.height()],
    );
}

fn merge(
    placed: Vec<(AugSample, [i32; 2])>,
    canvas: ByteImage,
) -> Result<AugSample, AugmentationError> {
    let mut source = placed[0].0.source.clone();
    let mut geometry = placed[0].0.geometry.clone();
    let mut groups = Vec::with_capacity(placed.len());
    let mut classes = Vec::new();
    let mut sources = Vec::new();
    for (mut s, pad) in placed {
        s.instances
            .denormalize(s.image.width() as f32, s.image.height() as f32);
        s.instances.pad(pad[0] as f32, pad[1] as f32)?;
        groups.push(s.instances);
        classes.extend(s.classes);
        sources.push(s.source.primary_index);
    }
    let mut instances = Instances::concatenate_owned(groups)?;
    instances.clip(canvas.width() as f32, canvas.height() as f32);
    let keep = instances.remove_zero_area();
    source
        .mixed_indexes
        .extend(sources.into_iter().filter(|i| *i != source.primary_index));
    geometry.current_shape = [canvas.height(), canvas.width()];
    geometry.reversible = false;
    let sample = AugSample {
        image: canvas,
        instances,
        classes: keep.iter().map(|&i| classes[i]).collect(),
        source,
        geometry,
    };
    sample.validate()?;
    Ok(sample)
}

fn four(
    primary: AugSample,
    partners: Vec<AugSample>,
    side: usize,
    center: [i32; 2],
) -> Result<AugSample, AugmentationError> {
    if partners.len() != 3 {
        return Err(AugmentationError::new(
            "Mosaic-4 requires exactly three partners",
        ));
    }
    let mut canvas = ByteImage::filled(
        side * 2,
        side * 2,
        primary.image.channels(),
        primary.image.color(),
        114,
    );
    let mut placed = Vec::new();
    for (i, s) in std::iter::once(primary).chain(partners).enumerate() {
        if s.image.channels() != canvas.channels() {
            return Err(AugmentationError::new("Mosaic channel mismatch"));
        }
        let w = s.image.width() as i32;
        let h = s.image.height() as i32;
        let dst = match i {
            0 => [center[0] - w, center[1] - h],
            1 => [center[0], center[1] - h],
            2 => [center[0] - w, center[1]],
            _ => center,
        };
        paste(&mut canvas, &s.image, dst);
        placed.push((s, dst));
    }
    merge(placed, canvas)
}

fn nine(
    primary: AugSample,
    partners: Vec<AugSample>,
    side: usize,
    _center: [i32; 2],
) -> Result<AugSample, AugmentationError> {
    if partners.len() != 8 {
        return Err(AugmentationError::new(
            "Mosaic-9 requires exactly eight partners",
        ));
    }
    let mut canvas = ByteImage::filled(
        side * 2,
        side * 2,
        primary.image.channels(),
        primary.image.color(),
        114,
    );
    let mut placed = Vec::new();
    let mut previous = [-1_i32, -1_i32];
    let mut center_shape = [0_i32, 0_i32];
    for (index, s) in std::iter::once(primary).chain(partners).enumerate() {
        let width = s.image.width() as i32;
        let height = s.image.height() as i32;
        let [previous_height, previous_width] = previous;
        let [center_height, center_width] = center_shape;
        let x = side as i32;
        let y = side as i32;
        let dst = match index {
            0 => {
                center_shape = [height, width];
                [x, y]
            }
            1 => [x, y - height],
            2 => [x + previous_width, y - height],
            3 => [x + center_width, y],
            4 => [x + center_width, y + previous_height],
            5 => [x + center_width - width, y + center_height],
            6 => [x + center_width - previous_width - width, y + center_height],
            7 => [x - width, y + center_height - height],
            _ => [x - width, y + center_height - previous_height - height],
        };
        let cropped_dst = dst.map(|v| v - side as i32 / 2);
        paste(&mut canvas, &s.image, cropped_dst);
        placed.push((s, cropped_dst));
        previous = [height, width];
    }
    merge(placed, canvas)
}

#[cfg(test)]
mod tests {
    use super::super::{BBox, BoxFormat, ColorOrder, GeometryMetadata, SourceMetadata};
    use super::*;

    fn sample(index: usize, value: u8) -> AugSample {
        AugSample {
            image: ByteImage::filled(4, 4, 3, ColorOrder::Bgr, value),
            classes: vec![index as u32],
            instances: Instances::new(vec![BBox([0., 0., 4., 4.])], BoxFormat::Xyxy, false, None)
                .unwrap(),
            source: SourceMetadata {
                primary_id: index.to_string(),
                primary_index: index,
                mixed_indexes: vec![],
            },
            geometry: GeometryMetadata {
                original_shape: [4, 4],
                current_shape: [4, 4],
                ratio: [1., 1.],
                pad: [0., 0.],
                reversible: true,
            },
        }
    }

    #[test]
    fn mosaic_four_places_all_quadrants_without_mutating_sources() {
        let primary = sample(0, 1);
        let cached = primary.clone();
        let output = apply(
            primary,
            vec![sample(1, 2), sample(2, 3), sample(3, 4)],
            4,
            MosaicGrid::Four,
            [4, 4],
        )
        .unwrap();
        assert_eq!([output.image.height(), output.image.width()], [8, 8]);
        assert_eq!(output.classes, [0, 1, 2, 3]);
        assert_eq!(cached.image.data()[0], 1);
        assert_eq!(output.image.pixel(1, 1)[0], 1);
        assert_eq!(output.image.pixel(6, 1)[0], 2);
        assert_eq!(output.image.pixel(1, 6)[0], 3);
        assert_eq!(output.image.pixel(6, 6)[0], 4);
    }

    #[test]
    fn mosaic_nine_crops_to_double_side() {
        let output = apply(
            sample(0, 0),
            (1..9).map(|i| sample(i, i as u8)).collect(),
            4,
            MosaicGrid::Nine,
            [0, 0],
        )
        .unwrap();
        assert_eq!([output.image.height(), output.image.width()], [8, 8]);
        let tiles = [[8, 1, 2], [7, 0, 3], [6, 5, 4]];
        for y in 0..8 {
            for x in 0..8 {
                let expected = tiles[(y + 2) / 4][(x + 2) / 4];
                assert_eq!(output.image.pixel(x, y), &[expected; 3]);
            }
        }
        assert_eq!(output.classes, [0, 1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
