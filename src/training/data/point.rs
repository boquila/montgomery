use super::sample::VisionSample;
use crate::data::augmentation::{
    AugRng, AugSample, AugmentationConfig, SeedKey, flip,
    letterbox::{self, LetterBoxParams},
    perspective::{self, PerspectiveParams, PerspectiveRanges},
    resize,
};
use burn::tensor::Tensor;
use std::path::Path;

pub struct PointBatch {
    pub images: Tensor<4>,
    /// Continuous XY in transformed canvas pixels, grouped by image.
    pub points: Vec<Vec<[f32; 2]>>,
}

fn project_visible(points: &mut Vec<[f32; 2]>, matrix: [[f32; 3]; 3], [h, w]: [usize; 2]) {
    points.retain_mut(|p| {
        let Some(q) = perspective::point(matrix, *p, true) else {
            return false;
        };
        *p = q;
        (0.0..=w as f32).contains(&q[0]) && (0.0..=h as f32).contains(&q[1])
    });
}

fn letterbox_points(
    points: &[[f64; 2]],
    [w, h]: [u32; 2],
    scale: [f32; 2],
    pad: [f32; 2],
) -> Vec<[f32; 2]> {
    // LetterBox resamples each axis to an integer extent (Python ties-to-even).
    let resized: [f32; 2] = std::array::from_fn(|i| {
        crate::data::augmentation::python_round([w, h][i] as f32 * scale[i]).max(1) as f32
    });
    points
        .iter()
        .map(|&[x, y]| {
            [
                x as f32 * resized[0] + pad[0],
                y as f32 * resized[1] + pad[1],
            ]
        })
        .collect()
}

pub(crate) fn prepare(
    path: &Path,
    config: &AugmentationConfig,
    key: SeedKey<'_>,
    pixels: &mut [u8],
) -> crate::Result<Vec<[f32; 2]>> {
    let image = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = [image.width(), image.height()];
    let (labels, _) = crate::dataset::read_point_labels(path)?;
    let sample = VisionSample {
        image,
        targets: Vec::new(),
        image_id: key.path.to_owned(),
        source_size: size,
    };
    let mut sample = AugSample::from_vision(
        sample,
        key.sample_index as usize,
        size[0].max(size[1]) as usize,
        false,
    )?;
    let side = config.imgsz;
    sample = letterbox::apply(
        sample,
        LetterBoxParams {
            scaleup: true,
            ..LetterBoxParams::validation(side)
        },
    )?;
    let mut points = letterbox_points(&labels, size, sample.geometry.ratio, sample.geometry.pad);
    let mut rng = AugRng::new(key);
    let shape = [side, side];
    let params = PerspectiveParams::sample(
        &mut rng,
        shape,
        shape,
        PerspectiveRanges {
            degrees: config.degrees,
            scale: config.scale,
            shear: config.shear,
            perspective: config.perspective,
            translate: config.translate,
        },
    );
    let matrix = perspective::matrix(shape, params);
    sample.image = resize::warp(
        &sample.image,
        matrix,
        side,
        side,
        params.perspective != [0., 0.],
        114,
    )?;
    project_visible(&mut points, matrix, shape);
    if rng.gate(config.fliplr) {
        sample = flip::horizontal(sample)?;
        for p in &mut points {
            p[0] = side as f32 - p[0];
        }
    }
    if rng.gate(config.flipud) {
        sample = flip::vertical(sample)?;
        for p in &mut points {
            p[1] = side as f32 - p[1];
        }
    }
    sample.image.write_chw(false, pixels)?;
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn non_square_edges_and_crop_removing_last_point() {
        let mut points = letterbox_points(&[[0., 0.], [1., 1.]], [80, 40], [0.8; 2], [0., 16.]);
        assert_eq!(points, [[0., 16.], [64., 48.]]);
        let edges = letterbox_points(&[[1., 1.]], [99, 50], [64. / 99.; 2], [0., 16.]);
        assert_eq!(edges, [[64., 48.]]);
        let shift = [[1., 0., 1.], [0., 1., 0.], [0., 0., 1.]];
        project_visible(&mut points, shift, [64, 64]);
        assert_eq!(points, [[1., 16.]]);
        project_visible(
            &mut points,
            [[1., 0., 64.], [0., 1., 0.], [0., 0., 1.]],
            [64, 64],
        );
        assert!(points.is_empty());
    }
}
