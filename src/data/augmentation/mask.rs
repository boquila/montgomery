use super::{Instances, Polygon, resize, sample::AugmentationError};

#[derive(Debug, Clone, PartialEq)]
pub enum IndexedMask {
    U8 {
        data: Vec<u8>,
        width: usize,
        height: usize,
    },
    U16 {
        data: Vec<u16>,
        width: usize,
        height: usize,
    },
}

pub fn polygon_mask(width: usize, height: usize, polygon: &Polygon) -> Vec<u8> {
    let mut mask = vec![0; width * height];
    if width > 0 && polygon.len() >= 3 {
        let mut crossings = Vec::new();
        for (y, row) in mask.chunks_exact_mut(width).enumerate() {
            fill_polygon_row(row, y, polygon, &mut crossings, 1);
        }
    }
    mask
}

fn fill_polygon_row(
    row: &mut [u8],
    y: usize,
    polygon: &Polygon,
    crossings: &mut Vec<f32>,
    value: u8,
) {
    let scan = y as f32 + 0.5;
    crossings.clear();
    for (a, b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
        if (a[1] <= scan && b[1] > scan) || (b[1] <= scan && a[1] > scan) {
            crossings.push(a[0] + (scan - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
        }
    }
    crossings.sort_by(|a, b| a.total_cmp(b));
    for pair in crossings.as_chunks::<2>().0 {
        let start = pair[0].ceil().max(0.) as usize;
        let end = (pair[1].floor() as usize).min(row.len() - 1);
        if start <= end {
            row[start..=end].fill(value);
        }
    }
}

fn downsample_polygon(width: usize, height: usize, polygon: &Polygon, ratio: usize) -> Vec<u8> {
    if ratio == 1 {
        return polygon_mask(width, height, polygon);
    }
    let (w, h) = (width / ratio, height / ratio);
    let mut mask = vec![0; w * h];
    if polygon.len() < 3 {
        return mask;
    }
    // Bilinear downsampling only reads two source rows for each output row.
    let samples = |src: usize, dst: usize| {
        (0..dst).map(move |i| {
            let position = resize::resize_center(i, src, dst).clamp(0.0, (src - 1) as f32);
            resize::bilinear_span(position, src)
        })
    };
    let columns: Vec<_> = samples(width, w).collect();
    let mut above = vec![0; width];
    let mut below = vec![0; width];
    let mut crossings = Vec::new();
    let (min_y, max_y) = polygon
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p[1]), hi.max(p[1]))
        });
    for ((y0, y1, wy), row) in samples(height, h).zip(mask.chunks_exact_mut(w)) {
        if (y1 as f32 + 0.5) < min_y || y0 as f32 + 0.5 >= max_y {
            continue;
        }
        above.fill(0);
        below.fill(0);
        fill_polygon_row(&mut above, y0, polygon, &mut crossings, 255);
        if wy != 0.0 {
            fill_polygon_row(&mut below, y1, polygon, &mut crossings, 255);
        }
        for (pixel, &(x0, x1, wx)) in row.iter_mut().zip(&columns) {
            *pixel = u8::from(
                resize::bilinear_value([above[x0], above[x1]], [below[x0], below[x1]], wx, wy) > 0,
            );
        }
    }
    mask
}

pub fn overlap(
    instances: &mut Instances,
    classes: &mut Vec<u32>,
    width: usize,
    height: usize,
    ratio: usize,
) -> Result<IndexedMask, AugmentationError> {
    if ratio == 0 || ratio > width.min(height) {
        return Err(AugmentationError::new("invalid mask ratio"));
    }
    if instances.is_empty() {
        return Ok(IndexedMask::U8 {
            data: vec![0; (width / ratio) * (height / ratio)],
            width: width / ratio,
            height: height / ratio,
        });
    }
    let segments = instances
        .segments()
        .ok_or_else(|| AugmentationError::new("segmentation masks require polygons"))?;
    let mut masks: Vec<_> = segments
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let m = downsample_polygon(width, height, p, ratio);
            let area = m.iter().map(|v| *v as usize).sum::<usize>();
            (i, m, area)
        })
        .collect();
    masks.sort_by_key(|entry| std::cmp::Reverse(entry.2));
    let order: Vec<_> = masks.iter().map(|m| m.0).collect();
    instances.select(&order);
    *classes = order.iter().map(|&i| classes[i]).collect();
    let w = width / ratio;
    let h = height / ratio;
    if masks.len() <= 255 {
        let mut out = vec![0u8; w * h];
        for (id, (_, m, _)) in masks.iter().enumerate() {
            for (i, v) in m.iter().enumerate() {
                if *v != 0 {
                    out[i] = out[i].max((id + 1) as u8);
                }
            }
        }
        Ok(IndexedMask::U8 {
            data: out,
            width: w,
            height: h,
        })
    } else {
        let mut out = vec![0u16; w * h];
        for (id, (_, m, _)) in masks.iter().enumerate() {
            for (i, v) in m.iter().enumerate() {
                if *v != 0 {
                    out[i] = out[i].max((id + 1) as u16);
                }
            }
        }
        Ok(IndexedMask::U16 {
            data: out,
            width: w,
            height: h,
        })
    }
}

pub fn separate(
    instances: &Instances,
    width: usize,
    height: usize,
    ratio: usize,
) -> Result<(Vec<Vec<u8>>, usize, usize), AugmentationError> {
    if ratio == 0 || ratio > width.min(height) {
        return Err(AugmentationError::new("invalid mask ratio"));
    }
    if instances.is_empty() {
        return Ok((Vec::new(), width / ratio, height / ratio));
    }
    let segments = instances
        .segments()
        .ok_or_else(|| AugmentationError::new("segmentation masks require polygons"))?;
    Ok((
        segments
            .iter()
            .map(|p| downsample_polygon(width, height, p, ratio))
            .collect(),
        width / ratio,
        height / ratio,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::{BBox, BoxFormat, ByteImage, ColorOrder, Interpolation};
    use super::*;

    #[test]
    fn downsampled_polygon_matches_resized_binary_mask() {
        let (width, height) = (18, 15);
        for polygon in [
            vec![[-2.0, 1.0], [8.5, 0.0], [5.0, 6.0], [2.5, 3.5]],
            vec![[1.0, 4.5], [12.0, 4.5], [12.0, 5.5], [1.0, 5.5]],
            vec![[0.0, 16.0], [5.0, 19.0], [7.0, 24.0]],
            vec![],
        ] {
            let binary = polygon_mask(width, height, &polygon);
            let gray = ByteImage::new(
                width,
                height,
                1,
                ColorOrder::Gray,
                binary.iter().map(|&v| v * 255).collect(),
            )
            .unwrap();
            for ratio in [1, 2, 3, 4, 15] {
                let resized = resize::resize(
                    &gray,
                    width / ratio,
                    height / ratio,
                    Interpolation::Bilinear,
                )
                .unwrap();
                let expected: Vec<_> = resized.data().iter().map(|&v| u8::from(v > 0)).collect();
                assert_eq!(downsample_polygon(width, height, &polygon, ratio), expected);
            }
        }
    }

    #[test]
    fn overlap_reorders_and_widens() {
        let mut boxes = Vec::new();
        let mut polygons = Vec::new();
        let mut classes = Vec::new();
        for i in 0..256 {
            boxes.push(BBox([0., 0., 4., 4.]));
            polygons.push(vec![[0., 0.], [4., 0.], [4., 4.], [0., 4.]]);
            classes.push(i as u32);
        }
        let mut instances = Instances::new(boxes, BoxFormat::Xyxy, false, Some(polygons)).unwrap();
        assert!(matches!(
            overlap(&mut instances, &mut classes, 4, 4, 1).unwrap(),
            IndexedMask::U16 { .. }
        ));
    }

    #[test]
    fn empty_background_has_valid_mask_targets() {
        let mut instances = Instances::empty();
        let mut classes = Vec::new();
        assert_eq!(
            overlap(&mut instances, &mut classes, 8, 4, 2).unwrap(),
            IndexedMask::U8 {
                data: vec![0; 8],
                width: 4,
                height: 2,
            }
        );
        assert_eq!(separate(&instances, 8, 4, 2).unwrap(), (vec![], 4, 2));
    }
}
