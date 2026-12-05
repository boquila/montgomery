use crate::{
    PointDetection, PointTiling, Result, data::LetterboxedImage, models::point::PointOutput,
};
use burn::tensor::activation::sigmoid;

pub(crate) fn decode(
    output: PointOutput,
    geometry: &LetterboxedImage,
    confidence: f32,
    limit: usize,
) -> Result<Vec<PointDetection>> {
    let [batch, channels, h, w] = output.heatmap.dims();
    if w == 0 || h == 0 || [batch, channels] != [1, 1] || output.offsets.dims() != [1, 2, h, w] {
        return Err("invalid point head output shape".into());
    }
    let stride = output.stride.pixels();
    let scores: Vec<f32> = sigmoid(output.heatmap)
        .into_data()
        .convert::<f32>()
        .try_into_vec()?;
    let offsets: Vec<f32> = output.offsets.into_data().convert::<f32>().try_into_vec()?;
    let [left, top, content_w, content_h] = crate::source_crop(geometry, [w * stride, h * stride]);
    let (sw, sh) = geometry.source_dimensions();
    let mut candidates = vec![None; w * h];
    for (i, &score) in scores.iter().enumerate() {
        if !score.is_finite() || score < confidence {
            continue;
        }
        let x = (((i % w) as f32 + offsets[i]) * stride as f32 - left as f32) / content_w as f32
            * sw as f32;
        let y = (((i / w) as f32 + offsets[w * h + i]) * stride as f32 - top as f32)
            / content_h as f32
            * sh as f32;
        if (0.0..=sw as f32).contains(&x) && (0.0..=sh as f32).contains(&y) {
            candidates[i] = Some(PointDetection {
                x,
                y,
                confidence: score,
            });
        }
    }
    let mut peaks = Vec::new();
    for (i, candidate) in candidates.iter().enumerate() {
        let Some(p) = candidate else { continue };
        let (row, col) = (i / w, i % w);
        let dominated = (row.saturating_sub(1)..=(row + 1).min(h - 1)).any(|r| {
            (col.saturating_sub(1)..=(col + 1).min(w - 1)).any(|c| {
                let j = r * w + c;
                candidates[j].is_some_and(|q| {
                    q.confidence > p.confidence || (q.confidence == p.confidence && j < i)
                })
            })
        });
        if !dominated {
            peaks.push(*p);
        }
    }
    peaks.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    peaks.truncate(limit);
    Ok(peaks)
}

/// Positions are spread over the full axis so an edge tile does not nearly duplicate
/// its neighbor. A point on a midpoint belongs to the tile on its right.
fn tile_axis(extent: u32, side: u32, overlap: u32) -> Vec<(u32, std::ops::Range<f64>)> {
    let travel = extent.saturating_sub(side);
    let steps = travel.div_ceil(side - overlap);
    let origin = |i: u32| (u64::from(i) * u64::from(travel) / u64::from(steps.max(1))) as u32;
    let midpoint = |i| (f64::from(origin(i)) + f64::from(side) + f64::from(origin(i + 1))) / 2.;
    (0..=steps)
        .map(|i| {
            let start = if i == 0 { 0. } else { midpoint(i - 1) };
            let end = if i == steps {
                f64::INFINITY
            } else {
                midpoint(i)
            };
            (origin(i), start..end)
        })
        .collect()
}

pub(crate) fn tiled(
    image: &image::DynamicImage,
    PointTiling {
        size: side,
        overlap,
    }: PointTiling,
    infer: impl Fn(&image::DynamicImage) -> Result<Vec<PointDetection>>,
) -> Result<Vec<PointDetection>> {
    if side == 0 || overlap >= side {
        return Err("tile size must be positive and overlap smaller than tile size".into());
    }
    let (width, height) = (image.width(), image.height());
    if width == 0 || height == 0 {
        return Err("point prediction requires a nonempty image".into());
    }
    if width <= side && height <= side {
        return infer(image);
    }
    let columns = tile_axis(width, side, overlap);
    let mut peaks = Vec::new();
    for (top, rows) in tile_axis(height, side, overlap) {
        for (left, cols) in &columns {
            let crop = image.crop_imm(*left, top, width.min(side), height.min(side));
            for mut p in infer(&crop)? {
                let x = f64::from(*left) + f64::from(p.x);
                let y = f64::from(top) + f64::from(p.y);
                if cols.contains(&x) && rows.contains(&y) {
                    p.x = x as f32;
                    p.y = y as f32;
                    peaks.push(p);
                }
            }
        }
    }
    peaks.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    Ok(peaks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Tensor, TensorData};
    #[test]
    fn tile_midpoints_preserve_close_points_edges_and_confidence_order() {
        // Pixel color encodes the tile's source origin for a deterministic stand-in model.
        let image = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(11, 9, |x, y| {
            image::Rgb([x as u8, y as u8, 0])
        }));
        let expected = [[11., 9.], [5., 4.5], [5.5, 4.5], [6., 4.5], [0., 0.]];
        let points = tiled(
            &image,
            PointTiling {
                size: 7,
                overlap: 3,
            },
            |crop| {
                let [left, top, _] = crop.as_rgb8().unwrap().get_pixel(0, 0).0;
                Ok(expected
                    .iter()
                    .enumerate()
                    .filter_map(|(i, [x, y])| {
                        let x = x - f32::from(left);
                        let y = y - f32::from(top);
                        ((0.0..=crop.width() as f32).contains(&x)
                            && (0.0..=crop.height() as f32).contains(&y))
                        .then_some(PointDetection {
                            x,
                            y,
                            confidence: 1. - i as f32 / 10.,
                        })
                    })
                    .collect())
            },
        )
        .unwrap();
        assert_eq!(
            points.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>(),
            expected
        );
        assert!(
            tiled(
                &image,
                PointTiling {
                    size: 7,
                    overlap: 7
                },
                |_| unreachable!()
            )
            .is_err()
        );
        assert!(
            tiled(
                &image,
                PointTiling {
                    size: 0,
                    overlap: 0
                },
                |_| unreachable!()
            )
            .is_err()
        );
        assert_eq!(tile_axis(5, 7, 2).len(), 1);
    }

    #[test]
    fn stride_controls_xy_offsets_on_a_rectangular_letterbox() {
        let device = Device::flex();
        let image = image::DynamicImage::new_rgb8(128, 32);
        let geometry = LetterboxedImage::ultralytics(&image, 64, 32);
        // Pixel (21, 19) on the 64 x 32 canvas maps to (42, 22) in the source.
        for pixels in [1, 2, 4, 8, 16] {
            let stride = crate::PointStride::new(pixels).unwrap();
            let n = stride.pixels();
            let (h, w) = (32 / n, 64 / n);
            let i = (19 / n) * w + 21 / n;
            let mut logits = vec![-20.; h * w];
            logits[i] = 8.;
            let mut offsets = vec![0.; 2 * h * w];
            offsets[i] = (21 % n) as f32 / n as f32;
            offsets[h * w + i] = (19 % n) as f32 / n as f32;
            let output = PointOutput {
                stride,
                heatmap: Tensor::from_data(TensorData::new(logits, [1, 1, h, w]), &device),
                offsets: Tensor::from_data(TensorData::new(offsets, [1, 2, h, w]), &device),
            };
            let peaks = decode(output, &geometry, 0.5, 300).unwrap();
            assert_eq!(peaks.len(), 1);
            assert_eq!([peaks[0].x, peaks[0].y], [42., 22.]);
        }
    }

    #[test]
    fn padding_adjacent_peaks_and_cell_offsets() {
        let device = Device::flex();
        // 64 x 16 content centered vertically on a 64 x 32 rectangular canvas.
        let image = image::DynamicImage::new_rgb8(128, 32);
        let geometry = LetterboxedImage::ultralytics(&image, 64, 32);
        let mut logits = vec![-20.; 32];
        logits[1] = 15.; // padding, adjacent to the first real peak
        logits[9] = 8.;
        logits[10] = 6.;
        logits[21] = 7.;
        let output = || PointOutput {
            stride: Default::default(),
            heatmap: Tensor::from_data(TensorData::new(logits.clone(), [1, 1, 4, 8]), &device),
            offsets: Tensor::full([1, 2, 4, 8], 0.5, &device),
        };
        let xy: Vec<_> = decode(output(), &geometry, 0.5, 300)
            .unwrap()
            .into_iter()
            .map(|p| [p.x, p.y])
            .collect();
        assert_eq!(xy, [[24., 8.], [88., 24.]]);
        assert!(decode(output(), &geometry, 1., 300).unwrap().is_empty());
    }
}
