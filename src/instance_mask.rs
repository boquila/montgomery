//! Rasterize instance masks only inside the detection window. All candidates of an image
//! share the sampling geometry and two scratch buffers.
use crate::{InstanceMask, LetterboxedImage, SegmentationOutputCpu};
use std::ops::Range;

struct Sample {
    lo: usize,
    hi: usize,
    fraction: f64,
}

fn samples(proto: usize, canvas: usize) -> Vec<Sample> {
    let scale = proto as f64 / canvas.max(1) as f64;
    (0..canvas)
        .map(|pixel| {
            let position = ((pixel as f64 + 0.5) * scale - 0.5).max(0.0);
            let lo = position.floor() as usize;
            Sample {
                lo,
                hi: (lo + 1).min(proto - 1),
                fraction: position - lo as f64,
            }
        })
        .collect()
}

pub(super) struct Raster {
    x: Vec<Sample>,
    y: Vec<Sample>,
    logits: Vec<f64>,
    horizontal: [Vec<f64>; 2],
    pixels: Vec<bool>,
}

pub(super) struct Crop<'a> {
    left: usize,
    top: usize,
    width: usize,
    pixels: &'a [bool],
}

impl Raster {
    pub(super) fn new(output: &SegmentationOutputCpu, width: usize, height: usize) -> Self {
        Self {
            x: samples(output.proto_width, width),
            y: samples(output.proto_height, height),
            logits: Vec::new(),
            horizontal: [Vec::new(), Vec::new()],
            pixels: Vec::new(),
        }
    }

    /// Blend the exact prototype footprint needed by this crop (including bilinear neighbors).
    /// Accumulate channels in checkpoint order and retain the original f64 interpolation.
    pub(super) fn render(
        &mut self,
        output: &SegmentationOutputCpu,
        anchor: usize,
        bbox: [f32; 4],
    ) -> Option<Crop<'_>> {
        let edge =
            |coord: f32, limit: usize| (coord.ceil().clamp(0.0, limit as f32) as usize).min(limit);
        let left = edge(bbox[0], self.x.len());
        let right = edge(bbox[2], self.x.len());
        let top = edge(bbox[1], self.y.len());
        let bottom = edge(bbox[3], self.y.len());
        if right <= left || bottom <= top {
            return None;
        }
        let xs = &self.x[left..right];
        let ys = &self.y[top..bottom];
        let px = xs[0].lo;
        let py = ys[0].lo;
        let width = xs[xs.len() - 1].hi + 1 - px;
        let height = ys[ys.len() - 1].hi + 1 - py;
        let plane = output.proto_width * output.proto_height;
        self.logits.clear();
        self.logits.resize(width * height, 0.0);
        for channel in 0..output.proto_channels {
            let coefficient = f64::from(output.coefficients[channel * output.anchors + anchor]);
            let start = channel * plane + py * output.proto_width + px;
            for (row, logits) in self.logits.chunks_exact_mut(width).enumerate() {
                let offset = start + row * output.proto_width;
                let proto = &output.prototypes[offset..offset + width];
                for (sum, &value) in logits.iter_mut().zip(proto) {
                    *sum += coefficient * f64::from(value);
                }
            }
        }

        self.pixels.clear();
        self.pixels.reserve(xs.len() * ys.len());
        // Neighboring prototype rows occupy opposite slots. During upsampling most
        // consecutive canvas rows blend the same horizontal interpolants.
        let mut cached = [usize::MAX; 2];
        for y in ys {
            for row in [y.lo, y.hi] {
                let slot = row % 2;
                if cached[slot] != row {
                    cached[slot] = row;
                    let start = (row - py) * width;
                    let logits = &self.logits[start..start + width];
                    self.horizontal[slot].clear();
                    self.horizontal[slot].extend(xs.iter().map(|x| {
                        logits[x.lo - px] * (1.0 - x.fraction) + logits[x.hi - px] * x.fraction
                    }));
                }
            }
            self.pixels.extend(
                self.horizontal[y.lo % 2]
                    .iter()
                    .zip(&self.horizontal[y.hi % 2])
                    .map(|(top, bottom)| top * (1.0 - y.fraction) + bottom * y.fraction > 0.0),
            );
        }
        self.pixels.contains(&true).then_some(Crop {
            left,
            top,
            width: xs.len(),
            pixels: &self.pixels,
        })
    }
}

pub(super) struct SourceGrid {
    columns: Vec<usize>,
    rows: Vec<usize>,
    contiguous_columns: bool,
}

impl SourceGrid {
    pub(super) fn new(
        prepared: &LetterboxedImage,
        canvas_width: usize,
        canvas_height: usize,
    ) -> Self {
        let (scale, pad_x, pad_y) = prepared.letterbox_geometry();
        let (width, height) = prepared.source_dimensions();
        let axis = |extent: u32, pad: f32, limit: usize| -> Vec<usize> {
            (0..extent)
                .map(|p| {
                    let canvas = (p as f32 * scale + pad + 0.5).floor();
                    canvas.clamp(0.0, limit as f32 - 1.0) as usize
                })
                .collect()
        };
        Self::from_axes(
            axis(width, pad_x, canvas_width),
            axis(height, pad_y, canvas_height),
        )
    }

    fn from_axes(columns: Vec<usize>, rows: Vec<usize>) -> Self {
        let contiguous_columns = columns.windows(2).all(|p| p[0] + 1 == p[1]);
        Self {
            columns,
            rows,
            contiguous_columns,
        }
    }

    #[cfg(feature = "training")]
    pub(super) fn for_validation(
        meta: &crate::training::data::sample::ImageMeta,
        mask_width: usize,
        mask_height: usize,
    ) -> Self {
        let axis = |dim: usize, mask: usize| {
            (0..meta.source_size[dim])
                .map(|pixel| {
                    let canvas = pixel as f32 * meta.scale[dim] + meta.pad[dim];
                    (canvas * mask as f32 / meta.canvas_size[dim].max(1) as f32 + 0.5)
                        .floor()
                        .clamp(0.0, mask.saturating_sub(1) as f32) as usize
                })
                .collect()
        };
        Self::from_axes(axis(0, mask_width), axis(1, mask_height))
    }

    #[cfg(feature = "training")]
    pub(super) fn project_target(&self, mask: &[f32], stride: usize) -> Vec<bool> {
        if mask.is_empty() || stride == 0 {
            return Vec::new();
        }
        let mut pixels = Vec::with_capacity(self.columns.len() * self.rows.len());
        for &y in &self.rows {
            let row = &mask[y * stride..(y + 1) * stride];
            pixels.extend(self.columns.iter().map(|&x| row[x] > 0.5));
        }
        pixels
    }

    pub(super) fn project(&self, crop: Crop<'_>) -> InstanceMask {
        let width = self.columns.len();
        let height = self.rows.len();
        let visible = |axis: &[usize], origin: usize, length: usize| -> Range<usize> {
            axis.partition_point(|&p| p < origin)..axis.partition_point(|&p| p < origin + length)
        };
        let xs = visible(&self.columns, crop.left, crop.width);
        let ys = visible(&self.rows, crop.top, crop.pixels.len() / crop.width);
        let mut data = vec![false; width * height];
        if !xs.is_empty() {
            for y in ys {
                let origin = (self.rows[y] - crop.top) * crop.width;
                let row = &crop.pixels[origin..origin + crop.width];
                let dest = &mut data[y * width + xs.start..y * width + xs.end];
                if self.contiguous_columns {
                    let start = self.columns[xs.start] - crop.left;
                    dest.copy_from_slice(&row[start..start + xs.len()]);
                } else {
                    for (&x, pixel) in self.columns[xs.clone()].iter().zip(dest) {
                        *pixel = row[x - crop.left];
                    }
                }
            }
        }
        InstanceMask {
            width: width as u32,
            height: height as u32,
            data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::DynamicImage;

    #[cfg(feature = "training")]
    #[test]
    fn validation_grid_matches_nearest_sampling_at_both_mask_resolutions() {
        let meta = crate::training::data::sample::ImageMeta {
            image_id: "example".into(),
            source_size: [13, 9],
            canvas_size: [19, 17],
            scale: [1.18, 1.49],
            pad: [1.0, 2.0],
            crowd: Vec::new(),
        };
        for (width, height) in [(19, 17), (5, 4)] {
            let mask = (0..width * height)
                .map(|i| (i % 7) as f32 / 6.0)
                .collect::<Vec<_>>();
            let bits = mask.iter().map(|&v| v > 0.5).collect::<Vec<_>>();
            let reference = (0..9)
                .flat_map(|y| (0..13).map(move |x| (x, y)))
                .map(|(x, y)| {
                    let i = (((x as f32 * 1.18 + 1.0) * width as f32 / 19.0 + 0.5).floor()
                        as usize)
                        .min(width - 1);
                    let j = (((y as f32 * 1.49 + 2.0) * height as f32 / 17.0 + 0.5).floor()
                        as usize)
                        .min(height - 1);
                    bits[j * width + i]
                })
                .collect::<Vec<_>>();
            let grid = SourceGrid::for_validation(&meta, width, height);
            assert_eq!(grid.project_target(&mask, width), reference);
            assert_eq!(
                grid.project(Crop {
                    left: 0,
                    top: 0,
                    width,
                    pixels: &bits
                })
                .data,
                reference
            );
        }
    }

    // Independent full-canvas oracle: accumulate every prototype pixel, threshold on the
    // canvas, then project its boolean pixels to the source with the original nearest map.
    fn reference(
        output: &SegmentationOutputCpu,
        anchor: usize,
        cw: usize,
        ch: usize,
        bbox: [f32; 4],
    ) -> Vec<bool> {
        let pw = output.proto_width;
        let ph = output.proto_height;
        let mut logits = vec![0.0_f64; pw * ph];
        for chn in 0..output.proto_channels {
            let coeff = f64::from(output.coefficients[chn * output.anchors + anchor]);
            for (p, value) in logits.iter_mut().enumerate() {
                *value += coeff * f64::from(output.prototypes[chn * pw * ph + p]);
            }
        }
        let mut result = vec![false; cw * ch];
        for y in 0..ch {
            for x in 0..cw {
                if (x as f32) < bbox[0]
                    || x as f32 >= bbox[2]
                    || (y as f32) < bbox[1]
                    || y as f32 >= bbox[3]
                {
                    continue;
                }
                let fx = ((x as f64 + 0.5) * (pw as f64 / cw as f64) - 0.5).max(0.0);
                let fy = ((y as f64 + 0.5) * (ph as f64 / ch as f64) - 0.5).max(0.0);
                let (x0, y0) = (fx as usize, fy as usize);
                let (x1, y1) = ((x0 + 1).min(pw - 1), (y0 + 1).min(ph - 1));
                let (fx, fy) = (fx - x0 as f64, fy - y0 as f64);
                let top = logits[y0 * pw + x0] * (1.0 - fx) + logits[y0 * pw + x1] * fx;
                let bottom = logits[y1 * pw + x0] * (1.0 - fx) + logits[y1 * pw + x1] * fx;
                result[y * cw + x] = top * (1.0 - fy) + bottom * fy > 0.0;
            }
        }
        result
    }

    #[test]
    fn cropped_instances_match_full_canvas_for_reused_scratch_and_letterbox_scales() {
        let head = SegmentationOutputCpu {
            candidates: vec![],
            proto_channels: 3,
            proto_width: 13,
            proto_height: 7,
            prototypes: (0..3 * 13 * 7)
                .map(|p| ((p * 491 % 31) as f32 - 15.0) / 17.0)
                .collect(),
            coefficients: vec![0.1, -2.0, 0.0, 1.3, 1.9, 0.0, -0.75, 2.1, 0.0],
            anchors: 3,
        };
        for (sw, sh) in [(64, 64), (173, 113), (17, 11), (1, 23)] {
            let geometry = LetterboxedImage::ultralytics(&DynamicImage::new_rgb8(sw, sh), 64, 32);
            let (cw, ch) = (
                geometry.image().width() as usize,
                geometry.image().height() as usize,
            );
            let source = SourceGrid::new(&geometry, cw, ch);
            let mut raster = Raster::new(&head, cw, ch);
            for bbox in [
                [-2.0, -1.0, 90.0, 80.0],
                [15.2, 0.9, 15.9, 15.1],
                [12.0, 2.4, 36.1, 21.0],
                [1.0, 2.0, 2.0, 3.0],
                [11.0, 9.0, 7.0, 10.0],
                [30.4, 16.9, 65.0, 33.0],
            ] {
                for anchor in 0..3 {
                    let expected = reference(&head, anchor, cw, ch, bbox);
                    let Some(crop) = raster.render(&head, anchor, bbox) else {
                        assert!(!expected.contains(&true));
                        continue;
                    };
                    assert!(expected.contains(&true));
                    for y in 0..ch {
                        for x in 0..cw {
                            let in_crop = x >= crop.left
                                && x < crop.left + crop.width
                                && y >= crop.top
                                && y < crop.top + crop.pixels.len() / crop.width;
                            assert_eq!(
                                in_crop && crop.pixels[(y - crop.top) * crop.width + x - crop.left],
                                expected[y * cw + x]
                            );
                        }
                    }
                    let mask = source.project(crop);
                    let (scale, px, py) = geometry.letterbox_geometry();
                    assert_eq!((mask.width, mask.height), (sw, sh));
                    for y in 0..sh {
                        for x in 0..sw {
                            let cx = ((x as f32 * scale + px + 0.5).floor() as usize).min(cw - 1);
                            let cy = ((y as f32 * scale + py + 0.5).floor() as usize).min(ch - 1);
                            assert_eq!(mask.data[(y * sw + x) as usize], expected[cy * cw + cx]);
                        }
                    }
                }
            }
        }
    }
}
