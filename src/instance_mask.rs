//! Rasterize instance masks only inside the detection window. All candidates of an image
//! share sampling geometry. Each worker reuses its own buffers.
use crate::SegmentationCandidate;
use crate::{InstanceMask, LetterboxedImage, SegmentationOutputCpu};
use rayon::prelude::*;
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
}

#[derive(Default)]
struct Scratch {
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
        }
    }

    pub(super) fn candidates<T: Send>(
        &self,
        output: &SegmentationOutputCpu,
        image: usize,
        candidates: &[(usize, &SegmentationCandidate)],
        assemble: impl Fn(&SegmentationCandidate, Crop<'_>) -> Option<T> + Sync,
    ) -> Vec<T> {
        let render = |scratch: &mut Scratch,
                      &(column, candidate): &(usize, &SegmentationCandidate)| {
            let b = &candidate.bbox;
            self.render(
                scratch,
                output,
                image,
                column,
                [b.xmin, b.ymin, b.xmax, b.ymax],
            )
            .and_then(|crop| assemble(candidate, crop))
        };
        // One large mask still has a single ordered accumulation. Split independent candidates
        // only when there is enough pixel work to amortize scheduling and worker scratch.
        let canvas = (self.x.len() * self.y.len()) as f32;
        let area = || {
            candidates
                .iter()
                .map(|(_, c)| {
                    let b = &c.bbox;
                    (b.xmax.min(self.x.len() as f32) - b.xmin.max(0.0)).max(0.0)
                        * (b.ymax.min(self.y.len() as f32) - b.ymin.max(0.0)).max(0.0)
                })
                .sum::<f32>()
        };
        if candidates.len() >= 4 && area() >= canvas {
            candidates
                .par_iter()
                .with_min_len(2)
                .map_init(Scratch::default, render)
                .flatten()
                .collect()
        } else {
            let mut scratch = Scratch::default();
            candidates
                .iter()
                .filter_map(|row| render(&mut scratch, row))
                .collect()
        }
    }

    /// Blend the exact prototype footprint needed by this crop (including bilinear neighbors).
    /// Accumulate channels in checkpoint order and retain the original f64 interpolation.
    fn render<'a>(
        &self,
        scratch: &'a mut Scratch,
        output: &SegmentationOutputCpu,
        image: usize,
        column: usize,
        bbox: [f32; 4],
    ) -> Option<Crop<'a>> {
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
        scratch.logits.clear();
        scratch.logits.resize(width * height, 0.0);
        let coefficients = &output.coefficients[image];
        let columns = coefficients.len() / output.proto_channels;
        for channel in 0..output.proto_channels {
            let coefficient = f64::from(coefficients[channel * columns + column]);
            let start =
                (image * output.proto_channels + channel) * plane + py * output.proto_width + px;
            for (row, logits) in scratch.logits.chunks_exact_mut(width).enumerate() {
                let offset = start + row * output.proto_width;
                let proto = &output.prototypes[offset..offset + width];
                for (sum, &value) in logits.iter_mut().zip(proto) {
                    *sum += coefficient * f64::from(value);
                }
            }
        }

        scratch.pixels.clear();
        scratch.pixels.reserve(xs.len() * ys.len());
        // Neighboring prototype rows occupy opposite slots. During upsampling most
        // consecutive canvas rows blend the same horizontal interpolants.
        let mut cached = [usize::MAX; 2];
        let mut any = false;
        for y in ys {
            for row in [y.lo, y.hi] {
                let slot = row % 2;
                if cached[slot] != row {
                    cached[slot] = row;
                    let start = (row - py) * width;
                    let logits = &scratch.logits[start..start + width];
                    scratch.horizontal[slot].clear();
                    scratch.horizontal[slot].extend(xs.iter().map(|x| {
                        logits[x.lo - px] * (1.0 - x.fraction) + logits[x.hi - px] * x.fraction
                    }));
                }
            }
            scratch.pixels.extend(
                scratch.horizontal[y.lo % 2]
                    .iter()
                    .zip(&scratch.horizontal[y.hi % 2])
                    .map(|(top, bottom)| {
                        let covered = top * (1.0 - y.fraction) + bottom * y.fraction > 0.0;
                        any |= covered;
                        covered
                    }),
            );
        }
        any.then_some(Crop {
            left,
            top,
            width: xs.len(),
            pixels: &scratch.pixels,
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
    pub(super) fn project_target(
        &self,
        mask: &[u8],
        stride: usize,
    ) -> crate::training::metrics::segmentation::MetricMask {
        use crate::training::metrics::segmentation::MetricMask;
        let width = self.columns.len();
        let mut runs = MetricMask::new(width * self.rows.len());
        if stride == 0 || mask.is_empty() {
            return runs;
        }
        for (y, &source_y) in self.rows.iter().enumerate() {
            let row = &mask[source_y * stride..(source_y + 1) * stride];
            let Some(left) = row.iter().position(|&v| v != 0) else {
                continue;
            };
            let right = row.iter().rposition(|&v| v != 0).unwrap() + 1;
            let xs = Self::visible(&self.columns, left..right);
            runs.push_row(
                y * width + xs.start,
                self.columns[xs].iter().map(|&x| row[x] != 0),
            );
        }
        runs
    }

    fn visible(axis: &[usize], range: Range<usize>) -> Range<usize> {
        axis.partition_point(|&p| p < range.start)..axis.partition_point(|&p| p < range.end)
    }

    fn crop_rows(&self, crop: Crop<'_>, mut visit: impl FnMut(usize, &[usize], &[bool])) {
        let xs = Self::visible(&self.columns, crop.left..crop.left + crop.width);
        if xs.is_empty() {
            return;
        }
        let ys = Self::visible(
            &self.rows,
            crop.top..crop.top + crop.pixels.len() / crop.width,
        );
        for y in ys {
            let origin = (self.rows[y] - crop.top) * crop.width;
            visit(
                y * self.columns.len() + xs.start,
                &self.columns[xs.clone()],
                &crop.pixels[origin..origin + crop.width],
            );
        }
    }

    #[cfg(feature = "training")]
    pub(super) fn project_metric(
        &self,
        crop: Crop<'_>,
    ) -> crate::training::metrics::segmentation::MetricMask {
        use crate::training::metrics::segmentation::MetricMask;
        let left = crop.left;
        let mut runs = MetricMask::new(self.columns.len() * self.rows.len());
        self.crop_rows(crop, |start, columns, row| {
            runs.push_row(start, columns.iter().map(|&x| row[x - left]));
        });
        runs
    }

    pub(super) fn project(&self, crop: Crop<'_>) -> InstanceMask {
        let width = self.columns.len();
        let height = self.rows.len();
        let left = crop.left;
        let mut data = vec![false; width * height];
        self.crop_rows(crop, |start, columns, row| {
            let dest = &mut data[start..start + columns.len()];
            if self.contiguous_columns {
                let x = columns[0] - left;
                dest.copy_from_slice(&row[x..x + columns.len()]);
            } else {
                for (pixel, &x) in dest.iter_mut().zip(columns) {
                    *pixel = row[x - left];
                }
            }
        });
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

    #[test]
    fn raster_preserves_a_positive_mask_logit_after_channel_cancellation() {
        let head = SegmentationOutputCpu {
            candidates: vec![],
            prototypes: vec![16_777_216.0, 1.0, -16_777_216.0],
            proto_width: 1,
            proto_height: 1,
            proto_channels: 3,
            coefficients: vec![vec![1.0; 3]],
        };
        let raster = Raster::new(&head, 1, 1);
        let mut scratch = Scratch::default();
        let mask = raster
            .render(&mut scratch, &head, 0, 0, [0.0, 0.0, 1.0, 1.0])
            .unwrap();
        assert_eq!(mask.pixels, [true]);
    }

    #[test]
    fn raster_uses_each_images_planes_and_keeps_parallel_candidate_order() {
        let candidates = || {
            (0..4)
                .map(|anchor| SegmentationCandidate {
                    anchor,
                    class_id: 0,
                    bbox: crate::BoundingBox {
                        xmin: 0.0,
                        ymin: 0.0,
                        xmax: 32.0,
                        ymax: 16.0,
                        confidence: 1.0,
                    },
                })
                .collect()
        };
        let head = SegmentationOutputCpu {
            candidates: vec![candidates(), candidates()],
            prototypes: vec![1.0, -1.0],
            proto_width: 1,
            proto_height: 1,
            proto_channels: 1,
            coefficients: vec![vec![1.0, -2.0, 3.0, -4.0], vec![1.0, 2.0, -3.0, -4.0]],
        };
        let raster = Raster::new(&head, 32, 16);
        for (image, expected) in [(0, [0, 2]), (1, [2, 3])] {
            let rows = head.candidates[image]
                .iter()
                .enumerate()
                .collect::<Vec<_>>();
            let actual = raster.candidates(&head, image, &rows, |candidate, crop| {
                assert!(crop.pixels.iter().all(|&pixel| pixel));
                Some(candidate.anchor)
            });
            assert_eq!(actual, expected);
        }
    }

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
                .map(|i| u8::from(i % 7 > 3))
                .collect::<Vec<_>>();
            let bits = mask.iter().map(|&v| v != 0).collect::<Vec<_>>();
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
            let projected = grid.project_target(&mask, width);
            assert_eq!(
                projected,
                crate::training::metrics::segmentation::MetricMask::from_dense(&reference)
            );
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
            let coeff = f64::from(
                output.coefficients[0]
                    [chn * (output.coefficients[0].len() / output.proto_channels) + anchor],
            );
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
            coefficients: vec![vec![0.1, -2.0, 0.0, 1.3, 1.9, 0.0, -0.75, 2.1, 0.0]],
        };
        for (sw, sh) in [(64, 64), (173, 113), (17, 11), (1, 23)] {
            let geometry = LetterboxedImage::ultralytics(&DynamicImage::new_rgb8(sw, sh), 64, 32);
            let (cw, ch) = (
                geometry.image().width() as usize,
                geometry.image().height() as usize,
            );
            let source = SourceGrid::new(&geometry, cw, ch);
            let raster = Raster::new(&head, cw, ch);
            let mut scratch = Scratch::default();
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
                    let Some(crop) = raster.render(&mut scratch, &head, 0, anchor, bbox) else {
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
                    #[cfg(feature = "training")]
                    let packed = source.project_metric(Crop {
                        left: crop.left,
                        top: crop.top,
                        width: crop.width,
                        pixels: crop.pixels,
                    });
                    let mask = source.project(crop);
                    #[cfg(feature = "training")]
                    assert_eq!(
                        packed,
                        crate::training::metrics::segmentation::MetricMask::from_dense(&mask.data)
                    );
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
