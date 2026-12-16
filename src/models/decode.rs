use burn::tensor::{Device, Tensor, TensorData, activation::softmax};
use std::sync::Mutex;

// A recorded head reads its original anchors even after the four-shape eager
// cache has evicted them. Bind these tensors to the graph for its entire life.
// The scope is local to the thread running the forward pass, never the GPU worker.
#[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
#[derive(Clone, Default)]
pub(crate) struct GraphGrid(Option<DecodeGrid>);

#[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
thread_local! {
    static ACTIVE_GRID: std::cell::RefCell<Option<GraphGrid>> = const { std::cell::RefCell::new(None) };
}

#[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
impl GraphGrid {
    pub(crate) fn bind<T>(&mut self, f: impl FnOnce() -> T) -> T {
        struct Reset(Option<GraphGrid>);
        impl Drop for Reset {
            fn drop(&mut self) {
                ACTIVE_GRID.set(self.0.take());
            }
        }
        let _reset = Reset(ACTIVE_GRID.replace(Some(std::mem::take(self))));
        let out = f();
        *self = ACTIVE_GRID.take().expect("active graph grid");
        out
    }
}

/// Dimensions and pixel stride of one prediction grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FeatureLevelLayout {
    pub height: usize,
    pub width: usize,
    pub stride: usize,
}

impl FeatureLevelLayout {
    #[cfg(feature = "training")]
    pub(crate) fn from_image<const N: usize>(
        [height, width]: [usize; 2],
        strides: [usize; N],
    ) -> [Self; N] {
        strides.map(|stride| Self {
            height: height / stride,
            width: width / stride,
            stride,
        })
    }
}

type Levels<const N: usize> = [(usize, usize, usize); N];

/// A model clone starts with an empty grid cache, including when Burn moves it to another device.
#[derive(Debug, Default)]
pub(super) struct DecodeCache<const N: usize, const BINS: usize, const CENTERED: bool = true> {
    entries: Mutex<Vec<(Levels<N>, DecodeGrid)>>,
}

impl<const N: usize, const BINS: usize, const CENTERED: bool> Clone
    for DecodeCache<N, BINS, CENTERED>
{
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<const N: usize, const BINS: usize, const CENTERED: bool> DecodeCache<N, BINS, CENTERED> {
    pub(super) fn grid(&self, levels: Levels<N>, device: &Device) -> DecodeGrid {
        #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
        if let Some(grid) = ACTIVE_GRID.with_borrow(|slot| slot.as_ref()?.0.clone()) {
            return grid;
        }
        let grid = self.cached_grid(levels, device);
        #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
        ACTIVE_GRID.with_borrow_mut(|slot| {
            if let Some(active) = slot {
                active.0 = Some(grid.clone());
            }
        });
        grid
    }

    fn cached_grid(&self, levels: Levels<N>, device: &Device) -> DecodeGrid {
        let total = levels.iter().map(|(h, w, _)| h * w).sum::<usize>();
        let offset = if CENTERED { 0.5 } else { 0.0 };
        // Keep at most four common shapes, each under 1 MiB of FP32 coordinates and strides.
        // Training graphs and unusually large images need no retained inference buffers.
        if device.is_autodiff() || total > 65_536 {
            return DecodeGrid::new(levels, total, BINS, offset, device);
        }
        let dtype = device.settings().float_dtype.into();
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, grid)) = entries.iter().find(|(key, grid)| {
            *key == levels && grid.anchors.device() == *device && grid.anchors.dtype() == dtype
        }) {
            return grid.clone();
        }
        let grid = DecodeGrid::new(levels, total, BINS, offset, device);
        if entries.len() == 4 {
            entries.remove(0);
        }
        entries.push((levels, grid.clone()));
        grid
    }
}

#[derive(Debug, Clone)]
pub(crate) struct DecodeGrid {
    pub(crate) anchors: Tensor<3>,
    pub(crate) strides: Tensor<3>,
    projection: Option<Tensor<4>>,
}

impl DecodeGrid {
    pub(crate) fn new(
        levels: impl IntoIterator<Item = (usize, usize, usize)>,
        total: usize,
        bins: usize,
        offset: f32,
        device: &Device,
    ) -> Self {
        let mut anchors = Vec::with_capacity(total * 2);
        let mut strides = Vec::with_capacity(total);
        for (height, width, stride) in levels {
            for y in 0..height {
                for x in 0..width {
                    anchors.extend([x as f32 + offset, y as f32 + offset]);
                    strides.push(stride as f32);
                }
            }
        }
        Self {
            anchors: Tensor::from_data(TensorData::new(anchors, [1, total, 2]), device),
            strides: Tensor::from_data(TensorData::new(strides, [1, total, 1]), device),
            projection: (bins > 1).then(|| {
                Tensor::from_data(
                    TensorData::new(
                        (0..bins).map(|value| value as f32).collect(),
                        [1, 1, bins, 1],
                    ),
                    device,
                )
            }),
        }
    }

    /// On Flex, bound each anchor by its largest class logit before evaluating the
    /// distributional boxes and all individual class probabilities. Keep NaNs so the
    /// ordinary backend postprocess still decides their treatment.
    pub(super) fn select_confident(
        mut self,
        boxes: Tensor<3>,
        logits: Tensor<3>,
        threshold: Option<(f32, usize)>,
    ) -> (Self, Tensor<3>, Tensor<3>) {
        use burn::tensor::{DType, Int, activation::sigmoid};
        let [batch, classes, anchors] = logits.dims();
        let device = logits.device();
        let Some((threshold, min_rows)) = threshold.filter(|&(score, _)| score > 0.) else {
            return (self, boxes, logits);
        };
        if batch != 1
            || classes == 0
            || anchors == 0
            || logits.dtype() != DType::F32
            || device.is_autodiff()
            || !matches!(device.as_dispatch(), burn::backend::DispatchDevice::Flex(_))
        {
            return (self, boxes, logits);
        }
        let data = logits.into_data();
        let planes = data.as_slice::<f32>().expect("FP32 logits");
        let mut maximum = planes[..anchors].to_vec();
        for plane in planes[anchors..].chunks_exact(anchors) {
            for (best, &score) in maximum.iter_mut().zip(plane) {
                if score > *best || score.is_nan() {
                    *best = score;
                }
            }
        }
        let best = sigmoid(Tensor::<1>::from_data(
            TensorData::new(maximum, [anchors]),
            (&device, DType::F32),
        ))
        .into_data();
        let best = best.as_slice::<f32>().expect("FP32 class probabilities");
        let mut indices = best
            .iter()
            .enumerate()
            .filter(|(_, s)| **s >= threshold || s.is_nan())
            .map(|(i, _)| i as i64)
            .collect::<Vec<_>>();
        let logits = Tensor::from_data(data, (&device, DType::F32));
        if indices.len() == anchors {
            return (self, boxes, logits);
        }
        // The end-to-end cap is min(original anchors, max detections), even when
        // several winning classes belong to the same anchor.
        let min_rows = min_rows.max(1).min(anchors);
        if indices.len() < min_rows {
            indices.extend(
                best.iter()
                    .enumerate()
                    .filter(|(_, s)| **s < threshold)
                    .take(min_rows - indices.len())
                    .map(|(i, _)| i as i64),
            );
        }
        let count = indices.len();
        let ids =
            Tensor::<1, Int>::from_data(TensorData::new(indices, [count]), (&device, DType::I64));
        self.anchors = self.anchors.select(1, ids.clone());
        self.strides = self.strides.select(1, ids.clone());
        (self, boxes.select(2, ids.clone()), logits.select(2, ids))
    }

    pub(super) fn dfl_xywh(&self, boxes: Tensor<3>) -> Tensor<3> {
        let distances = self.dfl_distances(boxes);
        let left_top = distances.clone().slice_dim(2, 0..2);
        let right_bottom = distances.slice_dim(2, 2..4);
        let center = self.anchors.clone() + (right_bottom.clone() - left_top.clone()) / 2.0;
        Tensor::cat(vec![center, left_top + right_bottom], 2) * self.strides.clone()
    }

    /// Integral of each box side's discrete distribution, in feature-map cells.
    pub(crate) fn dfl_distances(&self, boxes: Tensor<3>) -> Tensor<3> {
        let [batch, _, anchors] = boxes.dims();
        let projection = self
            .projection
            .as_ref()
            .expect("DFL head has multiple bins");
        let bins = projection.dims()[2];
        let distribution = softmax(boxes.reshape([batch, 4, bins, anchors]), 2);
        (distribution * projection.clone())
            .sum_dim(2)
            .squeeze_dim::<3>(2)
            .swap_dims(1, 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
    #[test]
    fn captured_grid_survives_eager_cache_eviction() {
        let device = Device::flex();
        let cache = DecodeCache::<1, 16>::default();
        let mut pinned = GraphGrid::default();
        let original = pinned.bind(|| cache.grid([(2, 3, 8)], &device));
        for w in 4..10 {
            cache.grid([(2, w, 8)], &device);
        }
        let reused = pinned.bind(|| cache.grid([(2, 3, 8)], &device));
        assert_eq!(original.anchors.into_data(), reused.anchors.into_data());
        assert!(
            !cache
                .entries
                .lock()
                .unwrap()
                .iter()
                .any(|(levels, _)| *levels == [(2, 3, 8)])
        );
        assert_eq!(cache.grid([(2, 11, 8)], &device).anchors.dims(), [1, 22, 2]);
    }

    #[test]
    fn confidence_filter_preserves_saturation_nan_threshold_and_topk_capacity() {
        let device = Device::flex();
        // Both saturated classes tie, NaN handling belongs to postprocess, and
        // zero is exactly at sigmoid threshold 0.5.
        let logits = Tensor::<3>::from_data(
            [[
                [30., -30., f32::NAN, 0., -30., -30.],
                [29., -31., -1., -30., -30., -30.],
            ]],
            &device,
        );
        let boxes = Tensor::<3>::zeros([1, 4, 6], &device);
        let grid = DecodeGrid::new([(1, 6, 8)], 6, 1, 0.5, &device);
        let (grid, _, subset) = grid.select_confident(boxes, logits, Some((0.5, 4)));
        assert_eq!(subset.dims(), [1, 2, 4]);
        let anchors = grid.anchors.into_data();
        assert_eq!(
            anchors.as_slice::<f32>().unwrap(),
            &[0.5, 0.5, 2.5, 0.5, 3.5, 0.5, 1.5, 0.5]
        );
        let scores = burn::tensor::activation::sigmoid(subset).into_data();
        let scores = scores.as_slice::<f32>().unwrap();
        assert_eq!(scores[0], scores[4]);
        assert!(scores[1].is_nan());
        assert_eq!(scores[2], 0.5);
    }

    #[test]
    fn survivor_dfl_matches_full_decode_across_rectangular_feature_levels() {
        use burn::tensor::Int;
        let device = Device::flex();
        let grid = DecodeGrid::new([(2, 3, 8), (1, 2, 16)], 8, 16, 0.5, &device);
        let values = (0..64 * 8)
            .map(|i| (i * 37 % 101) as f32 / 17. - 2.)
            .collect::<Vec<_>>();
        let boxes = Tensor::from_data(TensorData::new(values, [1, 64, 8]), &device);
        let scores = Tensor::from_data([[[-4., 1., -4., -4., -4., -4., 2., -4.]]], &device);
        let expected = grid
            .clone()
            .dfl_xywh(boxes.clone())
            .select(1, Tensor::<1, Int>::from_data([1, 6], &device));
        let (grid, kept, _) = grid.select_confident(boxes, scores, Some((0.5, 1)));
        assert_eq!(kept.dims(), [1, 64, 2]);
        let error = (grid.dfl_xywh(kept) - expected)
            .abs()
            .max()
            .into_scalar::<f32>();
        assert!(error < 1e-5, "DFL error {error}");
    }

    #[test]
    fn rectangular_anchor_grids_preserve_level_and_pixel_order() {
        let device = Device::flex();
        let cache = DecodeCache::<2, 1>::default();
        let DecodeGrid {
            anchors: centers,
            strides,
            ..
        } = cache.grid([(2, 3, 8), (1, 2, 16)], &device);
        assert_eq!(centers.dims(), [1, 8, 2]);
        assert_eq!(
            centers.into_data().as_slice::<f32>().unwrap(),
            &[
                0.5, 0.5, 1.5, 0.5, 2.5, 0.5, 0.5, 1.5, 1.5, 1.5, 2.5, 1.5, 0.5, 0.5, 1.5, 0.5
            ]
        );
        assert_eq!(
            strides.into_data().as_slice::<f32>().unwrap(),
            &[8., 8., 8., 8., 8., 8., 16., 16.]
        );
    }

    #[test]
    fn yolox_grids_start_each_level_at_the_integer_corner() {
        let grid =
            DecodeCache::<2, 1, false>::default().grid([(2, 3, 8), (1, 2, 16)], &Device::flex());
        let centers = grid.anchors * grid.strides;
        assert_eq!(
            centers.into_data().as_slice::<f32>().unwrap(),
            &[
                0., 0., 8., 0., 16., 0., 0., 8., 8., 8., 16., 8., 0., 0., 16., 0.
            ]
        );
    }

    #[test]
    fn uniform_box_distribution_projects_to_bin_center() {
        let device = Device::flex();
        let grid = DecodeCache::<1, 16>::default().grid([(1, 3, 8)], &device);
        let distances = grid.dfl_distances(Tensor::zeros([2, 64, 3], &device));
        assert_eq!(distances.dims(), [2, 3, 4]);
        assert_eq!(distances.into_data().as_slice::<f32>().unwrap(), &[7.5; 24]);
    }

    #[test]
    fn concurrent_repeated_shapes_share_a_bounded_cache() {
        let device = Device::flex();
        let cache = DecodeCache::<1, 1>::default();
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    for width in 1..=5 {
                        let grid = cache.grid([(1, width, 8)], &device);
                        assert_eq!(grid.anchors.dims(), [1, width, 2]);
                    }
                });
            }
        });
        assert_eq!(cache.entries.lock().unwrap().len(), 4);
        assert!(cache.clone().entries.lock().unwrap().is_empty());
    }

    #[test]
    fn new_shapes_replace_old_grids_and_oversized_grids_stay_uncached() {
        let device = Device::flex();
        let cache = DecodeCache::<1, 1>::default();
        for width in [1, 2, 3, 4, 5, 65_537] {
            assert_eq!(
                cache.grid([(1, width, 8)], &device).anchors.dims(),
                [1, width, 2]
            );
        }
        let entries = cache.entries.lock().unwrap();
        let widths: Vec<_> = entries.iter().map(|(levels, _)| levels[0].1).collect();
        assert_eq!(widths, [2, 3, 4, 5]);
    }
}
