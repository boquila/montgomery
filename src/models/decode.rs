use burn::tensor::{Device, Tensor, TensorData, activation::softmax};
use std::sync::Mutex;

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
