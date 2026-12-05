use serde::{Deserialize, Serialize};

pub use crate::models::FeatureLevelLayout;
use crate::models::decode::DecodeGrid;
use burn::tensor::Device;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AnchorPoint {
    /// Anchor center in feature-grid coordinates.
    pub grid_xy: [f32; 2],
    pub stride: f32,
    pub level: usize,
    pub index: usize,
}

impl AnchorPoint {
    pub(crate) fn center_xy(self) -> [f32; 2] {
        self.grid_xy.map(|v| v * self.stride)
    }
}

pub fn make_anchors(levels: &[FeatureLevelLayout]) -> Vec<AnchorPoint> {
    let mut anchors =
        Vec::with_capacity(levels.iter().map(|level| level.height * level.width).sum());
    for (level_index, level) in levels.iter().enumerate() {
        for y in 0..level.height {
            for x in 0..level.width {
                anchors.push(AnchorPoint {
                    grid_xy: [x as f32 + 0.5, y as f32 + 0.5],
                    stride: level.stride as f32,
                    level: level_index,
                    index: anchors.len(),
                });
            }
        }
    }
    anchors
}

/// Reuse the current feature layout. YOLOX needs only host points, while TAL also uses device tensors.
#[derive(Debug, Default)]
pub struct AnchorCache {
    levels: Vec<FeatureLevelLayout>,
    points: Arc<[AnchorPoint]>,
    device_grid: Option<(Device, usize, DecodeGrid)>,
}

impl AnchorCache {
    pub(crate) fn points(&mut self, levels: &[FeatureLevelLayout]) -> &[AnchorPoint] {
        if self.levels != levels {
            self.levels.clear();
            self.levels.extend_from_slice(levels);
            self.points = make_anchors(levels).into();
            self.device_grid = None;
        }
        &self.points
    }

    pub(crate) fn tensors(
        &mut self,
        levels: &[FeatureLevelLayout],
        device: &Device,
        bins: usize,
    ) -> (Arc<[AnchorPoint]>, &DecodeGrid) {
        let count = self.points(levels).len();
        let dtype = device.settings().float_dtype.into();
        if self
            .device_grid
            .as_ref()
            .is_none_or(|(last, last_bins, grid)| {
                last != device
                    || last.gradient_checkpointing_strategy()
                        != device.gradient_checkpointing_strategy()
                    || grid.anchors.dtype() != dtype
                    || *last_bins != bins
            })
        {
            let layout = levels.iter().map(|l| (l.height, l.width, l.stride));
            let grid = DecodeGrid::new(layout, count, bins, 0.5, device);
            self.device_grid = Some((device.clone(), bins, grid));
        }
        (
            self.points.clone(),
            &self.device_grid.as_ref().expect("initialized grid").2,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caches_points_separately_from_device_and_projection() {
        let device = Device::flex();
        let mut cache = AnchorCache::default();
        let layout = FeatureLevelLayout::from_image([8, 32], [8]);
        assert_eq!(cache.points(&layout), make_anchors(&layout));
        assert!(cache.device_grid.is_none());
        let (first, _) = cache.tensors(&layout, &device, 1);
        let (reused, grid) = cache.tensors(&layout, &device, 4);
        assert!(Arc::ptr_eq(&first, &reused));
        let distances = grid.dfl_distances(burn::tensor::Tensor::zeros([1, 16, 4], &device));
        assert_eq!(distances.into_data().as_slice::<f32>().unwrap(), &[1.5; 16]);
        let (reused, grid) = cache.tensors(&layout, &device.autodiff(), 4);
        assert!(Arc::ptr_eq(&first, &reused));
        assert!(grid.anchors.device().is_autodiff());
        let square = FeatureLevelLayout::from_image([32, 32], [16]);
        assert_eq!(cache.points(&square), make_anchors(&square));
        assert!(!Arc::ptr_eq(&first, &cache.points));
        assert!(cache.device_grid.is_none());
    }

    #[test]
    fn supports_two_level_heads() {
        let anchors = make_anchors(&[
            FeatureLevelLayout {
                height: 2,
                width: 3,
                stride: 16,
            },
            FeatureLevelLayout {
                height: 1,
                width: 1,
                stride: 32,
            },
        ]);
        assert_eq!(anchors.len(), 7);
        assert_eq!(anchors[6].grid_xy, [0.5, 0.5]);
        assert_eq!(anchors[6].level, 1);
    }
}
