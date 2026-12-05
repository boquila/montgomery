use super::boxes::BoxXyxy;

fn intersection(a: BoxXyxy, b: BoxXyxy) -> f32 {
    let intersection_width = (a.xmax.min(b.xmax) - a.xmin.max(b.xmin)).max(0.0);
    let intersection_height = (a.ymax.min(b.ymax) - a.ymin.max(b.ymin)).max(0.0);
    intersection_width * intersection_height
}

pub fn iou(a: BoxXyxy, b: BoxXyxy) -> f32 {
    let intersection = intersection(a, b);
    if intersection == 0.0 {
        return 0.0;
    }
    intersection / (a.area() + b.area() - intersection + 1e-7)
}

/// Complete IoU in the form used by Ultralytics' detection loss.
pub fn ciou(a: BoxXyxy, b: BoxXyxy) -> f32 {
    CiouTarget::new(a).ciou(b)
}

/// Box terms shared across the anchor comparisons for a single ground-truth object.
pub(crate) struct CiouTarget {
    bbox: BoxXyxy,
    area: f32,
    angle: f32,
}

impl CiouTarget {
    pub(crate) fn new(bbox: BoxXyxy) -> Self {
        let width = bbox.xmax - bbox.xmin;
        let height = bbox.ymax - bbox.ymin + 1e-7;
        Self {
            bbox,
            area: width * height,
            angle: (width / height).atan(),
        }
    }

    pub(crate) fn ciou(&self, b: BoxXyxy) -> f32 {
        let a = self.bbox;
        let intersection = intersection(a, b);
        let (bw, bh) = (b.xmax - b.xmin, b.ymax - b.ymin + 1e-7);
        let overlap = intersection / (self.area + bw * bh - intersection + 1e-7);
        let center_distance = ((b.xmin + b.xmax - a.xmin - a.xmax).powi(2)
            + (b.ymin + b.ymax - a.ymin - a.ymax).powi(2))
            * 0.25;
        let enclosing_width = a.xmax.max(b.xmax) - a.xmin.min(b.xmin);
        let enclosing_height = a.ymax.max(b.ymax) - a.ymin.min(b.ymin);
        let diagonal = enclosing_width.powi(2) + enclosing_height.powi(2) + 1e-7;
        let v =
            (4.0 / std::f64::consts::PI.powi(2)) as f32 * ((bw / bh).atan() - self.angle).powi(2);
        let alpha = v / (v - overlap + (1.0 + 1e-7));
        overlap - (center_distance / diagonal + alpha * v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_primitives_cover_disjoint_and_identical_boxes() {
        let a = BoxXyxy::new([0.0, 0.0, 10.0, 10.0]).unwrap();
        let b = BoxXyxy::new([20.0, 20.0, 30.0, 30.0]).unwrap();
        assert!((iou(a, a) - 1.0).abs() < 1e-6);
        assert_eq!(iou(a, b), 0.0);
        assert!(ciou(a, b) < 0.0);
    }
}
