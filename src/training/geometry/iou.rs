use super::boxes::BoxXyxy;

fn intersection(a: BoxXyxy, b: BoxXyxy) -> f32 {
    let intersection_width = (a.xmax.min(b.xmax) - a.xmin.max(b.xmin)).max(0.0);
    let intersection_height = (a.ymax.min(b.ymax) - a.ymin.max(b.ymin)).max(0.0);
    intersection_width * intersection_height
}

pub fn iou(a: BoxXyxy, b: BoxXyxy) -> f32 {
    let intersection = intersection(a, b);
    intersection / (a.area() + b.area() - intersection + 1e-7)
}

/// Complete IoU in the form used by Ultralytics' detection loss.
pub fn ciou(a: BoxXyxy, b: BoxXyxy) -> f32 {
    let intersection = intersection(a, b);
    let (aw, ah) = (a.xmax - a.xmin, a.ymax - a.ymin + 1e-7);
    let (bw, bh) = (b.xmax - b.xmin, b.ymax - b.ymin + 1e-7);
    let overlap = intersection / (aw * ah + bw * bh - intersection + 1e-7);
    let center_distance = ((b.xmin + b.xmax - a.xmin - a.xmax).powi(2)
        + (b.ymin + b.ymax - a.ymin - a.ymax).powi(2))
        * 0.25;
    let enclosing_width = a.xmax.max(b.xmax) - a.xmin.min(b.xmin);
    let enclosing_height = a.ymax.max(b.ymax) - a.ymin.min(b.ymin);
    let diagonal = enclosing_width.powi(2) + enclosing_height.powi(2) + 1e-7;
    let v =
        (4.0 / std::f64::consts::PI.powi(2)) as f32 * ((bw / bh).atan() - (aw / ah).atan()).powi(2);
    let alpha = v / (v - overlap + (1.0 + 1e-7));
    overlap - (center_distance / diagonal + alpha * v)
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
