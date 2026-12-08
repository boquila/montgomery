use crate::PointDetection;
use serde::Serialize;

/// Confidence-ordered, nearest unmatched label within this source-pixel distance.
pub const MATCH_RADIUS_PX: f32 = 8.0;

pub(crate) struct PointEvaluator {
    radius_px: f32,
    distances: Vec<f32>,
    predicted: usize,
    labeled: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PointMetrics {
    pub radius_px: f32,
    pub confidence: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tiling: Option<crate::PointTiling>,
    pub matched: usize,
    pub predictions: usize,
    pub labels: usize,
    pub precision: f32,
    pub recall: f32,
    pub f1: f32,
    pub median_distance_px: Option<f32>,
}

impl PointEvaluator {
    pub fn new(radius_px: f32) -> Self {
        Self {
            radius_px,
            distances: Vec::new(),
            predicted: 0,
            labeled: 0,
        }
    }

    /// The shared decoder supplies predictions in descending confidence order.
    pub fn update(&mut self, predictions: &[PointDetection], labels: &[[f32; 2]]) {
        self.predicted += predictions.len();
        self.labeled += labels.len();
        let mut used = vec![false; labels.len()];
        for p in predictions {
            let nearest = labels
                .iter()
                .enumerate()
                .filter(|(i, _)| !used[*i])
                .map(|(i, [x, y])| (i, (x - p.x).hypot(y - p.y)))
                .filter(|(_, d)| *d <= self.radius_px)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((i, d)) = nearest {
                used[i] = true;
                self.distances.push(d);
            }
        }
    }

    pub fn finish(mut self, confidence: f32, tiling: Option<crate::PointTiling>) -> PointMetrics {
        self.distances.sort_by(f32::total_cmp);
        let n = self.distances.len();
        let median_distance_px =
            (n > 0).then(|| (self.distances[(n - 1) / 2] + self.distances[n / 2]) * 0.5);
        PointMetrics {
            radius_px: self.radius_px,
            confidence,
            tiling,
            matched: n,
            predictions: self.predicted,
            labels: self.labeled,
            precision: n as f32 / self.predicted.max(1) as f32,
            recall: n as f32 / self.labeled.max(1) as f32,
            f1: 2. * n as f32 / (self.predicted + self.labeled).max(1) as f32,
            median_distance_px,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matching_radius_is_measured_in_source_pixels() {
        let p = PointDetection {
            x: 3.,
            y: 4.,
            confidence: 0.7,
        };
        for (radius, matches) in [(4.99, 0), (5.0, 1)] {
            let mut evaluator = PointEvaluator::new(radius);
            evaluator.update(&[p], &[[0., 0.]]);
            let metrics = evaluator.finish(0.25, None);
            assert_eq!(metrics.radius_px, radius);
            assert_eq!(metrics.matched, matches);
            assert_eq!(metrics.f1, matches as f32);
        }
    }

    #[test]
    fn duplicates_background_and_even_median() {
        let mut e = PointEvaluator::new(MATCH_RADIUS_PX);
        let p = |x| PointDetection {
            x,
            y: 0.,
            confidence: 0.9,
        };
        e.update(&[p(1.), p(2.), p(27.)], &[[0., 0.], [20., 0.]]);
        e.update(&[p(0.)], &[]);
        e.update(&[], &[[0., 0.]]);
        let m = e.finish(0.25, None);
        assert_eq!(
            (m.matched, m.predictions, m.labels, m.median_distance_px),
            (2, 4, 3, Some(4.))
        );
        assert_eq!(
            PointEvaluator::new(MATCH_RADIUS_PX)
                .finish(0.25, None)
                .median_distance_px,
            None
        );
    }
}
