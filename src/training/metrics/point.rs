use crate::PointDetection;
use serde::Serialize;

/// Confidence-ordered, nearest unmatched label within this source-pixel distance.
pub const MATCH_RADIUS_PX: f32 = 8.0;

#[derive(Default)]
pub(crate) struct PointEvaluator {
    distances: Vec<f32>,
    predicted: usize,
    labeled: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PointMetrics {
    pub radius_px: f32,
    pub confidence: f32,
    pub matched: usize,
    pub predictions: usize,
    pub labels: usize,
    pub precision: f32,
    pub recall: f32,
    pub median_distance_px: Option<f32>,
}

impl PointEvaluator {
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
                .filter(|(_, d)| *d <= MATCH_RADIUS_PX)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((i, d)) = nearest {
                used[i] = true;
                self.distances.push(d);
            }
        }
    }

    pub fn finish(mut self, confidence: f32) -> PointMetrics {
        self.distances.sort_by(f32::total_cmp);
        let n = self.distances.len();
        let median_distance_px =
            (n > 0).then(|| (self.distances[(n - 1) / 2] + self.distances[n / 2]) * 0.5);
        PointMetrics {
            radius_px: MATCH_RADIUS_PX,
            confidence,
            matched: n,
            predictions: self.predicted,
            labels: self.labeled,
            precision: n as f32 / self.predicted.max(1) as f32,
            recall: n as f32 / self.labeled.max(1) as f32,
            median_distance_px,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplicates_background_and_even_median() {
        let mut e = PointEvaluator::default();
        let p = |x| PointDetection {
            x,
            y: 0.,
            confidence: 0.9,
        };
        e.update(&[p(1.), p(2.), p(27.)], &[[0., 0.], [20., 0.]]);
        e.update(&[p(0.)], &[]);
        e.update(&[], &[[0., 0.]]);
        let m = e.finish(0.25);
        assert_eq!(
            (m.matched, m.predictions, m.labels, m.median_distance_px),
            (2, 4, 3, Some(4.))
        );
        assert_eq!(
            PointEvaluator::default().finish(0.25).median_distance_px,
            None
        );
    }
}
