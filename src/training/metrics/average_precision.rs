use std::collections::BTreeMap;

use super::detection::DetectionMetrics;

const THRESHOLDS: usize = 10;

#[derive(Debug, Default)]
pub(super) struct AveragePrecision {
    classes: BTreeMap<usize, ClassScores>,
}

#[derive(Debug, Default)]
struct ClassScores {
    support: usize,
    predictions: Vec<(f32, [i8; THRESHOLDS])>,
}

impl AveragePrecision {
    /// A prediction can claim only a target of its class in the same image.
    pub(super) fn update<'a, G: Copy>(
        &mut self,
        predictions: impl Iterator<Item = (&'a str, usize, f32, G)>,
        targets: impl Iterator<Item = (&'a str, usize, bool, G)>,
        iou: impl Fn(G, G) -> f32,
    ) {
        let mut groups = BTreeMap::new();
        for (image, class, crowd, target) in targets {
            let (_, truth): &mut (Vec<_>, Vec<_>) = groups.entry((image, class)).or_default();
            truth.push((crowd, target));
        }
        for (image, class, score, prediction) in predictions {
            groups
                .entry((image, class))
                .or_default()
                .0
                .push((score, prediction));
        }
        for ((_, class), (mut candidates, truth)) in groups {
            let scores = self.classes.entry(class).or_default();
            scores.support += truth.iter().filter(|(crowd, _)| !crowd).count();
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut used = vec![[false; THRESHOLDS]; truth.len()];
            let mut overlaps = Vec::with_capacity(truth.len());
            for (confidence, prediction) in candidates {
                overlaps.clear();
                let mut crowd_overlap = 0.0_f32;
                for (index, &(crowd, target)) in truth.iter().enumerate() {
                    let overlap = iou(prediction, target);
                    if crowd {
                        crowd_overlap = crowd_overlap.max(overlap);
                    } else if overlap >= 0.5 {
                        overlaps.push((index, overlap));
                    }
                }
                // Stable ties retain the original target order at equal overlap.
                overlaps.sort_by(|a, b| b.1.total_cmp(&a.1));
                let outcomes = std::array::from_fn(|i| {
                    let threshold = 0.5 + i as f32 * 0.05;
                    for &(target, overlap) in &overlaps {
                        if overlap < threshold {
                            break;
                        }
                        if !used[target][i] {
                            used[target][i] = true;
                            return 1;
                        }
                    }
                    if crowd_overlap >= threshold { -1 } else { 0 }
                });
                scores.predictions.push((confidence, outcomes));
            }
        }
    }

    pub(super) fn finish(self) -> DetectionMetrics {
        let mut support = BTreeMap::new();
        let mut ap = [0.0; THRESHOLDS];
        let (mut precision, mut recall) = (0.0, 0.0);
        for (id, mut class) in self.classes {
            if class.support == 0 {
                continue;
            }
            support.insert(id, class.support);
            class.predictions.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut curve = Vec::with_capacity(class.predictions.len());
            for (threshold, sum) in ap.iter_mut().enumerate() {
                curve.clear();
                let (mut tp, mut fp) = (0.0_f32, 0.0_f32);
                for (_, outcomes) in &class.predictions {
                    match outcomes[threshold] {
                        1 => tp += 1.0,
                        0 => fp += 1.0,
                        _ => continue,
                    }
                    curve.push((tp / (tp + fp), tp / class.support as f32));
                }
                *sum += interpolated_ap(&curve);
                if threshold == 0 {
                    let f1 = |(p, r): (f32, f32)| 2.0 * p * r / (p + r).max(1e-9);
                    if let Some((p, r)) = curve
                        .iter()
                        .copied()
                        .max_by(|a, b| f1(*a).total_cmp(&f1(*b)))
                    {
                        precision += p;
                        recall += r;
                    }
                }
            }
        }
        let classes = support.len().max(1) as f32;
        let ap = ap.map(|sum| sum / classes);
        DetectionMetrics {
            precision: precision / classes,
            recall: recall / classes,
            map_50: ap[0],
            map_50_95: ap.iter().sum::<f32>() / THRESHOLDS as f32,
            per_class_support: support,
        }
    }
}

/// COCO samples the precision envelope at 101 equally spaced recall thresholds.
fn interpolated_ap(curve: &[(f32, f32)]) -> f32 {
    let mut remaining = curve.len();
    let mut peak = 0.0_f32;
    let mut samples = [0.0; 101];
    for (point, precision) in samples.iter_mut().enumerate().rev() {
        let threshold = point as f32 / 100.0;
        while remaining != 0 && curve[remaining - 1].1 >= threshold {
            remaining -= 1;
            peak = peak.max(curve[remaining].0);
        }
        *precision = peak;
    }
    samples.iter().sum::<f32>() / 101.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_is_image_local_and_each_threshold_has_its_own_owners() {
        let mut scores = AveragePrecision::default();
        scores.update(
            [("b", 0, 0.9, 0.0), ("a", 0, 0.9, 0.6), ("a", 0, 0.8, 1.0)].into_iter(),
            [("a", 0, false, 1.0)].into_iter(),
            |overlap, _| overlap,
        );
        let metrics = scores.finish();
        assert_eq!(metrics.per_class_support[&0], 1);
        assert_eq!(
            (metrics.precision, metrics.recall, metrics.map_50),
            (1.0, 1.0, 1.0)
        );
        // The tied prediction in image a comes first. Above 0.60, only the third prediction hits.
        assert!((metrics.map_50_95 - (3.0 + 7.0 / 3.0) / 10.0).abs() < 1e-6);
    }

    #[test]
    fn crowd_only_suppresses_unmatched_predictions() {
        let mut scores = AveragePrecision::default();
        scores.update(
            [("a", 1, 0.9, 1.0), ("a", 1, 0.8, 1.0), ("b", 1, 0.7, 1.0)].into_iter(),
            [
                ("a", 1, true, 1.0),
                ("a", 1, false, 1.0),
                ("b", 1, false, 1.0),
            ]
            .into_iter(),
            |_, _| 1.0,
        );
        let metrics = scores.finish();
        assert_eq!(metrics.per_class_support[&1], 2);
        assert_eq!(
            (metrics.precision, metrics.recall, metrics.map_50_95),
            (1.0, 1.0, 1.0)
        );
    }
}
