//! Class selection in the heads' native [batch, class, anchor] storage order.

use super::into_floats;
use burn::tensor::{Tensor, TensorData, Transaction};

#[cfg(feature = "gpu")]
#[path = "score_gpu.rs"]
mod gpu;

#[derive(Clone, Copy)]
pub(crate) enum Selection {
    Classic,
    EndToEnd(usize),
}

/// (confidence, anchor index, class index). The anchor also indexes mask coefficients.
pub(crate) type ScoredAnchor = (f32, usize, usize);

/// Read the other head outputs and scores together. Packed rows carry every qualifying
/// end-to-end class or explicitly request a full read when an anchor has more than two.
pub(crate) fn read<const N: usize>(
    transaction: Transaction,
    scores: Tensor<3>,
    selection: Selection,
    threshold: f32,
) -> ([TensorData; N], Vec<Vec<ScoredAnchor>>) {
    let [batch, anchors, classes] = scores.dims();
    let from_planes = |data: TensorData| {
        let planes = into_floats(data);
        (0..batch)
            .map(|i| {
                let planes = &planes[i * anchors * classes..(i + 1) * anchors * classes];
                match selection {
                    Selection::Classic => classic(planes, anchors, classes, threshold),
                    Selection::EndToEnd(limit) => {
                        let mut best = vec![f32::NEG_INFINITY; anchors];
                        for class in 0..classes {
                            for (best, &score) in best
                                .iter_mut()
                                .zip(&planes[class * anchors..(class + 1) * anchors])
                            {
                                if score > *best {
                                    *best = score;
                                }
                            }
                        }
                        end_to_end(&best, threshold, limit, |anchor, push| {
                            for class in 0..classes {
                                let score = planes[class * anchors + anchor];
                                if score >= threshold {
                                    push(score, class);
                                }
                            }
                        })
                    }
                }
            })
            .collect()
    };

    #[cfg(feature = "gpu")]
    if let Some(packed) = gpu::compact(&scores, selection, threshold) {
        let (outputs, data) = split(transaction.register(packed).execute());
        let rows = data.try_into_vec::<u32>().expect("u32 packed scores");
        let selected = match selection {
            Selection::Classic => (0..batch)
                .map(|image| {
                    rows[image * anchors * 2..(image + 1) * anchors * 2]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .enumerate()
                        .filter_map(|(anchor, row)| {
                            let score = f32::from_bits(row[0]);
                            if score < threshold {
                                None
                            } else {
                                Some((score, anchor, row[1] as usize))
                            }
                        })
                        .collect()
                })
                .collect(),
            Selection::EndToEnd(limit) => {
                let (pairs, remainder) = rows.as_chunks::<4>();
                debug_assert!(remainder.is_empty());
                if pairs.iter().any(|row| row[0] == gpu::OVERFLOW) {
                    from_planes(scores.swap_dims(1, 2).into_data())
                } else {
                    (0..batch)
                        .map(|image| {
                            let pairs = &pairs[image * anchors..(image + 1) * anchors];
                            let best = pairs
                                .iter()
                                .map(|row| f32::from_bits(row[1]).max(f32::from_bits(row[3])))
                                .collect::<Vec<_>>();
                            end_to_end(&best, threshold, limit, |anchor, push| {
                                let row = pairs[anchor];
                                for [class, bits] in [[row[0], row[1]], [row[2], row[3]]] {
                                    if class != gpu::EMPTY {
                                        push(f32::from_bits(bits), class as usize);
                                    }
                                }
                            })
                        })
                        .collect()
                }
            }
        };
        return (outputs, selected);
    }
    let (outputs, planes) = split(transaction.register(scores.swap_dims(1, 2)).execute());
    (outputs, from_planes(planes))
}

fn split<const N: usize>(mut tensors: Vec<TensorData>) -> ([TensorData; N], TensorData) {
    let scores = tensors.pop().expect("scores registered last");
    (tensors.try_into().expect("registered output count"), scores)
}

fn classic(scores: &[f32], anchors: usize, classes: usize, threshold: f32) -> Vec<ScoredAnchor> {
    let mut planes = scores.chunks(anchors.max(1)).take(classes);
    let mut best_scores = planes.next().unwrap_or_default().to_vec();
    for plane in planes {
        for (best, &score) in best_scores.iter_mut().zip(plane) {
            if score.total_cmp(best).is_gt() {
                *best = score;
            }
        }
    }
    best_scores
        .into_iter()
        .enumerate()
        .filter_map(|(anchor, score)| {
            if score < threshold {
                return None;
            }
            let class = (0..classes)
                .rfind(|&class| scores[class * anchors + anchor].to_bits() == score.to_bits())
                .expect("best score came from a class plane");
            Some((score, anchor, class))
        })
        .collect()
}

/// Preserve the head's two-stage top-k, including unstable tie order at either cutoff.
fn end_to_end(
    best: &[f32],
    threshold: f32,
    limit: usize,
    collect: impl Fn(usize, &mut dyn FnMut(f32, usize)),
) -> Vec<ScoredAnchor> {
    let keep = limit.min(best.len());
    let mut anchors = (0..best.len())
        .filter(|&i| best[i] >= threshold)
        .collect::<Vec<_>>();
    if anchors.len() > keep {
        anchors.select_nth_unstable_by(keep, |&a, &b| best[b].total_cmp(&best[a]));
        anchors.truncate(keep);
    }
    anchors.sort_unstable_by(|&a, &b| best[b].total_cmp(&best[a]));
    let mut pairs = Vec::new();
    for (selected, &anchor) in anchors.iter().enumerate() {
        collect(anchor, &mut |score, class| {
            pairs.push((score, selected, class))
        });
    }
    if pairs.len() > keep {
        pairs.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0));
        pairs.truncate(keep);
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    for (_, index, _) in &mut pairs {
        *index = anchors[*index];
    }
    pairs
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use burn::tensor::Device;

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_score_selection_matches_flex_for_sparse_and_overflow_rows() {
        let (gpu, _) = crate::default_wgpu_device();
        let anchors = 1024;
        let classes = 80;
        let mut data = vec![0.0; anchors * classes];
        for (i, score) in data.iter_mut().enumerate() {
            *score = match i % 127 {
                0 => 0.5,
                1 => f32::NAN,
                2 => -f32::NAN,
                3 => -0.0,
                4 => f32::INFINITY,
                _ => 0.0,
            };
        }
        for force_overflow in [false, true] {
            if force_overflow {
                for class in 0..3 {
                    data[class * anchors + 1] = 0.25;
                }
            }
            let input = |device: &Device| {
                Tensor::from_data(TensorData::new(data.clone(), [1, classes, anchors]), device)
                    .swap_dims(1, 2)
            };
            let host = input(&Device::flex());
            let device = input(&gpu);
            for selection in [Selection::Classic, Selection::EndToEnd(300)] {
                assert!(super::gpu::compact(&device, selection, 0.25).is_some());
                for threshold in [0.25, 0.001, f32::NAN] {
                    let selected_bits = |tensor| {
                        read::<0>(Transaction::default(), tensor, selection, threshold)
                            .1
                            .remove(0)
                            .into_iter()
                            .map(|(score, anchor, class)| (score.to_bits(), anchor, class))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(selected_bits(device.clone()), selected_bits(host.clone()));
                }
            }
        }
    }
}
