//! Benchmark predecoded images through the public GPU predictor, including host output.
use std::{env, fs, path::PathBuf, time::Instant};

use montgomery::{ModelTask, Prediction, Predictor};

#[cfg(windows)]
#[path = "../src/windows_allocator.rs"]
mod windows_allocator;

fn main() -> montgomery::Result<()> {
    let mut args = env::args_os().skip(1).peekable();
    let batch = if args.next_if(|arg| arg == "--batch").is_some() {
        Some(
            args.next()
                .and_then(|n| n.to_str()?.parse::<std::num::NonZeroUsize>().ok())
                .ok_or("--batch requires a positive integer")?,
        )
    } else {
        None
    };
    let weights = PathBuf::from(args.next().ok_or("expected Burnpack")?);
    let output = PathBuf::from(args.next().ok_or("expected output directory or -")?);
    let images = args.map(image::open).collect::<Result<Vec<_>, _>>()?;
    if images.is_empty() {
        return Err("at least one image is required".into());
    }
    let loading = Instant::now();
    let predictor = Predictor::new_on_gpu(weights)?;
    eprintln!("load_ms {}", loading.elapsed().as_secs_f64() * 1000.0);
    eprintln!("imgsz {}", predictor.input_size());
    let save = output != std::path::Path::new("-");
    if let Some(batch) = batch {
        if save {
            return Err("--batch requires - for the output directory".into());
        }
        return match predictor.task() {
            ModelTask::Detection => batch_times(&images, batch.get(), |chunk| {
                Ok(predictor.predict_batch(chunk))
            }),
            ModelTask::Segmentation => batch_times(&images, batch.get(), |chunk| {
                predictor.predict_segmentation_batch(chunk)
            }),
            _ => Err("--batch requires a detector or instance segmenter".into()),
        };
    }
    if save {
        fs::create_dir_all(&output)?;
    }
    let mut priming = Vec::with_capacity(images.len());
    let mut output_counts = Vec::with_capacity(images.len());
    let mut times = Vec::with_capacity(images.len() * 2);
    // Prime every input shape once, then time two passes in the same order.
    for pass in 0..3 {
        for (index, image) in images.iter().enumerate() {
            let start = Instant::now();
            let prediction = predictor.inference(image)?;
            let elapsed = start.elapsed();
            if pass == 0 {
                let count = match &prediction {
                    Prediction::Classifications(items) => items.len(),
                    Prediction::Detections(items) => items.len(),
                    Prediction::Segmentations(items) => {
                        for item in items {
                            assert_eq!(
                                (item.mask.width, item.mask.height),
                                (image.width(), image.height())
                            );
                        }
                        items.len()
                    }
                    Prediction::Semantics(map) => map.data.len(),
                    Prediction::Depth(map) => map.data.len(),
                };
                output_counts.push(count);
            }
            if save && pass == 2 {
                let bytes: Vec<u8> = match prediction {
                    Prediction::Semantics(map) => {
                        map.data.into_iter().flat_map(u32::to_le_bytes).collect()
                    }
                    Prediction::Depth(map) => {
                        map.data.into_iter().flat_map(f32::to_le_bytes).collect()
                    }
                    _ => return Err("map export requires a semantic or depth model".into()),
                };
                fs::write(output.join(format!("{index}.bin")), bytes)?;
            }
            let samples = if pass == 0 { &mut priming } else { &mut times };
            samples.push(elapsed.as_secs_f64() * 1000.0);
        }
    }
    eprintln!("priming_ms {}", serde_json::to_string(&priming)?);
    eprintln!("output_counts {}", serde_json::to_string(&output_counts)?);
    println!("{}", serde_json::to_string(&times)?);
    Ok(())
}

fn batch_times<T>(
    images: &[image::DynamicImage],
    batch: usize,
    predict: impl Fn(&[image::DynamicImage]) -> montgomery::Result<Vec<Vec<T>>>,
) -> montgomery::Result<()> {
    let mut passes = [0.0; 4];
    let mut counts = Vec::new();
    for (index, pass) in passes.iter_mut().enumerate() {
        for chunk in images.chunks(batch) {
            let start = Instant::now();
            let output = predict(chunk)?;
            *pass += start.elapsed().as_secs_f64() * 1000.0;
            if index == 0 {
                counts.extend(output.iter().map(Vec::len));
            }
        }
    }
    let [warmup, measured @ ..] = passes;
    let mut sorted = measured;
    sorted.sort_by(f64::total_cmp);
    println!(
        "{}",
        serde_json::json!({
            "batch": batch, "images": images.len(), "output_counts": counts, "warmup_ms": warmup, "pass_ms": measured,
            "images_per_second": images.len() as f64 * 1000.0 / sorted[1],
        })
    );
    Ok(())
}
