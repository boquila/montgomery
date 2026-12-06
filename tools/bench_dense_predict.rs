//! Benchmark predecoded images through the public predictor, including host output.
use std::{fs, num::NonZeroUsize, path::PathBuf, time::Instant};

use clap::Parser;
use montgomery::{ModelTask, Prediction, Predictor};

#[cfg(windows)]
#[path = "../src/windows_allocator.rs"]
mod windows_allocator;

#[derive(Parser)]
struct Args {
    /// Run on the Flex CPU backend. The default is WGPU.
    #[arg(long)]
    cpu: bool,
    /// Time one warmup and three complete detection or segmentation passes.
    #[arg(long)]
    batch: Option<NonZeroUsize>,
    weights: PathBuf,
    output: PathBuf,
    #[arg(required = true)]
    images: Vec<PathBuf>,
}

fn main() -> montgomery::Result<()> {
    let Args {
        cpu,
        batch,
        weights,
        output,
        images,
    } = Args::parse();
    let images = images
        .iter()
        .map(image::open)
        .collect::<Result<Vec<_>, _>>()?;
    let loading = Instant::now();
    let predictor = if cpu {
        Predictor::new_on_device(weights, burn::tensor::Device::flex())?
    } else {
        Predictor::new_on_gpu(weights)?
    };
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
                    Prediction::Embeddings(features) => features.image_embedding.len(),
                    Prediction::Points(points) => points.len(),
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
            let output = std::hint::black_box(predict(chunk)?);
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
