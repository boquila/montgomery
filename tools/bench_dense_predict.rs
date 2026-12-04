//! Benchmark predecoded images through the public GPU predictor, including host output.
use std::{env, fs, path::PathBuf, time::Instant};

use montgomery::{Prediction, Predictor};

#[cfg(windows)]
#[path = "../src/windows_allocator.rs"]
mod windows_allocator;

fn main() -> montgomery::Result<()> {
    let mut args = env::args_os().skip(1);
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
