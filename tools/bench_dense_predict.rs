//! Benchmark predecoded images through the public GPU predictor, including host output.
use std::{env, fs, path::PathBuf, time::Instant};

use montgomery::{ModelTask, Predictor};

fn main() -> montgomery::Result<()> {
    let mut args = env::args_os().skip(1);
    let weights = PathBuf::from(args.next().ok_or("expected Burnpack")?);
    let output = PathBuf::from(args.next().ok_or("expected output directory or -")?);
    let images = args.map(image::open).collect::<Result<Vec<_>, _>>()?;
    if images.is_empty() {
        return Err("at least one image is required".into());
    }
    let predictor = Predictor::new_on_gpu(weights)?;
    let save = output != std::path::Path::new("-");
    if save {
        fs::create_dir_all(&output)?;
    }
    let mut priming = Vec::with_capacity(images.len());
    let mut times = Vec::with_capacity(images.len() * 2);
    // Prime every input shape once, then time two passes in the same order.
    for pass in 0..3 {
        for (index, image) in images.iter().enumerate() {
            let start = Instant::now();
            let dump = save && pass == 2;
            let (elapsed, bytes) = match predictor.task() {
                ModelTask::Semantic => {
                    let map = predictor.predict_semantic(image)?;
                    (
                        start.elapsed(),
                        dump.then(|| {
                            map.data
                                .into_iter()
                                .flat_map(u32::to_le_bytes)
                                .collect::<Vec<_>>()
                        }),
                    )
                }
                ModelTask::Depth => {
                    let map = predictor.predict_depth(image)?;
                    (
                        start.elapsed(),
                        dump.then(|| {
                            map.data
                                .into_iter()
                                .flat_map(f32::to_le_bytes)
                                .collect::<Vec<_>>()
                        }),
                    )
                }
                _ => return Err("expected a semantic segmentation or depth model".into()),
            };
            let samples = if pass == 0 { &mut priming } else { &mut times };
            samples.push(elapsed.as_secs_f64() * 1000.0);
            if let Some(bytes) = bytes {
                fs::write(output.join(format!("{index}.bin")), bytes)?;
            }
        }
    }
    eprintln!("priming_ms {}", serde_json::to_string(&priming)?);
    println!("{}", serde_json::to_string(&times)?);
    Ok(())
}
