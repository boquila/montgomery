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
    let (device, _) = montgomery::default_wgpu_device();
    let predictor = Predictor::new_on_device(weights, device)?;
    let save = output != std::path::Path::new("-");
    if save {
        fs::create_dir_all(&output)?;
    }
    let mut times = Vec::new();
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
            if pass != 0 {
                times.push(elapsed.as_secs_f64() * 1000.0);
            }
            if let Some(bytes) = bytes {
                fs::write(output.join(format!("{index}.bin")), bytes)?;
            }
        }
    }
    println!("{}", serde_json::to_string(&times)?);
    Ok(())
}
