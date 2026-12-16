//! Compare automatic GPU prediction against eager execution across many shapes
//! and model lifetimes in one process. Pass the benchmark weights directory,
//! eight single-image inputs, then eight batch inputs in report order.
use montgomery::{ModelTask, Prediction, Predictor, Result};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let dir = args.next().ok_or("expected a Burnpack directory")?;
    let images = args
        .map(image::open)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if images.len() != 16 {
        return Err("expected eight single-image and eight batch inputs".into());
    }
    let mut paths = std::fs::read_dir(dir)?
        .map(|entry| entry.map(|file| file.path()))
        .collect::<std::io::Result<Vec<PathBuf>>>()?;
    paths.retain(|p| p.extension().is_some_and(|ext| ext == "bpk"));
    if paths.is_empty() {
        return Err("no Burnpacks found".into());
    }
    paths.sort();
    for path in paths {
        let auto = Predictor::new_on_gpu(&path)?;
        let eager = Predictor::new_on_device(&path, montgomery::default_wgpu_device().0)?;
        let mut checked = 0;
        let mut compare = |x: Prediction, y: Prediction| {
            checked += 1;
            assert!(x == y, "{} differs at prediction {checked}", path.display());
        };
        // Revisit old canvases after interleaving other aspect ratios.
        for i in [0, 5, 0, 5, 1, 2, 3, 1, 4, 6, 7, 5, 3, 0, 7, 4, 6, 2] {
            compare(auto.inference(&images[i])?, eager.inference(&images[i])?);
        }
        if matches!(auto.task(), ModelTask::Detection | ModelTask::Segmentation) {
            // Alternate box-only and mask results. Finish with a mixed-shape batch.
            for (start, n) in [
                (8, 4),
                (12, 4),
                (8, 4),
                (12, 4),
                (8, 1),
                (10, 1),
                (13, 1),
                (8, 4),
                (9, 2),
                (11, 2),
                (13, 2),
                (0, 8),
            ] {
                let batch = &images[start..start + n];
                let x = auto.predict_batch(batch);
                let y = eager.predict_batch(batch);
                assert_eq!((x.len(), y.len()), (n, n));
                for (a, b) in x.into_iter().zip(y) {
                    compare(Prediction::Detections(a), Prediction::Detections(b));
                }
                if auto.task() == ModelTask::Segmentation {
                    let x = auto.predict_segmentation_batch(batch)?;
                    let y = eager.predict_segmentation_batch(batch)?;
                    assert_eq!((x.len(), y.len()), (n, n));
                    for (a, b) in x.into_iter().zip(y) {
                        compare(Prediction::Segmentations(a), Prediction::Segmentations(b));
                    }
                }
            }
        }
        println!("{} {checked} checked", path.display());
    }
    Ok(())
}
