use super::{Case, ModelTask, Result, Training};
use crate::TemporaryWorkspace;
use montgomery::training::runtime::{TrainingInitialization, TrainingRequest, benchmark_training};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

fn workspace() -> Result<TemporaryWorkspace> {
    let id = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let path = std::env::temp_dir().join(format!("montgomery-bench-{}-{id}", std::process::id()));
    fs::create_dir(&path)?;
    Ok(TemporaryWorkspace(path))
}

// Keep the source images and annotations identical across machines and revisions.
fn generated(root: &Path, task: ModelTask, count: usize) -> Result<PathBuf> {
    let manifest = root.join("data.yaml");
    let classification = task == ModelTask::Classification;
    let (header, label) = match task {
        ModelTask::Detection => ("format: yolo\nnames: [object]\n", "0 0.5 0.5 0.5 0.5\n"),
        ModelTask::Segmentation => (
            "format: yolo\nnames: [object]\n",
            "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n",
        ),
        ModelTask::PointDetection => ("task: point-detect\n", "0.5 0.5\n"),
        ModelTask::Classification => ("format: classification-folders\n", ""),
        _ => return Err("unsupported training task".into()),
    };
    let split = if classification {
        "train"
    } else {
        "images/train"
    };
    fs::write(&manifest, format!("{header}train: {split}\n"))?;
    let images = root.join(split);
    let labels = root.join("labels/train");
    if classification {
        for class in ["a", "b"] {
            fs::create_dir_all(images.join(class))?;
        }
    } else {
        fs::create_dir_all(&images)?;
        fs::create_dir_all(&labels)?;
    }
    let mut samples = Vec::new();
    for color in [0, 255] {
        let image = image::RgbImage::from_fn(256, 256, |x, y| {
            if (64..192).contains(&x) && (64..192).contains(&y) {
                image::Rgb([color, 255 - color, 128])
            } else {
                image::Rgb([x as u8, y as u8, (x ^ y) as u8])
            }
        });
        let mut bytes = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut bytes).encode_image(&image)?;
        samples.push(bytes);
    }
    for i in 0..count.max(if classification { 2 } else { 1 }) {
        let dir = if classification {
            images.join(["a", "b"][i % 2])
        } else {
            fs::write(labels.join(format!("{i:08}.txt")), label)?;
            images.clone()
        };
        fs::write(dir.join(format!("{i:08}.jpg")), &samples[i % 2])?;
    }
    Ok(manifest)
}

#[test]
fn generated_manifests_load_for_each_training_task() {
    use montgomery::dataset::manifest::DatasetManifest;
    for task in [
        ModelTask::Detection,
        ModelTask::Segmentation,
        ModelTask::PointDetection,
        ModelTask::Classification,
    ] {
        let dir = workspace().unwrap();
        let path = generated(&dir.0, task, 3).unwrap();
        let data = DatasetManifest::load(path).unwrap();
        assert_eq!(data.train_images.len(), 3);
        assert_eq!(
            data.class_names.len(),
            if task == ModelTask::Classification {
                2
            } else {
                1
            }
        );
    }
}

pub(super) fn measure(case: &Case) -> Result<Training> {
    let workspace = workspace()?;
    let data = match &case.data {
        Some(path) => path.clone(),
        None => {
            let count = case
                .steps
                .checked_mul(case.batch)
                .ok_or("training image count overflow")?;
            if count > 100_000 {
                return Err(
                    "generated benchmark exceeds 100,000 images. Reduce --steps or provide --data"
                        .into(),
                );
            }
            generated(&workspace.0, case.model.task(), count)?
        }
    };
    let request = TrainingRequest {
        initialization: case
            .weights
            .clone()
            .map(TrainingInitialization::Pretrained)
            .unwrap_or(TrainingInitialization::Scratch(case.model)),
        data: Some(data),
        epochs: case.warmup + case.runs,
        learning_rate: None,
        batch_size: case.batch,
        accumulation: 1,
        workers: case.workers,
        prefetch: 2,
        image_size: case.imgsz,
        point_stride: None,
        train_backbone: None,
        seed: 0,
        run_root: workspace.0.join("runs"),
        name: "bench".into(),
        dry_run: false,
        val_confidence: None,
        val_iou: None,
        point_radius: None,
        max_detections: None,
        validation_enabled: false,
        export_artifacts: false,
        checkpoint_interval: 1,
    };
    let stats = benchmark_training(request, case.steps)?;
    if stats.epoch_ms.len() != case.warmup + case.runs
        || !stats.losses.iter().all(|l| l.is_finite())
    {
        return Err("training did not finish with finite losses".into());
    }
    Ok(Training {
        model: stats.model,
        adapter: stats.adapter,
        input_size_px: stats.input_size,
        dataset: stats.dataset_fingerprint,
        images_per_epoch: stats.images,
        epoch_ms: stats.epoch_ms,
        losses: stats.losses,
    })
}
