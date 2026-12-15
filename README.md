<div align="center">

<picture>
  <img alt="Montgomery" src="/docs/logo.svg" width="58%">
</picture>

Native object detection, instance segmentation, semantic segmentation, depth estimation, and image classification in Rust with [Burn](https://burn.dev)

<h3>

[Performance](docs/performance-comparison.MD) | [Model support](#supported-models)

</h3>

[![CI](https://github.com/boquila/montgomery/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/boquila/montgomery/actions/workflows/ci.yml?query=event%3Apull_request)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-33da72)](LICENSE)

</div>

---

Montgomery is a Rust library and CLI for computer vision.

- Computer vision inference on CPU or GPU
- WGPU training with validation, resumable checkpoints, and ready-to-use exports
- Detection, instance segmentation, semantic segmentation, depth estimation, and classification
- Burnpack and ONNX export

Normal inference needs no Python, PyTorch, or ONNX Runtime.

![Instance segmentation produced by YOLO11n-seg](docs/dog_bike_man-segmentation.png)

## Supported models

| Model | Variants | Tasks |
| --- | --- | --- |
| YOLOX | `nano, tiny, s, m, l, x` | Detect |
| YOLOv3 | `tinyu` | Detect |
| YOLOv8 | `n, s, m, l, x` | Detect, segment, classify |
| YOLOv10 | `n, s, m, b, l, x` | Detect |
| YOLO11 | `n, s, m, l, x` | Detect, segment, classify |
| YOLO12 | `n, s, m, l, x` | Detect |
| YOLO26 | `n, s, m, l, x` | Detect, segment, semantic, depth, classify, point detection |
| DINOv3 | `S, S+, B, L, H+, 7B` / `T, S, B, L` | Embeddings, point detection |
| EfficientNetV2 | `s, m, l`, `speciesnet-crop`, `speciesnet-full` | Classify |

## Rust API

```rust,no_run
use montgomery::Model;

fn main() -> montgomery::Result<()> {
    let model = Model::new("yolo26n.bpk")?;

    let prediction = model.inference("image.jpg")?;
    for detection in prediction.detections().expect("detection model") {
        println!("{}: {:.1}%", detection.class_name, detection.confidence * 100.0);
    }
    Ok(())
}
```

## Inference

```console
montgomery predict --model best.bpk --source image.jpg --json
montgomery predict --device gpu --model best.bpk --source photos/ --batch 4 --output predictions/
```

Benchmark cold-start and steady-state inference without loading an image:

```console
montgomery bench --device gpu --model best.bpk
```

## Datasets

Inspect and prepare dataset

```console
montgomery data --path dataset/data.yaml
montgomery data inspect --path dataset/data.yaml --verify-images --check
montgomery data convert --path dataset/data.yaml --to detect --out-dir boxes
montgomery data convert --path boxes/data.yaml --to classify --out-dir crops --imgsz 224
montgomery data resize --path crops/data.yaml --imgsz 224 --mode letterbox --out-dir small
```

Preview changes with `--dry-run`. Use `--out-dir` to create a new dataset or `--override` to replace
the source and keep a backup. See the [dataset guide](docs/DATASETS.md) for formats and resize options.

## Train

```console
# Train from scratch
montgomery train --architecture yolo26n --data dataset.yaml --epochs 100

# Fine-tune a Burnpack with automatic batch sizing
montgomery train --model yolo26n.bpk --data dataset.yaml --batch -1 --epochs 100

# Resume an interrupted run
montgomery train --resume path/to/run/checkpoints/last
```

Fine-tuning matches output weights by class name and initializes weights for new classes.
Use `--learning-rate` to set the starting rate and `--save-period` to set the checkpoint interval.

Each run saves metrics in `results.csv`, a plot in `results.svg`, and validation metrics in `validation.jsonl`.
Find the best and latest Burnpacks in `exports/` and their resumable checkpoints in `checkpoints/`.

## Data-free classifier distillation

With `--features training`, any supported classifier can teach any other classifier on WGPU.
This example runs two small batches to check the workflow.

```console
montgomery distill --teacher efficientnetv2-s.bpk --student yolov8n-cls --iterations 2 --batch 4 --inversion-steps 10 --output student.bpk
```

Each iteration starts with fresh RGB noise and updates the student once using the teacher's
full class distribution. `--method noise` uses the pixels directly. `inversion` optimizes them
for target classes, smoothness and the frozen teacher's BatchNorm statistics.
The default `adi` adds [Adaptive DeepInversion](https://arxiv.org/abs/1912.08795) to seek
examples where the two classifiers disagree. Use `--inversion-steps` to control the cost per batch.
For 10 or more inversion steps on supported Vulkan devices, Montgomery records the pixel
gradient once per batch and replays it with updated pixels and reusable Adam buffers.
If recording is unavailable, the same optimization runs eagerly.

Both graphs use the student's input size (override with `--imgsz`) and their own normalization.
Use at least two images per batch and an input size of at least 32 pixels.
The output is an inference Burnpack with the teacher's ordered labels. Distillation uses no
dataset. Check accuracy separately with `montgomery val` after training.

## Validation

```console
montgomery val --model best.bpk --data dataset.yaml --json
```

To validate a training checkpoint on its saved dataset, run `montgomery val --checkpoint path/to/run/checkpoints/best`.

## Export ONNX

```console
montgomery export --model yolo26n.bpk --format onnx
```

The exporter writes `yolo26n.onnx` and checks it with ONNX Runtime. Use `--output` to change the path.
See the [ONNX setup guide](tools/onnx/README.md).

## Develop

Use stable Rust for development.

```console
git clone https://github.com/boquila/montgomery.git
cd montgomery
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

See the [verification guide](AGENTS.md#verification) for training and augmentation checks,
and the [model bring-up guide](docs/MODEL_BRINGUP.md) for new model families.

![Source image plus classification, detection, instance segmentation, semantic segmentation, and depth estimation of the same image with YOLO26n](docs/tasks-grid.png)

## License

Montgomery is [AGPL-3.0](LICENSE)
