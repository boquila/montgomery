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

## Benchmark a machine or compare revisions

For a quick GPU training measurement, run this from a checkout. It needs no dataset or weights.

```console
cargo run --release --features training -- bench train
```

The default trains YOLO26n at batch 4. To compare two builds, save a baseline on the first
and replay it on the second. Both builds need the benchmark command. Run from the same
working directory when using relative paths.

Local release builds use thin LTO. This increases link time, particularly on the first
build. To isolate runtime changes across revisions, set `CARGO_PROFILE_RELEASE_LTO=thin`
for **both** builds. Published binaries use full LTO.

```console
montgomery bench train --suite --save main.json
montgomery bench --compare main.json --save branch.json --fail-on-regression 5
```

`--suite` runs YOLOX-Nano, YOLOv8n, YOLOv10n, YOLO11n, YOLO12n and YOLO26n detection,
YOLOv8n, YOLO11n and YOLO26n segmentation and classification, and YOLO26n point detection.
Select specific tasks and batch sizes, measure fine-tuning on your own data, or benchmark
inference for a directory of Burnpacks with these commands.

```console
montgomery bench train --architecture yolo26n,yolo26n-seg,yolo26n-cls --batch 4,8
montgomery bench train --model best.bpk --data dataset.yaml --batch 16 --steps 50
montgomery bench predict --model weights/ --device gpu --save inference.json
```

Each case runs separately. Training uses generated JPEGs and labels by default. It measures
data loading and augmentation, forward and backward passes, optimizer steps and EMA updates.
It excludes setup, validation, checkpoints and exports. Each epoch uses up to 16 batches
from the start of the training split, including any partial last batch. After two warmup
epochs, the table reports images/s from the median of five timed epochs and their range.
Use `--data` for realistic image sizes and label counts. For a rough estimate of training time,
divide the number of images per epoch by images/s and multiply by the number of epochs.

Inference uses black images at the model input size. It reports mean batch time and p50/p95
latency over 20 batches after a cold call and three warmups. Detectors and instance segmenters
support batches larger than one. Adjust either benchmark with `--warmup` and `--runs`.

`--save` creates a new JSON file with settings, hardware, measurements and input hashes.
`--compare` reuses the saved settings and checks the inputs. A negative change means lower
throughput. The optional threshold above returns exit code 1 if any case loses more than 5%.
If a model fails during a sweep, the remaining cases still run. The report lists failures
and the command exits unsuccessfully. Only a complete report can serve as a baseline.
If timings vary widely, increase warmup and timed runs before judging a change.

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
For classifiers, each new class gets its starting weights and bias from `--seed` and its exact
name. Adding or reordering other classes leaves those starting values unchanged.
Use `--learning-rate` to set the starting rate and `--save-period` to set the checkpoint interval.

Each run saves metrics in `results.csv`, a plot in `results.svg`, and validation metrics in `validation.jsonl`.
Find the best and latest Burnpacks in `exports/` and their resumable checkpoints in `checkpoints/`.

## Data-free classifier distillation

```console
montgomery distill --teacher efficientnetv2-s.bpk --student yolov8n-cls --iterations 2
```

With `--features training`, this runs two synthetic batches on WGPU and saves `yolov8n-cls.bpk`.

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

Use stable Rust for development. Cargo fetches pinned Git revisions of Burn, CubeCL and
CubeK on the first build. See the [Burn upgrade benchmarks](docs/burn-upgrade.md) for
the revisions, performance measurements and validation results.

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
