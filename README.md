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

Montgomery is an experimental Rust computer-vision stack:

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
| EfficientNetV2 (experimental) | `s, m, l` | ImageNet classification |
| SpeciesNet (experimental) | `crop, full` | Wildlife classification (EfficientNetV2-M) |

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

### Import a SpeciesNet classifier

Download and unpack Google's [v4.0.3b whole-image release](https://www.kaggle.com/api/v1/models/google/speciesnet/pyTorch/v4.0.3b/1/download) into `target/speciesnet`. Point the converter at the directory containing `info.json`. It reads the classifier and the ordered label file named in that manifest.

```console
uv run --project tools --group speciesnet tools/export_checkpoint_state.py target/speciesnet target/speciesnet-full-state.pt
montgomery pack-weights --architecture speciesnet-full --state target/speciesnet-full-state.pt
montgomery predict --model speciesnet-full.bpk --source wildlife.jpg --json
```

For the [v4.0.3a crop release](https://www.kaggle.com/api/v1/models/google/speciesnet/pyTorch/v4.0.3a/1/download), use `speciesnet-crop` and supply an already cropped animal image. Both artifacts embed all 2,498 taxonomic labels in checkpoint order. The full-image variant trims the camera overlay area before resizing to 480 pixels. Montgomery runs the classifier component of [Google's SpeciesNet ensemble](https://github.com/google/cameratrapai). Detector-based crop selection and geographic filtering are separate upstream steps. The Google release archives identify the weights as Apache-2.0.

### Import TorchVision EfficientNetV2

Download the official [S](https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth), [M](https://download.pytorch.org/models/efficientnet_v2_m-dc08266a.pth), or [L](https://download.pytorch.org/models/efficientnet_v2_l-59c71312.pth) ImageNet-1K checkpoint. For S, run:

```console
uv run --project tools tools/export_checkpoint_state.py target/efficientnet_v2_s-dd5fe13b.pth target/efficientnetv2-s-state.pt
montgomery pack-weights --architecture efficientnetv2-s --state target/efficientnetv2-s-state.pt
montgomery predict --model efficientnetv2-s.bpk --source docs/dog_bike_man.jpg --json
```

S uses a 384-pixel crop. M and L use a 480-pixel crop. The artifact selects the resize filter and RGB normalization and carries the original checkpoint hash and class order. TorchVision's [pretrained model terms](https://pytorch.org/vision/stable/models.html) apply to the source weights. All five classifiers support the Rust classification API, native WGPU fine-tuning, and portable ONNX export.

## Datasets

Inspect and prepare datasets entirely in Rust, without loading a model:

```console
montgomery data --path dataset/data.yaml
montgomery data inspect --path dataset/data.yaml --verify-images --check
montgomery data convert --path dataset/data.yaml --to detect --out-dir boxes
montgomery data convert --path boxes/data.yaml --to classify --out-dir crops --imgsz 224
montgomery data resize --path crops/data.yaml --imgsz 224 --mode letterbox --out-dir small
```

Inspection reports image/label counts, label types, class balance, image sizes, missing labels,
and split leakage. Segmentation-to-detection retains images and replaces masks with boxes;
classification conversion crops one image per object. Resizing preserves labels and splits.
`--imgsz 224` fits within 224×224 without stretching or upscaling; `--mode letterbox` produces
an exact 224×224 padded image, and `--mode stretch` produces an exact size by changing aspect ratio.

Every transformation requires `--out-dir DIRECTORY` for a new dataset or `--override` to replace
the source dataset after processing. Override retains a recovery backup; existing output
directories are refused with `--out-dir`.
Use `--dry-run` to preview a transformation and `--json` for scripting. YOLO, COCO, and class-folder
datasets are supported in the standard build, without the training feature.
See [the dataset guide](docs/DATASETS.md) for manifests, options, and complete workflows.

## Train

```console
# Fresh initialization
montgomery train --architecture yolo26n --data dataset.yaml --epochs 100

# Pretrained initialization
montgomery train --model yolo26n.bpk --data dataset.yaml --epochs 100

# Automatically choose a hardware-specific batch size
montgomery train --model yolo26n.bpk --data dataset.yaml --batch -1 --epochs 100

# Exact continuation (model and dataset come from the training checkpoint)
montgomery train --resume runs/detect/train-<timestamp>-<pid>/checkpoints/last
```

Choose one way to start training. Use `--architecture` to train from scratch or `--model` to start
a fresh run from a Burnpack, including one exported by an earlier run. Montgomery initializes any
omitted training-only heads. Fine-tuning transfers compatible output weights and biases by class name,
even when labels change order. New classes keep their initial weights. Matching ignores capitalization
and surrounding whitespace when the name identifies a single class in each dataset.
Use `--learning-rate` to set the initial optimizer learning rate for a new run.
Use `--resume` with a full native checkpoint to restore the model, optimizer, EMA, and training progress.

Every run contains:

- `results.csv`, `results.svg`, and `validation.jsonl`
- `exports/best.bpk` and `exports/last.bpk`
- `checkpoints/best` and `checkpoints/last`

Only the best and latest resumable models are retained.
Use `--save-period` to control recovery checkpoints and `--workers` to override automatic CPU
worker selection.
`--batch -1` runs isolated WGPU optimizer-step probes, finds the largest fitting microbatch up to
the training-set size (capped at 1024), and uses 80% of that verified maximum for runtime headroom.

## Validation

```console
montgomery val --model best.bpk --data dataset.yaml
```

Reports task-appropriate metrics for the dataset's validation split. Use `--json` for structured
output, or `--checkpoint checkpoints/best` to validate a resumable training checkpoint.

## Export ONNX

```console
montgomery export --model yolo26n.bpk --format onnx
```

This reads the explicit Burnpack and writes `yolo26n.onnx`; use `--output` to select another path.

The offline exporter validates the graph with ONNX Runtime. Setup details are in
[tools/onnx/README.md](tools/onnx/README.md).

## Develop

Stable Rust is the only requirement to start development

```console
git clone https://github.com/boquila/montgomery.git && cd montgomery
cargo test
```

Before you open a pull request, run the quick checks:

```console
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Changes to training or augmentation also need these:

```console
cargo clippy --features training --all-targets -- -D warnings
cargo test --features training --lib
```

CI runs the full set, including the minimal-library Clippy pass and the slow every-scale model
tests.

See [docs/MODEL_BRINGUP.md](docs/MODEL_BRINGUP.md) for new model families.

## All five tasks on one image

Same `docs/dog_bike_man.jpg` through the YOLO26n family: classification top-5,
detection boxes, per-object instance masks, the dense semantic map, and the depth map
in meters.

![Source image plus classification, detection, instance segmentation, semantic segmentation, and depth estimation of the same image with YOLO26n](docs/tasks-grid.png)

## License

Montgomery is [AGPL-3.0](LICENSE)
