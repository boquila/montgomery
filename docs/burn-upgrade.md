# Burn upgrade benchmarks

Measured on 16 December 2026 on a shared Windows workstation with a Ryzen 9 9950X3D, GeForce RTX 5080, NVIDIA 610.88 and Rust 1.100.0. All runs used FP32 and release binaries with the `training` feature. Small differences can reflect other activity on the machine.

The upgrade initially reduced warm YOLO26n training throughput by 9–31%. After the kernel changes the remaining differences were −2.3% for classification, −0.9% for detection and −0.3% for instance segmentation. Short training jobs still took 9.5% longer in aggregate on their repeat pass.

GPU inference results varied by model. YOLO26n instance segmentation, semantic segmentation and depth improved by 12–17%. YOLO12n detection remained 30% slower. All three CPU medians stayed within 4% of baseline. The [alternating runs](#alternating-runs) check how well these differences repeat.

[Trial data and hashes](burn-upgrade.json) · [Comparison data](burn-upgrade.csv) · [Montgomery and Ultralytics comparison](performance-comparison.MD)

## Training

The baseline was Montgomery `fb0c1a2` on Burn 0.23.0-pre.1, CubeCL 0.12.0-pre.1 and CubeK 0.4.0-pre.1. The updated build pins [Burn e967b0b](https://github.com/tracel-ai/burn/commit/e967b0bb097c920e22d2a2a9f3bcbddff43b655c), [CubeCL 831ada8](https://github.com/tracel-ai/cubecl/commit/831ada82cdb14650934fccc1e68db8edf2fe51e3) and [CubeK 0efb609](https://github.com/tracel-ai/cubek/commit/0efb609a06eb1928bc171ce1d7708935e5db9077). In paired columns the baseline comes first. The training binary was built before the final inference-only changes to attention, RGB input layers, prepared projections and depthwise filters. The JSON records both executable hashes.

Each task ran four times, starting from the same pretrained weights. The first run primed caches. The table shows medians of the next three runs. Warm epoch time averages epochs two and three within each run. Total time includes startup, three epochs and checkpoint writes. RAM measures peak process tree usage. GPU memory is the whole device’s peak sampled by `nvidia-smi` about every 120 ms, including other programs.

| Task | Warm s | Old img/s | New img/s | Change | Total s | RAM GiB | GPU GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classification | 3.91 / 4.00 | 2411.9 | 2357.1 | -2.3% | 13.17 / 13.36 | 0.45 / 0.47 | 2.25 / 2.58 |
| Detection | 9.19 / 9.27 | 222.9 | 221.0 | -0.9% | 29.23 / 29.50 | 0.67 / 0.70 | 9.62 / 7.46 |
| Instance segmentation | 4.32 / 4.33 | 118.5 | 118.2 | -0.3% | 15.63 / 15.55 | 0.63 / 0.67 | 6.80 / 6.80 |

| Model | Training images | Input | Batch | Validation images |
| --- | ---: | ---: | ---: | ---: |
| `yolo26n-cls` | 9,440 Imagenette | 224 px | 128 | 200 |
| `yolo26n` | 2,048 COCO val2017 | 640 px | 32 | 192 |
| `yolo26n-seg` | 512 COCO val2017 | 640 px | 16 | 192 |

### What changed

Warm training throughput in images/s shows the effect of the upgrade and the subsequent fixes.

| Task | Baseline | Published pre.3 | Git before fixes | Git after fixes |
| --- | ---: | ---: | ---: | ---: |
| Classification | 2411.9 | 2275.8 | 2197.9 | 2357.1 |
| Detection | 222.9 | 206.0 | 194.0 | 221.0 |
| Instance segmentation | 118.5 | 94.6 | 81.3 | 118.2 |

The published pre.3 stack (Burn 0.23.0-pre.3, CubeCL 0.12.0-pre.3 and CubeK 0.4.0-pre.3) failed the WGPU distillation replay test. Its reduction counters required a host write during graph capture. The pinned revision includes [Burn’s GPU initialization fix](https://github.com/tracel-ai/burn/pull/6840). The Git revisions carry the same pre.3 version strings. Fresh builds need Git access to fetch them, and publishing to crates.io requires replacing those pins with published versions. The new graph planner does not execute optimizer steps. Montgomery now replays every requested update, with a GPU test comparing the result to eager execution.

Separate synchronized profiles showed the detector’s second-epoch forward pass growing from 3.48 to 4.33 s and the segmenter’s backward pass growing from 2.57 to 4.10 s. The profiles guided changes to the shared training code.

- [Convolution training](../src/models/conv/training.rs) uses Montgomery’s tiled GPU kernels for eligible trainable 1×1 projections and stride-two input gradients. When one image exceeds the 128 MiB filter-gradient workspace, the calculation now splits the output into horizontal strips. Adjacent strips share their input boundary pixels. Unsupported shapes still use Burn.
- [Prototype upsampling](../src/models/conv.rs) exploits the nonoverlapping 2×2 filters in YOLOv8, YOLO11 and YOLO26 segmentation. A matrix product computes four pixels per input location. Splitting it into blocks lets the GPU compute partial filter gradients in parallel. Inference still uses the original transposed convolution.

### Held-out scores

All scores are percentages. Box and mask scores use mAP50–95. The baseline evaluator scored both sets of exported detector and segmenter EMA weights. Each classifier used its own build’s checkpoint validator. The ranges cover three training runs with seed zero. A fixed seed does not guarantee bitwise reproducibility on the GPU. These short runs measure variability and do not establish a change in convergence.

| Score | Old median (range) | New median (range) |
| --- | ---: | ---: |
| Top-1 | 94.50 (94.50 to 94.50) | 94.00 (94.00 to 94.00) |
| Top-5 | 100.00 (100.00 to 100.00) | 100.00 (100.00 to 100.00) |
| Detector boxes | 28.29 (28.22 to 30.10) | 29.58 (28.49 to 29.87) |
| Segmenter boxes | 18.31 (17.03 to 19.20) | 17.15 (17.09 to 17.50) |
| Masks | 13.86 (13.83 to 15.46) | 13.40 (13.10 to 13.44) |

The fixed pretrained detector scored 41.33 box mAP on both builds. The fixed segmenter scored 41.56 box and 32.14 mask mAP on both. After training, the classifier correctly ranked 189 of 200 images first on the baseline and 188 on the update. Top-five accuracy remained 100%.

## Single-image inference

The first upgrade increased latency on every GPU model. Layer timings exposed slow narrow 3×3 filters. The [prepared convolutions](../src/models/conv/dense_conv.rs) now cover more 1×1 projections, narrow 3×3 bottlenecks, RGB inputs and both 3×3 and 7×7 depthwise filters. The [shared attention calculation](../src/models/mod.rs) applies attention probabilities to the value vectors in token order, then transposes the result as a view. This preserves the channel order used by the projection.

For example, YOLOv8n classification went from 1.56 ms on the baseline to 5.76 ms on the first upgrade and 1.32 ms after tuning. YOLO12n detection went from 3.84 to 7.06 ms, then reached 17.17 ms in an intermediate build. Changing the attention layout and RGB input layer brought it to 4.99 ms.

The same decoded photos and Burnpacks went through the public predictor on each build. Loading and image decoding are excluded from warm latency. Each of three processes primed every input shape once and timed two passes. The tables pool all observations for the median and nearest-rank p95. Lower times are faster. Load plus first prediction is the median across processes, after a separate run to sample peak RAM. It excludes any initial cache population in that separate run.

### WGPU

Eight COCO8 photos gave 48 warm measurements per model.

| Model | Old ms | New ms | Change | p95 ms | Load + first ms | RAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov8n-cls` | 1.56 | 1.32 | -15.2% | 1.67 / 1.45 | 215 / 197 | 351 / 318 |
| `yolov8n` | 3.11 | 3.09 | -0.7% | 4.53 / 4.62 | 388 / 309 | 386 / 348 |
| `yolov8n-seg` | 3.66 | 4.66 | +27.3% | 4.23 / 7.81 | 375 / 306 | 360 / 358 |
| `yolo11n-cls` | 1.55 | 1.89 | +22.5% | 1.74 / 1.96 | 239 / 211 | 352 / 327 |
| `yolo11n` | 3.01 | 3.04 | +1.0% | 3.58 / 4.00 | 432 / 359 | 390 / 344 |
| `yolo11n-seg` | 4.51 | 3.97 | -11.8% | 5.84 / 5.52 | 375 / 305 | 362 / 340 |
| `yolo26n-cls` | 1.51 | 1.90 | +26.0% | 1.65 / 2.00 | 231 / 210 | 267 / 257 |
| `yolo26n` | 2.98 | 3.28 | +9.9% | 3.55 / 4.53 | 383 / 316 | 334 / 316 |
| `yolo26n-seg` | 4.57 | 3.81 | -16.7% | 5.03 / 4.50 | 618 / 530 | 357 / 334 |
| `yolov3-tinyu` | 2.32 | 2.49 | +7.3% | 3.09 / 3.14 | 277 / 248 | 350 / 336 |
| `yolov10n` | 2.53 | 3.21 | +26.9% | 3.12 / 5.07 | 498 / 441 | 329 / 329 |
| `yolo12n` | 3.84 | 4.99 | +29.9% | 4.40 / 6.62 | 569 / 482 | 389 / 349 |
| `yolo26n-sem` | 3.47 | 2.94 | -15.3% | 15.13 / 5.10 | 342 / 311 | 508 / 561 |
| `yolo26n-depth` | 5.22 | 4.57 | -12.5% | 5.69 / 5.08 | 511 / 451 | 514 / 504 |

### Flex CPU

Three photos gave 18 warm measurements per model with `RAYON_NUM_THREADS=8`.

| Model | Old ms | New ms | Change | p95 ms | Load + first ms | RAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov8n` | 25.94 | 25.11 | -3.2% | 27.96 / 27.89 | 44 / 39 | 80 / 78 |
| `yolo26n-cls` | 4.84 | 4.82 | -0.4% | 5.36 / 5.05 | 17 / 13 | 44 / 44 |
| `yolo26n` | 25.10 | 24.82 | -1.1% | 27.87 / 27.57 | 47 / 38 | 89 / 89 |

### Batch throughput on WGPU

Eight equal-size photos ran in batches of one and four. Each process warmed up once and measured three passes. The table shows the median throughput from three processes.

| Model | Batch | Old img/s | New img/s | Change |
| --- | ---: | ---: | ---: | ---: |
| `yolo26n` | 1 | 349.9 | 256.7 | -26.7% |
| `yolo26n` | 4 | 705.8 | 653.6 | -7.4% |
| `yolo26n-seg` | 1 | 223.5 | 260.0 | +16.3% |
| `yolo26n-seg` | 4 | 448.6 | 422.5 | -5.8% |

### Alternating runs

To check for changes in workstation load, follow-up trials alternated builds in the order old, new, new, old twice. Single-image values are median milliseconds. Batch values are median images/s.

| Workload | Old | New | Change |
| --- | ---: | ---: | ---: |
| `batch1-yolo26n-seg` | 228.12 | 258.99 | +13.5% |
| `batch1-yolo26n` | 351.62 | 257.43 | -26.8% |
| `batch4-yolo26n-seg` | 464.15 | 422.85 | -8.9% |
| `batch4-yolo26n` | 712.63 | 650.98 | -8.7% |
| `cpu-yolo26n-cls` | 4.82 | 4.81 | -0.2% |
| `cpu-yolo26n` | 25.01 | 24.23 | -3.1% |
| `cpu-yolov8n` | 25.04 | 25.75 | +2.8% |
| `gpu-yolo11n-cls` | 1.55 | 1.93 | +24.8% |
| `gpu-yolo11n-seg` | 4.59 | 4.22 | -8.2% |
| `gpu-yolo11n` | 2.98 | 3.11 | +4.3% |
| `gpu-yolo12n` | 3.85 | 5.12 | +32.8% |
| `gpu-yolo26n-cls` | 1.50 | 1.96 | +30.2% |
| `gpu-yolo26n-depth` | 5.22 | 4.62 | -11.5% |
| `gpu-yolo26n-seg` | 4.44 | 3.76 | -15.4% |
| `gpu-yolo26n-sem` | 3.44 | 2.97 | -13.8% |
| `gpu-yolo26n` | 2.93 | 3.43 | +17.1% |
| `gpu-yolov10n` | 2.53 | 3.25 | +28.4% |
| `gpu-yolov3-tinyu` | 2.28 | 2.49 | +9.1% |
| `gpu-yolov8n-cls` | 1.49 | 1.32 | -11.0% |
| `gpu-yolov8n-seg` | 3.57 | 4.65 | +30.5% |
| `gpu-yolov8n` | 3.03 | 3.07 | +1.5% |

The alternating runs confirmed the largest slowdowns. Median GPU latency rose 32.8% for YOLO12n detection, 30.5% for YOLOv8n segmentation and 30.2% for YOLO26n classification. YOLO26n detection throughput fell 26.8% at batch one and 8.7% at batch four. The batch benchmark uses a different set of photos from the single-image test, so its throughput cannot be inferred from the single-image median.

### Output checks

The builds agreed on all 112 GPU and nine CPU per-image output counts. Batch sizes one and four also returned matching counts. Counts alone do not verify individual coordinates or scores.

On [the reference photo](dog_bike_man.jpg), YOLO26n returned the same three classes on CPU and GPU. Across builds the maximum coordinate difference was 0.00010 px and confidence differed by at most 0.00000036. Comparing CPU and GPU on the upgraded build gave a maximum difference of 0.00015 px.

Across all eight photos, all 2,242,340 semantic labels matched. Depth differed by a mean absolute 0.00000073 m and a maximum 0.00003815 m.

## Short training runs

Across all 21 cases, repeat time totaled 83.36 s on the baseline and 91.28 s after the upgrade (+9.5%). The first passes took 104.54 and 196.03 s respectively. The old stack already had a large shader cache on this machine, so the first-pass totals are not controlled cold-start measurements.

Before the strip fix, a 1280 px YOLOv3-Tiny repeat took 117.24 s because the filter-gradient workspace could not hold even one image. Splitting by output row brought the repeat back to 4.05 s. The same change reduced the 1280 px YOLOv8n segmentation repeat from 14.52 to 5.10 s. The JSON retains that intermediate build under `before_inference_and_strip_fixes`.

Each process ran three epochs with batch size two. The classification subset has 48 training images. Detection and segmentation use 32 training entries each. First and repeat columns give total seconds for each build. The first pass encountered different cache histories on the two stacks. The repeat is one observation per build and includes process startup and checkpointing.

| Model | Input px | First run s | Repeat s | Repeat change |
| --- | ---: | ---: | ---: | ---: |
| `yolov8n-cls` | 224 | 5.03 / 14.03 | 1.31 / 1.39 | +6.1% |
| `yolov8n` | 640 | 6.55 / 13.53 | 2.30 / 2.68 | +16.5% |
| `yolov8n-seg` | 640 | 3.97 / 6.59 | 2.98 / 3.36 | +12.6% |
| `yolo11n-cls` | 224 | 3.63 / 11.94 | 1.82 / 2.00 | +10.0% |
| `yolo11n` | 640 | 3.60 / 8.39 | 3.11 / 3.52 | +13.4% |
| `yolo11n-seg` | 640 | 4.21 / 4.73 | 3.93 / 4.48 | +14.1% |
| `yolo26n-cls` | 224 | 1.83 / 2.03 | 1.82 / 2.01 | +10.3% |
| `yolo26n` | 640 | 4.97 / 8.98 | 4.30 / 4.91 | +14.3% |
| `yolo26n-seg` | 640 | 7.09 / 9.92 | 6.22 / 7.14 | +14.8% |
| `yolov3-tinyu` | 640 | 3.64 / 8.44 | 2.01 / 2.23 | +10.8% |
| `yolov10n` | 640 | 5.65 / 6.72 | 4.31 / 4.82 | +11.9% |
| `yolo12n` | 640 | 6.30 / 7.05 | 4.42 / 5.12 | +15.8% |
| `yolov8n` | 1280 | 3.47 / 7.17 | 3.20 / 3.34 | +4.4% |
| `yolov8n-seg` | 1280 | 4.69 / 8.11 | 4.56 / 5.10 | +11.7% |
| `yolo11n` | 1280 | 5.43 / 6.38 | 3.64 / 3.70 | +1.8% |
| `yolo11n-seg` | 1280 | 5.10 / 7.45 | 5.12 / 5.30 | +3.4% |
| `yolo26n` | 1280 | 4.67 / 7.36 | 4.68 / 5.16 | +10.4% |
| `yolo26n-seg` | 1280 | 7.39 / 12.31 | 7.29 / 8.65 | +18.6% |
| `yolov3-tinyu` | 1280 | 4.37 / 31.67 | 4.05 / 4.05 | -0.0% |
| `yolov10n` | 1280 | 5.29 / 5.68 | 4.82 / 5.15 | +6.9% |
| `yolo12n` | 1280 | 7.67 / 7.57 | 7.46 / 7.17 | -4.0% |

## Reproduction

Build the baseline first and retain its binaries and lockfile before applying the upgrade. Use the same input files on both builds. The [JSON](burn-upgrade.json) records SHA-256 hashes, dataset fingerprints, model settings and individual measurements. The workloads follow the [existing report](performance-comparison.MD#reproduce-the-comparison). Both builds used the same local Burnpacks. Some of their hashes differ from the earlier report. Use the hashes here to identify these inputs.

```console
cargo build --locked --release --features training --bin montgomery --example bench_dense_predict
```

- Use the three `FEATURED` workloads and `training_trial` from [benchmark_scaling.py](../tools/benchmark_scaling.py). Run classification, detection and segmentation in order four times. Use four workers, prefetch two, seed zero, the default 0.001 learning rate, `--no-val --no-export --save-period 1` and separate output directories. Validate after timing.
- Run [bench_dense_predict](../tools/bench_dense_predict.rs) with the model path, `-` for output and the ordered PNG inputs in the JSON file. Use `--cpu` for Flex or `--batch 1` and `--batch 4` for batched predictions.
- Run the native `--docs-matrix` scenarios in [bench_training_matrix.py](../tools/bench_training_matrix.py) twice, in order. Keep training, inference, compilation and GPU tests separate during timed trials.
