# Burn upgrade benchmarks

Measured on 16 December 2026 on a shared Windows workstation with a Ryzen 9 9950X3D, GeForce RTX 5080, NVIDIA 610.88 and Rust 1.100.0. All runs used FP32 and release binaries with the `training` feature. Small differences can reflect other activity on the machine.

**Hold the merge if every workload must match or beat the baseline.** Thirteen of 14 GPU models improved median latency by 14–31% in alternating runs. All four batch tests improved throughput. Warm YOLO26n training throughput rose 31.4% for classification, 1.4% for detection and 2.1% for segmentation. The 21 paired short jobs finished 9.2% faster overall.

The follow-up trials identified three areas to review.

- YOLOv3-Tiny GPU median latency rose from 2.33 to 3.23 ms (+38.6%). The faster large-filter implementation lost the GPU device during mixed-model prediction.
- YOLO26n segmentation GPU p95 rose from 5.13 to 6.10 ms (+18.7%) despite a 20.1% faster median. Its 1280 px short training jobs also ran slower (+4.1%).
- Mean classifier top-1 after three epochs with a new head fell from 95.5% to 94.5% across three seeds. With identical fresh heads, top-1 and top-5 matched for all three seeds. Fixed-weight box and mask mAP agreed within 0.00001 percentage points across nine models.

CPU median latency was 0.6–1.4% higher in the longer trials. Differences this small are hard to separate from workstation load.

[Trial data and hashes](burn-upgrade.json) · [Comparison data](burn-upgrade.csv) · [Montgomery and Ultralytics comparison](performance-comparison.MD)

## Training

The baseline was Montgomery `fb0c1a2` on Burn 0.23.0-pre.1, CubeCL 0.12.0-pre.1 and CubeK 0.4.0-pre.1. The updated build pins [Burn e967b0b](https://github.com/tracel-ai/burn/commit/e967b0bb097c920e22d2a2a9f3bcbddff43b655c), [CubeCL 831ada8](https://github.com/tracel-ai/cubecl/commit/831ada82cdb14650934fccc1e68db8edf2fe51e3) and [CubeK 0efb609](https://github.com/tracel-ai/cubek/commit/0efb609a06eb1928bc171ce1d7708935e5db9077). In paired columns the baseline comes first. The training binary predates the final inference changes to replay and the Winograd filter limit. Training and validation use the standard device. The JSON records both executable hashes. The timing builds predate a subsequent fix that restores the standard allocator for distillation. None of the timed workloads uses distillation.

Each task ran four times, starting from the same pretrained weights. The first run primed caches. The table shows medians of the next three runs. Warm epoch time averages epochs two and three within each run. Total time includes startup, three epochs and checkpoint writes. RAM measures peak process tree usage. GPU memory is the whole device’s peak sampled by `nvidia-smi` about every 120 ms, including other programs.

| Task | Warm s | Old img/s | New img/s | Change | Total s | RAM GiB | GPU GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classification | 3.91 / 2.98 | 2411.9 | 3170.2 | +31.4% | 13.17 / 10.26 | 0.45 / 0.46 | 2.25 / 2.22 |
| Detection | 9.19 / 9.06 | 222.9 | 226.1 | +1.4% | 29.23 / 28.62 | 0.67 / 0.70 | 9.62 / 7.42 |
| Instance segmentation | 4.32 / 4.23 | 118.5 | 120.9 | +2.1% | 15.63 / 14.96 | 0.63 / 0.70 | 6.80 / 6.83 |

| Model | Training images | Input | Batch | Validation images |
| --- | ---: | ---: | ---: | ---: |
| `yolo26n-cls` | 9,440 Imagenette | 224 px | 128 | 200 |
| `yolo26n` | 2,048 COCO val2017 | 640 px | 32 | 192 |
| `yolo26n-seg` | 512 COCO val2017 | 640 px | 16 | 192 |

### What changed

Warm training throughput in images/s shows the effect of the upgrade and the subsequent fixes.

| Task | Baseline | Published pre.3 | Git before fixes | Git after fixes |
| --- | ---: | ---: | ---: | ---: |
| Classification | 2411.9 | 2275.8 | 2197.9 | 3170.2 |
| Detection | 222.9 | 206.0 | 194.0 | 226.1 |
| Instance segmentation | 118.5 | 94.6 | 81.3 | 120.9 |

The published pre.3 stack (Burn 0.23.0-pre.3, CubeCL 0.12.0-pre.3 and CubeK 0.4.0-pre.3) failed the WGPU distillation replay test. Its reduction counters required a host write during graph capture. The pinned revision includes [Burn’s GPU initialization fix](https://github.com/tracel-ai/burn/pull/6840). The Git revisions carry the same pre.3 version strings. Fresh builds need Git access to fetch them, and publishing to crates.io requires replacing those pins with published versions. The new graph planner does not execute optimizer steps. Montgomery now replays every requested update, with a GPU test comparing the result to eager execution.

Separate synchronized profiles showed the detector’s second-epoch forward pass growing from 3.48 to 4.33 s and the segmenter’s backward pass growing from 2.57 to 4.10 s. The profiles guided changes to the shared training code.

- [Convolution training](../src/models/conv/training.rs) uses Montgomery’s tiled GPU kernels for eligible trainable 1×1 projections and stride-two input gradients. When one image exceeds the 128 MiB filter-gradient workspace, the calculation now splits the output into horizontal strips. Adjacent strips share their input boundary pixels. Unsupported shapes still use Burn.
- [Prototype upsampling](../src/models/conv.rs) exploits the nonoverlapping 2×2 filters in YOLOv8, YOLO11 and YOLO26 segmentation. A matrix product computes four pixels per input location. Splitting it into blocks lets the GPU compute partial filter gradients in parallel. Inference still uses the original transposed convolution.
- The [filter-gradient kernel](../src/models/conv/training/columns.rs) gathers padded 3×3 patches in one pass. Batch normalization updates the running statistics as it finishes the channel reductions. The first AdamW step skips reading zero moments. Jobs with at most 64 optimizer steps use a direct EMA kernel to avoid fusion setup costs.
- The [data loader](../src/training/runtime.rs) assigns images to free workers while retaining sample order and augmentation seeds. Large classification batches can enter the queue individually so the GPU can start while workers fill the rest of the prefetch window.

### Held-out scores

All scores are percentages. Box and mask scores use mAP50–95. The baseline evaluator scored both sets of exported detector and segmenter EMA weights. Each classifier used its own build’s checkpoint validator. The ranges cover three training runs with seed zero. A fixed seed does not guarantee bitwise reproducibility on the GPU. These short runs measure variability and do not establish a change in convergence.

| Score | Old median (range) | New median (range) |
| --- | ---: | ---: |
| Top-1 | 94.50 (94.50 to 94.50) | 94.00 (94.00 to 94.00) |
| Top-5 | 100.00 (100.00 to 100.00) | 100.00 (100.00 to 100.00) |
| Detector boxes | 28.29 (28.22 to 30.10) | 28.62 (27.93 to 29.16) |
| Segmenter boxes | 18.31 (17.03 to 19.20) | 17.72 (17.15 to 18.07) |
| Masks | 13.86 (13.83 to 15.46) | 13.82 (13.20 to 14.19) |

After training, the classifier correctly ranked 189 of 200 images first on the baseline and 188 on the update. Top-five accuracy remained 100%.

### Fixed pretrained weights

Each build validated the same nine Burnpacks on 192 held-out COCO images. The table shows baseline / update mAP50–95 in percent. All three mask scores matched exactly. The largest box score difference was 0.000009 percentage points. These checks cover the validation code. The public predictor has separate checks below.

| Model | Box mAP | Mask mAP |
| --- | ---: | ---: |
| yolov8n | 40.859753 / 40.859747 | — |
| yolov8n-seg | 40.704840 / 40.704840 | 31.089488 / 31.089488 |
| yolo11n | 41.678244 / 41.678244 | — |
| yolo11n-seg | 42.035237 / 42.035246 | 31.578457 / 31.578457 |
| yolo26n | 41.326293 / 41.326293 | — |
| yolo26n-seg | 41.564736 / 41.564736 | 32.143680 / 32.143680 |
| yolov3-tinyu | 32.044142 / 32.044142 | — |
| yolov10n | 41.586286 / 41.586286 | — |
| yolo12n | 41.808430 / 41.808430 | — |

### Additional training seeds

For an accuracy check, we reused the first measured seed-zero run and added seeds one and two. The columns give baseline / update. Each score uses the same held-out split as above.

| Score | Seed 0 | Seed 1 | Seed 2 |
| --- | ---: | ---: | ---: |
| Classifier top-1 | 94.50 / 94.00 | 95.00 / 95.00 | 97.00 / 94.50 |
| Classifier top-5 | 100 / 100 | 99.50 / 99.50 | 99.00 / 99.50 |
| Segmenter boxes | 18.31 / 18.07 | 19.57 / 18.62 | 19.07 / 20.25 |
| Masks | 13.86 / 14.19 | 15.35 / 15.01 | 14.99 / 16.05 |

Mean top-1 fell from 95.5% to 94.5%. Both versions of the classifier validator gave identical scores on each of the six checkpoints. The standard run replaces the 1,000-class projection with a fresh ten-class head. As a control, we exported the baseline seed-zero EMA with its ten-class head and used that same Burnpack to start three more epochs with seed zero on each build. Both runs reached 95.5% top-1 and 100% top-5. This checks training from a common fitted head.

### Matching the initial classifier weights

For a second control we copied all 195 non-projection tensors byte for byte from the original 1,000-class Burnpack into the ten-class layout. For each seed we drew new bias values followed by weights in storage order using Python `random.Random(seed).uniform(-bound, bound)` with `bound = 1280**-0.5`, stored as little-endian FP16. Both builds loaded the same resulting Burnpack and trained in FP32 for three epochs. The JSON includes the initial weight hashes, losses and both validators’ scores.

| Seed | Top-1 old / new | Top-5 old / new |
| --- | ---: | ---: |
| 0 | 94.50 / 94.50 | 99.50 / 99.50 |
| 1 | 96.50 / 96.50 | 100.00 / 100.00 |
| 2 | 96.00 / 96.00 | 99.50 / 99.50 |

The largest difference between corresponding epoch losses was 8e-08. Both validators agreed on every checkpoint. With identical initial weights, all three pairs also matched across builds on top-1 and top-5. The one-point difference appeared only in the standard transfer runs, where each backend initialized its own projection. These tests do not establish that the backends initialize a given seed identically.

## Single-image inference

The first upgrade increased latency on every GPU model. Layer timings exposed slow narrow 3×3 filters. The [prepared convolutions](../src/models/conv/dense_conv.rs) now cover more 1×1 projections, narrow 3×3 bottlenecks, RGB inputs and both 3×3 and 7×7 depthwise filters. The [shared attention calculation](../src/models/mod.rs) applies attention probabilities to the value vectors in token order, then transposes the result as a view. This preserves the channel order used by the projection.

The default GPU predictor can record recurring NCHW shapes on a private Vulkan queue. The cache holds up to four graphs across predictors. It separates box and mask outputs, retains the decode grid and checks reserved memory against the smaller of 512 MiB and one eighth of device memory. Calls on this queue serialize. Explicit devices, non-Vulkan adapters, YOLOv3-Tiny and unsupported shapes use eager execution. The benchmark covers one active predictor at a time.

A stress test exposed a missing YOLO11n mask with shared allocation pages. Inference replay now uses exclusive pages. Distillation uses a separate device with the standard memory pool. Applying the inference policy to distillation caused the adaptive inversion test to fall back to eager execution.

The mixed-model test also exposed device loss in YOLOv3-Tiny, even when running eagerly. Synchronizing after each layer localized a failure to the 256-to-512-channel convolution on a 640×512 image. The shared convolution implementation now applies the 4 MiB transformed-filter limit to all callers. Larger filters use spatial convolution. Two alternatives also failed the mixed-model test, one with wider spatial tiles and replay enabled, another with separate Winograd filters per output group. Materializing image patches for a matrix product took 3.49 ms compared with 2.35 ms for the original build. We discarded all three alternatives.

The same decoded photos and Burnpacks went through the public predictor on each build. Loading and image decoding are excluded from warm latency. Each of three processes primed every input shape once and timed two passes. The tables pool all observations for the median and nearest-rank p95. Lower times are faster. Load plus first prediction is the median across processes, after a separate run to sample peak RAM. It excludes any initial cache population in that separate run.

### WGPU

Eight COCO8 photos gave 48 warm measurements per model.

| Model | Old ms | New ms | Change | p95 ms | Load + first ms | RAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov8n-cls` | 1.56 | 1.17 | -25.1% | 1.67 / 1.30 | 215 / 219 | 351 / 319 |
| `yolov8n` | 3.11 | 2.24 | -28.0% | 4.53 / 2.99 | 388 / 311 | 386 / 348 |
| `yolov8n-seg` | 3.66 | 3.13 | -14.4% | 4.23 / 3.84 | 375 / 308 | 360 / 355 |
| `yolo11n-cls` | 1.55 | 1.14 | -26.0% | 1.74 / 1.26 | 239 / 220 | 352 / 314 |
| `yolo11n` | 3.01 | 2.32 | -23.1% | 3.58 / 2.98 | 432 / 359 | 390 / 335 |
| `yolo11n-seg` | 4.51 | 3.15 | -30.0% | 5.84 / 4.12 | 375 / 334 | 362 / 345 |
| `yolo26n-cls` | 1.51 | 1.16 | -22.7% | 1.65 / 1.28 | 231 / 219 | 267 / 258 |
| `yolo26n` | 2.98 | 2.47 | -17.3% | 3.55 / 3.20 | 383 / 358 | 334 / 318 |
| `yolo26n-seg` | 4.57 | 3.62 | -20.8% | 5.03 / 6.04 | 618 / 574 | 357 / 354 |
| `yolov3-tinyu` | 2.32 | 3.25 | +40.3% | 3.09 / 3.92 | 277 / 244 | 350 / 347 |
| `yolov10n` | 2.53 | 2.05 | -18.9% | 3.12 / 2.79 | 498 / 438 | 329 / 319 |
| `yolo12n` | 3.84 | 3.00 | -21.9% | 4.40 / 4.05 | 569 / 506 | 389 / 341 |
| `yolo26n-sem` | 3.47 | 2.96 | -14.7% | 15.13 / 3.73 | 342 / 255 | 508 / 328 |
| `yolo26n-depth` | 5.22 | 4.57 | -12.5% | 5.69 / 5.18 | 511 / 391 | 514 / 348 |

### Flex CPU

Three photos gave 18 warm measurements per model with `RAYON_NUM_THREADS=8`.

| Model | Old ms | New ms | Change | p95 ms | Load + first ms | RAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov8n` | 25.94 | 27.78 | +7.1% | 27.96 / 31.06 | 44 / 39 | 80 / 78 |
| `yolo26n-cls` | 4.84 | 4.98 | +2.7% | 5.36 / 5.52 | 17 / 13 | 44 / 44 |
| `yolo26n` | 25.10 | 29.41 | +17.2% | 27.87 / 31.57 | 47 / 44 | 89 / 93 |

### Batch throughput on WGPU

Eight equal-size photos ran in batches of one and four. Each process warmed up once and measured three passes. The table shows the median throughput from three processes.

| Model | Batch | Old img/s | New img/s | Change |
| --- | ---: | ---: | ---: | ---: |
| `yolo26n` | 1 | 349.9 | 428.3 | +22.4% |
| `yolo26n` | 4 | 705.8 | 844.0 | +19.6% |
| `yolo26n-seg` | 1 | 223.5 | 259.3 | +16.0% |
| `yolo26n-seg` | 4 | 448.6 | 488.9 | +9.0% |

### Alternating runs

To check for changes in workstation load, follow-up trials alternated builds in the order old, new, new, old twice. Single-image values are median milliseconds. Batch values are median images/s.

| Workload | Old | New | Change |
| --- | ---: | ---: | ---: |
| `batch1-yolo26n-seg` | 226.08 | 258.90 | +14.5% |
| `batch1-yolo26n` | 348.26 | 432.63 | +24.2% |
| `batch4-yolo26n-seg` | 466.12 | 497.61 | +6.8% |
| `batch4-yolo26n` | 708.65 | 829.83 | +17.1% |
| `cpu-yolo26n-cls` | 4.92 | 4.93 | +0.3% |
| `cpu-yolo26n` | 25.24 | 25.59 | +1.4% |
| `cpu-yolov8n` | 26.67 | 28.54 | +7.0% |
| `gpu-yolo11n-cls` | 1.57 | 1.18 | -24.9% |
| `gpu-yolo11n-seg` | 4.56 | 3.17 | -30.5% |
| `gpu-yolo11n` | 3.11 | 2.32 | -25.5% |
| `gpu-yolo12n` | 3.92 | 3.01 | -23.2% |
| `gpu-yolo26n-cls` | 1.52 | 1.14 | -25.1% |
| `gpu-yolo26n-depth` | 5.21 | 4.48 | -14.1% |
| `gpu-yolo26n-seg` | 4.60 | 3.65 | -20.7% |
| `gpu-yolo26n-sem` | 3.48 | 2.90 | -16.8% |
| `gpu-yolo26n` | 2.93 | 2.47 | -15.8% |
| `gpu-yolov10n` | 2.55 | 2.05 | -19.7% |
| `gpu-yolov3-tinyu` | 2.36 | 3.24 | +37.5% |
| `gpu-yolov8n-cls` | 1.54 | 1.12 | -27.7% |
| `gpu-yolov8n-seg` | 3.61 | 3.12 | -13.7% |
| `gpu-yolov8n` | 3.08 | 2.20 | -28.7% |

### Additional latency trials

We repeated all three CPU workloads and the two GPU workloads with worse p95 latency. Each ran in 12 processes per build, alternating the order in pairs. This gives 72 CPU or 192 GPU warm measurements per build and model. The same binaries ran in both sets of alternating trials.

| Workload | Old ms | New ms | Change | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| `cpu-yolo26n-cls` | 4.98 | 5.01 | +0.6% | 5.44 / 5.44 |
| `cpu-yolo26n` | 26.69 | 27.06 | +1.4% | 30.51 / 30.49 |
| `cpu-yolov8n` | 27.55 | 27.72 | +0.6% | 32.26 / 30.86 |
| `gpu-yolo26n-seg` | 4.56 | 3.64 | -20.1% | 5.13 / 6.10 |
| `gpu-yolov3-tinyu` | 2.33 | 3.23 | +38.6% | 3.02 / 3.94 |

In the 12-process follow-up, all ten slowest updated YOLO26n segmentation predictions occurred on the first timed image after priming. Its median rose from 4.89 to 6.21 ms. For that same image on the second timed pass it fell from 4.68 to 3.87 ms. Across all photos on the second pass, p95 fell from 5.04 to 4.23 ms. Both passes count toward the reported p95.

The batch benchmark uses a different set of photos from the single-image test, so its throughput cannot be inferred from the single-image median.

### Output checks

The builds agreed on all 112 GPU and nine CPU per-image output counts. Batch sizes one and four also returned matching counts. The [changing-input test](../tools/check_replay.rs) compared complete public results from automatic and explicit eager GPU execution on the updated build. All 696 results matched exactly in each of three fresh processes. A fourth run built from `e744738` after the distillation fix also matched all 696. This includes changing aspect ratios and batch sizes, switching models and alternating box and mask calls. That check compares the two updated paths, while the tests below compare against the original build.

On [the reference photo](dog_bike_man.jpg), YOLO26n returned the same three classes on CPU and GPU. Across builds the maximum coordinate difference was 0.00010 px and confidence differed by at most 0.00000036. Comparing CPU and GPU on the upgraded build gave a maximum difference of 0.00015 px.

Across all eight photos, all 2,242,340 semantic labels matched. Depth differed by a mean absolute 0.00000073 m and a maximum 0.00003815 m.

## Short training runs

Across all 21 cases, repeat time fell from 83.36 to 75.19 s (−9.8%). Of the 21 repeats, 20 were faster. The exception was YOLO26n segmentation at 1280 px (+2.3%). The first passes took 104.54 and 198.69 s. Disk contention affected the updated first pass. An 8 MiB write and flush during this period took 0.68 s, and the 640 px YOLOv3-Tiny job spent 37 s in total. Cache histories also differed, so these first runs are unsuitable for comparing cold starts.

Before the strip fix, a 1280 px YOLOv3-Tiny repeat took 117.24 s because the filter-gradient workspace could not hold even one image. Splitting by output row brought the repeat back to 3.95 s. The same change reduced the 1280 px YOLOv8n segmentation repeat from 14.52 to 4.20 s. The JSON retains that intermediate build under `before_inference_and_strip_fixes`.

The paired runs below finished 9.2% faster overall, with 19 of 21 faster. YOLO26n segmentation at 1280 px was again slower (7.26 to 7.45 s, +2.6%). YOLO11n segmentation at 640 px went from 26.4% faster in the repeat to 24.9% slower in the paired run. The additional trials below check both workloads.

The first updated runs in the additional trials took 8.31 s for YOLO11n and 11.93 s for YOLO26n. The medians include both observations.

Each process ran three epochs with batch size two. The classification subset has 48 training images. Detection and segmentation use 32 training entries each. First and repeat columns give total seconds for each build. The first pass encountered different cache histories on the two stacks. The repeat is one observation per build and includes process startup and checkpointing.

| Model | Input px | First run s | Repeat s | Repeat change |
| --- | ---: | ---: | ---: | ---: |
| `yolov8n-cls` | 224 | 5.03 / 6.17 | 1.31 / 1.24 | -5.7% |
| `yolov8n` | 640 | 6.55 / 12.12 | 2.30 / 1.91 | -16.9% |
| `yolov8n-seg` | 640 | 3.97 / 11.89 | 2.98 / 2.27 | -23.9% |
| `yolo11n-cls` | 224 | 3.63 / 5.83 | 1.82 / 1.58 | -12.9% |
| `yolo11n` | 640 | 3.60 / 9.49 | 3.11 / 2.51 | -19.0% |
| `yolo11n-seg` | 640 | 4.21 / 9.51 | 3.93 / 2.89 | -26.4% |
| `yolo26n-cls` | 224 | 1.83 / 4.89 | 1.82 / 1.52 | -16.5% |
| `yolo26n` | 640 | 4.97 / 10.06 | 4.30 / 3.82 | -11.1% |
| `yolo26n-seg` | 640 | 7.09 / 15.81 | 6.22 / 5.32 | -14.5% |
| `yolov3-tinyu` | 640 | 3.64 / 37.00 | 2.01 / 1.97 | -1.9% |
| `yolov10n` | 640 | 5.65 / 11.22 | 4.31 / 3.73 | -13.5% |
| `yolo12n` | 640 | 6.30 / 11.56 | 4.42 / 4.36 | -1.4% |
| `yolov8n` | 1280 | 3.47 / 11.67 | 3.20 / 3.02 | -5.6% |
| `yolov8n-seg` | 1280 | 4.69 / 4.56 | 4.56 / 4.20 | -8.1% |
| `yolo11n` | 1280 | 5.43 / 3.51 | 3.64 / 3.21 | -11.6% |
| `yolo11n-seg` | 1280 | 5.10 / 4.40 | 5.12 / 4.39 | -14.4% |
| `yolo26n` | 1280 | 4.67 / 4.67 | 4.68 / 4.60 | -1.8% |
| `yolo26n-seg` | 1280 | 7.39 / 7.88 | 7.29 / 7.46 | +2.3% |
| `yolov3-tinyu` | 1280 | 4.37 / 4.41 | 4.05 / 3.95 | -2.5% |
| `yolov10n` | 1280 | 5.29 / 4.85 | 4.82 / 4.44 | -7.8% |
| `yolo12n` | 1280 | 7.67 / 7.17 | 7.46 / 6.79 | -9.1% |

### Paired short jobs

Each scenario ran once more on each build with warmed caches, alternating which build ran first. The times include checkpoint I/O.

| Model | Input px | Old s | New s | Change |
| --- | ---: | ---: | ---: | ---: |
| `yolov8n-cls` | 224 | 1.49 | 1.19 | -19.9% |
| `yolov8n` | 640 | 2.65 | 1.97 | -25.5% |
| `yolov8n-seg` | 640 | 3.16 | 2.23 | -29.5% |
| `yolo11n-cls` | 224 | 1.99 | 1.57 | -21.0% |
| `yolo11n` | 640 | 3.61 | 2.71 | -25.0% |
| `yolo11n-seg` | 640 | 3.87 | 4.84 | +24.9% |
| `yolo26n-cls` | 224 | 1.81 | 1.50 | -17.1% |
| `yolo26n` | 640 | 4.33 | 3.72 | -14.1% |
| `yolo26n-seg` | 640 | 6.05 | 5.16 | -14.7% |
| `yolov3-tinyu` | 640 | 2.07 | 1.97 | -4.8% |
| `yolov10n` | 640 | 4.36 | 3.63 | -16.8% |
| `yolo12n` | 640 | 4.36 | 4.27 | -2.0% |
| `yolov8n` | 1280 | 3.14 | 3.00 | -4.5% |
| `yolov8n-seg` | 1280 | 4.56 | 4.18 | -8.3% |
| `yolo11n` | 1280 | 3.65 | 3.22 | -11.8% |
| `yolo11n-seg` | 1280 | 5.09 | 4.39 | -13.6% |
| `yolo26n` | 1280 | 4.61 | 4.58 | -0.6% |
| `yolo26n-seg` | 1280 | 7.26 | 7.45 | +2.6% |
| `yolov3-tinyu` | 1280 | 4.02 | 3.95 | -1.8% |
| `yolov10n` | 1280 | 4.89 | 4.43 | -9.5% |
| `yolo12n` | 1280 | 7.49 | 6.74 | -10.0% |
| All jobs |  | 84.47 | 76.70 | -9.2% |

### Additional short training trials

We repeated both slower paired jobs four more times per build in alternating order. These medians use the final inference build, which includes the same training changes.

| Workload | Old s | New s | Change |
| --- | ---: | ---: | ---: |
| `yolo11n-segment` | 3.91 | 2.83 | -27.7% |
| `yolo26n-segment-1280px` | 7.25 | 7.55 | +4.1% |

## Merge decision

Keep the upgrade on its branch until the slower workloads are resolved. When evaluating the next change, run the mixed-model check before timing YOLOv3-Tiny. Compare both the first prediction after priming and the second pass for YOLO26n segmentation. Include the 1280 px training job and all three CPU workloads in alternating trials.

For classifier transfer, compare the ten-class projection immediately after each backend initializes it. Use both the normal transfer path and identical starting weights to distinguish changes in initialization from differences in training.

## Reproduction

Build the baseline first and retain its binaries and lockfile before applying the upgrade. Use the same input files on both builds. The [JSON](burn-upgrade.json) records SHA-256 hashes, dataset fingerprints, model settings and individual measurements. The workloads follow the [existing report](performance-comparison.MD#reproduce-the-comparison). Both builds used the same local Burnpacks. Some of their hashes differ from the earlier report. Use the hashes here to identify these inputs.

```console
cargo build --locked --release --features training --bin montgomery --example bench_dense_predict
# On the upgrade branch
cargo build --locked --release --features training --example check_replay
```

- Use the three `FEATURED` workloads and `training_trial` from [benchmark_scaling.py](../tools/benchmark_scaling.py). Run classification, detection and segmentation in order four times. Use four workers, prefetch two, seed zero, the default 0.001 learning rate, `--no-val --no-export --save-period 1` and separate output directories. Validate after timing.
- For fixed-weight accuracy, run `montgomery val --model <file.bpk> --data <coco-192/data.yaml> --json` on both builds for each listed detector and segmenter. For the seed comparison, repeat classification and segmentation with seeds one and two.
- Run [bench_dense_predict](../tools/bench_dense_predict.rs) with the model path, `-` for output and the ordered PNG inputs in the JSON file. Use `--cpu` for Flex or `--batch 1` and `--batch 4` for batched predictions.
- Run [check_replay](../tools/check_replay.rs) with a directory containing the 14 Burnpacks, then the eight single-image and eight batch PNG paths in report order. Repeat in three fresh processes. This example is present only on the upgrade branch. To run the hardware tests, use `cargo test --locked --release --features training --lib wgpu -- --ignored --test-threads 1`.
- Run the native `--docs-matrix` scenarios in [bench_training_matrix.py](../tools/bench_training_matrix.py) twice, in order. Keep training, inference, compilation and GPU tests separate during timed trials.
