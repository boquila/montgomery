# Burn upgrade benchmarks

Measured on 16–17 December 2026 on a shared Windows workstation with a Ryzen 9 9950X3D, GeForce RTX 5080, NVIDIA 610.88 and Rust 1.100.0. All runs used FP32 and release binaries with the `training` feature. Small differences can reflect other activity on the machine.

**The matched release builds improved training throughput by 5.9% across
13 batch-4 cases.** At larger batches, pretrained YOLO26n detection was
effectively tied, segmentation improved 10.2% and classification improved
35.5%. The main uncertainties are YOLO12n training variability, a 1% CPU
slowdown on YOLOv8n detection in repeat tests, and small differences in
held-out accuracy. See the [CLI comparison](#native-cli-comparison) and
[matched measurements](bench-thin.csv).

**All four latency retests and both short training jobs improved.** YOLO26n segmentation GPU p95 fell from 5.09 to 4.22 ms. Its median 1280 px training time fell from 7.38 to 6.10 s. The three Flex CPU medians fell by 2.7–5.2%. Classifier top-1 on the original three seeds rose from 95.50% to 96.33%. Across all six seeds, both builds reached 95.75% top-1. Top-5 rose from 99.42% to 99.67%. After three training epochs, six-seed mean mAP was lower by 0.28 points for detector boxes, 0.31 for segmenter boxes and 0.02 for masks. The intervals include zero. Fixed-weight scores agreed within 0.00001 points. See the [follow-up](#follow-up-after-the-regression-fixes) for timings, additional seeds and correctness checks.

YOLOv3-Tiny remains outside this follow-up. Its earlier GPU median rose from 2.33 to 3.23 ms (+38.6%). The experiment with a faster large-filter implementation lost the GPU device during mixed-model prediction and was discarded.

[Trial data and hashes](burn-upgrade.json) · [Comparison data](burn-upgrade.csv) · [Montgomery and Ultralytics comparison](performance-comparison.MD)

## Native CLI comparison

On 17 December we compared 13 training cases on the RTX 5080.
The first pair used each checkout’s local release defaults. The second pair
used thin link-time optimization (LTO) on both sides. Each pair compares
`main` at `8d3d224` against the runtime in `1e83430`. The candidate binary
was built before the final test and formatting edits, with thin LTO set
through Cargo’s environment variable.

The [default baseline](bench-main-train.json) and [candidate](bench-upgrade-train.json)
show gains on all 13 cases, with a **14.1% geometric mean gain** in images/s.
Before the SGD and build changes, the same suite on `551e5ac` was 7.8% slower
than the baseline. The new SGD kernel shares the per-parameter norm reduction
with AdamW, keeps Burn’s momentum record and leaves selective decay unchanged.

**With thin LTO on both builds, the geometric mean gain was 5.9%.**
Ten cases improved and three slowed down. Each cell below shows images/s
or the change relative to the corresponding baseline. The candidate ran
separately in each pair. The two candidate columns show the variation between runs.

| Model | Main default | Upgrade | Change | Main thin | Upgrade thin | Change |
|---|---:|---:|---:|---:|---:|---:|
| yolox-nano | 110.26 | 149.06 | +35.19% | 121.17 | 150.35 | +24.08% |
| yolov8n | 178.72 | 180.97 | +1.26% | 181.40 | 180.71 | -0.38% |
| yolov10n | 108.58 | 124.32 | +14.49% | 118.92 | 113.39 | -4.65% |
| yolo11n | 139.45 | 151.19 | +8.42% | 150.36 | 155.05 | +3.12% |
| yolo12n | 85.67 | 88.44 | +3.23% | 93.89 | 88.17 | -6.10% |
| yolo26n | 90.85 | 105.65 | +16.28% | 101.89 | 105.28 | +3.33% |
| yolov8n-seg | 127.05 | 136.37 | +7.33% | 127.40 | 136.00 | +6.75% |
| yolo11n-seg | 113.12 | 126.72 | +12.02% | 119.53 | 126.71 | +6.00% |
| yolo26n-seg | 66.97 | 78.06 | +16.57% | 71.26 | 73.02 | +2.48% |
| yolov8n-cls | 523.17 | 584.08 | +11.64% | 536.18 | 572.57 | +6.79% |
| yolo11n-cls | 324.45 | 418.51 | +28.99% | 349.07 | 414.87 | +18.85% |
| yolo26n-cls | 325.70 | 423.74 | +30.10% | 348.32 | 412.79 | +18.51% |
| yolo26n-point | 179.97 | 186.09 | +3.40% | 185.41 | 189.86 | +2.40% |

We repeated the three slower cases in three additional pairs, alternating
which build ran first. Median throughput across the repeats changed by
−0.21% for YOLOv8n (181.00 to 180.62 images/s), +4.77% for YOLOv10n
(117.40 to 123.00) and +1.17% for YOLO12n (92.52 to 93.60). YOLO12n
was slower in one repeat by 5.46% and faster in the other two by 2.73%
and 1.17%. The suite results above retain the initial observations.

Each case trained from scratch at batch 4 on 64 generated images per epoch
at its native input size. The CLI reports throughput from the median of
five measured epochs after two warmup epochs. Small changes can reflect
machine load. Losses must stay finite, but these synthetic runs do not
measure accuracy. See the [held-out scores](#follow-up-after-the-regression-fixes).

For the default comparison, run the first command on the baseline and the
second on the candidate. Keep both reports in a shared directory if using
two worktrees. To match build settings, set `CARGO_PROFILE_RELEASE_LTO=thin`
for both commands and use fresh output paths.

```console
cargo run --release --features training -- bench train --suite --save main.json
cargo run --release --features training -- bench --compare main.json --save branch.json --fail-on-regression 5
```

Thin LTO increases build time. The first candidate build took 12 min 49 s
including dependencies. Published releases already use full LTO with one
codegen unit. These measurements cover local release builds only.

### Pretrained training at larger batches

We replayed the same weights and dataset on each build with thin LTO. The
detector used COCO-2048, the segmenter used COCO-512 and the classifier used
the 9,440-image photo dataset from the scaling tests. Each epoch covered
32 batches with four workers. The timing includes data loading, backward,
optimizer and EMA updates. Validation, checkpoint writes and startup are
excluded. As above, each value is the median throughput in images/s after
two warmups and five measured epochs.

| Model | Batch | Main thin | Upgrade thin | Change |
|---|---:|---:|---:|---:|
| yolo26n | 32 | 221.20 | 223.19 | +0.90% |
| yolo26n-seg | 16 | 123.74 | 136.39 | +10.22% |
| yolo26n-cls | 128 | 2310.27 | 3131.21 | +35.53% |

Detection was effectively tied. Both thin-LTO segmentation runs had stable
epoch times. In a separate default-build check, main delivered 122.26 and
103.06 images/s across two runs, with one epoch taking 7.38 s instead of
the usual 4.2 s. The table uses the same matched-build protocol for all tasks.

For example, to benchmark detection on a local dataset and replay it,
use the same working directory for both binaries.

```console
montgomery bench train --model yolo26n.bpk --data data.yaml --batch 32 --steps 32 --save main-det.json
montgomery bench --compare main-det.json --save branch-det.json
```

### Inference

We compared the same 13 Burnpacks on the two thin-LTO builds. Each
batch-one case used a black image at native resolution, 15 warmup calls
and 100 timed calls on WGPU or 30 on Flex. The geometric mean change in
images/s was +29.5% on GPU and +5.2% on CPU. This excludes loading and
the first prediction.

| Model | GPU main | GPU upgrade | Change | CPU main | CPU upgrade | Change |
|---|---:|---:|---:|---:|---:|---:|
| yolo11n-cls | 688.7 | 977.7 | +41.96% | 123.93 | 148.91 | +20.15% |
| yolo11n-seg | 194.8 | 305.9 | +57.07% | 15.67 | 16.30 | +4.00% |
| yolo11n | 321.0 | 391.3 | +21.90% | 20.26 | 21.44 | +5.83% |
| yolo12n | 236.5 | 299.9 | +26.81% | 15.54 | 15.99 | +2.88% |
| yolo26n-cls | 727.7 | 987.2 | +35.67% | 123.74 | 147.02 | +18.82% |
| yolo26n-depth | 175.2 | 191.5 | +9.29% | 8.16 | 8.47 | +3.77% |
| yolo26n-seg | 233.7 | 301.7 | +29.12% | 14.81 | 15.38 | +3.86% |
| yolo26n-sem | 243.0 | 286.1 | +17.74% | 14.94 | 15.18 | +1.65% |
| yolo26n | 304.7 | 367.7 | +20.69% | 19.76 | 20.51 | +3.84% |
| yolov10n | 364.3 | 440.8 | +20.98% | 20.23 | 20.24 | +0.04% |
| yolov8n-cls | 727.9 | 1012.8 | +39.13% | 129.08 | 131.49 | +1.87% |
| yolov8n-seg | 296.2 | 343.2 | +15.87% | 15.03 | 16.03 | +6.66% |
| yolov8n | 257.3 | 405.2 | +57.49% | 20.58 | 19.97 | -2.95% |

In four alternating CPU pairs with ten warmups and 100 timed calls per
build, median YOLOv8n throughput fell from 20.20 to 20.00 images/s
(−1.01%). Main won three pairs. The [CSV](bench-thin.csv) records the
initial comparisons as repeat zero and numbers the follow-ups separately.
Epoch columns contain the five measured training epochs. Inference times
are per call.

### Verification

The default test suite and training library tests passed. All 30 WGPU
tests passed in release mode with LTO disabled for the test executable.
The new checks compare clipped Nesterov weights and velocity to Burn on
Flex and resume from a stock SGD record in both directions. The CLI
benchmarks exercised the optimized binaries. The six-seed accuracy
measurements below predate the final SGD and release profile changes.

## Follow-up after the regression fixes

We compared release binaries from `fb0c1a2` and `0a073d3` on the same machine. Later sections preserve the earlier upgrade measurements. The [JSON](burn-upgrade.json) groups these new trials under `regression_fixes`. The [CSV](burn-upgrade.csv) labels them `followup`.

### Latency

We alternated 12 process pairs per workload, reversing the order each time. Each process primed the ordered inputs once, then timed both passes. CPU tests used eight Rayon threads and the first three images (72 timings per build). GPU tests used all eight images (192 timings per build). The table shows pooled medians and nearest-rank p95. The final column gives the median of load time plus the first prediction per process.

| Workload | Old ms | Fixed ms | Change | p95 ms, old / fixed | Load + first ms, old / fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cpu-yolov8n` | 25.75 | 25.04 | -2.7% | 27.63 / 27.37 | 42.75 / 36.59 |
| `cpu-yolo26n` | 26.40 | 25.12 | -4.9% | 29.48 / 28.45 | 47.08 / 37.45 |
| `cpu-yolo26n-cls` | 4.89 | 4.64 | -5.2% | 5.30 / 4.87 | 16.58 / 13.55 |
| `gpu-yolo26n-seg` | 4.52 | 3.54 | -21.6% | 5.09 / 4.22 | 612.16 / 572.35 |

The first GPU graph capture could run out of planned memory. The cache then permanently skipped that shape. [Graph capture](../src/dense_graph.rs) now retries once with the same input and grid before falling back to eager execution. On the first photo, median latency after priming was 4.83 / 3.76 ms (old / fixed). On its second pass it was 4.56 / 3.65 ms.

[Flex inference](../src/models/conv/flex.rs) copies padded 3×3 patches in channel order and uses the existing pointwise convolution for the product. This path requires one contiguous FP32 image and at most 16 MiB of patches. Other layouts keep the native convolution. [Prepared SiLU](../src/models/conv.rs) uses a vectorizable polynomial with scalar fallback for tails and outliers. The scalar comparison test covers the range from −80 to 80 in steps of 1/1024, plus nonfinite inputs.

### Training

The shared [prediction head](../src/models/conv.rs) splits large spatial reductions into 256-pixel tiles, capping partial weight gradients at 128 MiB. This exposes parallel work for narrow projections. Flex and WGPU tests compare outputs, input gradients, filter gradients and bias gradients against native convolution on exactly representable inputs.

These are median end-to-end times across four alternating runs per build. All runs include startup and checkpoints. The first fixed-build run took 9.95 s for YOLO11n and 10.23 s for YOLO26n. These executables had different prior workloads. The medians describe repeated jobs and do not establish cold-start parity.

| Workload | Old s | Fixed s | Change |
| --- | ---: | ---: | ---: |
| `yolo11n-segment` | 3.91 | 2.89 | -26.3% |
| `yolo26n-segment-1280px` | 7.38 | 6.10 | -17.3% |

To check sensitivity to startup, we made a byte-identical copy at a fresh executable path for each job and reversed the order for the second pair. We left the driver and system caches intact. Both jobs completed faster on the update in both orders. Each cell gives baseline / fixed in seconds.

| Workload | Pair 1 | Pair 2 |
| --- | ---: | ---: |
| `yolo11n-segment` | 23.32 / 11.27 | 23.13 / 11.32 |
| `yolo26n-segment-1280px` | 23.33 / 15.35 | 23.02 / 15.29 |

We also repeated the 640 px training workloads with 2,048 images at batch 32 for detection and 512 at batch 16 for segmentation. Throughput is the median of the three runs after priming. Scores are mean mAP50–95 percentages on 192 held-out images, using the baseline evaluator for both builds.

| Model | Old img/s | Fixed img/s | Change | Box, old / fixed | Mask, old / fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `yolo26n` | 222.93 | 230.22 | +3.3% | 28.87 / 28.63 | — |
| `yolo26n-seg` | 118.48 | 128.99 | +8.9% | 18.18 / 18.00 | 14.38 / 14.30 |

All three mean scores above were lower, by 0.08–0.24 percentage points. For a second comparison, we kept the first measured run with seed zero and added seeds one and two, then three through five. The same baseline evaluator scored each pair.

| mAP50–95, old / fixed | Seed 0 | Seed 1 | Seed 2 |
| --- | ---: | ---: | ---: |
| Detector boxes | 30.10 / 27.91 | 27.76 / 29.14 | 29.38 / 27.82 |
| Segmenter boxes | 18.31 / 17.14 | 19.57 / 18.78 | 19.07 / 19.61 |
| Masks | 13.86 / 13.53 | 15.35 / 14.64 | 14.99 / 15.43 |

| mAP50–95, old / fixed | Seed 3 | Seed 4 | Seed 5 |
| --- | ---: | ---: | ---: |
| Detector boxes | 27.16 / 28.27 | 30.33 / 29.72 | 27.80 / 27.96 |
| Segmenter boxes | 17.72 / 18.35 | 18.17 / 18.90 | 19.81 / 18.01 |
| Masks | 13.61 / 14.31 | 14.13 / 14.98 | 15.47 / 14.38 |

| Six-seed mean | Old | Fixed | Change in points | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Detector boxes | 28.75 | 28.47 | -0.28 | -1.79 to +1.22 |
| Segmenter boxes | 18.78 | 18.47 | -0.31 | -1.44 to +0.83 |
| Masks | 14.57 | 14.54 | -0.02 | -0.87 to +0.82 |

Changes use unrounded scores. The intervals estimate the uncertainty in the mean change across training seeds on this split. We used the paired Student t interval with five degrees of freedom on the six differences. The sample is small, and a three-epoch run can vary even at a fixed seed. This comparison cannot establish equivalent accuracy after full training.

### Classifier transfer

For a missing class, [transfer](../src/training/runtime.rs) now draws the weight column and bias from separate ChaCha20 streams keyed by the training seed, parameter name and exact class name. It retains the linear layer’s uniform bound. Matching classes keep their checkpoint values. Reordering or adding classes preserves each new class’s initialization. This changes the initial weights for previously unseen classes. Resume uses the saved weights.

The same three seeds and 200-image split were used during development, including trials with other initialization schemes. These scores describe the measured runs. They cannot establish a general accuracy improvement. Each cell gives baseline / fixed in percent. Both validators agreed on every checkpoint. The shared-projection control uses the identical [starting weights](#matching-the-initial-classifier-weights) on both builds.

| Initialization and score | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Transfer Top-1 | 94.50 / 96.50 | 95.00 / 95.50 | 97.00 / 97.00 | 95.50 / 96.33 |
| Transfer Top-5 | 100.00 / 99.50 | 99.50 / 100.00 | 99.00 / 99.50 | 99.50 / 99.67 |
| Shared Top-1 | 94.50 / 94.50 | 96.50 / 96.50 | 96.00 / 96.00 | 95.67 / 95.67 |
| Shared Top-5 | 99.50 / 99.50 | 100.00 / 100.00 | 99.50 / 99.50 | 99.67 / 99.67 |

After fixing the implementation we tested three additional seeds on the same split. Across all six seeds, mean top-1 was 95.75% / 95.75%.

| Transfer | Seed 3 | Seed 4 | Seed 5 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Top-1 | 96.50 / 95.50 | 94.50 / 93.50 | 97.00 / 96.50 | 96.00 / 95.17 |
| Top-5 | 99.00 / 100.00 | 99.50 / 99.50 | 99.50 / 99.50 | 99.33 / 99.67 |

### Prediction checks

- All 29 ignored WGPU tests passed in release mode with one test thread at `0cbd6d7`, which adds the GPU gradient check to the timed code.
- Automatic GPU predictions matched eager execution exactly for 641 comparisons in each of three fresh processes across 13 models. YOLOv3-Tiny was excluded.
- Across eight fixed-weight detectors and segmenters, the largest change in box or mask mAP50–95 was 0.000009 percentage points on 192 images.
- On the eight photos for each of the three CPU models, all 82 detections and classification results retained class IDs and ordering. The largest coordinate change was 0.000140 px and the largest confidence change was 0.00000310. On the reference image, YOLO26n CPU and GPU box edges differed by at most 0.000150 px.

## Original training comparison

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

The published pre.3 stack (Burn 0.23.0-pre.3, CubeCL 0.12.0-pre.3 and CubeK 0.4.0-pre.3) failed the WGPU distillation replay test. Its reduction counters required a host write during graph capture. The Git revisions measured here carry the same pre.3 version strings and include [Burn’s GPU initialization fix](https://github.com/tracel-ai/burn/pull/6840). [Burn 0.23.0-pre.4](https://github.com/tracel-ai/burn/releases/tag/v0.23.0-pre.4) also includes the fix, so Montgomery can use the published crates again. The new graph planner does not execute optimizer steps. Montgomery now replays every requested update, with a GPU test comparing the result to eager execution.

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

## Reproduction

For the follow-up, exclude YOLOv3-Tiny from the weights directory. Run the four latency workloads in 12 alternating pairs and the two short training jobs in four alternating pairs. Keep all timed samples, including the first after priming. For the startup check, copy the binaries to fresh paths before every run and use two alternating pairs per training workload. Use seeds zero through five for classifier transfer, detection and segmentation. Use zero through two for the shared-projection control. Run the mixed-model check three times with the 13 remaining Burnpacks.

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
