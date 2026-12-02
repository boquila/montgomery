# Montgomery vs Ultralytics training and inference performance

On the RTX 5080, Montgomery's latest YOLO26n inference benchmark at `b0cdb814` measured 22.9% lower median latency for semantic segmentation and 3.6% lower for depth. Ultralytics had faster first predictions and used less GPU memory for depth. [Inference timings, memory and output agreement](#yolo26-per-pixel-inference-on-the-rtx-5080)

The seven training comparisons below use `f741d0c`. The full 21-workload training matrix and its charts use December main at `522ac54`. Training timings include process startup, three epochs and the final resumable checkpoint. [Training matrix and build details](#builds-and-workload)

## Training follow-up on classification, detection and instance segmentation

Montgomery finished all seven sampled training workloads sooner and used less system RAM in each. Classification used 0.33–0.40 GiB of system RAM and 0.22–0.23 GiB of GPU memory. Two vision workloads used more GPU memory than Ultralytics.

Each cell gives **Montgomery / Ultralytics** on the RTX 5080. Training times cover three epochs, including process startup and checkpoints. System RAM is peak process-tree working set. VRAM is peak dedicated GPU memory attributed to the same processes. Memory comes from separate runs sampled every 100 ms. Shared pages can count in more than one process's working set. The raw results also include private bytes, process counts and sampling intervals. [Commands, samples and build identities](assets/task-memory-comparison.json)

| Training workload | Wall time (s) | System RAM (GiB) | VRAM (GiB) |
| --- | ---: | ---: | ---: |
| YOLOv8n classify, 224 px | 2.21 / 13.21 | 0.33 / 5.95 | 0.22 / 0.44 |
| YOLO11n classify, 224 px | 3.88 / 15.44 | 0.33 / 6.02 | 0.23 / 0.44 |
| YOLO26n classify, 224 px | 3.08 / 14.14 | 0.40 / 6.02 | 0.23 / 0.44 |
| YOLOv8n detect, 640 px | 5.09 / 17.54 | 0.40 / 4.69 | 0.88 / 0.84 |
| YOLO26n detect, 640 px | 9.50 / 16.43 | 0.46 / 4.67 | 1.00 / 1.01 |
| YOLO26n instance segment, 640 px | 11.34 / 16.03 | 0.48 / 4.72 | 1.26 / 1.62 |
| YOLO26n instance segment, 1280 px | 19.97 / 20.97 | 0.53 / 5.35 | 4.61 / 4.38 |

Classification used all ten ImageNet10 classes, with 12 distinct training images repeated four times per epoch. COCO8 and COCO8-seg used four distinct training images repeated eight times. The three classifiers and both new 640 px YOLO26 rows each received one prime, one unmonitored timing and one memory pass per framework. The other two rows reuse the earlier unmonitored timings and have fresh memory passes. All seven used the tagged `f741d0c` executable, batch 2 and four requested workers. The small repeated datasets measure short-run cost. Validation was disabled.

**Change from earlier Montgomery builds.** YOLOv8n classification went from 0.37 GiB RAM / 2.19 GiB VRAM on December main to 0.33 / 0.22. YOLO26n instance segmentation at 1280 px went from 0.59 / 6.73 on main to 0.57 / 5.05 on the first optimized tag, then to 0.53 / 4.61 on the loss-optimization tag.

**Loader controls.** Four requested Ultralytics workers produced a peak of nine processes for YOLOv8n classification on Windows. With zero workers it peaked at two processes and 1.70 GiB RAM, down from 5.95 GiB. Montgomery used one process. Changing Montgomery's 1280 px segmentation settings from four workers and two prefetched batches to one of each saved about 11 MiB of working set. VRAM was 4.64 GiB in that run. Lower prefetch had little effect on this workload.

## YOLO26 per-pixel inference on the RTX 5080

The native Vulkan predictor and Ultralytics CUDA ran YOLO26n on the same eight predecoded COCO8 photos. Both returned the complete source-resolution map to the host before the timer stopped. Each framework ran in two fresh processes per task, with one priming pass and two measured passes per process. The table pools the 32 measured calls per framework and task. The first pair ran Montgomery first and the second ran Ultralytics first.

| Task | Montgomery median / p95 | Ultralytics median / p95 | Lower median latency with Montgomery |
| --- | ---: | ---: | ---: |
| Semantic segmentation, 1024 px | 4.13 / 10.43 ms | 5.35 / 6.91 ms | 22.9% |
| Depth estimation, 768 px | 6.21 / 11.15 ms | 6.44 / 11.15 ms | 3.6% |

The previous native tag measured 5.92 ms for semantic segmentation and 16.09 ms for depth. The new build led on median latency in both paired comparisons. Depth's pooled lead was 0.23 ms. Recording the fourth semantic canvas on its second encounter took 17.6 and 17.8 ms, raising Montgomery's p95.

The first prediction in each fresh process also favored Ultralytics. Semantic segmentation took 1.84–1.85 s with Montgomery and 1.27–1.29 s with Ultralytics. Depth took 2.34–2.42 s and 1.28–1.34 s respectively. These times start with the first image after the model constructor returns.

| Task | Montgomery peak RAM / dedicated VRAM | Ultralytics peak RAM / dedicated VRAM |
| --- | ---: | ---: |
| Semantic segmentation, 1024 px | 0.432 / 0.386 GiB | 1.369 / 0.550 GiB |
| Depth estimation, 768 px | 0.456 / 0.749 GiB | 1.536 / 0.449 GiB |

System RAM is the process-tree working set. Dedicated VRAM is the Windows per-process GPU counter. Both were sampled every 100 ms in separate launches that included model loading and prediction. The FP32 Winograd convolution and retained command graphs trade device memory for latency.

The GPU predictor records recurring canvases on a private Vulkan device on the selected adapter. One stream serializes these predictions through host readback. A shared cache retains up to four graphs across predictors. A graph is admitted when the allocator reports at most 512 MiB reserved, or one eighth of device capacity on smaller adapters. Recording can temporarily exceed that threshold. New shapes run eagerly first. The GPU CLI and `Predictor::new_on_gpu` use this path for YOLO26n semantic and depth at up to their native resolution. Explicitly supplied devices and default devices already initialized by another library use ordinary eager execution.

Both measured native processes produced identical maps. Across 2,242,340 pixels, class IDs agreed with Ultralytics on 99.699% of pixels, and mean absolute depth disagreement was 0.00629 m (99th percentile 0.03909 m). These photos have no semantic or depth ground truth. The asset includes raw priming and measured latencies, executable and weight hashes, per-image output comparisons and sampled memory peaks. [Benchmark data](assets/task-memory-comparison.json)

Montgomery used Burn 0.23.0-pre.1 and CubeCL 0.12.0-pre.1. Ultralytics used 8.4.117 with PyTorch 2.11.0+cu130 and FP32 inputs. The measured Montgomery commit is `b0cdb814`. [Tagged source](https://github.com/boquila/montgomery/tree/benchmarks/inference-2026-12-02-dense-replay)

### Earlier GPU runtime

Semantic segmentation assigns a class to each pixel. Depth estimation assigns a distance in meters to each pixel. On each of eight predecoded COCO8 photos, we measured from the call to the predictor until the full source-resolution map was available on the host. Each process loaded its model, warmed the eight inputs, then timed two passes at batch one. The table reports the median of those 16 calls. Atlas was active during the comparison.

| Task | Previous Montgomery | Revised Montgomery | Ultralytics | Previous / revised / Ultralytics peak RAM | Previous / revised / Ultralytics peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Semantic, 1024 px | 34.34 ms | 5.92 ms | 5.42 ms | 0.250 / 0.254 / 1.369 GiB | 0.174 / 0.185 / 0.550 GiB |
| Depth, 768 px | 39.97 ms | 16.09 ms | 6.57 ms | 0.246 / 0.289 / 1.534 GiB | 0.228 / 0.227 / 0.449 GiB |

Montgomery ran semantic segmentation 5.8 times as fast and depth 2.5 times as fast as its previous runtime. Ultralytics finished 0.49 ms sooner for semantic segmentation and 9.52 ms sooner for depth. Montgomery's peak RAM grew by 4 MiB and 44 MiB respectively.

The previous runtime was `4ae5768`. The revised runtime is tagged `benchmarks/inference-2026-12-02-dense-gpu` at `2e8e766e`. The Ultralytics run used 8.4.117 with PyTorch 2.11.0+cu130 and FP32. Memory was sampled every 100 ms in separate launches. The previous and Ultralytics peaks come from the earlier runs on this machine.

Across 2,242,340 output pixels, revised Montgomery agreed with Ultralytics on 99.700% of pixel class IDs. Their depth maps differed by 0.00618 m on average and 0.03870 m at the 99th percentile. Against previous Montgomery, 130 semantic pixels changed, and the mean absolute depth change was 0.00034 m. COCO8 supplies neither semantic ground truth nor measured depth for these photos. [Per-image comparisons, timings, hashes and memory samples](assets/task-memory-comparison.json)

On supported devices the predictor uploads RGB bytes and resizes and normalizes them on the GPU. It folds batch normalization into FP32 convolution weights when loading the model. The semantic output kernel performs both bilinear resizes and selects the class per pixel without allocating a source-sized plane for each class. A direct FP32 SiLU calculation removed 84 GPU launches from a profiled depth prediction on the 640×480 photo.

For wide FP32 convolutions on Vulkan adapters lacking a suitable matrix instruction, the predictor uses CubeK's tiled Unit convolution. It reads image patches directly. On the RTX 5080, one 256-to-256-channel depth convolution went from 8.78 to 0.99 ms and produced identical FP32 output. [Ultralytics model fusion](https://github.com/ultralytics/ultralytics/blob/461196cf09175b64c9b9bd8babebf081c0540520/ultralytics/nn/tasks.py#L236) · [Ultralytics semantic predictor](https://github.com/ultralytics/ultralytics/blob/461196cf09175b64c9b9bd8babebf081c0540520/ultralytics/models/yolo/semantic/predict.py)

### Earlier CPU postprocessing optimization

| Inference workload | Montgomery ms/image, before → after | Ultralytics ms/image | System RAM, before → after / U (GiB) | VRAM, after / U (GiB) |
| --- | ---: | ---: | ---: | ---: |
| YOLO26n semantic, 1024 px | 55.15 → 34.15 | 5.36 | 0.297 → 0.250 / 1.369 | 0.17 / 0.55 |
| YOLO26n depth, 768 px | 40.16 → 39.61 | 6.56 | 0.251 → 0.246 / 1.534 | 0.23 / 0.45 |

The revised predictor retains two rows of intermediate pixels for both bilinear resizes. For a square 1024 px semantic input, the 19-class float canvas alone used to occupy 76 MiB. The two rows occupy 152 KiB, alongside coordinate tables and the source-size result. The first unmonitored semantic timings varied substantially. Two additional paired launches in opposite orders gave 55.15 / 34.15 ms and 54.74 / 34.08 ms for the previous / revised build. The table uses the median of the three process medians. Depth and Ultralytics timings use one process median of 16 calls each. The small depth latency difference is within run-to-run variation.

Across 2,242,340 pixels, the old and revised native maps were bit-identical for both tasks. Against Ultralytics, semantic class IDs agreed on 99.70% of pixels. Mean absolute depth disagreement was 0.0062 m, with a 99th percentile of 0.0387 m. The photos have no Cityscapes semantic labels or measured depth in this fixture, so these numbers measure agreement between implementations. The revised runtime is tagged `benchmarks/inference-2026-12-02-dense-maps` at `4ae5768`. [Image and model hashes, raw timings and map comparisons](assets/task-memory-comparison.json)

An instrumented run of `4ae5768` located the latency before GPU postprocessing. For semantic segmentation, median image preparation and upload submission took 7.49 ms, model execution through host readback took 11.14 ms, and source-map assembly took 15.42 ms. For depth the same stages took 4.25, 34.53 and 0.58 ms. These measurements identified semantic postprocessing and depth model execution as the largest opportunities on that revision.

## Follow-up on the published branch

These two RTX 5080 workloads exercise the classic DFL detector and the dual-head segmentation model. Each cell is one warmed, unprofiled three-epoch command, including startup and resumable checkpoints. All runs used the same batch size, images, input resolution and precision settings as the December matrix.

| Workload | Previous branch | Revised branch | Ultralytics, same session | Change from previous branch |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n detection, 640 px | 8.95 s | 5.09 s | 17.54 s | -43.1% |
| YOLO26n segmentation, 1280 px | 22.61 s | 19.91 s | 21.39 s | -11.9% |

The previous branch is tagged `benchmarks/training-2026-12-02-optimized`. The revised branch is tagged `benchmarks/training-2026-12-02-loss-optimizations` at `f741d0c`. A second warmed segmentation comparison in reverse order took 20.03 s for Montgomery and 20.56 s for Ultralytics. Across both trials the medians were 19.97 s and 20.97 s. The two Ultralytics medians in the full matrix were 12.00 s and 16.25 s respectively. The difference between sessions matters when interpreting these short runs. Each workload received a prime before timing. The named cache was shared between compatible builds, so prime times depend on what was already cached. Validation and memory sampling were disabled during timing. [Exact commands, binary hashes and prime times](assets/training-benchmark-controls.json)

The revised build's untimed primes took 7.67 s for detection and 31.52 s for segmentation. Ultralytics took 17.92 s and 21.12 s. Ultralytics finished segmentation sooner on the first launch. With seed 0, the revised native segmentation runs ended at reported losses of 7.16, 6.89 and 7.64. GPU training varied across launches even with the same input fingerprint.

## Change since September 2026

Ultralytics finished sooner than the original December main build in all 21 workloads. Montgomery previously won 13, including all classification and 640 px cases. Montgomery still used less host RAM in every case. The largest percentage increase was YOLOv8n classification, from 3.74 to 23.18 seconds.

| Workload | Montgomery timing wins | M wall time | U wall time | M peak RAM | M peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classification, 224 px | 0/3 | +467.3% | -2.9% | +17.2% | +728.7% |
| Detection and segmentation, 640 px | 0/9 | +274.1% | -12.6% | +8.1% | +63.4% |
| Detection and segmentation, 1280 px | 0/9 | +154.5% | -10.9% | +6.6% | -5.3% |

Changes are relative to the September result for each workload. The summary gives each workload equal weight using the geometric mean of its new-to-old ratio. Positive changes mean more time or memory. In the matrix, M is the clean December main build at 522ac54 and U is Ultralytics.

![Median training times at 640 and 1280 pixels](assets/resolution-scaling.png)

## How fast was the release tag?

We rebuilt the unmodified `v0.1.0` tag (`aa4d3b81e4c3f9c7fc5b419740691495dc05503a`) using its lockfile, release configuration and weight packer. It uses Burn 0.21.0-pre.4 and CubeCL 0.10.0-pre.4. The table shows tag / December main in seconds. Each value is a median with the same warm-up and repeat count as the main matrix. All nine cases used the same manifests and upstream weights.

| Model | Classification 224 px | Detection 640 px | Segmentation 640 px |
| --- | ---: | ---: | ---: |
| YOLOv8n | 2.95 / 23.18 | 8.73 / 31.47 | 11.17 / 35.40 |
| YOLO11n | 3.66 / 28.56 | 10.76 / 36.21 | 13.48 / 40.26 |
| YOLO26n | 4.03 / 29.82 | 14.14 / 40.13 | 22.09 / 48.75 |

The tag predates several training and optimizer changes. Its executable SHA-256 is `6c847e809b09e2744c77f1779df4d3c6bc5bfbeac8eb504675932c7a637c65da`. [Version comparison commands and trials](assets/training-benchmark-controls.json)

## Why main got slower on Windows

The untimed prime could warm GPU kernels inside one process, but the next training process could not reuse them. CubeCL 0.11.4 requested multiprocess write-ahead logging. The active Windows database driver rejected that request, leaving a zero-byte cache and forcing each CLI launch to redo GPU setup. On YOLOv8n classification the original build printed its first epoch at 21.86 seconds and finished epoch three at 22.69 seconds.

After Atlas stopped, the original executable still took 23.25 seconds. Rebuilding the same source and dependency graph with only the Windows write-ahead logging setting changed let a second process read the first process’s autotuning and compiled-kernel entries. Warm classification took 2.11 and 2.20 seconds. [Upstream fix](https://github.com/tracel-ai/cubecl/pull/1752)

| Montgomery build | YOLOv8n classification (s) | YOLO26n segmentation, 1280 px (s) |
| --- | ---: | ---: |
| December main, timed median | 23.18 | 63.88 |
| Isolated Windows fix, first / warmed | 47.57 / 2.15 | 105.12 / 32.99 |
| Burn 0.23.0-pre.2, first / warmed | 203.97 / 2.55 | 289.31 / 17.47 |
| **Branch pin, Burn 0.23.0-pre.1, first / warmed** | **32.51 / 2.05** | 55.71 / 22.61 (follow-up) |

The branch pins Burn `0.23.0-pre.1` and CubeCL `0.12.0-pre.1`. This upstream release contains the cache fix and retains the earlier matrix-multiplication tuner. Its first classification run took 32.51 s and the next took 2.05 s, 11.3× faster than December main’s median. Pre.2 also recovered warm performance, but initializing a new cache took 203.97 s for classification. These targeted controls used one first run and one warmed run per cell, except the isolated classification fix, whose warm value is the median of two runs. First runs include any compilation and tuning for kernels missing from that build’s named cache.

The complete matrix is tagged `benchmarks/training-2026-12-02-main`. The branch measurement is tagged `benchmarks/training-2026-12-02-optimized` at `2e1153d670de1afc9cc8b560e1f20286c386218c`. Its runtime, manifests, tests and lockfiles match branch revision `4f28426b9c7a7bf943538d9fdf5af1bd8d000f89`. The controls include both executable hashes and the exact upstream revisions. [Build manifests and run data](assets/training-benchmark-controls.json)

The later CubeCL release also adds recovery for oversized shared write-ahead logs. Windows uses a process-local writer with the selected release. Long-running shared caches on Unix are an outstanding difference between these versions. [Upstream recovery change](https://github.com/tracel-ai/cubecl/pull/2087)

## Builds and workload

| | September baseline | December rerun |
| --- | --- | --- |
| Montgomery crate | 0.1.0 | 0.1.0 |
| Source checkout | `v0.1.0-7-g03d9817-dirty` | `v0.1.0-16-g522ac54` (clean) |
| Training backend | Burn 0.22.0-pre.3, as reported | Burn 0.22.1, CubeCL 0.11.4, WGPU/Vulkan |
| Ultralytics / PyTorch | 8.4.117 / 2.11.0+cu130 | 8.4.117 / 2.11.0+cu130 |
| GPU | RTX 5080, 16 GB | RTX 5080, 16 GB, driver 610.88 |

The rerun used release mode, the training feature, and the locked dependency graph. Its full Git revision is `522ac5442d716c4e220bb851674d9d602e20911d` and its executable SHA-256 is `a4e43b6aaadda7bf0afb6824b48da2ce39830fbaa54612f1284525fcec111acc`. The baseline recorded checkout `03d98179eaca4789376ce32ac9a87a3e992d47b8` and executable SHA-256 `d1a4d096272c2b238e832a92bec2d38c0da8a26b0fa3dd065437fd184b35d78a`. Its checkout had uncommitted changes, so the recorded binary hash is the strongest identifier for the historical build.

Both programs used 32 vision images at 640 or 1280 px, or 48 classification images at 224 px, batch 2, seed 0, FP32 tensors, AdamW and four requested loader workers. Ultralytics disables AMP. Both use their backend math defaults, which can select TF32. December main warms up for seven classification updates or four vision updates. The release tag and Ultralytics use zero warm-up updates in these runs. Each writes a resumable checkpoint per epoch with validation and export disabled. Montgomery saves full-precision model, EMA and optimizer states. Ultralytics writes a half-precision EMA and downcasts the first AdamW moment. Montgomery uses four threads and a two-batch prefetch queue. Ultralytics uses four worker processes with pinned host memory. Its wrapper disables final validation and checkpoint stripping.

Each framework received one untimed warm-up per workload. Timed order alternated. Values below are medians of three timed runs, or two for segmentation. Memory comes from one additional run per framework and workload, sampled every 100 ms using Windows process-tree and dedicated GPU memory counters.

## Detection and segmentation, 640 px

| Model and task | M (s) | M change | U (s) | U change | Faster | RAM M / U (GiB) | VRAM M / U (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n detect | 31.47 | +357.2% | 12.00 | -13.1% | U 2.62× | 0.46 / 4.70 | 2.70 / 0.84 |
| YOLOv8n segment | 35.40 | +278.4% | 12.61 | -15.6% | U 2.81× | 0.44 / 4.71 | 2.98 / 1.41 |
| YOLO11n detect | 36.21 | +316.9% | 12.61 | -6.8% | U 2.87× | 0.45 / 4.67 | 2.75 / 0.93 |
| YOLO11n segment | 40.26 | +254.3% | 13.17 | -11.7% | U 3.06× | 0.48 / 4.66 | 3.00 / 1.47 |
| YOLO26n detect | 40.13 | +250.2% | 13.71 | -5.9% | U 2.93× | 0.53 / 4.66 | 2.93 / 1.01 |
| YOLO26n segment | 48.75 | +202.2% | 15.17 | -12.5% | U 3.21× | 0.53 / 4.71 | 3.24 / 1.62 |
| YOLOv3-Tiny-U detect | 31.05 | +387.2% | 11.69 | -2.7% | U 2.66× | 0.69 / 4.74 | 3.01 / 1.16 |
| YOLOv10n detect | 40.51 | +253.4% | 13.34 | -20.6% | U 3.04× | 0.47 / 4.69 | 3.01 / 1.08 |
| YOLO12n detect | 37.92 | +208.2% | 13.43 | -22.1% | U 2.82× | 0.47 / 4.72 | 3.01 / 1.03 |

## Detection and segmentation, 1280 px

| Model and task | M (s) | M change | U (s) | U change | Faster | RAM M / U (GiB) | VRAM M / U (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n detect | 39.03 | +169.4% | 12.58 | -15.4% | U 3.10× | 0.51 / 5.48 | 4.41 / 2.70 |
| YOLOv8n segment | 48.88 | +142.2% | 13.61 | -9.9% | U 3.59× | 0.50 / 5.34 | 5.44 / 3.80 |
| YOLO11n detect | 46.49 | +184.2% | 13.09 | -14.4% | U 3.55× | 0.50 / 5.46 | 4.62 / 2.81 |
| YOLO11n segment | 56.67 | +161.9% | 15.10 | -1.4% | U 3.75× | 0.53 / 5.30 | 5.53 / 3.55 |
| YOLO26n detect | 49.68 | +162.2% | 14.45 | -17.1% | U 3.44× | 0.54 / 5.43 | 5.31 / 3.17 |
| YOLO26n segment | 63.88 | +126.9% | 16.25 | -7.2% | U 3.93× | 0.59 / 5.34 | 6.73 / 4.38 |
| YOLOv3-Tiny-U detect | 50.80 | +165.0% | 13.17 | -6.4% | U 3.86× | 0.71 / 5.49 | 5.23 / 3.23 |
| YOLOv10n detect | 50.98 | +147.0% | 14.17 | -14.5% | U 3.60× | 0.53 / 5.43 | 5.56 / 3.39 |
| YOLO12n detect | 50.06 | +137.2% | 14.84 | -10.6% | U 3.37× | 0.52 / 5.50 | 7.62 / 4.08 |

## Classification, 224 px

| Model and task | M (s) | M change | U (s) | U change | Faster | RAM M / U (GiB) | VRAM M / U (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n-cls | 23.18 | +520.6% | 11.92 | -6.3% | U 1.94× | 0.37 / 5.97 | 2.19 / 0.44 |
| YOLO11n-cls | 28.56 | +425.6% | 12.76 | -0.3% | U 2.24× | 0.45 / 6.02 | 2.21 / 0.44 |
| YOLO26n-cls | 29.82 | +459.9% | 12.44 | -2.1% | U 2.40× | 0.43 / 6.02 | 2.21 / 0.44 |

## Memory and repeatability

![Peak RAM for both process trees](assets/resolution-ram.png)

![Peak dedicated GPU memory](assets/resolution-vram.png)

The nine points of comparison in the trial chart cover YOLOv8n, YOLO11n and YOLO26n across the three tasks. Circles show individual trials, diamonds show medians, and the bars span the observed minimum and maximum.

![Individual trials and median training times](assets/trial-repeatability.png)

## Performance investigation

### Allocation changes on the branch

- **Segmentation batch preparation.** An overlap mask stores one owner per pixel. One pass now fills dense instance masks, semantic classes and coverage. The previous loop reconstructed and rescanned one temporary image per object. At batch 2 and a 320 × 320 mask resolution, eight objects per image took 2.31 ms before and 0.62 ms after. With 32 objects it fell from 17.04 to 1.12 ms. All six CPU cases produced bit-identical outputs. These timings cover just mask collation. [Measurements](assets/training-benchmark-controls.json)
- **Image and polygon preprocessing.** The loader consumes the RGB buffer, swaps red and blue in place, and reuses the buffer when the size already matches. Polygon rasterization reuses one scanline buffer, fills contiguous spans, and thresholds resized masks in place. These changes avoid full-image temporaries before the GPU sees a batch.
- **Detector assignment.** Only classes present in a batch cross from the GPU to the host. At 1280 px and batch 2, copying all 80 classes took 20.51 MiB per head. The seven classes in these fixtures put the new upper bound at 1.80 MiB per head. Empty batches copy zero score bytes. Classification BCE still trains every class.
- **Classic DFL.** The 16-bin regression loss now works on matched anchors. Each match uploads 256 bytes of weighted targets and 16 bytes of indices. The old 1280 px target occupied 16.41 MiB per head at batch 2. Tests compare all logit gradients with a dense reference.
- **GPU synchronization.** Training now waits after backward only when profiling. The trainer still checks finite losses before each update and bounds the optimizer/EMA queue at the end of each step.

### Training correctness

The earlier tag reproduced its previous TAL implementation on 24,576 generated inputs. The revised branch instead checks target assignment against the pinned Ultralytics implementation. It uses CIoU, expands small candidate regions, resolves ownership before normalizing scores and retains one final anchor per target for the one-to-one head. An independent CPU comparison matched foreground indices and owners in 768 trials, with a maximum score or overlap difference of 2.39 × 10⁻⁷. Montgomery chooses the lower anchor index for tied scores. PyTorch leaves that ordering unspecified. [Pinned assigner](https://github.com/ultralytics/ultralytics/blob/461196cf09175b64c9b9bd8babebf081c0540520/ultralytics/utils/tal.py)

The revised detector averages four DFL sides, measures normalized YOLO26 side errors in pixels, and matches the reference gradients for coincident box edges. YOLOv10 and YOLO26 train with the same decaying dual-head weights. Segmentation computes auxiliary BCE/Dice at the semantic head resolution with per-image, per-class reduction and branch-specific foreground checks. Detection and segmentation scale backward by the actual microbatch size while reporting the unscaled loss. These corrections change the objective relative to the previous native tag. On the RTX 5080, four direct and DFL loss checks agreed with the Flex CPU backend on all positive anchors. The largest absolute difference across loss values and raw-logit gradients was 7.63 × 10⁻⁶. Timing differences combine changes to the objective and implementation. Convergence and validation accuracy require separate measurements. [Measured differences](assets/training-benchmark-controls.json) · [Pinned losses](https://github.com/ultralytics/ultralytics/blob/461196cf09175b64c9b9bd8babebf081c0540520/ultralytics/utils/loss.py)

### Remaining opportunities

The loader expands RGB bytes to FP32 before transfer. At batch 2 and 1280 px that is 37.5 MiB per batch, versus 9.38 MiB for RGB bytes. Device normalization and overlapping loader refills with GPU work are candidates for a sustained-throughput benchmark. Their end-to-end effects are unmeasured.

## Results and reproduction

The frozen December matrix uses benchmark format v5. Its Ultralytics loss curves omit the YOLO26 L1 term and the auxiliary semantic term for segmentation. The semantic term is zero for YOLOv8 and YOLO11. Format v6 records every reported training component and checks that every requested epoch has finite losses. Montgomery reports the weighted total across both YOLO26 heads. Ultralytics reports the one-to-one head in its training CSV. Wall times are measured independently of these diagnostics.

The raw files preserve timings, memory summaries, task settings and failed attempts. [December results](assets/training-benchmark-results.json) · [September results](https://github.com/boquila/montgomery/blob/522ac5442d716c4e220bb851674d9d602e20911d/docs/assets/training-benchmark-results.json)

All 114 timed commands, 42 warm-ups and 42 memory runs completed with three finite epoch losses each. The 42 resource passes collected 11,716 samples with GPU attribution and no reported monitoring errors. Montgomery's path-and-length dataset fingerprints matched September. Independent byte comparisons matched all 204 prepared image and label files to their source archives. Atlas was reported stopped during the 14th case, YOLOv8n segmentation at 1280 px, and restarted after five tag cases. During later controls, ten-second samples attributed up to 31.5% of machine CPU and no GPU-engine activity to processes named Atlas. CPU contention can affect these end-to-end times. The September dirty checkout and the intervening application changes prevent assigning the entire historical delta to dependencies.

Restore the weights and dataset inputs listed by SHA-256 in the December results. The benchmark expects the official `.pt` and converted `.bpk` pairs under `target/` and the ImageNet10, COCO8 and COCO8-seg source fixtures under `target/training-quality/`. From `benchmarks/training-2026-12-02-main` (`522ac54`), run the matrix with the locked tools environment.

```console
uv run --locked --project tools tools/benchmark_training.py --docs-matrix --output target/performance-comparison-rerun
```

To compare just the two follow-up workloads, check out `benchmarks/training-2026-12-02-loss-optimizations`, restore the same inputs, and run the smaller matrix.

```console
uv run --locked --project tools tools/benchmark_training.py --scenario yolov8n-detect --scenario yolo26n-segment-1280px --repeats 1 --segmentation-repeats 2 --no-resource-monitor --output target/performance-comparison-followup
```

For the latest dense inference comparison, use `benchmarks/inference-2026-12-02-dense-replay` (`b0cdb814`). Restore `yolo26n-sem.bpk` and `yolo26n-depth.bpk` in the repository root and their official `.pt` counterparts under `target/`. Decode the eight COCO8 JPEGs in `inference_inputs` to RGB8 PNGs under `target/dense-coco8`, retaining their original stems. The results list each PNG's SHA-256 and the model hashes. [Inputs and hashes](assets/task-memory-comparison.json)

These PowerShell commands reproduce the two timed pairs. Each invocation prints eight priming times to stderr and 16 measured times in milliseconds to stdout. Pool the 32 measured times per framework and task for the median and p95. Each harness saves the full maps after timing for output comparison. [Rust harness](../tools/bench_dense_predict.rs) · [Ultralytics harness](../tools/bench_dense_predict.py)

```powershell
$env:CUBECL_ENVIRONMENT = 'montgomery-chosen-pre1-4f28426'
$frames = (Get-ChildItem target/dense-coco8 -Filter *.png | Sort-Object Name).FullName
function Measure-Montgomery($task, $pair) {
    cargo run --locked --release --features training --example bench_dense_predict -- "yolo26n-$task.bpk" "target/dense-results/native-$pair-$task" @frames
}
function Measure-Ultralytics($task, $pair) {
    uv run --locked --project tools tools/bench_dense_predict.py "target/yolo26n-$task.pt" "target/dense-results/ultralytics-$pair-$task" @frames
}
foreach ($task in 'sem', 'depth') { Measure-Montgomery $task 'a' }
foreach ($task in 'depth', 'sem') { Measure-Ultralytics $task 'a' }
foreach ($task in 'sem', 'depth') { Measure-Ultralytics $task 'b' }
foreach ($task in 'depth', 'sem') { Measure-Montgomery $task 'b' }
```
