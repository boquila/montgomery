# Montgomery vs Ultralytics training performance

This RTX 5080 benchmark measures the time from launching the training command through three epochs and the final resumable checkpoint. The full 21-workload matrix also includes separately sampled peaks for process-tree RAM and dedicated GPU memory.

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

The revised detector averages four DFL sides, measures normalized YOLO26 side errors in pixels, and matches the reference gradients for coincident box edges. YOLOv10 and YOLO26 train with the same decaying dual-head weights. Segmentation computes auxiliary BCE/Dice at the semantic head resolution with per-image, per-class reduction and branch-specific foreground checks. Detection and segmentation scale backward by the actual microbatch size while reporting the unscaled loss. These corrections change the objective relative to the previous native tag. On the RTX 5080, four direct and DFL loss checks agreed with the Flex CPU backend on all positive anchors. The largest absolute difference across loss values and raw-logit gradients was 7.63 ? 10??. Timing differences combine changes to the objective and implementation. Convergence and validation accuracy require separate measurements. [Pinned losses](https://github.com/ultralytics/ultralytics/blob/461196cf09175b64c9b9bd8babebf081c0540520/ultralytics/utils/loss.py)

### Remaining opportunities

The loader expands RGB bytes to FP32 before transfer. At batch 2 and 1280 px that is 37.5 MiB per batch, versus 9.38 MiB for RGB bytes. Device normalization and overlapping loader refills with GPU work are candidates for a sustained-throughput benchmark. Their end-to-end effects are unmeasured.

## Results and reproduction

The frozen December matrix uses benchmark format v5. Its Ultralytics loss curves omit the YOLO26 L1 term and the auxiliary semantic term for segmentation. The semantic term is zero for YOLOv8 and YOLO11. Format v6 records every reported training component and checks that every requested epoch has finite losses. Montgomery reports the weighted total across both YOLO26 heads. Ultralytics reports the one-to-one head in its training CSV. Wall times are measured independently of these diagnostics.

The raw files preserve timings, memory summaries, task settings and failed attempts. [December results](assets/training-benchmark-results.json) · [September results](https://github.com/boquila/montgomery/blob/522ac5442d716c4e220bb851674d9d602e20911d/docs/assets/training-benchmark-results.json)

All 114 timed commands, 42 warm-ups and 42 memory runs completed with three finite epoch losses each. The 42 resource passes collected 11,716 samples with GPU attribution and no reported monitoring errors. Montgomery's path-and-length dataset fingerprints matched September. Independent byte comparisons matched all 204 prepared image and label files to their source archives. Atlas was reported stopped during the 14th case, YOLOv8n segmentation at 1280 px, and restarted after five tag cases. During later controls, ten-second samples attributed up to 31.5% of machine CPU and no GPU-engine activity to processes named Atlas. CPU contention can affect these end-to-end times. The September dirty checkout and the intervening application changes prevent assigning the entire historical delta to dependencies.

Restore the weights and dataset inputs listed by SHA-256 in the December results. The benchmark expects the official `.pt` and converted `.bpk` pairs under `target/` and the ImageNet10, COCO8 and COCO8-seg source fixtures under `target/training-quality/`. From the measured checkout, run the documented matrix with the locked tools environment.

```console
uv run --locked --project tools tools/benchmark_training.py --docs-matrix --output target/performance-comparison-rerun
```

To compare just the two follow-up workloads, check out `benchmarks/training-2026-12-02-loss-optimizations`, restore the same inputs, and run the smaller matrix.

```console
uv run --locked --project tools tools/benchmark_training.py --scenario yolov8n-detect --scenario yolo26n-segment-1280px --repeats 1 --segmentation-repeats 2 --no-resource-monitor --output target/performance-comparison-followup
```
