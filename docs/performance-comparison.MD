# Montgomery vs Ultralytics training performance

This RTX 5080 benchmark measures the time from launching the training command through three epochs and the final resumable checkpoint. Each row also has a separately sampled peak for process-tree RAM and dedicated GPU memory.

## Change since September 2026

Ultralytics finished sooner in all 21 December workloads. Montgomery previously won 13, including all classification and 640 px cases. Montgomery still used less host RAM in every case. The largest timing change was YOLOv8n classification, from 3.74 to 23.18 seconds.

| Workload | Montgomery timing wins | M wall time | U wall time | M peak RAM | M peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classification, 224 px | 0/3 | +467.3% | -2.9% | +17.2% | +728.7% |
| Detection and segmentation, 640 px | 0/9 | +274.1% | -12.6% | +8.1% | +63.4% |
| Detection and segmentation, 1280 px | 0/9 | +154.5% | -10.9% | +6.6% | -5.3% |

Changes are relative to the September result for each workload. The summary gives each workload equal weight using the geometric mean of its new-to-old ratio. Positive changes mean more time or memory. M denotes Montgomery and U denotes Ultralytics.

![Median training times at 640 and 1280 pixels](assets/resolution-scaling.png)

## Builds and workload

| | September baseline | December rerun |
| --- | --- | --- |
| Montgomery crate | 0.1.0 | 0.1.0 |
| Source checkout | `v0.1.0-7-g03d9817-dirty` | `v0.1.0-16-g522ac54` (clean) |
| Training backend | Burn 0.22.0-pre.3, as reported | Burn 0.22.1, CubeCL 0.11.4, WGPU/Vulkan |
| Ultralytics / PyTorch | 8.4.117 / 2.11.0+cu130 | 8.4.117 / 2.11.0+cu130 |
| GPU | RTX 5080, 16 GB | RTX 5080, 16 GB, driver 610.88 |

The rerun used release mode, the training feature, and the locked dependency graph. Its full Git revision is `522ac5442d716c4e220bb851674d9d602e20911d` and its executable SHA-256 is `a4e43b6aaadda7bf0afb6824b48da2ce39830fbaa54612f1284525fcec111acc`. The baseline recorded checkout `03d98179eaca4789376ce32ac9a87a3e992d47b8` and executable SHA-256 `d1a4d096272c2b238e832a92bec2d38c0da8a26b0fa3dd065437fd184b35d78a`. Its checkout had uncommitted changes, so the recorded binary hash is the strongest identifier for the historical build.

Both programs used 32 vision images at 640 or 1280 px, or 48 classification images at 224 px, batch 2, seed 0, FP32 tensors, AdamW and four requested loader workers. Ultralytics disables AMP. Both use their backend math defaults, which can select TF32. Montgomery warms up the learning rate, and the Ultralytics wrapper sets zero warm-up epochs. Each writes a resumable checkpoint per epoch with validation and export disabled. Montgomery saves full-precision model, EMA and optimizer states. Ultralytics writes a half-precision EMA and downcasts optimizer state. Montgomery uses four threads and a two-batch prefetch queue. Ultralytics uses four worker processes with pinned host memory. Its wrapper disables final validation and checkpoint stripping.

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

The pinned CubeCL 0.11.4 cache cannot open for writes on this Windows machine. A standalone executable linked to the measured library reported that its database driver rejects multiprocess write-ahead logging. Its database stayed at zero bytes. Changing only that setting on Windows allowed a second process to read the first process’s stored value. The upstream implementation opens the Windows cache for a single writer. [CubeCL change](https://github.com/tracel-ai/cubecl/pull/1752)

## Results and reproduction

The raw files preserve timings, memory samples, task settings and failed attempts. [December results](assets/training-benchmark-results.json) · [September results](https://github.com/boquila/montgomery/blob/522ac5442d716c4e220bb851674d9d602e20911d/docs/assets/training-benchmark-results.json)

All 114 timed commands, 42 warm-ups and 42 memory runs completed with three finite epoch losses each. All Montgomery dataset fingerprints matched September. The 42 resource passes collected 11,716 samples with GPU attribution and no reported monitoring errors. Atlas was reported stopped during the resource passes for the 14th case, YOLOv8n segmentation at 1280 px. Earlier Atlas activity was not measured continuously.

Restore the weights and dataset inputs listed by SHA-256 in the December results. The benchmark expects the official `.pt` and converted `.bpk` pairs under `target/` and the ImageNet10, COCO8 and COCO8-seg source fixtures under `target/training-quality/`. From the measured checkout, run the documented matrix with the locked tools environment.

```console
uv run --locked --project tools tools/benchmark_training.py --docs-matrix --output target/performance-comparison-rerun
```
