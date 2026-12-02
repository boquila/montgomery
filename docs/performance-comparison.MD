# Montgomery vs Ultralytics

NVIDIA GeForce RTX 5080 · Windows · FP32 tensors · Montgomery (Burn WGPU) and Ultralytics (PyTorch CUDA).

## Training

Three epochs at batch 2 with four workers, including startup and resumable checkpoints. Each epoch uses 48 classification images or 32 detection/segmentation images, including repeats. The table averages the two-run median for each workload.

| Training workload | Montgomery | Ultralytics | Montgomery faster |
| --- | ---: | ---: | ---: |
| 224 px classification | 6.04 s | 12.41 s | 3/3 |
| 640 px detection / instance segmentation | 13.87 s | 13.19 s | 3/9 |
| 1280 px detection / instance segmentation | 22.49 s | 14.02 s | 0/9 |

![Three-epoch wall time in seconds. Each dot is one run. Labels give the two-run range.](assets/trial-repeatability.png)

![Peak RAM and dedicated VRAM in GiB for 21 training workloads.](assets/training-memory.png)

## Inference

Batch 1 on eight predecoded COCO8 photos. Median and p95 cover 32 predictions per model through delivery to CPU memory. First-image timing starts after model loading. Montgomery had lower median latency on 5/14 models and lower p95 on 3/14.

![Median and p95 prediction latency in milliseconds and first-image latency in seconds.](assets/inference-latency.png)

![Peak RAM and dedicated VRAM in GiB for 14 inference workloads.](assets/inference-memory.png)

Memory peaks come from separate runs sampled every 100 ms. RAM sums process working sets, so shared pages can count more than once.

[Training data and build ID](assets/training-benchmark-results.json) · [Inference data and build ID](assets/inference-benchmark-results.json)

`uv run --locked --project tools tools/benchmark_performance.py`
