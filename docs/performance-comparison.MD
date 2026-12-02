# Montgomery vs Ultralytics

Montgomery uses Burn with WGPU. Ultralytics uses PyTorch with CUDA. Both ran with FP32 tensors on NVIDIA GeForce RTX 5080 (Windows).

## Training

Three epochs at batch 2 with four workers, including startup and resumable checkpoints. Each epoch uses 48 classification images or 32 detection/segmentation images, including repeats. The table averages the two-run median for each workload.

| Training workload | Montgomery | Ultralytics | Montgomery faster |
| --- | ---: | ---: | ---: |
| 224 px classification | 2.86 s | 13.84 s | 3/3 |
| 640 px detection / instance segmentation | 7.37 s | 14.57 s | 9/9 |
| 1280 px detection / instance segmentation | 13.44 s | 15.96 s | 7/9 |

![Median three-epoch training time in seconds. Paired bars compare the frameworks for each workload. Whiskers span the two runs.](assets/trial-repeatability.png)

![Peak RAM and dedicated VRAM in GiB for 21 training workloads.](assets/training-memory.png)

## Inference

Batch 1 on eight predecoded COCO8 photos. Each framework timed 32 predictions per model through delivery to CPU memory. Montgomery had lower median latency on 14/14 models and lower p95 on 10/14. Object counts matched on 69/72 detection and instance segmentation model/image pairs.

![Median and p95 prediction latency in milliseconds, and model load plus first prediction in seconds.](assets/inference-latency.png)

![Peak RAM and dedicated VRAM in GiB for 14 inference workloads.](assets/inference-memory.png)

Memory peaks come from separate runs sampled every 100 ms. RAM sums process working sets, so shared pages can count more than once.

[Raw measurements (JSON)](performance-comparison.json) · [Montgomery `bc239ec`](https://github.com/boquila/montgomery/commit/bc239ec2b275efa3bf98a59b2bd57b8b9d78b496) · [Ultralytics `8.4.117`](https://github.com/ultralytics/ultralytics/commit/461196cf09175b64c9b9bd8babebf081c0540520)

`uv run --locked --project tools tools/benchmark_performance.py`
