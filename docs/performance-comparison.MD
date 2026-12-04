# Montgomery vs Ultralytics

On GPU, Montgomery uses Burn with WGPU and Ultralytics uses PyTorch with CUDA. All workloads use FP32 tensors. The GPU charts use NVIDIA GeForce RTX 5080 (Windows).

[Plot data (CSV)](performance-comparison.csv) · [Raw measurements (JSON)](performance-comparison.json). Each CSV row identifies the build used for that trial.

## Training

### Larger datasets

Both frameworks trained on the same images with four workers on NVIDIA GeForce RTX 5080 (Windows). Warm epoch time averages epochs 2 and 3. Total time includes startup and checkpoints. Each column shows the median across runs. Peak RAM sums process working sets. Peak VRAM is dedicated GPU memory. Both were sampled every 120 ms.

| Task · model | Training images | Input / batch | Framework | Warm epoch | 3 epochs | Peak RAM | Peak VRAM |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Classification · `yolov8n-cls` | 9,440 Imagenette | 224 px / 128 | Montgomery | 4.08 s | 17.65 s | 0.51 GiB | 1.95 GiB |
| Classification · `yolov8n-cls` | 9,440 Imagenette | 224 px / 128 | Ultralytics | 5.09 s | 29.49 s | 6.17 GiB | 2.92 GiB |
| Detection · `yolo26n` | 2,048 COCO val2017 | 640 px / 32 | Montgomery | 11.26 s | 51.09 s | 0.78 GiB | 9.01 GiB |
| Detection · `yolo26n` | 2,048 COCO val2017 | 640 px / 32 | Ultralytics | 10.25 s | 41.59 s | 7.65 GiB | 10.34 GiB |
| Instance segmentation · `yolo26n-seg` | 512 COCO val2017 | 640 px / 16 | Montgomery | 5.81 s | 27.16 s | 0.68 GiB | 6.11 GiB |
| Instance segmentation · `yolo26n-seg` | 512 COCO val2017 | 640 px / 16 | Ultralytics | 5.43 s | 27.02 s | 5.73 GiB | 6.63 GiB |

![Warm epoch and three-epoch training times for Montgomery and Ultralytics on matched Imagenette and COCO workloads.](assets/larger-training-time.png)

![Peak RAM and dedicated VRAM for Montgomery and Ultralytics on the same larger training workloads.](assets/larger-training-memory.png)

### Batch 2 on small datasets

Three epochs at batch 2 with four workers, including startup and resumable checkpoints. Each epoch uses 48 classification images or 32 detection/segmentation images, including repeats. The table averages the two-run median for each workload.

| Training workload | Montgomery | Ultralytics | Montgomery faster |
| --- | ---: | ---: | ---: |
| 224 px classification | 2.86 s | 13.84 s | 3/3 |
| 640 px detection / instance segmentation | 7.37 s | 14.57 s | 9/9 |
| 1280 px detection / instance segmentation | 13.44 s | 15.96 s | 7/9 |

![Montgomery vs Ultralytics training the same model on the same dataset and GPU at matching input and batch sizes. Bars show median seconds for three epochs. Whiskers span two runs.](assets/trial-repeatability.png)

![Peak RAM and dedicated VRAM in GiB for Montgomery vs Ultralytics across 21 matched training workloads on the same GPU.](assets/training-memory.png)

## Inference

### Batch throughput

Both frameworks processed the same eight predecoded 640 × 480 COCO val2017 photos and returned boxes and source-resolution masks for segmentation to CPU memory. Throughput uses the median of three warm passes. Peak memory includes startup.

| Model | Batch | Montgomery img/s | Ultralytics img/s | Montgomery RAM / VRAM | Ultralytics RAM / VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `yolo26n` | 1 | 356.5 | 153.3 | 0.35 / 0.16 GiB | 1.52 / 0.37 GiB |
| `yolo26n` | 4 | 719.9 | 412.4 | 0.32 / 0.20 GiB | 1.45 / 0.48 GiB |
| `yolo26n-seg` | 1 | 226.8 | 124.7 | 0.31 / 0.21 GiB | 1.54 / 0.41 GiB |
| `yolo26n-seg` | 4 | 449.5 | 291.9 | 0.34 / 0.23 GiB | 1.55 / 0.51 GiB |

### Single-image GPU latency

Batch 1 on eight predecoded COCO8 photos. Each framework timed 32 predictions per model through delivery to CPU memory. Montgomery had lower median latency on 14/14 models and lower p95 on 10/14. Object counts matched on 69/72 detection and instance segmentation model/image pairs.

![Montgomery vs Ultralytics predicting on the same images, one at a time, with matching models, input sizes and GPU. Median and p95 latency in milliseconds, load plus first prediction in seconds.](assets/inference-latency.png)

![Peak RAM and dedicated VRAM in GiB for Montgomery vs Ultralytics running the same 14 models on the same images and GPU.](assets/inference-memory.png)

Memory peaks in the batch-2 training and single-image GPU charts come from separate runs sampled every 100 ms. Shared pages can count toward more than one process's RAM.

### CPU inference

Batch 1 on AMD Ryzen 9 9950X3D. Median of six warm predictions per model on the same three COCO8 photos.

| Model | Montgomery (Burn Flex) | Ultralytics (PyTorch CPU) |
| --- | ---: | ---: |
| `yolov8n` | 24.70 ms | 14.15 ms |
| `yolo26n` | 24.03 ms | 16.67 ms |
| `yolo26n-cls` | 4.88 ms | 4.06 ms |

Batch-2 training and batch-1 chart builds · [Montgomery `bc239ec`](https://github.com/boquila/montgomery/commit/bc239ec2b275efa3bf98a59b2bd57b8b9d78b496) · [Ultralytics `8.4.117`](https://github.com/ultralytics/ultralytics/commit/461196cf09175b64c9b9bd8babebf081c0540520)

Rerun batch-2 training and inference with `uv run --locked --project tools tools/benchmark_performance.py`.
