# Montgomery vs Ultralytics

Montgomery uses Burn with WGPU. Ultralytics uses PyTorch with CUDA. All workloads use FP32 tensors. The batch-2 and inference benchmarks ran on NVIDIA GeForce RTX 5080 (Windows).

[Plot data (CSV)](performance-comparison.csv) · [Raw measurements (JSON)](performance-comparison.json). Each CSV row is one trial. For the Imagenette batch-2/32 and 64-image COCO numbers in PR #22, filter `comparison = pr-scaling` and `build = final` or `ultra`.

## Training

### Larger datasets

Both frameworks trained on the same images with four workers on NVIDIA GeForce RTX 5080 (Windows). Warm epoch time averages epochs 2 and 3. Total time includes startup and checkpoints. Each column shows the median across runs. Memory was sampled every 120 ms, with separate Montgomery memory runs for classification and detection. RAM sums process working sets. VRAM is dedicated GPU memory.

| Task · model | Training images | Input / batch | Framework | Warm epoch | 3 epochs | Peak RAM | Peak VRAM |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Classification · `yolov8n-cls` | 9,440 Imagenette | 224 px / 128 | Montgomery | 4.64 s | 17.81 s | 0.48 GiB | 3.63 GiB |
| Classification · `yolov8n-cls` | 9,440 Imagenette | 224 px / 128 | Ultralytics | 5.09 s | 29.49 s | 6.17 GiB | 2.92 GiB |
| Detection · `yolo26n` | 2,048 COCO val2017 | 640 px / 32 | Montgomery | 15.23 s | 50.98 s | 0.61 GiB | 9.69 GiB |
| Detection · `yolo26n` | 2,048 COCO val2017 | 640 px / 32 | Ultralytics | 10.25 s | 41.59 s | 7.65 GiB | 10.34 GiB |
| Instance segmentation · `yolo26n-seg` | 512 COCO val2017 | 640 px / 16 | Montgomery | 6.67 s | 31.60 s | 0.59 GiB | 6.29 GiB |
| Instance segmentation · `yolo26n-seg` | 512 COCO val2017 | 640 px / 16 | Ultralytics | 5.43 s | 27.02 s | 5.73 GiB | 6.63 GiB |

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

Batch 1 on eight predecoded COCO8 photos. Each framework timed 32 predictions per model through delivery to CPU memory. Montgomery had lower median latency on 14/14 models and lower p95 on 10/14. Object counts matched on 69/72 detection and instance segmentation model/image pairs.

![Montgomery vs Ultralytics predicting on the same images, one at a time, with matching models, input sizes and GPU. Median and p95 latency in milliseconds, load plus first prediction in seconds.](assets/inference-latency.png)

![Peak RAM and dedicated VRAM in GiB for Montgomery vs Ultralytics running the same 14 models on the same images and GPU.](assets/inference-memory.png)

Batch-2 training and inference memory peaks come from separate runs sampled every 100 ms. Shared pages can count toward more than one process's RAM.

Batch-2 and inference builds · [Montgomery `bc239ec`](https://github.com/boquila/montgomery/commit/bc239ec2b275efa3bf98a59b2bd57b8b9d78b496) · [Ultralytics `8.4.117`](https://github.com/ultralytics/ultralytics/commit/461196cf09175b64c9b9bd8babebf081c0540520)

Rerun batch-2 training and inference with `uv run --locked --project tools tools/benchmark_performance.py`.
