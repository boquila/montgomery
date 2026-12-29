# Montgomery vs Ultralytics

GPU measurements used NVIDIA GeForce RTX 5080 on Windows. Montgomery used Burn/WGPU. [Ultralytics 8.4.117](https://github.com/ultralytics/ultralytics/commit/461196cf09175b64c9b9bd8babebf081c0540520) used PyTorch 2.11.0+cu130 with CUDA. Both used FP32 tensors. Ultralytics training ran with AMP disabled and cuDNN convolution precision set to `tf32`. Other processes were active on this workstation. Their load was unmeasured.

[Training](#training) · [Inference](#inference) · [Accuracy](#accuracy-and-training-time-after-12-epochs) · [Trial data (CSV)](performance-comparison.csv) · [Raw measurements (JSON)](performance-comparison.json) · [Reproduce](#reproduce-the-comparison)

## Training

### YOLO26 throughput by batch size

We compared Montgomery [`1e83430`](https://github.com/boquila/montgomery/commit/1e8343015e73596b61879e713e9a77e057376438) and Ultralytics on 2026-12-17. For each model we kept the pretrained weights, images, input resolution and four data workers fixed while varying batch size.

Throughput uses the image count divided by the mean duration of epochs 2 and 3. Each cell shows the median across 3 runs per framework and the minimum–maximum range. Change compares the Montgomery median with the Ultralytics median.

| Batch | Task · model | Input | Dataset | Images/epoch | Montgomery img/s | Ultralytics img/s | Change |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Classification · `yolo26n-cls` | 224 px | Imagenette | 9,440 | 1,431.8<br>(1,428.7–1,441.5) | 895.1<br>(886.9–898.6) | +60.0% |
| 32 | Classification · `yolo26n-cls` | 224 px | Imagenette | 9,440 | 2,375.4<br>(2,104.1–2,384.7) | 1,501.0<br>(1,445.8–1,524.4) | +58.3% |
| 128 | Classification · `yolo26n-cls` | 224 px | Imagenette | 9,440 | 3,092.7<br>(3,092.2–3,190.6) | 1,841.4<br>(1,837.1–1,842.6) | +68.0% |
| 8 | Detection · `yolo26n` | 640 px | COCO val2017 | 2,048 | 125.4<br>(121.2–146.3) | 95.9<br>(94.0–108.2) | +30.7% |
| 16 | Detection · `yolo26n` | 640 px | COCO val2017 | 2,048 | 211.5<br>(204.2–213.8) | 175.9<br>(137.7–176.6) | +20.3% |
| 32 | Detection · `yolo26n` | 640 px | COCO val2017 | 2,048 | 225.3<br>(224.7–225.7) | 198.0<br>(195.6–198.6) | +13.8% |
| 2 | Instance segmentation · `yolo26n-seg` | 640 px | COCO val2017 | 512 | 33.8<br>(33.6–33.8) | 23.0<br>(23.0–23.1) | +46.6% |
| 4 | Instance segmentation · `yolo26n-seg` | 640 px | COCO val2017 | 512 | 64.0<br>(42.9–65.2) | 33.8<br>(23.8–35.0) | +89.2% |
| 16 | Instance segmentation · `yolo26n-seg` | 640 px | COCO val2017 | 512 | 129.8<br>(121.6–130.7) | 85.6<br>(65.4–90.0) | +51.6% |

### Three-epoch time and peak memory

Warm epoch is the mean of epochs 2 and 3. Total time includes startup and resumable checkpoints. Each framework ran once per workload before timing. Peak RAM sums the working sets of the training process and its workers, sampled every 120 ms. Windows did not expose per-process GPU memory counters for these runs. A dash indicates missing VRAM data.

| Batch | Model | Framework | Warm epoch | 3 epochs | Peak RAM | Peak VRAM |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 16 | `yolo26n-cls` | Montgomery | 6.59 s | 20.96 s | 0.42 GiB | — |
| 16 | `yolo26n-cls` | Ultralytics | 10.55 s | 53.43 s | 7.25 GiB | — |
| 32 | `yolo26n-cls` | Montgomery | 3.97 s | 14.26 s | 0.41 GiB | — |
| 32 | `yolo26n-cls` | Ultralytics | 6.29 s | 40.80 s | 7.95 GiB | — |
| 128 | `yolo26n-cls` | Montgomery | 3.05 s | 10.42 s | 0.47 GiB | — |
| 128 | `yolo26n-cls` | Ultralytics | 5.13 s | 28.60 s | 6.05 GiB | — |
| 8 | `yolo26n` | Montgomery | 16.33 s | 47.61 s | 0.58 GiB | — |
| 8 | `yolo26n` | Ultralytics | 21.35 s | 73.99 s | 5.83 GiB | — |
| 16 | `yolo26n` | Montgomery | 9.68 s | 30.85 s | 0.62 GiB | — |
| 16 | `yolo26n` | Ultralytics | 11.64 s | 45.47 s | 6.48 GiB | — |
| 32 | `yolo26n` | Montgomery | 9.09 s | 28.76 s | 0.70 GiB | — |
| 32 | `yolo26n` | Ultralytics | 10.35 s | 40.79 s | 7.53 GiB | — |
| 2 | `yolo26n-seg` | Montgomery | 15.16 s | 48.00 s | 0.59 GiB | — |
| 2 | `yolo26n-seg` | Ultralytics | 22.22 s | 76.53 s | 6.84 GiB | — |
| 4 | `yolo26n-seg` | Montgomery | 8.00 s | 26.24 s | 0.62 GiB | — |
| 4 | `yolo26n-seg` | Ultralytics | 15.15 s | 66.40 s | 6.00 GiB | — |
| 16 | `yolo26n-seg` | Montgomery | 3.94 s | 14.60 s | 0.65 GiB | — |
| 16 | `yolo26n-seg` | Ultralytics | 5.98 s | 33.38 s | 5.62 GiB | — |

![Warm epoch and three-epoch times by model and batch size.](assets/yolo26-training-time.png)

![Peak memory by model and batch size.](assets/yolo26-training-memory.png)

### Classification accuracy by batch size

Each framework scored its final `yolo26n-cls` EMA checkpoint on the same 200 held-out Imagenette photos after three epochs. The table shows median accuracy across three runs. Validation ran separately from timing.

| Batch | Montgomery top-1 | Ultralytics top-1 | Montgomery top-5 | Ultralytics top-5 |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 94.5% | 93.0% | 99.5% | 99.5% |
| 32 | 94.5% | 95.5% | 99.5% | 99.5% |
| 128 | 96.5% | 96.5% | 99.5% | 100.0% |

### Batch 2 · three-epoch wall time by model

[Montgomery `84a1a47`](https://github.com/boquila/montgomery/commit/84a1a4717c3df860d5ea1c9340d5290a84d0db58) and Ultralytics ran each model twice with four workers. Each time is the median for three epochs including startup and resumable checkpoints. Image counts include repeated samples. These runs differ from the YOLO26 table in model coverage, training split and batch size.

| Batch | Model | Input | Dataset | Images/epoch | Montgomery | Ultralytics |
| ---: | --- | ---: | --- | ---: | ---: | ---: |
| 2 | `yolo11n-cls` | 224 px | ImageNet10 | 48 | 1.85 s | 12.27 s |
| 2 | `yolo26n-cls` | 224 px | ImageNet10 | 48 | 1.87 s | 12.39 s |
| 2 | `yolov8n-cls` | 224 px | ImageNet10 | 48 | 1.29 s | 11.76 s |
| 2 | `yolo11n` | 640 px | COCO8 | 32 | 3.26 s | 12.40 s |
| 2 | `yolo12n` | 640 px | COCO8 | 32 | 4.95 s | 13.23 s |
| 2 | `yolo26n` | 640 px | COCO8 | 32 | 4.74 s | 13.74 s |
| 2 | `yolov10n` | 640 px | COCO8 | 32 | 4.50 s | 13.29 s |
| 2 | `yolov3-tinyu` | 640 px | COCO8 | 32 | 2.04 s | 11.47 s |
| 2 | `yolov8n` | 640 px | COCO8 | 32 | 2.43 s | 11.90 s |
| 2 | `yolo11n-seg` | 640 px | COCO8-seg | 32 | 4.43 s | 13.03 s |
| 2 | `yolo26n-seg` | 640 px | COCO8-seg | 32 | 6.91 s | 14.92 s |
| 2 | `yolov8n-seg` | 640 px | COCO8-seg | 32 | 3.43 s | 12.40 s |
| 2 | `yolo11n` | 1280 px | COCO8 | 32 | 3.94 s | 12.92 s |
| 2 | `yolo12n` | 1280 px | COCO8 | 32 | 7.72 s | 14.68 s |
| 2 | `yolo26n` | 1280 px | COCO8 | 32 | 4.88 s | 14.04 s |
| 2 | `yolov10n` | 1280 px | COCO8 | 32 | 5.21 s | 13.84 s |
| 2 | `yolov3-tinyu` | 1280 px | COCO8 | 32 | 4.32 s | 12.89 s |
| 2 | `yolov8n` | 1280 px | COCO8 | 32 | 3.46 s | 12.77 s |
| 2 | `yolo11n-seg` | 1280 px | COCO8-seg | 32 | 5.89 s | 13.68 s |
| 2 | `yolo26n-seg` | 1280 px | COCO8-seg | 32 | 8.16 s | 15.77 s |
| 2 | `yolov8n-seg` | 1280 px | COCO8-seg | 32 | 5.12 s | 13.33 s |

<details>
<summary>Batch 2 timing ranges and peak memory</summary>

![Three-epoch wall time by model and input resolution. Whiskers span the two runs.](assets/trial-repeatability.png)

![Peak RAM and dedicated VRAM for 21 training workloads at batch 2.](assets/training-memory.png)

</details>

For [batch-4 training on 13 architectures and tasks](burn-upgrade.md#native-cli-comparison), the Montgomery CLI measures five epochs after two warmups on generated inputs. Those timings exclude validation and checkpoint writes.

## Inference

GPU throughput and CPU latency used [Montgomery `1e83430`](https://github.com/boquila/montgomery/commit/1e8343015e73596b61879e713e9a77e057376438).

### GPU throughput at batches 1 and 4

Both frameworks processed the same eight predecoded 640 × 480 COCO val2017 photos and returned boxes and source-resolution masks for segmentation to CPU memory. Throughput uses the median of three warm passes. Peak memory includes startup. Windows did not expose per-process GPU memory counters for these runs. A dash indicates missing VRAM data.

| Model | Batch | Montgomery img/s | Ultralytics img/s | Montgomery RAM / VRAM (GiB) | Ultralytics RAM / VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `yolo26n` | 1 | 253.5 | 176.0 | 0.33 / — | 1.50 / — |
| `yolo26n` | 4 | 833.2 | 469.8 | 0.32 / — | 1.44 / — |
| `yolo26n-seg` | 1 | 265.2 | 138.6 | 0.32 / — | 1.53 / — |
| `yolo26n-seg` | 4 | 475.8 | 329.0 | 0.37 / — | 1.54 / — |

### CPU latency at batch 1

Median of six warm predictions per model on the same three COCO8 photos on AMD Ryzen 9 9950X3D.

| Model | Montgomery (Burn Flex) | Ultralytics (PyTorch CPU) |
| --- | ---: | ---: |
| `yolov8n` | 25.11 ms | 10.11 ms |
| `yolo26n` | 24.16 ms | 12.26 ms |
| `yolo26n-cls` | 4.80 ms | 3.60 ms |

### GPU latency at batch 1

[Montgomery `84a1a47`](https://github.com/boquila/montgomery/commit/84a1a4717c3df860d5ea1c9340d5290a84d0db58) and Ultralytics timed 32 predictions per model on eight predecoded COCO8 photos through delivery to CPU memory. Montgomery had lower median latency on 14/14 models and lower p95 on 13/14. Object counts matched on 69/72 detection and instance segmentation model/image pairs.

![Median and p95 latency in milliseconds and load plus first prediction in seconds.](assets/inference-latency.png)

![Peak RAM and dedicated VRAM for 14 models at batch 1.](assets/inference-memory.png)

Memory peaks in the batch-2 training and batch-1 GPU latency charts come from separate runs sampled every 100 ms. Shared pages can count toward more than one process's RAM.

### Reference checks

The YOLO26n classifier matched the Ultralytics reference for backbone features, logits, probabilities and the end-to-end top-five predictions.
The YOLO26n detector passed the Ultralytics reference checks on backbone, head and decoded tensors. YOLO26n-seg matched all 3 reference objects on the dog, bike and person photo. Source-image mask IoUs were person 0.9910, bicycle 0.9918, dog 0.9851.

The release build passed 29 loss tests and 10 target-assignment tests. These cover Ultralytics reference values and gradients for box regression and segmentation. 8 metric tests checked scoring, including the precision envelope, class and image matching, and box and mask overlap. It also passed 20 WGPU tests, including loss gradients, convolution gradients, and AdamW weights and moments. Two additional checks covered large-offset batch-normalization statistics and overflowing gradients.

For each image with unequal object counts, we matched predictions by class and box IoU at 0.50 or higher. The table shows each unmatched prediction at the published confidence threshold of 0.25, the other framework’s score for the corresponding box down to 0.10, and its best box IoU with a COCO8 annotation of the same class. A dash means no corresponding box. For each framework, an annotation can be claimed once, in descending confidence order, at IoU ≥ 0.50.

| Model | Image | Extra prediction | Class | Score | Other score | Label IoU | Label result |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `yolo26n-seg` | `000000000025.png` | Ultralytics | giraffe | 0.2504 | 0.2483 | 0.821 | duplicate |
| `yolov3-tinyu` | `000000000049.png` | Ultralytics | person | 0.2524 | 0.2449 | 0.091 | no label match |
| `yolov10n` | `000000000049.png` | Ultralytics | person | 0.2507 | 0.2493 | 0.003 | no label match |

## Accuracy and training time after 12 epochs

The three-seed study used [Montgomery `84a1a47`](https://github.com/boquila/montgomery/commit/84a1a4717c3df860d5ea1c9340d5290a84d0db58) for training and [Montgomery `2fb52e3`](https://github.com/boquila/montgomery/commit/2fb52e3edaccea1cd0fd2522ef9672d75354bd6f) to score both frameworks on 192 held-out images.

### COCO training time and mAP after 12 epochs

Detection used 2,048 images at batch 32. Instance segmentation used 512 images at batch 16. Mosaic augmentation ran for the first two epochs. Wall time includes startup and resumable checkpoints. After training, the same Montgomery evaluator scored both frameworks’ EMA weights on 192 disjoint COCO photos. Each row represents one run at seed 0 and initial learning rate 0.001. Accuracy is mAP averaged over IoU thresholds 0.50–0.95, expressed on a 0–100 scale.

| Model | Framework | Epoch 2 with mosaic | 12 epochs | Box mAP | Mask mAP |
| --- | --- | ---: | ---: | ---: | ---: |
| `yolo26n` | Montgomery | 9.99 s | 120.98 s | 29.38 | — |
| `yolo26n` | Ultralytics | 10.25 s | 138.96 s | 29.72 | — |
| `yolo26n-seg` | Montgomery | 4.79 s | 60.27 s | 22.03 | 16.91 |
| `yolo26n-seg` | Ultralytics | 5.42 s | 81.75 s | 22.58 | 17.93 |

### Held-out accuracy across three seeds

Both trainers started from the same pretrained weights at learning rate 0.001 for each seed. The same evaluator scored all 12 final checkpoints against the annotated boxes and instance masks on 192 held-out images. The pretrained column gives the starting score. Paired cells give Montgomery / Ultralytics mAP50–95 on a 0–100 scale.

| Output | Pretrained | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Detector boxes | 41.33 | 29.38 / 29.72 | 28.35 / 29.72 | 29.35 / 29.72 | 29.03 / 29.72 |
| Segmenter boxes | 41.56 | 22.03 / 22.58 | 21.30 / 22.58 | 20.81 / 22.58 | 21.38 / 22.58 |
| Instance masks | 32.14 | 16.91 / 17.93 | 16.75 / 17.93 | 16.35 / 17.93 | 16.67 / 17.93 |

For detection and instance segmentation, all three Ultralytics processes produced identical final EMA tensor values. Its pinned data loader seeds the sampling generator from the process rank. The repeated scores therefore describe one distinct trained checkpoint per task. [Ultralytics data loader](https://github.com/ultralytics/ultralytics/blob/461196cf09175b64c9b9bd8babebf081c0540520/ultralytics/data/build.py#L365).

### Fine-tuning accuracy on 384 held-out images

We compared initial learning rates of 0.001 and 0.0001 on 384 COCO val2017 photos. These photos were excluded from training, the in-training validation split and the 192-image evaluation. Both trainers used seed 0, the same starting weights and 12 epochs for each rate. Detection used 2,048 training images at batch 32 and instance segmentation used 512 at batch 16. The same Montgomery evaluator scored all ten checkpoints. mAP50–95 measures how well predictions find and localize labeled objects over ten overlap thresholds. Scores range from 0 to 100.

| Output | Pretrained | Montgomery 0.001 | Ultralytics 0.001 | Montgomery 0.0001 | Ultralytics 0.0001 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Detector boxes | 45.36 | 29.24 | 29.19 | 43.36 | 41.78 |
| Segmenter boxes | 43.48 | 21.07 | 20.74 | 39.84 | 40.96 |
| Instance masks | 33.18 | 16.28 | 16.74 | 30.48 | 32.21 |

Changing Montgomery’s initial learning rate from 0.001 to 0.0001 shifted mAP for detector boxes by +14.12 points, segmenter boxes by +18.77 points, and instance masks by +14.20 points. The original pretrained checkpoint scored highest on all three outputs.

To use the lower rate on a new Montgomery run, pass `train --learning-rate 0.0001`. The table measures one training seed per rate on polygon-labeled subsets. YOLO labels use the longest polygon of each non-crowd instance. The full COCO benchmark uses its original annotations. Montgomery warmed up the learning rate over the first tenth of training. The Ultralytics benchmark used zero warmup epochs. Both used AdamW and cosine decay, with each trainer’s own augmentation pipeline. [Lower-rate trainer `421393b`](https://github.com/boquila/montgomery/commit/421393b1d11fc2697c0d97c0b5f018261b0e8682) · [Common evaluator `2fb52e3`](https://github.com/boquila/montgomery/commit/2fb52e3edaccea1cd0fd2522ef9672d75354bd6f).

## Reproduce the comparison

To run the full comparison on a CUDA-capable machine with Rust and uv installed, run this command from the repository root.

```console
uv run --locked --project tools tools/benchmark_performance.py
```

The command verifies pinned inputs, builds release binaries, checks outputs and gradients, then measures both frameworks. It regenerates the report, charts, CSV and JSON. The CSV records each trial’s build. Other CPU and GPU workloads can skew timings.

Logs and `pr-performance.md` live under `.montgomery-local/performance-comparison/`. Keep its shared `splits-v1-*` directories while you need to validate or resume saved runs.
