# Montgomery vs Ultralytics

Montgomery uses Burn/WGPU and Ultralytics 8.4.117 uses PyTorch 2.11.0+cu130 with CUDA on NVIDIA GeForce RTX 5080 (Windows). All workloads used FP32 tensors. Ultralytics training ran with AMP disabled and cuDNN convolution precision set to `tf32`.

The workstation was also running other programs during this benchmark session. Their load was unmeasured, so small timing differences on this machine are inconclusive.

[Plot data (CSV)](performance-comparison.csv) · [Raw measurements (JSON)](performance-comparison.json) · [Rerun the benchmark](#reproduce-the-comparison). Each CSV row identifies the build used for that trial.

## Training

### Fine-tuning accuracy on 384 held-out images

We chose one lower initial learning rate before scoring a fresh set of 384 COCO val2017 photos. These photos were excluded from training, the in-training validation split and the 192-image evaluation. Both trainers used seed 0, the same starting weights and 12 epochs for each rate. Detection used 2,048 training images and instance segmentation used 512. The same Montgomery evaluator scored all ten checkpoints. mAP50–95 measures how well predictions find and localize labeled objects over ten overlap thresholds. Scores range from 0 to 100. Higher is better.

| Output | Pretrained | Montgomery 0.001 | Ultralytics 0.001 | Montgomery 0.0001 | Ultralytics 0.0001 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Detector boxes | 45.36 | 29.24 | 29.19 | 43.36 | 41.78 |
| Segmenter boxes | 43.48 | 21.07 | 20.74 | 39.84 | 40.96 |
| Instance masks | 33.18 | 16.28 | 16.74 | 30.48 | 32.21 |

Changing Montgomery’s initial learning rate from 0.001 to 0.0001 shifted mAP for detector boxes by +14.12 points, segmenter boxes by +18.77 points, and instance masks by +14.20 points. The original pretrained checkpoint scored highest on all three outputs.

To use the lower rate on a new Montgomery run, pass `train --learning-rate 0.0001`. The table measures one training seed per rate on polygon-labeled subsets. YOLO labels use the longest polygon of each non-crowd instance. The full COCO benchmark uses its original annotations. Montgomery warmed up the learning rate over the first tenth of training. The Ultralytics benchmark used zero warmup epochs. Both used AdamW and cosine decay, with each trainer’s own augmentation pipeline. [Lower-rate trainer `421393b`](https://github.com/boquila/montgomery/commit/421393b1d11fc2697c0d97c0b5f018261b0e8682) · [Common evaluator `2fb52e3`](https://github.com/boquila/montgomery/commit/2fb52e3edaccea1cd0fd2522ef9672d75354bd6f).

### Larger datasets

Both frameworks trained on the same images with four workers on NVIDIA GeForce RTX 5080 (Windows). Warm epoch time averages epochs 2 and 3. Total time includes startup and checkpoints. Each framework ran each workload 3 times. Each column shows the median across runs. Peak RAM sums process working sets. Peak VRAM is dedicated GPU memory. Both were sampled every 120 ms. The GPU had already run these workloads. First-use shader compilation can add to startup time.

| Task · model | Training images | Input / batch | Framework | Warm epoch | Images/s | 3 epochs | Peak RAM | Peak VRAM |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Classification · `yolo26n-cls` | 9,440 Imagenette | 224 px / 128 | Montgomery | 4.25 s | 2221.1 | 14.35 s | 0.46 GiB | 2.26 GiB |
| Classification · `yolo26n-cls` | 9,440 Imagenette | 224 px / 128 | Ultralytics | 5.41 s | 1744.5 | 29.92 s | 6.02 GiB | 3.19 GiB |
| Detection · `yolo26n` | 2,048 COCO val2017 | 640 px / 32 | Montgomery | 9.84 s | 208.1 | 31.48 s | 0.69 GiB | 9.01 GiB |
| Detection · `yolo26n` | 2,048 COCO val2017 | 640 px / 32 | Ultralytics | 10.24 s | 200.0 | 41.22 s | 7.64 GiB | 10.34 GiB |
| Instance segmentation · `yolo26n-seg` | 512 COCO val2017 | 640 px / 16 | Montgomery | 4.61 s | 111.1 | 17.22 s | 0.67 GiB | 6.37 GiB |
| Instance segmentation · `yolo26n-seg` | 512 COCO val2017 | 640 px / 16 | Ultralytics | 5.42 s | 94.4 | 26.71 s | 5.72 GiB | 6.63 GiB |

![Warm epoch and three-epoch training times for Montgomery and Ultralytics on matched Imagenette and COCO workloads.](assets/larger-training-time.png)

![Peak RAM and dedicated VRAM for Montgomery and Ultralytics on the same larger training workloads.](assets/larger-training-memory.png)

After three epochs, `yolo26n-cls` reached 95.0% top-1 and 100.0% top-5 accuracy in Montgomery versus 96.5% and 100.0% in Ultralytics. Each framework used its own validator to score its final EMA checkpoint on the same 200 held-out Imagenette photos. Values are medians across the three timed runs. Validation ran separately from timing.

### Twelve epochs on COCO

The detector and instance segmenter also trained for 12 epochs at the same image counts and batch sizes. Mosaic augmentation ran for the first two epochs. Wall time includes startup and resumable checkpoints. After training, the same Montgomery evaluator scored both frameworks’ EMA weights on 192 disjoint COCO photos. Each row represents one run at seed 0 and initial learning rate 0.001. Accuracy is mAP averaged over IoU thresholds 0.50–0.95, expressed on a 0–100 scale.

| Model | Framework | Epoch 2 with mosaic | 12 epochs | Box mAP | Mask mAP |
| --- | --- | ---: | ---: | ---: | ---: |
| `yolo26n` | Montgomery | 9.99 s | 120.98 s | 29.38 | — |
| `yolo26n` | Ultralytics | 10.25 s | 138.96 s | 29.72 | — |
| `yolo26n-seg` | Montgomery | 4.79 s | 60.27 s | 22.03 | 16.91 |
| `yolo26n-seg` | Ultralytics | 5.42 s | 81.75 s | 22.58 | 17.93 |

### Held-out accuracy across three seeds

Both trainers started from the same pretrained weights at learning rate 0.001 for each seed. The same evaluator scored all 12 final checkpoints against the annotated boxes and instance masks on 192 held-out images. The pretrained column gives the starting score. Paired cells give Montgomery / Ultralytics mAP50–95 on a 0–100 scale. Higher is better.

| Output | Pretrained | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Detector boxes | 41.33 | 29.38 / 29.72 | 28.35 / 29.72 | 29.35 / 29.72 | 29.03 / 29.72 |
| Segmenter boxes | 41.56 | 22.03 / 22.58 | 21.30 / 22.58 | 20.81 / 22.58 | 21.38 / 22.58 |
| Instance masks | 32.14 | 16.91 / 17.93 | 16.75 / 17.93 | 16.35 / 17.93 | 16.67 / 17.93 |

For detection and instance segmentation, all three Ultralytics processes produced identical final EMA tensor values. Its pinned data loader seeds the sampling generator from the process rank. The repeated scores therefore describe one distinct trained checkpoint per task. [Ultralytics data loader](https://github.com/ultralytics/ultralytics/blob/461196cf09175b64c9b9bd8babebf081c0540520/ultralytics/data/build.py#L365).

### Batch 2 on small datasets

Three epochs at batch 2 with four workers, including startup and resumable checkpoints. Each epoch uses 48 classification images or 32 detection/segmentation images, including repeats. The table averages the two-run median for each workload.

| Training workload | Montgomery | Ultralytics | Montgomery faster |
| --- | ---: | ---: | ---: |
| 224 px classification | 1.67 s | 12.14 s | 3/3 |
| 640 px detection / instance segmentation | 4.08 s | 12.93 s | 9/9 |
| 1280 px detection / instance segmentation | 5.41 s | 13.77 s | 9/9 |

![Montgomery vs Ultralytics training the same model on the same dataset and GPU at matching input and batch sizes. Bars show median seconds for three epochs. Whiskers span two runs.](assets/trial-repeatability.png)

![Peak RAM and dedicated VRAM in GiB for Montgomery vs Ultralytics across 21 matched training workloads on the same GPU.](assets/training-memory.png)

## Inference

### Batch throughput

Both frameworks processed the same eight predecoded 640 × 480 COCO val2017 photos and returned boxes and source-resolution masks for segmentation to CPU memory. Throughput uses the median of three warm passes. Peak memory includes startup.

| Model | Batch | Montgomery img/s | Ultralytics img/s | Montgomery RAM / VRAM | Ultralytics RAM / VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `yolo26n` | 1 | 347.3 | 180.9 | 0.27 / 0.16 GiB | 1.50 / 0.37 GiB |
| `yolo26n` | 4 | 722.8 | 510.8 | 0.31 / 0.20 GiB | 1.44 / 0.48 GiB |
| `yolo26n-seg` | 1 | 230.0 | 146.9 | 0.33 / 0.21 GiB | 1.53 / 0.41 GiB |
| `yolo26n-seg` | 4 | 430.3 | 375.9 | 0.37 / 0.23 GiB | 1.54 / 0.51 GiB |

### Single-image GPU latency

Batch 1 on eight predecoded COCO8 photos. Each framework timed 32 predictions per model through delivery to CPU memory. Montgomery had lower median latency on 14/14 models and lower p95 on 13/14. Object counts matched on 69/72 detection and instance segmentation model/image pairs.

![Montgomery vs Ultralytics predicting on the same images, one at a time, with matching models, input sizes and GPU. Median and p95 latency in milliseconds, load plus first prediction in seconds.](assets/inference-latency.png)

![Peak RAM and dedicated VRAM in GiB for Montgomery vs Ultralytics running the same 14 models on the same images and GPU.](assets/inference-memory.png)

Memory peaks in the batch-2 training and single-image GPU charts come from separate runs sampled every 100 ms. Shared pages can count toward more than one process's RAM.

### CPU inference

Batch 1 on AMD Ryzen 9 9950X3D. Median of six warm predictions per model on the same three COCO8 photos.

| Model | Montgomery (Burn Flex) | Ultralytics (PyTorch CPU) |
| --- | ---: | ---: |
| `yolov8n` | 24.51 ms | 9.93 ms |
| `yolo26n` | 25.77 ms | 11.48 ms |
| `yolo26n-cls` | 4.62 ms | 3.54 ms |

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

Measured builds · [Montgomery `84a1a47`](https://github.com/boquila/montgomery/commit/84a1a4717c3df860d5ea1c9340d5290a84d0db58) · [Ultralytics `8.4.117`](https://github.com/ultralytics/ultralytics/commit/461196cf09175b64c9b9bd8babebf081c0540520)

## Reproduce the comparison

From the repository root on a CUDA-capable machine with Rust and uv installed, run

```console
uv run --locked --project tools tools/benchmark_performance.py
```

The command downloads checksum-pinned inputs, builds the release binaries, and checks detector tensors and instance masks against the pinned Ultralytics release. It runs the WGPU gradient and optimizer tests before collecting timings. It then measures every table above and regenerates this document, the charts, CSV, and JSON. The run directory under `.montgomery-local/performance-comparison/` contains the logs and a generated `pr-performance.md` for the PR description.
