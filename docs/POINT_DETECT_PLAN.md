# Point detection implementation plan

Add `point-detect` as a native training and prediction task. Start with `yolo26n-point`.
Each object contributes one XY training target. The public prediction is a list of floating-point
`[x, y]` pairs in original-image pixels, measured from the top left. An image with no detections
returns an empty list.

## Data contract

Use the existing image and split layout with `task: point-detect` in the dataset manifest.
A point label file contains one normalized `x y` pair per line. For example, on a 640 by 480
image, `0.25 0.75` labels the point at (160, 360). All points belong to the same task regardless
of the source object's class.

Add a conversion target to the [dataset CLI](DATASETS.md). A YOLO box row
`3 0.25 0.75 0.10 0.20` becomes `0.25 0.75`. Copy the center fields directly and preserve
the images, split membership and backgrounds. The proposed command is
`montgomery data convert --path boxes/data.yaml --to point-detect --out-dir points`.
Make converted and hand-authored XY files use the same parser in inspection and training.

## Implementation

1. **Load points and transform their coordinates.** Add a point target and batch to
   `src/training/data/`. Validate finite coordinates in [0, 1] and permit empty target lists.
   Apply each image's letterbox, flip, crop or affine transform to the points with the same
   geometry. Remove points outside the visible crop. Test a non-square image, edge points
   and an image whose last point disappears after cropping.
2. **Train a point head.** Reuse the YOLO26n body and initialize its matching layers from
   pretrained detection weights. Start with its stride-8 P3 features. Add one heatmap logit
   and two continuous offsets per cell. Train center presence with focal loss and the XY
   offsets at positive cells with L1 loss. Use a fixed heatmap radius so targets require
   only XY. Keep the heatmap loss active on background images and the offset loss finite.
   Measure how often two training points occupy the same cell. Test closer spacing with a
   finer output grid if collisions limit recall.
3. **Expose the task.** Register `point-detect` in the dataset, model, trainer and validation
   dispatch. Extract confident local heatmap peaks, apply the offsets, and invert the saved
   letterbox geometry. Carry scores internally for filtering and evaluation. Expose XY pairs
   through `Predictor::predict_points`, task-aware prediction and CLI JSON. Integrate with
   full-precision training resume and native inference Burnpack export and load.
4. **Validate localization.** Match predictions one-to-one with labeled points within a
   stated radius in source-image pixels. Report precision, recall and median distance for
   matched pairs. Count duplicate predictions as false positives. Exercise empty images,
   multiple objects, adjacent peaks and padding. Use a tiny labeled set to check that training
   can overfit, then measure on the held-out split of a converted box dataset.

## First release check

Convert a box dataset, train and resume `yolo26n-point` on WGPU, export its Burnpack, and run
standalone prediction on held-out images. Compare CPU and GPU XY results and confirm the public
output contains one coordinate pair per accepted peak. Publish the matching radius with the
validation results so localization accuracy can be reproduced.

## Running the implementation

Build the CLI with `cargo build --release --features training`. Run these commands with that
binary on the path. The trainer prints the run directory to use in subsequent commands.

```console
montgomery data convert --path boxes/data.yaml --to point-detect --out-dir points
montgomery train --model yolo26n.bpk --data points/data.yaml --batch 8 --epochs 30 --imgsz 384
montgomery train --resume <run>/checkpoints/last
montgomery val --checkpoint <run>/checkpoints/best --json
montgomery export-checkpoint --checkpoint <run>/checkpoints/best --output yolo26n-point.bpk
montgomery predict --model yolo26n-point.bpk --source held-out.jpg --json
```

A native `task: point-detect` dataset selects the point head for the requested YOLO26 scale.
Use `--architecture yolo26m` to train from scratch or `--model yolo26m.bpk` to transfer the detector body.
The conversion command above is only for an existing box dataset. Each of `yolo26n-point`, `yolo26s-point`, `yolo26m-point`,
`yolo26l-point`, and `yolo26x-point` supports scratch training, initialization from a matching
YOLO26 detector Burnpack, fine-tuning a point Burnpack, resume, and export. The detector loads
all shared layers through P3. The point tower starts fresh. A completed run writes
`exports/best.bpk` and `exports/last.bpk`.

All five scales accept `train --point-stride 1|2|4|8|16`. The stride is measured in
model-input pixels. For a square 512 px input, the native heatmap and both offset channels
have the following spatial dimensions.

| Point stride | Output grid |
| ---: | ---: |
| 1 | 512 x 512 |
| 2 | 256 x 256 |
| 4 | 128 x 128 |
| 8 (default) | 64 x 64 |
| 16 | 32 x 32 |

```console
montgomery train --model yolo26m.bpk --data points/data.yaml --imgsz 512 --point-stride 2 --batch -1
```

Strides 4, 2, and 1 add learned decoder stages. Each stage upsamples P3-derived context
and fuses it with features at that resolution. The stride-4 and stride-2 stages use encoder
features, and the final full-resolution stage uses RGB. Stride 8 predicts directly from P3.
Stride 16 downsamples P3 with a learned convolution. Smaller strides use more activation memory.

The model specification and Burnpack store the stride. Validation, resume, tiled inference,
and export use the saved value. Older artifacts and checkpoints use stride 8. Fine-tuning a
point Burnpack keeps its head unless you explicitly change stride, which transfers the body and
initializes a new head. The Rust API exposes `PointStride::new`, each scale's `init_with_stride`,
and `Predictor::point_stride`.

For large images, assign source images to splits before cropping. Train on patches that
preserve the desired target scale and retain background patches.

For overlapping inference use `predict --tile-size 640 --tile-overlap 128` on files or folders,
or `Predictor::predict_points_tiled` in Rust. Both settings are in source pixels. The default
minimum overlap is one quarter of the tile side. Tiles are spaced to reach both image edges.
Each tile owns predictions up to the midpoint of each overlap. The merged result is confidence ordered and may exceed 300 points across the image.
Choose the tile side to match the field of view of your training patches. Standalone `val` accepts
both tile flags and matches the merged predictions to the full-image labels.

Training applies a centered letterbox, a sampled affine transform and flips jointly to the image
and labels. The point head uses a radius-one Gaussian around each center, focal heatmap loss,
and L1 cell offsets. If several labels occupy one cell, its first label supplies the offsets.
Each batch's `events.jsonl` record includes `targets` and `components.point_collisions`.

Inference uses a stride-aligned rectangular letterbox. The decoder takes 3-by-3 local peaks,
resolves equal neighboring scores in row-major order, rejects offsets landing in padding, and
keeps up to 300 peaks above the confidence floor (default 0.25). The Rust API and single-image
CLI JSON return arrays such as `[[160.0, 360.0]]` or `[]`. Validation visits predictions in
score order and matches the nearest unused label within **8 source-image pixels** by default.
Set `train --point-radius` to choose the matching tolerance for checkpoint selection.
On a saved checkpoint or Burnpack,
`val --point-radius R --confidence C --json` reports precision, recall, F1, and median matched
distance at the specified settings. An extra prediction counts as a false positive. With zero matches the median distance is `null`.

## Import and ONNX export

Train directly from a YOLO26 detector Burnpack to initialize the shared layers. For a complete
PyTorch point head, `pack-weights` accepts a tensor-only `.pt` with a `model` state dict matching
the [point export graph](../tools/onnx/point.py). Supply the trained stride and input size to reproduce the original predictions. Strides 8 and
16 have identical weight shapes. The packer checks the backbone, decoder and projections.

```console
montgomery pack-weights --architecture yolo26s-point --point-stride 2 --imgsz 512 --state point-state.pt --output points.bpk
montgomery export --model <run>/exports/best.bpk --format onnx --output points.onnx
```

Set up the [ONNX export environment](../tools/onnx/README.md) once. The portable FP32 graph
uses the trained input size by default. Override with `--imgsz H,W` for another fixed canvas
with sides divisible by 32. For input `[N,3,H,W]` and trained stride S, the outputs are
`heatmap [N,1,H/S,W/S]` (logits) and `offsets [N,2,H/S,W/S]` (dx, dy in cells).
The ONNX metadata and JSON sidecar record S. To obtain source-image XY coordinates, use the
same letterbox and peak decoding described above. Export verifies both tensors against Burn
and ONNX Runtime.

## Release check results

Release-mode WGPU training on an NVIDIA GeForce RTX 5080 used a pretrained YOLO26n detector
body. On a synthetic set of visible markers, training resumed from the epoch-1 checkpoint
and reached epoch 40. The final exported Burnpack located all 17 training markers and all 7
validation markers, including images containing two markers and backgrounds.

For natural images, the input was the repository's COCO scaling dataset converted from polygons
to enclosing YOLO boxes and then to center points. The run used 512 training images, input
size 384, batch 8, seed 0, and 20 epochs. Epoch 16 had the best point F1 on the 16-image
validation split. Its exported Burnpack was evaluated on a separate 192-image split with no
image IDs shared with training or checkpoint selection. [COCO split construction](../tools/prepare_scaling_data.py)

| Evaluation split | Images | Matches / predictions / labels | Precision | Recall | Median matched distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic markers, training | 16 | 17 / 17 / 17 | 100% | 100% | 0.51 px |
| Synthetic markers, validation | 6 | 7 / 7 / 7 | 100% | 100% | 0.55 px |
| COCO, held out | 192 | 257 / 1,579 / 1,304 | 16.3% | 19.7% | 4.38 px |

All rows use a confidence floor of 0.25 and an 8 px matching radius. The COCO artifact missed
1,047 labeled centers at this operating point. CPU and GPU standalone predictions agreed on
the point count for each of the 192 images. The largest positional difference was 0.00014 px.
On `docs/dog_bike_man.jpg` both devices returned three XY pairs.

A separate spacing check on the 64-image training subset counted same-cell collisions in the
first augmented epoch. At input size 192, 14 of 363 targets collided on the 24-by-24 grid.
At input size 384, 2 of 363 collided on the 48-by-48 grid.

## Scale verification

All five pretrained P3 outputs matched the layer-16 tensor fixtures from the official YOLO26
detectors. Each of S, M, L, and X then trained for one epoch from its detector Burnpack on a
small native XY dataset, validated from both its checkpoint and exported Burnpack, and ran
standalone on CPU and WGPU. On the reference image, each scale returned the same number of
points on both devices, with at most 0.0001 px between corresponding predictions. Tiled
validation also counted the same predictions as tiled CLI inference. An interrupted X run
resumed from epoch 1 and finished epoch 3 with six optimizer steps in total. The original
Nano point checkpoint and Burnpack also loaded successfully.

These checks exercise transfer, training, and inference. Accuracy estimates for the larger
scales require training and evaluation on a representative dataset.
