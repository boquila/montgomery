# YOLO26 point-detect implementation plan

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
