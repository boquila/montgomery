# DINOv3 implementation plan

Add DINOv3 as one experimental model family. Start with Meta's pretrained ViT-S/16 for image
and patch embeddings. Then reuse that encoder for Montgomery's existing point detection task.
The first release targets one scale so both tasks can be checked against reference tensors
and exercised through the public API, training CLI and export tools. Follow the
[model bring-up guide](MODEL_BRINGUP.md) and the [point detection contract](POINT_DETECT_PLAN.md).

## 1. Import the encoder and verify embeddings

- Implement the ViT-S/16 encoder in Rust/Burn. Match the checkpoint's patch projection,
  class and storage tokens, 2D rotary positions, attention, layer scales, MLPs and normalization.
  Expose intermediate block outputs to the point decoder through the same encoder.
  Use the [pinned Meta implementation](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/models/vision_transformer.py).
- Extend the conversion tool to accept Meta's tensor state dictionary. Have `pack-weights`
  validate keys and shapes and write `dinov3-vits16.bpk`. Record the checkpoint identifier,
  SHA-256, source revision, preprocessing and weight terms alongside the conversion recipe.
  Keep the weights local and use native Burnpacks for inference.
- Add an embeddings entry point to `Predictor` and expose it through `predict`. Return the
  final LayerNorm class token as the image embedding and the spatial patch tokens in NCHW
  order. The CLI should let callers request the patch grid explicitly. For a 512 × 512 model
  input the shapes are `[N,384]` and `[N,384,32,32]`. Storage tokens have no grid coordinates.
- Pin the embedding image transform, including interpolation, crop and RGB normalization.
  Test raw tensors separately from image preprocessing. Compare class, patch and intermediate
  tensors against Meta's `forward_features` and `get_intermediate_layers` on square and
  rectangular grids. Include a non-patch-aligned source image to exercise preprocessing.
  Check Flex CPU, WGPU and a reloaded Burnpack, with recorded tolerances for each precision.

## 2. Train a point decoder on native XY labels

Use the four intermediate ViT-S/16 block outputs at zero-based indices 2, 5, 8 and 11.
Each map starts at patch stride 16. Project them into decoder channels, reassemble them at
multiple resolutions, and fuse them from coarse to fine as in OWL-D's DPT decoder. Connect
the fused features to Montgomery's heatmap and XY offset projections. This choice supports
the existing point loss and sub-cell localization. Importing a trained OWL-D decoder would
require separate work on its heatmap target and decoding rule. [OWL-D reference](https://github.com/microsoft/MegaDetector-Overhead/blob/975cc76a9ae618088159efe1f1fe611124e13b3e/animaloc/models/owl_d.py)

- Build the decoder at the existing `--point-stride 1|2|4|8|16` and save that choice with
  the model. At `--imgsz 512 --point-stride 2` it must produce logits `[N,1,256,256]` and
  offsets `[N,2,256,256]`. Test all five shapes and at least one rectangular input.
- Let a point dataset select the point task when training from the embedding Burnpack.
  Reuse the [XY loader](../src/training/data/point.rs), [point loss](../src/training/loss/point.rs),
  [peak decoder](../src/postprocess/points.rs) and [metrics](../src/training/metrics/point.rs).
  Preserve the full image under point letterboxing, apply DINOv3 RGB normalization, and invert
  the saved geometry for source-pixel XY. Cover points near image edges, padding and tile seams.
- Start with a frozen pretrained encoder and a trainable decoder. Exercise a release-mode WGPU
  run on a small XY dataset with background images. Verify finite loss, decoder updates,
  unchanged encoder weights, and recovery of known centers when overfitting the fixture.
  Compare resumed training to an uninterrupted run and validate both the checkpoint and its
  exported Burnpack through the CLI.

The planned training command uses the pretrained encoder and builds a stride-2 point decoder.

```console
montgomery train --model dinov3-vits16.bpk --data points/data.yaml --imgsz 512 --point-stride 2
```

## 3. Export both tasks and evaluate the detector

- Extend the existing ONNX exporter to read each Burnpack and produce a portable FP32 graph.
  Export `image_embedding` and `patch_embeddings` for embeddings, and the existing `heatmap`
  and `offsets` outputs for point detection. Preserve image preprocessing, output layout and
  trained stride in the export metadata. Run the ONNX checker and compare ONNX Runtime
  against PyTorch and Burn on the same tensors, then compare decoded source-image points.
- Benchmark DINOv3 and YOLO26 on the same held-out source images and native XY labels.
  Include OWL-D wherever a comparable evaluation is available. Match the input field of view,
  tiling and source-pixel matching radius. Report precision, recall, F1 and median matched
  distance with the confidence threshold. For point AP, sweep confidence and report the
  area under the precision-recall curve at each declared matching radius. Measure latency
  and peak memory on the same hardware.
  A 256 × 256 output verifies spatial resolution. Detection quality requires the held-out run.
- When each task ships, list it in the DINOv3 family row of the README. Use the verified
  ViT-S/16 results to decide whether to add larger checkpoints or fine-tune the encoder.
