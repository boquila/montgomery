# DINOv3

DINOv3 is an experimental Montgomery family with two tasks. An encoder Burnpack produces image and spatial embeddings. Training that Burnpack on a point dataset adds Montgomery's class-agnostic point decoder. The encoder architecture and point heatmap stride are independent choices.

## Choose a backbone

Use `dinov3-<backbone>` with `pack-weights`. The point artifact records the same identifier with a `-point` suffix. Each public backbone supports both tasks. [Meta's pretrained model catalog](https://github.com/facebookresearch/dinov3#pretrained-backbones)

| Backbone | Identifier component | Embedding width | Native spatial stride |
| --- | --- | ---: | ---: |
| ViT-S/16 | `vits16` | 384 | 16 |
| ViT-S+/16 | `vits16plus` | 384 | 16 |
| ViT-B/16 | `vitb16` | 768 | 16 |
| ViT-L/16 | `vitl16` | 1024 | 16 |
| ViT-H+/16 | `vith16plus` | 1280 | 16 |
| ViT-7B/16 | `vit7b16` | 4096 | 16 |
| ConvNeXt Tiny | `convnext-tiny` | 768 | 32 |
| ConvNeXt Small | `convnext-small` | 768 | 32 |
| ConvNeXt Base | `convnext-base` | 1024 | 32 |
| ConvNeXt Large | `convnext-large` | 1536 | 32 |

The released OWL-D uses ViT-H+/16. That is the direct encoder-capacity match. ViT-7B/16 is the original large teacher and has about 6.7 billion encoder parameters. A single FP32 copy requires about 25 GiB before activations, optimizer state and EMA. Montgomery uses its own decoder and training recipe. Comparing localization quality requires training and evaluating on a common dataset. [Microsoft's OWL-D implementation](https://github.com/microsoft/MegaDetector-Overhead/blob/main/animaloc/models/owl_d.py)

## Import and extract embeddings

Obtain the chosen Meta encoder checkpoint under its DINOv3 License. The conversion tool consumes the original Meta PyTorch tensor dictionary. Runtime inference consumes the resulting Burnpack. The optional state digest identifies the converted FP32 tensors. [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)

```console
uv run --project tools tools/export_checkpoint_state.py target/dinov3_vits16_pretrain_lvd1689m-08c60483.pth target/dino-state.pt --state-sha256 target/dino-state.sha256
montgomery pack-weights --architecture dinov3-vits16 --state target/dino-state.pt
montgomery predict --model dinov3-vits16.bpk --source image.jpg --patch-embeddings --json
```

All ten backbones have LVD-1689M web weights. ViT-L and ViT-7B also have SAT-493M satellite weights. Keep the official checkpoint filename or pass `--dinov3-weights sat493m` to the converter when using a renamed satellite checkpoint. The converter folds the satellite RGB normalization into the patch projection so every runtime graph accepts RGB floats in [0, 1].

Embedding inference uses Meta's classification evaluation crop, with bicubic shortest-edge resize to 256 and centered 224-pixel crop by default. ViTs return the final normalized CLS vector and the spatial patch tokens. ConvNeXts normalize a globally pooled vector and each spatial feature in the final stage. In Rust, `Predictor::predict_embeddings(&image, true)` returns both. The patch array has shape `[channels, height, width]` and excludes storage tokens. [Meta's evaluation transforms](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/data/transforms.py)

## Train on native XY

Set `task: point-detect` in the dataset manifest. Each label line holds one normalized `x y` pair. Empty label files represent background images. Training transfers the encoder from the Burnpack and initializes the point head. Training requires a release build with the `training` feature. [Point dataset contract](POINT_DETECT_PLAN.md)

```console
montgomery train --model dinov3-vith16plus.bpk --data points/data.yaml --imgsz 512 --point-stride 2 --train-backbone frozen
montgomery predict --model <run>/exports/best.bpk --source image.jpg --json
montgomery train --resume <run>/checkpoints/last
```

| `--train-backbone` | Parameters updated |
| --- | --- |
| `frozen` (default) | Point decoder only. This follows the frozen feature-extraction approach used in DINOv3 downstream evaluation. |
| A positive integer, e.g. `4` | Decoder and the last N encoder blocks or stages. ViTs also train the final LayerNorm used by their four taps. |
| `all` | Decoder and the full encoder path that produces its taps, including the input projection. ViT rotary periods and the ConvNeXt embedding-only LayerNorm stay fixed. |

The optimizer learning rate can be set with `--learning-rate`. Resume restores the saved policy, optimizer, EMA and schedule. Starting from a point Burnpack at the same stride transfers the trained head as well. Selecting a different stride initializes a new head.

The decoder projects and fuses four intermediate feature maps, then predicts one heatmap logit and two sub-cell offsets per cell. ViTs supply normalized patch tokens from four evenly spaced blocks. ConvNeXts supply their four native stage resolutions. A `--point-stride` of 1, 2, 4, 8 or 16 produces a 512, 256, 128, 64 or 32 pixel square heatmap respectively for a 512-pixel square input. Letterboxing preserves the field of view and decoded XY uses original image pixels.

## Export and verify

```console
montgomery export --model dinov3-vits16.bpk --format onnx --output features.onnx --keep-intermediate
montgomery export --model <run>/exports/best.bpk --format onnx --imgsz 512 --output points.onnx
```

Embedding ONNX outputs are `image_embedding` and `patch_embeddings` in NC and NCHW order. Point outputs are raw `heatmap` and `offsets`. Export checks the graph in ONNX Runtime and compares it against native Burn reference tensors. Large models use an external tensor-data file. Deploy that file beside its ONNX graph.

For independent encoder parity, check out Meta's pinned source revision and use the Python export environment with the manifest from `--keep-intermediate`. The verifier compares the image embedding, patch grid and four decoder taps on three deterministic inputs. Pass `--satellite` for SAT-493M. [Pinned encoder implementation](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751)

```console
python tools/onnx/verify_dinov3.py --source <meta-checkout> --catalog
python tools/onnx/verify_dinov3.py --source <meta-checkout> --checkpoint <meta-encoder.pth> --manifest <intermediate>/input-manifest.json
```

The native encoder tensor inventory covers all ten scales. Checkpoint-backed parity and ONNX execution were exercised on ViT-S, ViT-H+ and ConvNeXt Tiny. The remaining scales received graph and parameter-layout checks. In a synthetic native-XY learning test, a frozen ViT-S matched all seven validation points across six images at confidence 0.25 and an 8-pixel radius, with 1.02 px median matched distance. A real benchmark should report precision, recall and point AP at declared radii on held-out source images, with identical tiling and field of view for every model.
