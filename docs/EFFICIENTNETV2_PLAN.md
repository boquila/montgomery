# EfficientNetV2 classification plan

Bring up `efficientnetv2-s` as an experimental Montgomery classifier using TorchVision's
pretrained ImageNet-1K weights. The first milestone is a native `efficientnetv2-s.bpk` that
works with `Predictor::predict_classification` and `montgomery predict --json`.

## Import TorchVision EfficientNetV2

Download a TorchVision ImageNet-1K checkpoint into `target/`. Choose [S](https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth), [M](https://download.pytorch.org/models/efficientnet_v2_m-dc08266a.pth), or [L](https://download.pytorch.org/models/efficientnet_v2_l-59c71312.pth).

Run these commands from the repository root for the S checkpoint.

```console
uv run --project tools tools/export_checkpoint_state.py target/efficientnet_v2_s-dd5fe13b.pth target/efficientnetv2-s-state.pt
montgomery pack-weights --architecture efficientnetv2-s --state target/efficientnetv2-s-state.pt
montgomery predict --model efficientnetv2-s.bpk --source docs/dog_bike_man.jpg --json
```

S uses a 384-pixel crop. M and L use a 480-pixel crop. Each Burnpack records the resize filter, RGB normalization, checkpoint hash, and class order. All three scales support the Rust classification API, native WGPU fine-tuning, and portable ONNX export. The source weights are subject to [TorchVision's pretrained model terms](https://pytorch.org/vision/stable/models.html).

## Implementation and verification

TorchVision S/M/L and the Google SpeciesNet 4.0.3a/b classifiers use the same Rust blocks, with separate input profiles. The SpeciesNet releases supply an NHWC FX model with folded convolution biases, asymmetric downsampling padding and a 2,498-way classifier. The [converter](../tools/export_checkpoint_state.py) reads the release manifest, preserves its label order and embeds the source SHA-256.

To reproduce the parity checks, use the conversion commands to create `target/<architecture>-state.pt` and the root-level Burnpack. Then generate the fixture for each model, for example:

```console
uv run --project tools --group speciesnet tools/export_efficientnet_fixtures.py speciesnet-full target/speciesnet wildlife.jpg target
cargo test --release --lib speciesnet_full_parity -- --ignored --test-threads 1
```

The fixture contains the preprocessed image, sampled stem, third stage, top and pooled activations, every FP32 logit and the upstream top five. Each sampled value and logit must agree within `2e-4 * (1 + abs(reference))`. The reloaded FP16 Burnpack must return the same five IDs and names on the source image, with an absolute probability tolerance of 0.02 to cover FP16 weights and resize rounding. The reference images used for verification were `docs/dog_bike_man.jpg` for TorchVision and Google's `test_data/african_elephants.jpg` for SpeciesNet.

On that elephant image the whole-image release predicted African elephant with probability 0.993815 in PyTorch and 0.993808 in the FP16 Burnpack on Flex CPU. Both SpeciesNet models retained the upstream top five on CPU and WGPU. A two-class EfficientNetV2-S fine-tune also completed on WGPU, resumed from the first epoch, and exported a 64-pixel Burnpack and portable ONNX with the custom labels.

## Pretrained inference

1. **Capture a reference.** Use the locked TorchVision in `tools/` and
   `EfficientNet_V2_S_Weights.IMAGENET1K_V1` in evaluation mode. Record the weight identifier,
   hash, ordered categories and stage configurations. Export the preprocessed reference image,
   representative stage tensors, pooled features, logits and probabilities for parity testing.
   Follow the [model bring-up guide](MODEL_BRINGUP.md).
2. **Implement the graph.** Add `src/models/efficientnetv2/` with the S stage table, fused
   MBConv and MBConv blocks, squeeze-and-excitation, residuals, global average pooling and the
   linear classifier. Reuse shared Burn convolution and normalization code where its padding,
   activation and batch-norm settings match the reference. Verify full-precision logits with
   identical input tensors before testing image preprocessing.
3. **Import and pack the weights.** TorchVision supplies a plain state dictionary. Extend
   `tools/export_checkpoint_state.py` to accept a tensor-only root mapping alongside its
   existing checkpoint wrappers. Map feature and classifier keys, check every inference
   parameter and register `efficientnetv2-s` with `ModelId`, the runtime and `pack-weights`.
   Store the upstream weight identity and category order with the artifact.
4. **Select preprocessing by model.** Share the resize and center-crop implementation with the
   existing classifiers. For S, resize the shorter edge to 384, take a 384-pixel square crop,
   scale RGB to [0, 1], then normalize channels with mean (0.485, 0.456, 0.406) and standard
   deviation (0.229, 0.224, 0.225). Route input-size validation and CLI help through the
   model profile. Use the existing top-five result and reporting paths.
   [TorchVision weight and transform specification](https://docs.pytorch.org/vision/0.26/models/generated/torchvision.models.efficientnet_v2_s.html)
5. **Verify the shipped artifact.** Pack and reload the half-precision Burnpack, run the
   API and CLI on `docs/dog_bike_man.jpg`, and compare class IDs, names and probabilities
   with TorchVision. Include a non-square crop fixture and an existing YOLO classifier as a
   regression case. Check CPU and GPU predictions, record fixture tolerances and document
   the model, weight provenance and conversion command in this document.

## Follow-on milestones

- **Native fine-tuning.** Reuse the classification dataset, logits loss and top-k validation.
  Add a dataset-sized output layer, training-mode dropout and stochastic depth, and the S
  normalization profile in training and validation. Verify a small WGPU fine-tune, resume
  from a full-precision checkpoint and reload its exported Burnpack with custom class names.
- **M and L.** Reuse the verified blocks. For each additional scale, take its stage table,
  preprocessing and weights from the corresponding TorchVision entry and repeat the import
  and end-to-end fixture checks before listing it as supported.
