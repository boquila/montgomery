# Montgomery agent guide

Work from the Rust/Burn crate root unless the task targets a vendored sibling.
For performance work, read `.montgomery-local/HANDOFF.md` when present.
For new models, scales or tasks, follow [MODEL_BRINGUP.md](docs/MODEL_BRINGUP.md).

## Keep `cargo clean` safe

- Every `target/` is disposable. Never put worktrees, checkpoints, datasets, fixtures, reports,
  drafts or the only copy of anything there. Check older worktrees separately before cleaning them.
- Reuse gitignored `.montgomery-local/` for persistent inputs and results. Keep one copy.
  Check free space before large runs. Use temporary directories for scratch files. Reuse Cargo
  builds and disable incremental compilation for one-off checks. Remove your own scratch files
  after verification. Leave other work intact.
- User-facing Burnpacks stay at `<model>.bpk` in the root. Python is for development and conversion.
  Use `uv run --locked --project tools` with the pinned environment.

## Where to edit

Trace callers across families, scales and tasks. Fix shared behavior once. Keep checkpoint-specific
math explicit and graphs independent of CLI, filesystems, rendering and image decoding.

| Change | Start here |
| --- | --- |
| IDs, names, aliases, sizes, constructors | `src/catalog.rs` · preserve serialized names and variant indices |
| Graphs and heads | `src/models/<family>/` · shared YOLO wrappers in `src/models/ultralytics.rs` |
| PyTorch ↔ Burn paths | `src/models/ultralytics/keys.rs` · inference export omits training towers |
| Burnpack metadata, loading and packing | `src/artifact.rs` |
| Task dispatch and prediction | `src/runtime.rs`, `src/lib.rs`, `src/postprocess/` |
| Geometry and augmentation | `src/data/letterbox.rs`, `src/data/augmentation/` |
| Losses, validation and resume | `src/training/` · start with `dispatch.rs` and `runtime.rs` |
| CLI and public names | `src/main.rs`, [supported models](README.md#supported-models) |

Keep IDs, loaders, CLI and docs in sync. Describe architecture, scale and task. Add a task to its
family and append only its name to that family's README Tasks cell.

## Checks

Keep local checks light. CI runs the full matrix on PRs touching `src/**` or the root
`Cargo.toml`, `Cargo.lock` or `Burn.toml`. Run the matrix locally only on request.

```console
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

- Training, augmentation or training-gated edits also need
  `cargo clippy --features training --all-targets -- -D warnings` and
  `cargo test --features training --lib`. Drop `--lib` for training CLI changes.
- For feature gates, optional dependencies or library re-exports, also run
  `cargo clippy --no-default-features --lib -- -D warnings`.
- Pin tests to `Device::flex()`. Default devices can trigger WGPU autotuning. Use small N-scale
  inputs. Mark multi-graph tests `#[ignore]` and give them a CI step. With external fixtures,
  use `cargo test -- --ignored --skip latency`.
- Use `--release` for training runs, hardware smoke tests and latency. Single-image timings require
  `--test-threads 1`. For runtime/backend edits compare CPU and GPU JSON on `docs/dog_bike_man.jpg`.

## Contracts

- Native inference uses `.bpk`. Upstream `.pt` and `.pth` are conversion and parity inputs.
  Checkpoint behavior and golden tensors take precedence over newer upstream code.
- Boxes are continuous source-pixel XYXY edges. Width and height are valid maxima. YOLOX uses
  top-left letterboxing and raw RGB. Ultralytics uses stride-aligned rectangles and RGB in [0, 1].
- YOLOv10 and YOLO26 keep top 300 including near-duplicates, without NMS. YOLO26 is DFL-free.
  YOLOv8/11/12 use DFL (`reg_max = 16`) and class-aware NMS. YOLOv8 uses full 3×3 class towers,
  YOLO11/12 use DWConv. Preserve explicit scale choices for v10/12/26.
- YOLOv8/11 SPPF inputs retain SiLU. YOLO26 omits it and adds a residual. YOLO12 attention
  keeps positional-convolution bias. YOLOX BN uses eps 1e-3 and momentum 0.03. Classification
  uses `BnFlavor::Pytorch`, a 224 px antialiased shortest-edge resize, center crop and 1000-way
  softmax for YOLO. Compare top-five sets and probabilities.
- Instance masks carry 32 coefficients per selected anchor. Multiply by prototypes, upsample
  bilinearly with `align_corners = false`, threshold logits at > 0, crop and drop empty masks.
  Use the box letterbox geometry for boolean source coverage. `predict()` returns boxes only.
- YOLO26 semantic (1024 px, P3 stride 8) and depth (768 px, P3–P5, 256 channels) are inference-only.
  Use `predict_semantic()` or `predict_depth()`. Undo letterboxing before argmax or reporting meters.
  Depth fusion aligns corners. Skip dead `refine.2`, retain `cal_a` and `cal_b`.
- A `point-detect` manifest selects the matching point head. Labels are normalized XY, predictions
  are source-pixel XY. Saved stride is 1, 2, 4, 8 (default) or 16. Default match radius is 8 px.
- Augmentation follows Ultralytics `v8.4.117-2-g461196cf0`. Detection and segmentation stay HWC BGR
  u8 until Format emits CHW RGB u8. Classification converts before policy transforms and normalizes
  to CHW f32 after RandomErasing. Compare traces or injected parameters in `tests/integration.rs`.
  Equal seeds guarantee only native reproducibility.
- Training is opt-in and WGPU-only. Preserve inference. Losses use raw logits, SimOTA and objectness
  for YOLOX, TAL for other box models, dual branches with detached one-to-one features for v10/26.
  Assignment may sync detached values. Keep totals differentiable and empty batches finite.
- Resume requires full-precision model, optimizer, EMA, schedules, progress, model specification,
  ordered classes and payload hashes. Inference Burnpacks cannot resume training.
- Preserve AGPL-3.0, `LICENSE` and redistribution notices for checkpoints and derived artifacts.
