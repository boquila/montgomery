# Montgomery agent guide

This directory is the active Rust/Burn crate. Work from the repository root unless a task
explicitly targets a sibling vendored project. Use `target/` for disposable build and test output.
Store local worktrees, datasets, fixtures, benchmark results, and review drafts that must survive
`cargo clean` in the gitignored `.montgomery-local/` directory. User-facing Burnpacks use the
short `<model>.bpk` name in the repository root and are gitignored.

For ongoing performance work in this checkout, start with `.montgomery-local/HANDOFF.md` when present.

For a new family, scale, or task, follow [docs/MODEL_BRINGUP.md](docs/MODEL_BRINGUP.md) end to end.

## Code reuse

Before fixing a bug or optimizing an operation, trace its callers across model families, scales,
and tasks. Make the change in the shared implementation. If several callers duplicate the affected
logic, route them through one implementation so they all receive the fix. Keep family-specific
math explicit where the architecture or checkpoint requires it.

## Repository map

- `src/models/yolox/`: stable YOLOX nano/tiny/s/m/l/x implementation and tensor-state import.
- `src/models/yolov3_tiny/`, `yolov8/`, `yolov10/`, `yolo11/`, `yolo12/`, `yolo26/`:
  experimental Ultralytics-family graphs and native Burnpack loaders.
- YOLOv8, YOLO11, and YOLO26 also provide `-seg` variants; YOLOv8, YOLO11, and YOLO26 provide
  `-cls` variants. YOLO26 additionally provides inference-only `-sem` semantic-segmentation
  variants (dense class maps, no boxes; see `src/models/yolo26/semantic.rs`) and `-depth`
  monocular depth-estimation variants (dense meters, no boxes; see `src/models/yolo26/depth.rs`).
- `src/models/efficientnetv2/`: experimental TorchVision S/M/L classifiers and SpeciesNet crop/whole-image M graphs. The converter embeds ordered labels and checkpoint provenance.
- `src/data/letterbox.rs`: inference preprocessing and reversible source-image geometry.
- `src/data/augmentation/`: feature-gated, traceable detect/segment/classify augmentation pinned
  to Ultralytics `v8.4.117-2-g461196cf0`. Parity lives in the `augmentation` module of
  `tests/integration.rs`.
- `src/training/`: WGPU-only native training, validation, checkpointing, and reporting.
- `src/lib.rs`: `ModelId`, `Predictor`, result types, postprocessing, masks, and weight packing.
- `src/main.rs`: CLI dispatch.
- `tools/`: Python conversion, fixture, ONNX, and benchmark utilities. Its Python environment is
  defined by `tools/pyproject.toml`, `tools/uv.lock`, and `tools/.python-version`.

Keep graph code independent of CLI, filesystems, rendering, and image decoding. Keep `ModelId`, CLI
names, loaders, and documentation synchronized. Preserve the stable/experimental distinction in
user-facing text. Add new tasks to the existing model family and use its task dispatch. In the
README, append only the task name to that family's existing Tasks cell.

## Common workflows

Run Python tools from the repository root with the tools project selected:

```console
uv run --project tools tools/export_checkpoint_state.py target/yolo26n.pt target/yolo26n-state.pt
```

Stable YOLOX and Ultralytics-family models both run from native Burnpacks:

```console
uv run --project tools tools/export_checkpoint_state.py target/yolox_nano.pth target/yolox-nano-state.pt
montgomery pack-weights --architecture yolox-nano --state target/yolox-nano-state.pt
montgomery predict --model yolox-nano.bpk --source docs/dog_bike_man.jpg

montgomery pack-weights --architecture yolo26n --state target/yolo26n-state.pt
montgomery predict --model yolo26n.bpk --source docs/dog_bike_man.jpg
```

Python/PyTorch is conversion- and development-time only; normal inference is Rust/Burn.

## Verification

CI runs the full set on pull requests that change files under `src/`. Keep local checks light.
Don't run the whole CI matrix locally unless the user asks. Before handing off a change, run:

```console
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Add the training checks only when the change touches `src/training/`, `src/data/augmentation/`, or
code under `cfg(feature = "training")`. Drop `--lib` when it touches the training CLI:

```console
cargo clippy --features training --all-targets -- -D warnings
cargo test --features training --lib
```

Run `cargo clippy --no-default-features --lib -- -D warnings` only when the change touches feature
gates, optional dependencies, or `src/lib.rs` re-exports.

CI installs the current stable Rust toolchain on every run. A Linux lint job runs formatting, all
three Clippy passes, and `cargo doc` with warnings as errors. `cargo test` runs on Linux, Windows,
and macOS; Windows and macOS also run `cargo clippy --all-features`, which matches the release
build. Linux runs the ignored `every_scale` tests, `cargo test --features training`, and the WGPU
training smoke test on a software Vulkan driver.

Tests pin their device with `Device::flex()`. Don't use `Default::default()` or
`Device::default()` for a test device: with the `gpu` or `training` feature it resolves to WGPU,
which compiles and autotunes kernels in every test process. Keep default tests at N scale with
small inputs. Mark tests that build several large graphs `#[ignore]` and give them a CI step.

Checkpoint-backed parity tests are ignored too. When external checkpoints and fixtures are
available:

```console
cargo test -- --ignored --skip latency
```

Real training, hardware smoke tests, and latency measurements must use `--release`. Single-image
latency tests must use `--test-threads 1` to avoid CPU contention. When touching a runtime/backend
boundary, compare CPU and GPU JSON detections on the reference image.

## Inference contracts

- Public detections are continuous, unnormalized source-image `XYXY` edges in pixels. They are not
  `XYWH`; `xmax == width` and `ymax == height` are valid.
- YOLO26 point detection takes normalized XY labels and returns source-image XY pixels.
  A `point-detect` manifest selects the head for the requested YOLO26 scale. Its saved output
  stride is 1, 2, 4, 8 (default), or 16. The default matching radius is 8 source pixels.
- YOLOX uses top-left letterboxing and raw RGB pixels. Ultralytics detection/segmentation models use
  stride-aligned rectangular letterboxing and RGB values in `[0, 1]`. Semantic models reuse that
  letterbox at a 1024 px default input.
- YOLOX batch norm uses eps `1e-3`, momentum `0.03`. Classification checkpoints use plain PyTorch
  defaults (eps `1e-5`, momentum `0.1`) through `BnFlavor::Pytorch`.
- YOLOv10 and YOLO26 are NMS-free end-to-end heads with top-300 selection. YOLO26 is also DFL-free.
- YOLOv8, YOLO11, and YOLO12 use classic DFL (`reg_max = 16`) plus class-aware NMS. YOLOv8 uses
  legacy full-3x3 `cv3` classification towers; YOLO11/12 use the light DWConv flavor.
- End-to-end heads intentionally retain near-duplicates. Do not apply classic NMS to them.
- Runtime artifacts are native `.bpk` files. Upstream `.pth`/`.pt` files are conversion and parity
  inputs only.

Checkpoint behavior wins over current upstream source. Important known examples: YOLOv8/YOLO11
SPPF input projections retain SiLU; YOLO26 SPPF has no projection activation and adds its residual;
YOLO12 attention checkpoints include the positional-convolution bias. Scale-specific YAML module
choices are explicit for YOLOv10, YOLO12, and YOLO26 and must not be reduced to blind width/depth
rescaling. Golden tensor tests are the authority for these quirks.

## Segmentation and classification

- Segmentation mask coefficients are 32 raw values per anchor. Carry them through the family's
  existing postprocess: NMS for YOLOv8/11, end-to-end top-k for YOLO26.
- Assemble masks as `coefficients @ prototypes`, bilinear-upsample to the letterboxed canvas with
  `align_corners = false`, threshold logits at `> 0`, crop to the box, and drop empty masks.
- `InstanceMask` is boolean source-image coverage. Map pixels through the same retained letterbox
  geometry used for boxes. `predict()` returns the box branch; `predict_segmentation()` returns
  masks.
- YOLO classification uses the Ultralytics 224 px anti-aliased shortest-edge resize, centered crop, RGB
  `[0, 1]`, and a 1000-way softmax. End-to-end parity compares the top-5 set and probabilities,
  since near-tied class order is resize-rounding sensitive.
- Semantic segmentation (`yolo26n/s/m/l/x-sem`, inference-only) reuses the stride-32
  rectangular letterbox and RGB `[0, 1]` input, emits stride-8 logits from the P3-only
  `SemanticSegment` tower, and returns a dense source-image class map (`SemanticMask`) via
  bilinear upsample plus per-pixel argmax. `predict_semantic()` is the only entry point;
  `predict()` exposes no boxes for these models. Training rejects `-sem` architectures.
- Monocular depth estimation (`yolo26n/s/m/l/x-depth`, inference-only) reuses the same
  letterbox at a 768 px default input, fuses P3/P4/P5 through the 256-wide `Depth` tower
  with corner-aligned bilinear steps, and returns a dense source-image float map in meters
  (`DepthMap`) via bilinear upsample plus letterbox inversion. `predict_depth()` is the
  only entry point. The checkpoint's `refine.2` block is dead weight (never executed
  upstream) and stays unmapped; the `cal_a`/`cal_b` buffers are load-bearing. Training
  rejects `-depth` architectures.

## Augmentation and training

- Detection/segmentation augmentation stays HWC BGR `u8` until Format; default Format emits CHW
  RGB `u8`. Classification converts to RGB before policy transforms and emits normalized CHW
  `f32` after RandomErasing.
- Native seeded output is a Montgomery contract. Cross-language parity uses injected parameters or
  traces, not equal seed values.
- Training is opt-in through `--features training` and WGPU-only; inference graphs and prediction
  output must remain unchanged.
- Losses consume raw logits. YOLOX uses objectness; modern heads use TAL. YOLOv10/YOLO26 training
  retains one-to-many plus detached-feature one-to-one branches; YOLO26 remains DFL-free.
- Assignment may synchronize detached values to the host, but loss totals must remain connected to
  the model graph and empty batches must stay finite.
- Resume checkpoints are full precision and include model, optimizer, EMA, schedules, progress,
  model specification, ordered class names, and payload hashes. Lossy inference Burnpacks are never
  resume inputs.

## Licensing

Montgomery is AGPL-3.0. Keep the repository `LICENSE` and user-facing licensing statements current
when redistributing checkpoints or derived artifacts.
