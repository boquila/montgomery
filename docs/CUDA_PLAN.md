# CUDA training in Montgomery

**Design only.** Montgomery currently trains on WGPU. The `cuda` feature, CLI selections
and Rust additions below are proposed. Start with one binary that can train the same
YOLO26n detector on either runtime. Keep Flex as the inference default, WGPU as the
training default and `--device gpu` as WGPU, even on an NVIDIA machine.

The first performance target is **higher sustained images/s at matched training quality**
on 2,048 COCO images at 640 px, batch 32. An earlier Windows RTX 5080 experiment on
patched `5140b9a` (Burn 0.23.0-pre.1) averaged **14.95 s WGPU vs 19.86 s CUDA** over
epochs 2–3. This was one run per backend with checkpoint writes. Establish a fresh
baseline on pre.4 before tuning. The [published comparison](performance-comparison.MD)
uses CUDA on the Ultralytics side and WGPU on the Montgomery side.

[1. Device selection](#1-build-and-select-cuda) · [2. Trainer](#2-carry-the-choice-through-training) ·
[3. Parity and resume](#3-prove-the-training-path) · [4. Benchmarks and tuning](#4-measure-the-gap)

## 1. Build and select CUDA

Follow Waylon at `e0b87a8`, especially its [manifest](https://github.com/boquila/waylon/blob/e0b87a8974d05d884db2c5ae8b6322cff87efdb8/Cargo.toml),
[device initialization](https://github.com/boquila/waylon/blob/e0b87a8974d05d884db2c5ae8b6322cff87efdb8/src/gpu.rs)
and [hardware tests](https://github.com/boquila/waylon/blob/e0b87a8974d05d884db2c5ae8b6322cff87efdb8/tests/workflows.rs).
Both projects pin Burn 0.23.0-pre.4 and CubeCL 0.12.0-pre.4. Waylon enables training
by default. Montgomery needs `--features training,cuda` for the combined build.

Merge these entries into [Cargo.toml](../Cargo.toml). Keep `gpu` and `training` unchanged.
Target-scoping `burn-core/cuda` keeps the NVIDIA dependency out of macOS and WebAssembly
even when Cargo selects every feature.

```toml
[features]
cuda = ["gpu", "dep:burn-core", "dep:llvm-sys"]

[target.'cfg(any(target_os = "linux", target_os = "windows"))'.dependencies]
burn-core = { version = "=0.23.0-pre.4", default-features = false, features = ["cuda"], optional = true }
# pliron-llvm 0.20 uses wrappers hidden by later 231.x bindings.
llvm-sys = { version = "=231.0.3", default-features = false, features = ["no-llvm-linking"], optional = true }
```

Refresh [Cargo.lock](../Cargo.lock) once with `cargo check --features training,cuda`.
With the current lock, only `burn-core` and `llvm-sys` join the root dependency list.
The lock already lists CUDA crates. Inspect
`cargo tree --locked --features training,cuda -e features -i burn-core` for activation.
The build needs a C++ compiler and CubeCL's LLVM bundle. Reuse an existing compatible
bundle via `TRACEL_LLVM_PATH` when available. Run with an NVIDIA driver and CUDA toolkit.
[CUDA_VISIBLE_DEVICES](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-visible-devices)
controls which physical GPU appears as ordinal zero.

### One runtime selector

Expose `pub mod gpu` behind `#[cfg(feature = "gpu")]` in [lib.rs](../src/lib.rs).
Put this in `src/gpu.rs`. Resolve the device once per worker. Use the actual runtime
for kernel eligibility and report labels, including on autodiff devices.

```rust
use burn::{
    backend::{CubeDevice, DispatchDevice},
    tensor::Device,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuRuntime {
    #[default]
    Wgpu,
    Cuda,
}

impl GpuRuntime {
    pub fn of(device: &Device) -> Option<Self> {
        match device.clone().without_autodiff().as_dispatch() {
            DispatchDevice::Cube(CubeDevice::Wgpu(_)) => Some(Self::Wgpu),
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            DispatchDevice::Cube(CubeDevice::Cuda(_)) => Some(Self::Cuda),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Wgpu => "burn-wgpu",
            Self::Cuda => "burn-cuda",
        }
    }

    pub fn open(self) -> crate::Result<(Device, String)> {
        let (device, adapter) = match self {
            Self::Wgpu => crate::default_wgpu_device(),
            Self::Cuda => try_cuda_device()?,
        };
        if Self::of(&device) != Some(self) {
            return Err(format!("expected {}, got {adapter}", self.label()).into());
        }
        Ok((device, adapter))
    }
}
```

In the same module, check the driver and ordinal before creating a compute client.
Mirror `cubecl-llvm`'s `nvptx/libdevice.rs` search order. A simple square can succeed
without the math library. Never retry explicit CUDA on CPU or WGPU.

```rust
pub fn try_cuda_device() -> crate::Result<(Device, String)> {
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    {
        use std::path::PathBuf;

        let device = Device::cuda(0);
        let info = device
            .description()
            .ok_or("no visible CUDA device, check the NVIDIA driver and CUDA_VISIBLE_DEVICES")?;
        let root = std::env::var("CUDA_PATH")
            .ok()
            .map(PathBuf::from)
            .or_else(|| {
                ["/usr/local/cuda", "/opt/cuda", "/usr/lib/cuda", "/usr"]
                    .into_iter()
                    .map(PathBuf::from)
                    .find(|p| p.join("nvvm/libdevice").is_dir())
            });
        if !root.is_some_and(|p| p.join("nvvm/libdevice/libdevice.10.bc").is_file()) {
            return Err(
                "set CUDA_PATH to the toolkit containing nvvm/libdevice/libdevice.10.bc".into(),
            );
        }
        device
            .sync()
            .map_err(|e| format!("CUDA initialization failed ({e:?})"))?;
        let api = info.driver_version.as_deref().unwrap_or("unknown");
        Ok((device, format!("{} (CUDA 0, driver API {api})", info.name)))
    }
    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    Err("CUDA requires Linux or Windows and --features cuda".into())
}
```

In [main.rs](../src/main.rs), add `Cuda` to `DeviceSelection`. Accept the spelling
in all binaries so errors can name the required build. Share feature and OS checks
with [bench.rs](../src/bench.rs) `Case::validate`, including saved cases. Avoid
`Device::default()` because enabling CUDA can change Burn's default selection.
Preserve the worker's diagnostics on failure. Context creation can still panic
after a successful `description()`.

| CLI | Where the choice goes |
| --- | --- |
| `check-gpu` | Default to WGPU and accept `--device cuda`. Keep WGPU's software-adapter rejection. Run the [square and readback](../src/check_gpu.rs) on the selected device and fail on any mismatch. |
| `predict` and `bench` | Keep Flex and the WGPU `prepare_gpu` / `with_gpu_options` path. Time `GpuRuntime::Cuda.open()?` separately, then call `Predictor::with_options_on_device(path, device, options)`. |
| `train`, `bench train`, `val`, `export-checkpoint`, `distill` | Default to `gpu`. Reject `cpu`. Map `gpu` and `cuda` to `GpuRuntime`. Open the device in the worker that owns the workload. |

Leave [dense graph replay](../src/dense_graph.rs) on its private Vulkan queue.
Use eager CUDA for prediction and [distillation](../src/training/runtime/distill.rs).
Guard the latter's `private_device()` branch even for long inversion runs. Waylon's
[CUDA replay](https://github.com/boquila/waylon/blob/e0b87a8974d05d884db2c5ae8b6322cff87efdb8/src/gpu/graph.rs)
requires exclusive device use within the process. Revisit it only after eager parity.

## 2. Carry the choice through training

Keep the runtime out of `TrainingConfig` and checkpoint identity. A launch chooses
where the next update runs. A checkpoint determines what to restore. Wrap the public
`TrainingRequest` in [training/runtime.rs](../src/training/runtime.rs) so existing Rust
struct literals still compile and old JSON requests still select WGPU.

```rust
use crate::gpu::GpuRuntime;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TrainingLaunch {
    #[serde(default)]
    pub runtime: GpuRuntime,
    #[serde(flatten)]
    pub request: TrainingRequest,
}

impl From<TrainingRequest> for TrainingLaunch {
    fn from(request: TrainingRequest) -> Self {
        Self {
            runtime: GpuRuntime::Wgpu,
            request,
        }
    }
}

fn training_devices(runtime: GpuRuntime, seed: u64) -> crate::Result<(Device, Device, String)> {
    let (validation, adapter) = runtime.open()?;
    let train = validation.clone().autodiff();
    train.seed(seed);
    Ok((train, validation, adapter))
}
```

1. Keep `train(request)` as a WGPU wrapper. Pass `TrainingLaunch` through
   `train_with_overrides`, `spawn_training` and `train_inner`. Call `training_devices`
   on the training thread **after** resolving `config.seed` from the checkpoint or fresh
   config. Pass `train` to graph construction, batch upload, loss and optimizer. Use
   `validation` for `ema_model.valid()` and evaluation. Keep [dispatch.rs](../src/training/dispatch.rs)
   independent of the runtime.
2. Serialize the entire launch for `--batch -1` and deserialize it in `__batch-probe`.
   Make `has_capacity_failure` runtime-aware. Preserve WGPU's `device lost` handling.
   On CUDA, reduce the batch only for allocation errors such as `out of device memory
   allocating`. Test that driver, device-loss and compilation errors abort the search.
3. In `__bench-case`, pass `case.device` through
   [bench/train.rs](../src/bench/train.rs) to `benchmark_training`. Add the resolved
   `backend` to `measurement.train` with a serde default for old reports.
   At the end of each probe and outside benchmark timing, read back updated model,
   optimizer and EMA state with error handling. `sync()` alone can miss failures
   reported only when a specific tensor is read.
4. Thread the selection through `validate_resolved`, `export_run_artifacts` and `export_inner`.
   Preserve the final sync before renaming a file-backed Burnpack. Replace the hard-coded
   `burn-wgpu` in [report.rs](../src/training/report.rs) with the verified label. Record
   the adapter for each launch, including resumes, without erasing prior history.
   Keep the full checkpoint portable across runtimes and the inference `.bpk` format unchanged.

### Guard custom kernels before enabling the first CUDA run

In this build, `burn_wgpu::Wgpu` and `burn_cubecl::Cube` both alias `Fusion<CubeBackend>`.
Burn's `Cuda` also aliases `Cube`. A CUDA tensor can therefore pass both
`DispatchDevice::Cube(_)` and `try_into_primitive::<Wgpu>()`. Select by **device**
before converting a tensor or registering an operation. For example, initially restrict
[EMA blend](../src/training/ema/blend.rs) to its tested runtime.

```rust
// At the start of blend::apply, before converting either input.
if crate::gpu::GpuRuntime::of(&ema.device()) != Some(crate::gpu::GpuRuntime::Wgpu) {
    return None;
}
```

`None` here selects existing Burn tensor arithmetic on the same device. Initially
guard [`tracked`](../src/training/autodiff.rs) before extracting its `NodeGuard`.
This keeps custom forwards and their backwards paired. Guard operations outside that
bridge separately. As each kernel passes parity, move to per-operation eligibility.

| Boundary | First CUDA path |
| --- | --- |
| [Convolution](../src/models/conv/training.rs) and [activation](../src/models/conv/training/activation.rs) | Use Burn convolution and differentiable BN/SiLU. Include frozen weights and batch-one depthwise gradients. Leave `dense_conv::supported` and `product::launch` SPIR-V restrictions intact. |
| [Frozen BN](../src/models/conv/training/activation/frozen.rs) and [inversion](../src/models/inversion.rs) | Decline the fused path before it registers feature gradients. Verify `inversion::observe` contributes the explicit feature loss exactly once. |
| [Detection losses](../src/training/loss/ultralytics_detect) | Exercise the tensor CIoU and sparse BCE paths. Keep assignment detached, totals differentiable and empty targets finite. |
| [Clipped updates](../src/training/optimizer/clipped.rs) and [EMA](../src/training/ema.rs) | Use existing tensor updates. Verify per-tensor clipping, decay order, optimizer moments and frozen parameters before enabling fused kernels. |
| [Letterbox](../src/data/letterbox/gpu.rs), [folding](../src/models/conv/fold.rs), [SiLU](../src/models/conv/dense_activation.rs), [scores](../src/postprocess/score_gpu.rs), [dense maps](../src/semantic_gpu.rs) | Use existing reference paths. Check the caller-supplied device APIs as well as the CLI. Keep geometry, class order and postprocessing identical. |

## 3. Prove the training path

Start in [training/capability.rs](../src/training/capability.rs) with a deterministic
convolution. Compare the output, input gradient and weight gradient. The small integer
fixture avoids different device random streams and makes exact comparisons meaningful.

```rust
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA driver and CUDA toolkit"]
fn cuda_convolution_matches_flex() -> crate::Result<()> {
    use crate::gpu::GpuRuntime;
    use burn::tensor::{module::conv2d, ops::ConvOptions};

    let run = |device: Device| {
        let device = device.autodiff();
        let x = Tensor::<4>::from_floats([[[[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]]], &device)
            .require_grad();
        let w = Tensor::<4>::from_floats([[[[1., -1.], [2., 0.]]]], &device).require_grad();
        let opts = ConvOptions::new([1; 2], [0; 2], [1; 2], 1);
        let y = conv2d(x.clone(), w.clone(), None, opts);
        let grads = y.clone().square().sum().backward();
        [
            y.into_data(),
            x.grad(&grads).expect("input gradient").into_data(),
            w.grad(&grads).expect("filter gradient").into_data(),
        ]
    };
    let (cuda, _) = GpuRuntime::Cuda.open()?;
    assert_eq!(
        GpuRuntime::of(&cuda.clone().autodiff()),
        Some(GpuRuntime::Cuda)
    );
    assert_eq!(run(cuda), run(Device::flex()));
    Ok(())
}
```

Pass a device into shared fixtures such as `check_clipped_steps`. Leave tests that
force a specific WGPU kernel on WGPU. On CUDA, check the fallback through the public
layer first. Add ignored `cuda_` tests for each kernel as it becomes eligible.
In [dataset_cli.rs](../tests/dataset_cli.rs), share the existing export and
fine-tune test with `cuda_exported_yolo26n_starts_a_new_training_run`. Pass
`--device cuda` to **both** training processes. Verify that every filter runs tests
and that both runtimes appear in the integration test output.

```console
cargo run --locked --release --features training,cuda -- check-gpu --device cuda
cargo test --locked --release --features training,cuda --lib wgpu_ -- --ignored --test-threads 1
cargo test --locked --release --features training,cuda --lib cuda_ -- --ignored --test-threads 1
cargo test --locked --release --features training,cuda --test dataset_cli -- --ignored --test-threads 1
```

- **One step.** Start both devices from the same full-precision record and host batches.
  An inference pack omits training towers such as `.o2m_`. Use a positive learning
  rate since warmup can start at zero. Verify a trainable weight changes and a frozen
  one stays fixed. Compare losses, gradients, BN statistics, post-step weights,
  AdamW moments or SGD velocity and EMA. Include transposed 13×9 gradients
  from [optimizer.rs](../src/training/optimizer.rs). Use operation-specific
  tolerances for real-valued data. `--dry-run` alone never proves an optimizer update.
- **Resume.** Use six images, batch 2, accumulation 2, `--save-period 1 --no-val` and
  a three-epoch schedule. In a test, await epoch one's pending publication and stop
  before epoch two, final export or summary generation. Restore a copy of the tiny run tree
  for each continuation from `checkpoints/last`. Test both directions across runtimes
  and both same-runtime controls. Expect nine microsteps, six optimizer steps and
  six EMA updates. Check schedules, sample order and class
  order, verify payload hashes, and compare tensors against uninterrupted runs.
  A completed one-epoch checkpoint would exercise no further updates.
- **End to end.** Cover detection, segmentation, classification and point training.
  Compare `val --checkpoint …` with `val --model … --data …` on its exported EMA
  and the same split, allowing for the export's FP16 rounding.
  Compare CPU, WGPU and CUDA JSON predictions for `docs/dog_bike_man.jpg` and a
  second image, including a changed batch. Check an unavailable CUDA build, a hidden
  GPU and a missing toolkit in separate processes.

## 4. Measure the gap

Run the following **after** the device plumbing and parity tests land. Use one release
binary, the same physical GPU and a fixed 2,048-image COCO split with the same ordered
classes. Reuse a verified pack or convert a trusted upstream checkpoint once.
[Importing the one-to-many head](../src/models/ultralytics/keys.rs) requires `training`.

```console
uv run --locked --project tools tools/export_checkpoint_state.py .montgomery-local/yolo26n.pt .montgomery-local/yolo26n-state.pt
cargo run --locked --release --features training,cuda -- pack-weights --architecture yolo26n --state .montgomery-local/yolo26n-state.pt --output yolo26n.bpk
```

Check `burn_pack::Reader::tensor_names()` for `head.o2m_p3`, `head.o2m_p4` and
`head.o2m_p5` before timing. Otherwise the two workers can initialize missing weights
differently even with the same pack hash. Discard the intermediate state after verification.

Use PowerShell from the crate root. Substitute your dataset YAML for `coco2048.yaml`.
Reuse the inputs and prime both caches equally.
Leave `MONTGOMERY_PROFILE_TRAINING` and `MONTGOMERY_PROFILE_TAL` unset.

```powershell
cargo build --locked --release --features training,cuda
if ($LASTEXITCODE -ne 0) { throw "build failed" }
$bin = ".\target\release\montgomery.exe"
$out = New-Item -ItemType Directory -Path ".montgomery-local/cuda-$(Get-Date -Format yyyyMMdd-HHmmss)"
$work = @("bench", "train", "--model", "yolo26n.bpk", "--data", "coco2048.yaml",
          "--imgsz", "640", "--batch", "32", "--steps", "64", "--workers", "4",
          "--warmup", "2", "--runs", "5")
$backend = @{ gpu = "burn-wgpu"; cuda = "burn-cuda" }
$reference = $null
$gains = @()
foreach ($pair in 1..4) {
    $rate = @{}
    $order = if ($pair % 2) { "gpu", "cuda" } else { "cuda", "gpu" }
    foreach ($device in $order) {
        $file = Join-Path $out.FullName "$pair-$device.json"
        & $bin @work --device $device --save $file
        if ($LASTEXITCODE -ne 0) { throw "failed $pair-$device" }
        $report = Get-Content -LiteralPath $file -Raw -Encoding utf8 | ConvertFrom-Json
        if ($report.schema -ne 1 -or !$report.release -or $report.failures -or $report.rows.Count -ne 1) {
            throw "incomplete release run in $file"
        }
        $row = $report.rows[0]
        $t = $row.measurement.train
        $numbers = @($t.epoch_ms) + @($t.losses) + @($row.images_per_second)
        foreach ($n in $numbers) {
            if ($null -eq $n -or [double]::IsNaN($n) -or [double]::IsInfinity($n)) {
                throw "invalid measurement in $file"
            }
        }
        if ($row.case.device -ne $device -or $t.backend -ne $backend[$device] -or
            !$row.weights_sha256 -or !$t.dataset -or !$t.adapter -or $t.images_per_epoch -ne 2048 -or
            $row.case.warmup -ne 2 -or $row.case.runs -ne 5 -or $t.input_size_px -ne 640 -or
            $t.losses.Count -ne 7 -or $t.epoch_ms.Count -ne 7 -or
            @($t.epoch_ms | Where-Object { $_ -le 0 }).Count -gt 0 -or $row.images_per_second -le 0) {
            throw "invalid workload or device in $file"
        }
        $case = $row.case | Select-Object -Property * -ExcludeProperty device
        $key = ConvertTo-Json -Compress -Depth 8 -InputObject @(
            $case, $row.weights_sha256, $t.model, $t.input_size_px, $t.dataset)
        if ($null -eq $reference) { $reference = $key }
        if ($key -cne $reference) { throw "workload changed in $file" }
        $rate[$device] = $row.images_per_second
    }
    $gains += 100 * ($rate.cuda / $rate.gpu - 1)
}
$sorted = $gains | Sort-Object
"Paired gains (%) $gains"
"Median gain (%) $(($sorted[1] + $sorted[2]) / 2)"
```

[`--compare`](../src/bench.rs) replays the saved device, so collect separate reports.
`images_per_second` uses the median of five timed epochs after two warmup epochs.
Check the physical adapter in each report. Record installed driver (`nvidia-smi`),
GPU, peak VRAM, binary hash, precision settings and competing CPU/GPU load. Preserve
noisy samples and repeat both halves of an affected pair. Treat the result as
inconclusive if the gain falls within repeated WGPU variation.

`bench train` times synchronized epochs including input delivery, backpropagation,
optimizer and EMA. It excludes validation and checkpoint publication. This seven-epoch
schedule keeps mosaic closed (`close_mosaic = 10`) and runs 448 updates.

Confirm the result with ordinary training. For each seed run this command with
`--device gpu` and `--device cuda` using the same full initialization, augmentation
and checkpoint schedule. Use the release binary built above.

```console
montgomery train --device cuda --model yolo26n.bpk --data coco2048.yaml --imgsz 640 --batch 32 --workers 4 --epochs 12 --seed 0 --project .montgomery-local/cuda-runs
```

Report wall time through export, peak memory and box mAP50–95 on a disjoint split
using one evaluator. Claim a win only when the speedup repeats across seeds and
quality stays within the WGPU baseline's observed variation. Check YOLO26n-seg mask
mAP and YOLO26n-cls top-1 separately.

### Tune one measured bottleneck at a time

1. **Convolution.** Profile forward, input gradient and weight gradient separately,
   including layout conversions. Start with Burn's native CubeK choices. Compare
   1×1 projections, 3×3 stride 1/2 and depthwise cases before adding any custom kernel.
   FP32 storage can still use TF32. CubeK 0.4.0-pre.4's convolution problem sets
   `allow_tf32: true` independently of the matmul setting. Record the executed
   arithmetic or mark it unknown. Treat mixed precision as a separate experiment.
2. **Batch normalization and SiLU.** Measure the [forward](../src/models/conv/training/activation/channel_stats.rs)
   and [backward](../src/models/conv/training/activation/channel_grad.rs) reductions.
   Compare the 128-lane workgroup with a 32-lane plane on eligible CUDA devices.
   Retain FP64 partials, population variance and running-stat updates for the first trial.
3. **Host waits.** Use `MONTGOMERY_PROFILE_TRAINING=1` and `MONTGOMERY_PROFILE_TAL=1`
   only in diagnostic runs. Separate queued GPU work from transfer time in
   [`read_assignments`](../src/training/loss/ultralytics_detect.rs). Preserve TAL ties,
   ownership and one-to-one pruning. [The engine](../src/training/engine.rs) checks
   finite totals before committing a group and synchronizes after EMA. Test bounded
   overlap without allowing a failed group to advance state.
4. **Updates and replay.** Measure clipping, EMA and per-step launches. The direct EMA
   path is attempted only for schedules of at most 64 optimizer steps. Exercise both
   sides of that cutoff. Consider CUDA graph capture only if launch overhead dominates.
   Compare changing inputs against eager execution and retain a safe eager fallback.

For example, if the profile points to BN, try this in `channel_stats.rs` after the
shared CUDA BN path passes parity. Feed the chosen width into **both** the launch
dimensions and `channel_sum` specialization for forward and backward. Keep the existing
dtype, shape and memory checks. Toggle `use_plane` in an isolated experiment.

```rust
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(in crate::models) fn trial_lanes(x: &CubeTensor, use_plane: bool) -> usize {
    use burn::backend::CubeDevice;
    if !matches!(&x.device, CubeDevice::Cuda(_)) {
        return reduction_lanes(x);
    }
    let p = x.client.properties();
    if use_plane
        && p.features.plane.contains(cubecl::ir::features::Plane::Ops)
        && p.hardware.plane_size_min == 32
        && p.hardware.plane_size_max == 32
    {
        32
    } else {
        LANES
    }
}
```

Test `[32, 80, 80, 80]` and `[32, 128, 40, 40]` as well as a tail batch.
Check BN outputs, running buffers and gradients before timing. Retain the candidate
only for shapes where end-to-end training improves.

### Keep the release portable

[CI](../.github/workflows/ci.yml) already checks all features on Windows and macOS.
Add Linux `cargo check --locked --all-targets --features training,cuda`. Keep CPU,
Mesa/SwiftShader WGPU and the [web build](../.github/workflows/web-demo.yml) independent
of CUDA hardware. Test CUDA on an NVIDIA runner before publishing CUDA support.

[Release builds](../.github/workflows/release.yml) currently use `--all-features`.
In the feature PR, select `--features training,cpu-simd` with defaults enabled to keep
today's distribution feature set. Keep the CPU smoke test on every OS. Offer a separate
CUDA artifact only after checking startup on a driverless host and training on hardware.
Update [AGENTS.md](../AGENTS.md#contracts) and the [README](../README.md#train) when
those commands actually ship.
