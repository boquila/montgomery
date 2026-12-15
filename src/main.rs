use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
#[cfg(feature = "training")]
use std::{
    fmt,
    process::{Command as ProcessCommand, Stdio},
    str::FromStr,
    time::{SystemTime, UNIX_EPOCH},
};

use burn::tensor::Device;
#[cfg(feature = "training")]
use clap::ArgGroup;
use clap::{Args as ClapArgs, Parser, Subcommand, ValueEnum};
#[cfg(feature = "onnx")]
use montgomery::export::{
    CheckpointState, ExternalDataPolicy, OnnxExportOptions, OnnxPrecision, OnnxProfile, export_onnx,
};
#[cfg(feature = "training")]
use montgomery::training::automatic_worker_count;
#[cfg(feature = "training")]
use montgomery::training::runtime::{
    TrainingInitialization, TrainingRequest, ValidationSource, export as export_training,
    probe_batch as probe_training_batch, train_with_overrides, validate_with_options,
};
use montgomery::{
    BenchmarkOptions, InferenceBenchmark, ModelId, ModelTask, PredictOptions, Prediction,
    Predictor, annotate, annotate_depth, annotate_segmentation, annotate_semantic,
    pack_weights_to_with_options,
};
use serde::Serialize;

mod check_gpu;
mod data_cli;
#[cfg(windows)]
mod windows_allocator;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum DeviceSelection {
    /// Burn Flex backend on the CPU (default).
    Cpu,
    /// Burn Wgpu backend on the GPU: Vulkan/DX12 on Windows and Linux, Metal on macOS.
    Gpu,
}

#[cfg(feature = "onnx")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ExportFormat {
    /// Open Neural Network Exchange format.
    Onnx,
}

#[derive(Debug, Parser)]
#[command(
    name = "montgomery",
    version,
    about = "YOLO inference and training in Rust with Burn"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Test GPU acceleration.
    CheckGpu,
    /// Inspect, convert, and resize datasets without loading a model.
    Data(data_cli::DataArgs),
    /// Run the loaded model's task on an image or folder.
    Predict(PredictArgs),
    /// Measure cold-start and steady-state inference speed without loading an image.
    Bench(BenchArgs),
    /// Pack an imported tensor-only state into a versioned native Burnpack artifact.
    PackWeights(PackWeightsArgs),
    /// Export a Burnpack model to another artifact format.
    #[cfg(feature = "onnx")]
    Export(ExportArgs),
    /// Train a model with the native Burn/WGPU trainer.
    #[cfg(feature = "training")]
    Train(TrainArgs),
    /// Distill a classifier from synthetic tensors on WGPU, without a dataset.
    #[cfg(feature = "training")]
    Distill(montgomery::training::runtime::distill::Distill),
    /// Validate a Burnpack model and dataset, or inspect a resumable training checkpoint.
    #[cfg(feature = "training")]
    Val(ValArgs),
    /// Export a native training checkpoint to the existing inference Burnpack format.
    #[cfg(feature = "training")]
    ExportCheckpoint(ExportCheckpointArgs),
    /// Internal isolated worker used by automatic batch-size discovery.
    #[cfg(feature = "training")]
    #[command(name = "__batch-probe", hide = true)]
    BatchProbe(BatchProbeArgs),
}

#[cfg(feature = "training")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestedBatchSize {
    Fixed(usize),
    Auto,
}

#[cfg(feature = "training")]
impl Default for RequestedBatchSize {
    fn default() -> Self {
        Self::Fixed(8)
    }
}

#[cfg(feature = "training")]
impl fmt::Display for RequestedBatchSize {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fixed(value) => value.fmt(formatter),
            Self::Auto => formatter.write_str("-1"),
        }
    }
}

#[cfg(feature = "training")]
impl FromStr for RequestedBatchSize {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value == "-1" {
            return Ok(Self::Auto);
        }
        let parsed = value
            .parse::<usize>()
            .map_err(|_| "batch must be -1 (auto) or a positive integer".to_owned())?;
        if parsed == 0 {
            return Err("batch must be -1 (auto) or a positive integer".to_owned());
        }
        Ok(Self::Fixed(parsed))
    }
}

#[cfg(feature = "training")]
#[derive(Debug, ClapArgs)]
#[command(group(
    ArgGroup::new("initialization")
        .required(true)
        .multiple(false)
        .args(["architecture", "model", "resume"])
))]
struct TrainArgs {
    /// Initialize a new model architecture from scratch.
    #[arg(long)]
    architecture: Option<ModelId>,
    /// Initialize from a pretrained Montgomery .bpk model; its architecture is read from metadata.
    #[arg(long, value_name = "MODEL.bpk")]
    model: Option<PathBuf>,
    /// Resume a full native training checkpoint; its model and dataset configuration are retained.
    #[arg(long, value_name = "CHECKPOINT")]
    resume: Option<PathBuf>,
    /// Dataset manifest for a scratch or pretrained run. Resume uses the checkpoint's dataset.
    #[arg(long, required_unless_present = "resume", conflicts_with = "resume")]
    data: Option<PathBuf>,
    #[arg(long, default_value_t = 100)]
    epochs: usize,
    /// Input pixels per point heatmap cell (1, 2, 4, 8, or 16). New models default to 8.
    #[arg(long, conflicts_with = "resume")]
    point_stride: Option<montgomery::PointStride>,
    /// DINOv3 point encoder tuning: frozen (default), a count of trailing blocks/stages, or all.
    #[arg(long, conflicts_with = "resume")]
    train_backbone: Option<montgomery::models::dinov3::BackboneTuning>,
    /// Initial optimizer learning rate for a new run. Resume restores its saved schedule.
    #[arg(long, conflicts_with = "resume")]
    learning_rate: Option<f64>,
    /// Images per microbatch; use -1 to benchmark this model and choose a conservative hardware-specific value.
    #[arg(long, default_value_t, allow_hyphen_values = true)]
    batch: RequestedBatchSize,
    #[arg(long, default_value_t = 1)]
    accumulation: usize,
    /// CPU preprocessing workers.
    #[arg(long, default_value_t = automatic_worker_count())]
    workers: usize,
    /// Number of prepared CPU batches retained ahead of the active batch.
    #[arg(long, default_value_t = 2)]
    prefetch: usize,
    #[arg(long)]
    imgsz: Option<usize>,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value = "runs")]
    project: PathBuf,
    #[arg(long, default_value = "train")]
    name: String,
    /// Run data -> forward -> loss -> backward without mutating model or optimizer state.
    #[arg(long)]
    dry_run: bool,
    /// Validation confidence floor (0.25 for point detection, 0.001 for box or mask AP).
    #[arg(long)]
    val_confidence: Option<f32>,
    /// Maximum point matching distance in source pixels (defaults to 8 for a new run).
    #[arg(long, conflicts_with = "resume")]
    point_radius: Option<f32>,
    /// Class-aware NMS IoU used by classic detector/segment validation.
    #[arg(long)]
    val_iou: Option<f32>,
    /// Maximum predictions retained per validation image.
    #[arg(long)]
    max_detections: Option<usize>,
    /// Skip validation during training. Useful for throughput benchmarks.
    #[arg(long)]
    no_val: bool,
    /// Skip final best.bpk and last.bpk inference exports.
    #[arg(long)]
    no_export: bool,
    /// Save a resumable `last` checkpoint every N epochs (default 10 for new runs).
    /// Improvements and the final epoch always save.
    #[arg(long)]
    save_period: Option<usize>,
}

#[cfg(feature = "training")]
#[derive(Debug, ClapArgs)]
#[command(group(
    ArgGroup::new("validation_source")
        .required(true)
        .multiple(false)
        .args(["checkpoint", "model"])
))]
struct ValArgs {
    /// Resumable training checkpoint; its saved model and dataset settings are retained.
    #[arg(long, value_name = "CHECKPOINT")]
    checkpoint: Option<PathBuf>,
    /// Montgomery .bpk model to validate; architecture and input size come from metadata.
    #[arg(long, value_name = "MODEL.bpk", requires = "data")]
    model: Option<PathBuf>,
    /// Dataset manifest whose validation split and class table will be used.
    #[arg(
        long,
        value_name = "DATASET.yaml",
        requires = "model",
        conflicts_with = "checkpoint"
    )]
    data: Option<PathBuf>,
    /// Override the confidence floor for this evaluation.
    #[arg(long)]
    confidence: Option<f32>,
    /// Override the point matching distance in source pixels for this evaluation.
    #[arg(long)]
    point_radius: Option<f32>,
    #[command(flatten)]
    tiles: PointTileArgs,
    /// Print the validation summary as JSON.
    #[arg(long)]
    json: bool,
}

#[cfg(feature = "training")]
#[derive(Debug, ClapArgs)]
struct ExportCheckpointArgs {
    #[arg(long)]
    checkpoint: PathBuf,
    #[arg(long)]
    output: PathBuf,
}

#[cfg(feature = "training")]
#[derive(Debug, ClapArgs)]
struct BatchProbeArgs {
    /// JSON-encoded TrainingRequest prepared by the parent process.
    #[arg(long)]
    request: PathBuf,
}

#[cfg(feature = "onnx")]
#[derive(Debug, ClapArgs)]
struct ExportArgs {
    /// Montgomery .bpk model to export; architecture is read from artifact metadata.
    #[arg(long, value_name = "MODEL.bpk")]
    model: PathBuf,
    /// Artifact format to export.
    #[arg(long, value_enum)]
    format: ExportFormat,
    /// Final ONNX path (defaults to <model>.onnx). A missing suffix is added explicitly.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Square size or H,W. Classification uses the model's square input size; other tasks need multiples of 32.
    #[arg(long)]
    imgsz: Option<String>,
    /// Fixed batch size (dynamic batch is gated separately).
    #[arg(long, default_value_t = 1)]
    batch: usize,
    #[arg(long)]
    dynamic_batch: bool,
    #[arg(long)]
    dynamic_spatial: bool,
    #[arg(long, default_value_t = 17)]
    opset: u32,
    #[arg(long, value_enum, default_value = "portable")]
    profile: OnnxProfile,
    #[arg(long, value_enum, default_value = "fp32")]
    precision: OnnxPrecision,
    #[arg(long, value_enum, default_value = "auto")]
    external_data: ExternalDataPolicy,
    /// Exact Python executable from the locked export environment.
    #[arg(long)]
    python: Option<PathBuf>,
    /// Official YOLOX 0.1.1rc0 checkout (YOLOX only).
    #[arg(long)]
    yolox_repo: Option<PathBuf>,
    /// Training checkpoint state to export. Only EMA is currently available.
    #[arg(long, value_enum, default_value = "ema")]
    checkpoint_state: CheckpointState,
    #[arg(long)]
    simplify: bool,
    #[arg(long)]
    force: bool,
    #[arg(long)]
    keep_intermediate: bool,
    #[arg(long)]
    reproducible: bool,
    /// Skip the exact Burn-vs-PyTorch comparison. ONNX Runtime validation remains mandatory.
    #[arg(long)]
    no_verify: bool,
    /// Print the resulting artifact record as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, ClapArgs)]
struct PackWeightsArgs {
    /// Model architecture represented by the checkpoint.
    #[arg(long)]
    architecture: ModelId,

    /// Tensor-only state produced by tools/export_checkpoint_state.py.
    #[arg(long, value_name = "STATE.pt")]
    state: PathBuf,

    /// Trained heatmap stride for a point state (1, 2, 4, 8, or 16).
    #[arg(long)]
    point_stride: Option<montgomery::PointStride>,

    /// Square input side for an imported point state (defaults to the catalog size).
    #[arg(long, requires = "point_stride")]
    imgsz: Option<usize>,

    /// Native output artifact (defaults to <model>.bpk); must not already exist.
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Debug, ClapArgs)]
struct PointTileArgs {
    /// Run point detection on square crops of this side length in source-image pixels.
    #[arg(long)]
    tile_size: Option<std::num::NonZeroU32>,

    /// Minimum overlap between point-detection crops in source pixels (defaults to one quarter of tile size).
    #[arg(long, requires = "tile_size")]
    tile_overlap: Option<u32>,
}

impl PointTileArgs {
    fn settings(&self) -> Option<montgomery::PointTiling> {
        self.tile_size.map(|size| montgomery::PointTiling {
            size: size.get(),
            overlap: self.tile_overlap.unwrap_or(size.get() / 4),
        })
    }
}

#[derive(Debug, ClapArgs)]
#[command(
    after_long_help = "BOUNDING BOXES:\n  Output coordinates are unnormalized, continuous XYXY pixel edges in the source image.\n  (xmin, ymin) is the top-left edge; (xmax, ymax) is the bottom-right edge.\n  Values are clipped to [0, width] x [0, height]."
)]
struct PredictArgs {
    /// Include spatial patch embeddings alongside the image embedding.
    #[arg(long)]
    patch_embeddings: bool,
    /// Input JPEG, PNG, or WebP image, or a directory of these images.
    #[arg(long)]
    source: PathBuf,

    /// Maximum images per folder batch. Detection and instance segmentation group matching canvases.
    #[arg(long, default_value = "1")]
    batch: std::num::NonZeroUsize,

    /// Montgomery .bpk model to run; architecture and task are read from artifact metadata.
    #[arg(long, value_name = "MODEL.bpk")]
    model: PathBuf,

    /// Compute device for inference.
    #[arg(long, value_enum, default_value = "cpu")]
    device: DeviceSelection,

    /// Annotated output image (defaults to <input-stem>-detections.png, or
    /// <input-stem>-segmentation.png with --masks, <input-stem>-semantic.png for semantic models,
    /// or <input-stem>-depth.png for depth models). For folders this is an output directory
    /// (default <source>/predictions). Classification writes no image.
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Minimum object confidence.
    #[arg(long, default_value_t = 0.25)]
    confidence: f32,

    #[command(flatten)]
    tiles: PointTileArgs,

    /// Intersection-over-union threshold used by NMS.
    #[arg(long, default_value_t = 0.45)]
    iou: f32,

    /// Render instance-mask outlines over the annotated image and report per-detection mask
    /// coverage. Requires a segmentation model (yolo11n/s/m/l/x-seg, yolov8n/s/m/l/x-seg, or
    /// yolo26n/s/m/l/x-seg). No-op for semantic and depth models, which always render their
    /// dense map, and for classification models, which render no image.
    #[arg(long)]
    masks: bool,

    /// Print JSON. A folder produces one JSON object per line, in filename order.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, ClapArgs)]
struct BenchArgs {
    /// Montgomery .bpk model to benchmark; architecture and task are read from its metadata.
    #[arg(long, value_name = "MODEL.bpk")]
    model: PathBuf,

    /// Compute device for inference.
    #[arg(long, value_enum, default_value = "cpu")]
    device: DeviceSelection,

    /// Untimed steady-state warmup runs after the first cold inference.
    #[arg(long, default_value_t = 3)]
    warmup: usize,

    /// Number of timed steady-state runs.
    #[arg(long, default_value_t = 20)]
    runs: usize,

    /// Print the report as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Serialize)]
struct BenchReport {
    model: String,
    task: ModelTask,
    device: DeviceSelection,
    adapter: Option<String>,
    input_size_px: usize,
    device_setup_ms: f64,
    model_load_host_ms: f64,
    cold_start_ms: f64,
    #[serde(flatten)]
    inference: InferenceBenchmark,
}

fn default_output(input: &std::path::Path, masks: bool) -> PathBuf {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("prediction");
    // The suffix names the rendered content: mask outlines only appear with --masks, so a
    // segmentation rendering must not default to a *-detections.png path.
    let suffix = if masks { "segmentation" } else { "detections" };
    input.with_file_name(format!("{stem}-{suffix}.png"))
}

/// Default annotated output for the semantic task: a class-color overlay rendered from the
/// dense map, kept on its own `-semantic.png` path so it cannot be confused with the
/// per-object `-segmentation.png` renderings.
fn semantic_default_output(input: &std::path::Path) -> PathBuf {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("prediction");
    input.with_file_name(format!("{stem}-semantic.png"))
}

/// Default rendered output for the depth task: a viridis visualization of the dense map
/// in meters (nearer is yellow), kept on its own `-depth.png` path.
fn depth_default_output(input: &std::path::Path) -> PathBuf {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("prediction");
    input.with_file_name(format!("{stem}-depth.png"))
}

#[cfg(feature = "training")]
const AUTO_BATCH_MAX: usize = 1024;
#[cfg(feature = "training")]
const AUTO_BATCH_HEADROOM_PERCENT: usize = 80;
#[cfg(feature = "training")]
const BATCH_PROBE_SUCCESS: &str = "MONTGOMERY_BATCH_PROBE_OK";

#[cfg(feature = "training")]
struct AutoBatchWorkspace(PathBuf);

#[cfg(feature = "training")]
impl Drop for AutoBatchWorkspace {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(feature = "training")]
fn maximum_fitting_batch<F>(maximum: usize, mut fits: F) -> Result<usize, String>
where
    F: FnMut(usize) -> Result<bool, String>,
{
    if maximum == 0 {
        return Err("automatic batch sizing requires at least one training image".into());
    }
    if !fits(1)? {
        return Err("batch 1 does not fit on the selected training device".into());
    }
    if maximum == 1 {
        return Ok(1);
    }

    let mut fitting = 1;
    let mut candidate = 2.min(maximum);
    let failing = loop {
        if fits(candidate)? {
            fitting = candidate;
            if candidate == maximum {
                return Ok(candidate);
            }
            candidate = candidate.saturating_mul(2).min(maximum);
        } else {
            break candidate;
        }
    };

    let mut low = fitting + 1;
    let mut high = failing - 1;
    while low <= high {
        let middle = low + (high - low) / 2;
        if fits(middle)? {
            fitting = middle;
            low = middle + 1;
        } else {
            high = middle - 1;
        }
    }
    Ok(fitting)
}

#[cfg(feature = "training")]
fn has_capacity_failure(output: &str) -> bool {
    let output = output.to_ascii_lowercase();
    [
        "out of memory",
        "out-of-memory",
        "oom error",
        "failed to allocate",
        "memory allocation failed",
        "memory allocation of",
        "device lost",
    ]
    .iter()
    .any(|pattern| output.contains(pattern))
}

#[cfg(feature = "training")]
fn output_tail(output: &str) -> &str {
    const MAX_CHARS: usize = 8_000;
    if output.len() <= MAX_CHARS {
        return output;
    }
    let mut start = output.len() - MAX_CHARS;
    while !output.is_char_boundary(start) {
        start += 1;
    }
    &output[start..]
}

#[cfg(feature = "training")]
fn select_automatic_batch_size(request: &TrainingRequest) -> montgomery::Result<usize> {
    if matches!(request.initialization, TrainingInitialization::Resume(_)) {
        return Err("--batch -1 cannot be combined with --resume because exact resume retains the checkpoint batch size".into());
    }
    let dataset_path = request
        .data
        .as_ref()
        .ok_or("automatic batch sizing requires --data")?;
    let dataset = montgomery::training::data::DatasetManifest::load(dataset_path)?;
    let maximum = dataset.train_images.len().min(AUTO_BATCH_MAX);
    if maximum == 0 {
        return Err("automatic batch sizing requires at least one training image".into());
    }

    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let workspace_path = PathBuf::from("target")
        .join("auto-batch")
        .join(format!("{}-{timestamp}", std::process::id()));
    std::fs::create_dir_all(&workspace_path)?;
    let workspace = AutoBatchWorkspace(workspace_path);
    let request_path = workspace.0.join("request.json");
    let executable = std::env::current_exe()?;
    let mut outcomes = std::collections::HashMap::<usize, bool>::new();

    let mut probe = |batch: usize| -> Result<bool, String> {
        if let Some(result) = outcomes.get(&batch) {
            return Ok(*result);
        }
        let mut probe_request = request.clone();
        probe_request.batch_size = batch;
        probe_request.run_root = workspace.0.join("runs");
        probe_request.name = format!("probe-{batch}");
        probe_request.dry_run = false;
        probe_request.validation_enabled = false;
        probe_request.export_artifacts = false;
        let encoded = serde_json::to_vec(&probe_request).map_err(|error| error.to_string())?;
        std::fs::write(&request_path, encoded).map_err(|error| error.to_string())?;

        eprintln!("AutoBatch: probing batch {batch}...");
        let child = ProcessCommand::new(&executable)
            .arg("__batch-probe")
            .arg("--request")
            .arg(&request_path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|error| format!("failed to start isolated batch probe: {error}"))?;
        let stdout = String::from_utf8_lossy(&child.stdout);
        let stderr = String::from_utf8_lossy(&child.stderr);
        let combined = format!("{stdout}\n{stderr}");
        let result = if child.status.success() && stdout.contains(BATCH_PROBE_SUCCESS) {
            eprintln!("AutoBatch: batch {batch} fits");
            for diagnostic in stderr
                .lines()
                .filter(|line| line.contains("AutoBatch probe allocator reservation"))
            {
                eprintln!("{diagnostic}");
            }
            true
        } else if has_capacity_failure(&combined) {
            eprintln!("AutoBatch: batch {batch} exceeded available training memory");
            false
        } else {
            return Err(format!(
                "batch probe {batch} failed for a reason unrelated to training-memory capacity:\n{}",
                output_tail(&combined)
            ));
        };
        outcomes.insert(batch, result);
        Ok(result)
    };

    let verified_maximum = maximum_fitting_batch(maximum, &mut probe)
        .map_err(Box::<dyn std::error::Error + Send + Sync>::from)?;
    let selected = verified_maximum.saturating_mul(AUTO_BATCH_HEADROOM_PERCENT) / 100;
    let selected = selected.max(1);
    if selected != verified_maximum
        && !probe(selected).map_err(Box::<dyn std::error::Error + Send + Sync>::from)?
    {
        return Err(format!(
            "conservative automatic batch {selected} unexpectedly failed after batch {verified_maximum} fit"
        )
        .into());
    }
    eprintln!(
        "AutoBatch: selected batch {selected} (80% of verified maximum {verified_maximum}, search cap {maximum})"
    );
    Ok(selected)
}

#[cfg(feature = "training")]
fn run_batch_probe(args: BatchProbeArgs) -> montgomery::Result<()> {
    let encoded = std::fs::read(&args.request)?;
    let mut request: TrainingRequest = serde_json::from_slice(&encoded)?;
    if request.batch_size == 0 {
        return Err("internal batch probe received batch size zero".into());
    }
    request.dry_run = false;
    request.validation_enabled = false;
    request.export_artifacts = false;
    if let Err(error) = probe_training_batch(request) {
        eprintln!("MONTGOMERY_BATCH_PROBE_ERROR: {error}");
        return Err(error);
    }
    println!("{BATCH_PROBE_SUCCESS}");
    Ok(())
}

fn main() -> montgomery::Result<ExitCode> {
    #[cfg(all(windows, feature = "training", debug_assertions))]
    if std::env::var_os("RUST_MIN_STACK").is_none() {
        // Burn/CubeCL creates deep named worker threads after CLI startup. Windows' default Rust
        // worker stack is too small for debug training graphs. Optimized training does not need
        // this process-wide override. This point is still single-threaded and therefore satisfies
        // `set_var`'s process-environment safety rule.
        unsafe { std::env::set_var("RUST_MIN_STACK", "67108864") };
    }
    let args = Args::parse();
    match args.command {
        Command::CheckGpu => return Ok(check_gpu::run()),
        Command::Data(args) => data_cli::run(args),
        Command::Predict(args) => predict(args),
        Command::Bench(args) => bench(args),
        Command::PackWeights(args) => {
            let output = args
                .output
                .unwrap_or_else(|| args.architecture.artifact_filename().into());
            let packed = pack_weights_to_with_options(
                args.architecture,
                &args.state,
                output,
                args.point_stride
                    .map(|stride| montgomery::PointPackOptions {
                        stride,
                        input_size: args
                            .imgsz
                            .unwrap_or_else(|| args.architecture.default_input_size()),
                    }),
            )?;
            eprintln!(
                "Packed {} weights into {} ({} bytes, SHA-256 {})",
                args.architecture,
                packed.path.display(),
                packed.bytes,
                packed.sha256,
            );
            Ok(())
        }
        #[cfg(feature = "onnx")]
        Command::Export(args) => export_command(args),
        #[cfg(feature = "training")]
        Command::Distill(args) => args.run(),
        #[cfg(feature = "training")]
        Command::Train(args) => {
            let initialization = match (args.architecture, args.model, args.resume) {
                (Some(architecture), None, None) => TrainingInitialization::Scratch(architecture),
                (None, Some(model), None) => TrainingInitialization::Pretrained(model),
                (None, None, Some(checkpoint)) => TrainingInitialization::Resume(checkpoint),
                _ => unreachable!("clap enforces exactly one training initialization mode"),
            };
            let requested_batch = args.batch;
            let mut request = TrainingRequest {
                initialization,
                data: args.data,
                epochs: args.epochs,
                learning_rate: args.learning_rate,
                batch_size: match requested_batch {
                    RequestedBatchSize::Fixed(value) => value,
                    RequestedBatchSize::Auto => 1,
                },
                accumulation: args.accumulation,
                workers: args.workers,
                prefetch: args.prefetch,
                image_size: args.imgsz,
                point_stride: args.point_stride,
                train_backbone: args.train_backbone,
                seed: args.seed,
                run_root: args.project,
                name: args.name,
                dry_run: args.dry_run,
                val_confidence: args.val_confidence,
                point_radius: args.point_radius,
                val_iou: args.val_iou,
                max_detections: args.max_detections,
                validation_enabled: !args.no_val,
                export_artifacts: !args.no_export,
                checkpoint_interval: args.save_period.unwrap_or(10),
            };
            if requested_batch == RequestedBatchSize::Auto {
                request.batch_size = select_automatic_batch_size(&request)?;
            }
            let run =
                train_with_overrides(request, args.no_val.then_some(false), args.save_period)?;
            eprintln!("Training run: {}", run.display());
            let best = run.join("exports/best.bpk");
            if best.exists() {
                eprintln!("Best model: {}", best.display());
                eprintln!("Last model: {}", run.join("exports/last.bpk").display());
            } else if !args.dry_run {
                eprintln!(
                    "Best checkpoint: {}",
                    run.join("checkpoints/best").display()
                );
                eprintln!(
                    "Last checkpoint: {}",
                    run.join("checkpoints/last").display()
                );
            }
            Ok(())
        }
        #[cfg(feature = "training")]
        Command::BatchProbe(args) => run_batch_probe(args),
        #[cfg(feature = "training")]
        Command::Val(args) => {
            let source = match (args.checkpoint, args.model, args.data) {
                (Some(checkpoint), None, None) => ValidationSource::Checkpoint(checkpoint),
                (None, Some(model), Some(data)) => ValidationSource::Burnpack { model, data },
                _ => unreachable!("clap enforces the validation source arguments"),
            };
            let summary = validate_with_options(
                source,
                montgomery::training::runtime::ValidationOptions {
                    confidence: args.confidence,
                    point_radius: args.point_radius,
                    tiling: args.tiles.settings(),
                },
            )?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else if let Some(metrics) = &summary.point_metrics {
                let median = metrics
                    .median_distance_px
                    .map_or_else(|| "n/a".into(), |d| format!("{d:.2} px"));
                println!(
                    "{} images, radius {} px, confidence {}, precision {:.2}%, recall {:.2}%, F1 {:.2}%, median distance {}",
                    summary.images,
                    metrics.radius_px,
                    metrics.confidence,
                    metrics.precision * 100.,
                    metrics.recall * 100.,
                    metrics.f1 * 100.,
                    median
                );
            } else if let (Some(box_metrics), Some(mask_metrics)) =
                (&summary.box_metrics, &summary.mask_metrics)
            {
                println!(
                    "{} {} images: box P {:.2}%, R {:.2}%, mAP50 {:.2}%, mAP50-95 {:.2}%; mask P {:.2}%, R {:.2}%, mAP50 {:.2}%, mAP50-95 {:.2}%",
                    summary.model,
                    summary.images,
                    box_metrics.precision * 100.0,
                    box_metrics.recall * 100.0,
                    box_metrics.map_50 * 100.0,
                    box_metrics.map_50_95 * 100.0,
                    mask_metrics.precision * 100.0,
                    mask_metrics.recall * 100.0,
                    mask_metrics.map_50 * 100.0,
                    mask_metrics.map_50_95 * 100.0,
                );
            } else if let Some(metrics) = &summary.box_metrics {
                println!(
                    "{} {} images: box P {:.2}%, R {:.2}%, mAP50 {:.2}%, mAP50-95 {:.2}%",
                    summary.model,
                    summary.images,
                    metrics.precision * 100.0,
                    metrics.recall * 100.0,
                    metrics.map_50 * 100.0,
                    metrics.map_50_95 * 100.0,
                );
            } else {
                println!(
                    "{} {} images: loss {:.6}, top-1 {:.2}%, top-5 {:.2}%",
                    summary.model,
                    summary.images,
                    summary.mean_loss.unwrap_or_default(),
                    summary.top1_accuracy.unwrap_or_default() * 100.0,
                    summary.top5_accuracy.unwrap_or_default() * 100.0,
                );
            }
            Ok(())
        }
        #[cfg(feature = "training")]
        Command::ExportCheckpoint(args) => {
            let output = export_training(args.checkpoint, args.output)?;
            eprintln!("Exported inference artifact to {}", output.display());
            Ok(())
        }
    }?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "onnx")]
fn export_command(args: ExportArgs) -> montgomery::Result<()> {
    match args.format {
        ExportFormat::Onnx => export_onnx_command(args),
    }
}

#[cfg(feature = "onnx")]
fn export_onnx_command(args: ExportArgs) -> montgomery::Result<()> {
    let weights = args.model;
    let output = args
        .output
        .unwrap_or_else(|| weights.with_extension("onnx"));
    let (model, mut options) = OnnxExportOptions::from_burnpack(&weights, output)?;
    if let Some(imgsz) = &args.imgsz {
        let (height, width) = parse_imgsz(imgsz)?;
        options.input_shape = [args.batch, 3, height, width];
    } else {
        options.input_shape[0] = args.batch;
    }
    options.profile = args.profile;
    options.opset = args.opset;
    options.precision = args.precision;
    options.dynamic_batch = args.dynamic_batch;
    options.dynamic_spatial = args.dynamic_spatial;
    options.external_data = args.external_data;
    options.verify = !args.no_verify;
    options.python = args.python;
    options.yolox_repo = args.yolox_repo;
    options.checkpoint_state = args.checkpoint_state;
    options.simplify = args.simplify;
    options.force = args.force;
    options.keep_intermediate = args.keep_intermediate;
    options.reproducible = args.reproducible;
    let artifact = export_onnx(model, &weights, options)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&artifact)?);
    } else {
        eprintln!(
            "Exported {} to {} ({} bytes, SHA-256 {}); sidecar {}",
            model,
            artifact.path.display(),
            artifact.bytes,
            artifact.sha256,
            artifact.sidecar.display()
        );
    }
    Ok(())
}

#[cfg(feature = "onnx")]
fn parse_imgsz(value: &str) -> montgomery::Result<(usize, usize)> {
    let parts = value
        .split([',', 'x', 'X'])
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    match parts.as_slice() {
        [size] => Ok((*size, *size)),
        [height, width] => Ok((*height, *width)),
        _ => Err("--imgsz must be one integer or H,W".into()),
    }
}

fn predict(args: PredictArgs) -> montgomery::Result<()> {
    let options = PredictOptions {
        confidence: args.confidence,
        iou: args.iou,
    };
    let predictor = match args.device {
        DeviceSelection::Cpu => Predictor::with_options(&args.model, options),
        #[cfg(feature = "gpu")]
        DeviceSelection::Gpu => {
            let (_, adapter) = montgomery::default_wgpu_device();
            eprintln!("GPU adapter: {adapter}");
            Predictor::with_gpu_options(&args.model, options)
        }
        #[cfg(not(feature = "gpu"))]
        DeviceSelection::Gpu => Err(
            "GPU inference requires building Montgomery with the gpu feature: \
             cargo build --release --features gpu"
                .into(),
        ),
    }?;
    run_predict(&args, predictor)
}

fn bench(args: BenchArgs) -> montgomery::Result<()> {
    if args.runs == 0 {
        return Err("--runs must be at least 1".into());
    }
    let device_started = Instant::now();
    match args.device {
        DeviceSelection::Cpu => {
            let device = Device::flex();
            run_bench(
                &args,
                || Predictor::new_on_device(&args.model, device),
                None,
                device_started.elapsed().as_secs_f64() * 1e3,
            )
        }
        #[cfg(feature = "gpu")]
        DeviceSelection::Gpu => {
            let (_, adapter) = montgomery::default_wgpu_device();
            run_bench(
                &args,
                || Predictor::new_on_gpu(&args.model),
                Some(adapter),
                device_started.elapsed().as_secs_f64() * 1e3,
            )
        }
        #[cfg(not(feature = "gpu"))]
        DeviceSelection::Gpu => Err(
            "GPU inference requires building Montgomery with the gpu feature: \
             cargo build --release --features gpu"
                .into(),
        ),
    }
}

fn run_bench(
    args: &BenchArgs,
    load: impl FnOnce() -> montgomery::Result<Predictor>,
    adapter: Option<String>,
    device_setup_ms: f64,
) -> montgomery::Result<()> {
    let load_started = Instant::now();
    let predictor = load()?;
    let model_load_host_ms = load_started.elapsed().as_secs_f64() * 1e3;
    let inference = predictor.benchmark(BenchmarkOptions {
        warmup_runs: args.warmup,
        timed_runs: args.runs,
    })?;

    let report = BenchReport {
        model: predictor.model_id().to_string(),
        task: predictor.task(),
        device: args.device,
        adapter,
        input_size_px: predictor.input_size(),
        device_setup_ms,
        model_load_host_ms,
        cold_start_ms: device_setup_ms + model_load_host_ms + inference.first_inference_ms,
        inference,
    };
    print_bench_report(&report, args.json)
}

fn print_bench_report(report: &BenchReport, json: bool) -> montgomery::Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(report)?);
        return Ok(());
    }

    println!(
        "Model: {} ({:?}, {} px)",
        report.model, report.task, report.input_size_px
    );
    println!("Device: {:?}", report.device);
    if let Some(adapter) = &report.adapter {
        println!("Adapter: {adapter}");
    }
    println!("Cold start:       {:>9.2} ms", report.cold_start_ms);
    println!("  Device setup:   {:>9.2} ms", report.device_setup_ms);
    println!("  Model load host:{:>9.2} ms", report.model_load_host_ms);
    println!(
        "  First inference:{:>9.2} ms",
        report.inference.first_inference_ms
    );
    println!(
        "Steady state:     {:>9.2} ms mean  ({:.2} p50, {:.2} p95, {:.2} min, {:.2} max)",
        report.inference.mean_ms,
        report.inference.p50_ms,
        report.inference.p95_ms,
        report.inference.min_ms,
        report.inference.max_ms
    );
    println!(
        "Throughput:       {:>9.2} inferences/s  (timed runs: {}, warmup runs: {})",
        report.inference.inferences_per_second,
        report.inference.timed_runs,
        report.inference.warmup_runs
    );
    Ok(())
}

fn infer_image(
    args: &PredictArgs,
    predictor: &Predictor,
    image: &image::DynamicImage,
) -> montgomery::Result<Prediction> {
    if args.patch_embeddings {
        return Ok(Prediction::Embeddings(
            predictor.predict_embeddings(image, true)?,
        ));
    }
    if let Some(tiles) = args.tiles.settings() {
        return Ok(Prediction::Points(predictor.predict_points_tiled(
            image,
            tiles.size,
            tiles.overlap,
        )?));
    }
    predictor.inference(image)
}

fn run_predict(args: &PredictArgs, predictor: Predictor) -> montgomery::Result<()> {
    if args.patch_embeddings && predictor.task() != ModelTask::Embeddings {
        return Err("--patch-embeddings requires an embedding model".into());
    }
    if args.tiles.tile_size.is_some() && predictor.task() != ModelTask::PointDetection {
        return Err("--tile-size requires a point-detection model".into());
    }
    if args.masks
        && matches!(
            predictor.task(),
            ModelTask::Detection | ModelTask::PointDetection
        )
    {
        return Err("--masks requires a segmentation model".into());
    }
    eprintln!(
        "Loaded {} ({}) with Burn.",
        args.model.display(),
        predictor.model_id()
    );
    if args.source.is_dir() {
        return predict_folder(args, &predictor);
    }

    let image = image::open(&args.source)?;
    let result = infer_image(args, &predictor, &image)?;
    let output = args
        .output
        .clone()
        .unwrap_or_else(|| match predictor.task() {
            ModelTask::Semantic => semantic_default_output(&args.source),
            ModelTask::Depth => depth_default_output(&args.source),
            _ => default_output(&args.source, args.masks),
        });
    let report = Report {
        json: args.json,
        masks: args.masks,
        source: None,
    };
    report.write(
        &image,
        &output,
        predictor.input_size(),
        predictor.class_names(),
        &result,
    )
}

fn predict_folder(args: &PredictArgs, predictor: &Predictor) -> montgomery::Result<()> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(&args.source)? {
        let path = entry?.path();
        if path.is_file()
            && path.extension().is_some_and(|ext| {
                ["jpg", "jpeg", "png", "webp"]
                    .iter()
                    .any(|supported| ext.eq_ignore_ascii_case(supported))
            })
        {
            paths.push(path);
        }
    }
    if paths.is_empty() {
        return Err(format!("no supported images in {}", args.source.display()).into());
    }
    paths.sort_unstable();
    let output = args
        .output
        .clone()
        .unwrap_or_else(|| args.source.join("predictions"));
    if !matches!(
        predictor.task(),
        ModelTask::Classification | ModelTask::Embeddings
    ) {
        std::fs::create_dir_all(&output)?;
        if output.canonicalize()? == args.source.canonicalize()? {
            return Err("select an output directory separate from the input images".into());
        }
    }
    let batch = args.batch.get();
    let size = predictor.input_size();
    let classes = predictor.class_names();
    std::thread::scope(|scope| {
        // Rendezvous channels bound decoded images and pending renderings to one batch per stage.
        let (decoded, inputs) = std::sync::mpsc::sync_channel(0);
        let (predicted, outputs) =
            std::sync::mpsc::sync_channel::<(Vec<image::DynamicImage>, Vec<Prediction>)>(0);
        let chunks = paths.chunks(batch);
        scope.spawn(move || {
            for files in chunks {
                let images = files
                    .iter()
                    .map(|path| image::open(path).map_err(|e| format!("{}: {e}", path.display())))
                    .collect::<Result<Vec<_>, _>>();
                if decoded.send(images).is_err() {
                    break;
                }
            }
        });
        let output_chunks = paths.chunks(batch);
        let writer = scope.spawn(move || -> montgomery::Result<()> {
            for (files, (images, results)) in output_chunks.zip(outputs) {
                for ((file, image), result) in files.iter().zip(images).zip(results) {
                    let mut name = file.file_name().unwrap().to_os_string();
                    name.push(".png");
                    let report = Report {
                        json: args.json,
                        masks: args.masks,
                        source: Some(file),
                    };
                    if !args.json {
                        println!("{}", file.display());
                    }
                    report.write(&image, &output.join(name), size, classes, &result)?;
                }
            }
            Ok(())
        });
        let infer = (|| -> montgomery::Result<()> {
            for images in inputs {
                let images = images?;
                let results = match predictor.task() {
                    ModelTask::Detection => predictor
                        .predict_batch(&images)
                        .into_iter()
                        .map(Prediction::Detections)
                        .collect(),
                    ModelTask::Segmentation => predictor
                        .predict_segmentation_batch(&images)?
                        .into_iter()
                        .map(Prediction::Segmentations)
                        .collect(),
                    _ => images
                        .iter()
                        .map(|image| infer_image(args, predictor, image))
                        .collect::<montgomery::Result<_>>()?,
                };
                if predicted.send((images, results)).is_err() {
                    break;
                }
            }
            Ok(())
        })();
        drop(predicted);
        let saved = writer.join().map_err(|_| "image output worker panicked")?;
        infer.and(saved)
    })
}

struct Report<'a> {
    json: bool,
    masks: bool,
    source: Option<&'a Path>,
}

impl Report<'_> {
    fn print_json(&self, value: &impl Serialize) -> montgomery::Result<()> {
        if let Some(source) = self.source {
            #[derive(Serialize)]
            struct Record<'a, T> {
                source: &'a Path,
                prediction: &'a T,
            }
            println!(
                "{}",
                serde_json::to_string(&Record {
                    source,
                    prediction: value
                })?
            );
        } else {
            println!("{}", serde_json::to_string_pretty(value)?);
        }
        Ok(())
    }

    fn write(
        &self,
        image: &image::DynamicImage,
        output: &Path,
        size: usize,
        classes: &[String],
        result: &Prediction,
    ) -> montgomery::Result<()> {
        match result {
            Prediction::Embeddings(features) => self.print_json(features),
            Prediction::Points(points) => report_points(self, image, output, points),
            Prediction::Detections(items) => report_detections(self, image, output, items),
            Prediction::Segmentations(items) => report_segmentations(self, image, output, items),
            Prediction::Semantics(mask) => report_semantic(self, image, output, classes, mask),
            Prediction::Depth(map) => report_depth(self, output, map),
            Prediction::Classifications(items) => report_classifications(self, size, items),
        }
    }
}

fn report_points(
    report: &Report<'_>,
    image: &image::DynamicImage,
    output: &Path,
    points: &[[f32; 2]],
) -> montgomery::Result<()> {
    if report.json {
        report.print_json(&points)?;
    } else if points.is_empty() {
        println!("No points detected.");
    } else {
        for [x, y] in points {
            println!("{x:.2} {y:.2}");
        }
    }
    montgomery::annotate_points(image, points).save(output)?;
    Ok(())
}

fn report_detections(
    args: &Report<'_>,
    image: &image::DynamicImage,
    output: &Path,
    detections: &[montgomery::Detection],
) -> montgomery::Result<()> {
    if args.json {
        #[derive(Serialize)]
        struct JsonOutput<'a> {
            coordinate_format: &'static str,
            coordinate_units: &'static str,
            coordinate_space: &'static str,
            detections: &'a [montgomery::Detection],
        }

        args.print_json(&JsonOutput {
            coordinate_format: "xyxy",
            coordinate_units: "pixels",
            coordinate_space: "source_image",
            detections,
        })?;
    } else if detections.is_empty() {
        println!("No objects detected.");
    } else {
        for detection in detections {
            println!(
                "{:<16} {:>5.1}%  xyxy_px=[{:>6.1}, {:>6.1}, {:>6.1}, {:>6.1}]",
                detection.class_name,
                detection.confidence * 100.0,
                detection.xmin,
                detection.ymin,
                detection.xmax,
                detection.ymax,
            );
        }
    }

    annotate(image, detections).save(output)?;
    eprintln!(
        "Saved {} detections to {}",
        detections.len(),
        output.display()
    );
    Ok(())
}

/// Print classification results (top-5 table or JSON).
///
/// Classification models return class probabilities instead of spatial detections, so no annotated
/// image is produced; the strongest class is reported on stderr for parity with the other tasks'
/// output line.
fn report_classifications(
    args: &Report<'_>,
    input_size: usize,
    classifications: &[montgomery::Classification],
) -> montgomery::Result<()> {
    if args.json {
        #[derive(Serialize)]
        struct JsonOutput<'a> {
            task: &'static str,
            input_size_px: usize,
            classes: &'a [montgomery::Classification],
        }

        args.print_json(&JsonOutput {
            task: "classification",
            input_size_px: input_size,
            classes: classifications,
        })?;
    } else if classifications.is_empty() {
        println!("No classes predicted.");
    } else {
        println!("Top-{} classes:", classifications.len());
        for (rank, classification) in classifications.iter().enumerate() {
            println!(
                "{:>2}. {:<24} {:>6.2}%",
                rank + 1,
                classification.class_name,
                classification.confidence * 100.0
            );
        }
    }
    if let Some(best) = classifications.first() {
        eprintln!(
            "Top-1: {} ({:.2}%)",
            best.class_name,
            best.confidence * 100.0
        );
    }
    Ok(())
}

/// Print segmentation results (table or JSON) and save the annotated image.
///
/// With `--masks`, the table gains a per-detection covered-pixel count, the JSON gains a mask
/// summary per detection (the full bitmask is too large to print), and the annotated image gets
/// the mask outlines stroked under the boxes. Without it, output matches the detect task except
/// that the annotated image is produced from the same boxes.
fn report_segmentations(
    args: &Report<'_>,
    image: &image::DynamicImage,
    output: &std::path::Path,
    detections: &[montgomery::SegmentationDetection],
) -> montgomery::Result<()> {
    let masks = args.masks;
    if args.json {
        #[derive(Serialize)]
        struct JsonOutput {
            coordinate_format: &'static str,
            coordinate_units: &'static str,
            coordinate_space: &'static str,
            detections: Vec<JsonSegmentationDetection>,
        }

        #[derive(Serialize)]
        struct JsonSegmentationDetection {
            class_id: usize,
            class_name: String,
            confidence: f32,
            box_xyxy_px: [f32; 4],
            mask: Option<JsonMaskSummary>,
        }

        #[derive(Serialize)]
        struct JsonMaskSummary {
            width: u32,
            height: u32,
            coordinate_space: &'static str,
            filled_pixels: u64,
        }

        args.print_json(&JsonOutput {
            coordinate_format: "xyxy",
            coordinate_units: "pixels",
            coordinate_space: "source_image",
            detections: detections
                .iter()
                .map(|detection| JsonSegmentationDetection {
                    class_id: detection.class_id,
                    class_name: detection.class_name.clone(),
                    confidence: detection.confidence,
                    box_xyxy_px: [
                        detection.xmin,
                        detection.ymin,
                        detection.xmax,
                        detection.ymax,
                    ],
                    mask: masks.then(|| JsonMaskSummary {
                        width: detection.mask.width,
                        height: detection.mask.height,
                        coordinate_space: "source_image",
                        filled_pixels: detection.mask.data.iter().filter(|pixel| **pixel).count()
                            as u64,
                    }),
                })
                .collect(),
        })?;
    } else if detections.is_empty() {
        println!("No objects detected.");
    } else {
        for detection in detections {
            let mut line = format!(
                "{:<16} {:>5.1}%  xyxy_px=[{:>6.1}, {:>6.1}, {:>6.1}, {:>6.1}]",
                detection.class_name,
                detection.confidence * 100.0,
                detection.xmin,
                detection.ymin,
                detection.xmax,
                detection.ymax,
            );
            if masks {
                line.push_str(&format!(
                    "  mask_px={}",
                    detection.mask.data.iter().filter(|pixel| **pixel).count()
                ));
            }
            println!("{line}");
        }
    }

    let annotated = if masks {
        annotate_segmentation(image, detections)
    } else {
        let boxes: Vec<montgomery::Detection> = detections
            .iter()
            .map(|detection| montgomery::Detection {
                class_id: detection.class_id,
                class_name: detection.class_name.clone(),
                confidence: detection.confidence,
                xmin: detection.xmin,
                ymin: detection.ymin,
                xmax: detection.xmax,
                ymax: detection.ymax,
            })
            .collect();
        annotate(image, &boxes)
    };
    annotated.save(output)?;
    eprintln!(
        "Saved {} detections to {}",
        detections.len(),
        output.display()
    );
    Ok(())
}

/// Print semantic-segmentation results (per-class coverage table or JSON) and save the
/// class-color overlay image.
///
/// The JSON carries the source-space dimensions plus per-class pixel counts; the full class
/// map itself is rendered into the overlay image rather than printed.
fn report_semantic(
    args: &Report<'_>,
    image: &image::DynamicImage,
    output: &std::path::Path,
    class_names: &[String],
    mask: &montgomery::SemanticMask,
) -> montgomery::Result<()> {
    let histogram = mask.class_histogram(class_names.len());
    let total = mask.width as u64 * mask.height as u64;
    if args.json {
        #[derive(Serialize)]
        struct JsonOutput {
            task: &'static str,
            width: u32,
            height: u32,
            coordinate_space: &'static str,
            classes: Vec<JsonClassCoverage>,
        }

        #[derive(Serialize)]
        struct JsonClassCoverage {
            class_id: usize,
            class_name: String,
            pixels: u64,
            fraction: f64,
        }

        args.print_json(&JsonOutput {
            task: "semantic",
            width: mask.width,
            height: mask.height,
            coordinate_space: "source_image",
            classes: class_names
                .iter()
                .enumerate()
                .map(|(class_id, class_name)| JsonClassCoverage {
                    class_id,
                    class_name: class_name.clone(),
                    pixels: histogram[class_id],
                    fraction: histogram[class_id] as f64 / total.max(1) as f64,
                })
                .collect(),
        })?;
    } else {
        println!(
            "Semantic mask {}x{} ({} classes):",
            mask.width,
            mask.height,
            class_names.len()
        );
        let mut order: Vec<usize> = (0..class_names.len()).collect();
        order.sort_unstable_by(|&a, &b| histogram[b].cmp(&histogram[a]));
        for class_id in order {
            if histogram[class_id] == 0 {
                continue;
            }
            println!(
                "  {:<16} {:>9} px  {:>6.2}%",
                class_names[class_id],
                histogram[class_id],
                histogram[class_id] as f64 / total.max(1) as f64 * 100.0
            );
        }
    }

    annotate_semantic(image, mask).save(output)?;
    eprintln!(
        "Saved semantic mask ({}x{}) to {}",
        mask.width,
        mask.height,
        output.display()
    );
    Ok(())
}

/// Print depth-estimation results (range summary table or JSON) and save the viridis
/// visualization.
///
/// The JSON carries the source-space dimensions plus the map statistics in meters; the full
/// float map itself is rendered into the output image rather than printed.
fn report_depth(
    args: &Report<'_>,
    output: &std::path::Path,
    map: &montgomery::DepthMap,
) -> montgomery::Result<()> {
    let stats = map.stats();
    if args.json {
        #[derive(Serialize)]
        struct JsonOutput {
            task: &'static str,
            width: u32,
            height: u32,
            coordinate_space: &'static str,
            units: &'static str,
            min_meters: f32,
            max_meters: f32,
            mean_meters: f32,
        }

        args.print_json(&JsonOutput {
            task: "depth",
            width: map.width,
            height: map.height,
            coordinate_space: "source_image",
            units: "meters",
            min_meters: stats.min,
            max_meters: stats.max,
            mean_meters: stats.mean,
        })?;
    } else {
        println!(
            "Depth map {}x{} (meters): min {:.2}, max {:.2}, mean {:.2}",
            map.width, map.height, stats.min, stats.max, stats.mean
        );
    }

    annotate_depth(map).save(output)?;
    eprintln!(
        "Saved depth map ({}x{}) to {}",
        map.width,
        map.height,
        output.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_default_output_path() {
        assert_eq!(
            default_output(std::path::Path::new("photos/dog.jpg"), false),
            PathBuf::from("photos/dog-detections.png")
        );
        assert_eq!(
            default_output(std::path::Path::new("photos/dog.jpg"), true),
            PathBuf::from("photos/dog-segmentation.png")
        );
        assert_eq!(
            semantic_default_output(std::path::Path::new("photos/dog.jpg")),
            PathBuf::from("photos/dog-semantic.png")
        );
        assert_eq!(
            depth_default_output(std::path::Path::new("photos/dog.jpg")),
            PathBuf::from("photos/dog-depth.png")
        );
    }

    #[cfg(feature = "training")]
    #[test]
    fn learning_rate_can_be_set_for_new_runs_only() {
        let args = Args::try_parse_from([
            "montgomery",
            "train",
            "--model",
            "model.bpk",
            "--data",
            "data.yaml",
            "--learning-rate",
            "1e-4",
        ])
        .unwrap();
        let Command::Train(train) = args.command else {
            panic!("expected train")
        };
        assert_eq!(train.learning_rate, Some(0.0001));
        assert!(
            Args::try_parse_from([
                "montgomery",
                "train",
                "--resume",
                "last",
                "--learning-rate",
                "1e-4",
            ])
            .is_err()
        );
    }

    #[cfg(feature = "training")]
    #[test]
    fn parses_fixed_and_automatic_training_batch_sizes() {
        assert_eq!("-1".parse(), Ok(RequestedBatchSize::Auto));
        assert_eq!("16".parse(), Ok(RequestedBatchSize::Fixed(16)));
        assert!("0".parse::<RequestedBatchSize>().is_err());
        assert!("-2".parse::<RequestedBatchSize>().is_err());

        let args = Args::try_parse_from([
            "montgomery",
            "train",
            "--architecture",
            "yolo26n",
            "--data",
            "dataset.yaml",
            "--batch",
            "-1",
        ])
        .expect("clap should accept -1 as the batch value");
        let Command::Train(train) = args.command else {
            panic!("expected train command");
        };
        assert_eq!(train.batch, RequestedBatchSize::Auto);
    }

    #[cfg(feature = "training")]
    #[test]
    fn bare_resume_distinguishes_omitted_flags_from_an_explicit_save_period_of_ten() {
        for (flags, no_val, period) in [
            (vec![], false, None),
            (vec!["--no-val", "--save-period", "10"], true, Some(10)),
        ] {
            let args = ["montgomery", "train", "--resume", "last"]
                .into_iter()
                .chain(flags);
            let Command::Train(train) = Args::try_parse_from(args).unwrap().command else {
                panic!("expected train command");
            };
            assert_eq!(train.no_val, no_val);
            assert_eq!(train.save_period, period);
        }
    }

    #[cfg(feature = "training")]
    #[test]
    fn automatic_batch_search_finds_exact_boundary() {
        let mut probed = Vec::new();
        let maximum = maximum_fitting_batch(100, |batch| {
            probed.push(batch);
            Ok(batch <= 37)
        })
        .unwrap();
        assert_eq!(maximum, 37);
        assert_eq!(&probed[..7], &[1, 2, 4, 8, 16, 32, 64]);
    }

    #[cfg(feature = "training")]
    #[test]
    fn automatic_batch_search_honors_dataset_cap_and_batch_one_failure() {
        assert_eq!(maximum_fitting_batch(13, |_| Ok(true)), Ok(13));
        assert_eq!(
            maximum_fitting_batch(20, |batch| Ok(batch < 1)),
            Err("batch 1 does not fit on the selected training device".into())
        );
        assert!(maximum_fitting_batch(0, |_| Ok(true)).is_err());
    }

    #[cfg(feature = "training")]
    #[test]
    fn only_capacity_signatures_are_treated_as_a_fitting_boundary() {
        assert!(has_capacity_failure("DeviceError: Out of memory"));
        assert!(has_capacity_failure(
            "memory allocation of 8589934592 bytes failed"
        ));
        assert!(has_capacity_failure("GPU device lost"));
        assert!(!has_capacity_failure("dataset image could not be decoded"));
    }
}
