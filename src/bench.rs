//! Native hardware and revision comparisons. Each case gets a fresh allocator and GPU context.
use super::DeviceSelection;
use clap::ValueEnum;
use montgomery::{BenchmarkOptions, InferenceBenchmark, ModelId, ModelTask, Predictor, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::PathBuf,
    process::{Command, ExitCode, Stdio},
    time::Instant,
};

#[cfg(feature = "training")]
mod train;

#[derive(Clone, Copy, Debug, ValueEnum, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Predict,
    Train,
}

#[derive(Debug, clap::Args)]
#[command(after_help = "Examples:
  montgomery bench train
  montgomery bench train --suite --save base.json
  montgomery bench train --architecture yolo26n,yolo26n-seg,yolo26n-cls --batch 4,8
  montgomery bench train --model best.bpk --data dataset.yaml --save base.json
  montgomery bench --model ./weights --device gpu --save inference.json
  montgomery bench --compare base.json --fail-on-regression 5")]
pub(super) struct Args {
    /// Predict with a Burnpack (default) or train on the GPU.
    #[arg(value_enum)]
    mode: Option<Mode>,
    /// Burnpack files or directories of .bpk files. Repeat or separate with commas.
    #[arg(long, value_delimiter = ',', conflicts_with = "architecture")]
    model: Vec<PathBuf>,
    /// Train from scratch. Each name includes its task, e.g. yolo26n-seg.
    #[arg(long, value_delimiter = ',', value_name = "MODEL,...")]
    architecture: Vec<ModelId>,
    /// Benchmark nano YOLO detectors, segmenters, classifiers and point detection.
    #[arg(long, conflicts_with_all = ["model", "architecture", "data"])]
    suite: bool,
    /// Inference defaults to CPU. Training requires GPU.
    #[arg(long, value_enum)]
    device: Option<DeviceSelection>,
    /// Batch sizes to sweep. Defaults to 1 for prediction and 4 for training.
    #[arg(long, value_delimiter = ',')]
    batch: Vec<usize>,
    /// Dataset YAML. Omit for deterministic generated training images and labels.
    #[arg(long)]
    data: Option<PathBuf>,
    /// Training image size. Defaults to the architecture's native size.
    #[arg(long)]
    imgsz: Option<usize>,
    /// Maximum optimizer steps per benchmark epoch (default 16).
    #[arg(long)]
    steps: Option<usize>,
    /// CPU data loading workers for training (default 4).
    #[arg(long)]
    workers: Option<usize>,
    /// Untimed prediction batches (default 3) or training epochs (default 2).
    #[arg(long)]
    warmup: Option<usize>,
    /// Timed prediction batches (default 20) or training epochs (default 5).
    #[arg(long)]
    runs: Option<usize>,
    /// Write a replayable JSON report to a new file.
    #[arg(long, value_name = "FILE")]
    save: Option<PathBuf>,
    /// Repeat every saved workload and display throughput changes.
    #[arg(long, value_name = "FILE", conflicts_with_all = [
        "mode", "model", "architecture", "suite", "device", "batch", "data",
        "imgsz", "steps", "workers", "warmup", "runs"
    ])]
    compare: Option<PathBuf>,
    /// Exit with code 1 if throughput drops by more than this percentage.
    #[arg(long, requires = "compare", value_name = "PERCENT")]
    fail_on_regression: Option<f64>,
    /// Print machine-readable results to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Case {
    mode: Mode,
    model: ModelId,
    weights: Option<PathBuf>,
    device: DeviceSelection,
    batch: usize,
    warmup: usize,
    runs: usize,
    data: Option<PathBuf>,
    imgsz: Option<usize>,
    steps: usize,
    workers: usize,
}

impl Case {
    fn validate(&self) -> Result<()> {
        if self.batch == 0
            || self.runs == 0
            || self.steps == 0
            || self.imgsz == Some(0)
            || self.warmup.checked_add(self.runs).is_none()
        {
            return Err(
                "batch, runs, steps and image size must be positive and fit in memory".into(),
            );
        }
        match self.mode {
            Mode::Train => {
                if !cfg!(feature = "training") || self.device != DeviceSelection::Gpu {
                    return Err("training benchmarks need GPU support. Build with cargo build --release --features training".into());
                }
                if matches!(
                    self.model.task(),
                    ModelTask::Semantic | ModelTask::Depth | ModelTask::Embeddings
                ) {
                    return Err(format!("{} is inference-only", self.model).into());
                }
            }
            Mode::Predict => {
                if self.device == DeviceSelection::Gpu && !cfg!(feature = "gpu") {
                    return Err(
                        "GPU benchmarks require --features gpu or --features training".into(),
                    );
                }
                if self.weights.is_none() {
                    return Err("prediction needs --model FILE.bpk or --model DIRECTORY".into());
                }
                if self.batch > 1
                    && !matches!(
                        self.model.task(),
                        ModelTask::Detection | ModelTask::Segmentation
                    )
                {
                    return Err(
                        format!("{} only supports batch 1 for inference", self.model).into(),
                    );
                }
            }
        }
        Ok(())
    }
}

fn expand(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut entries = fs::read_dir(path)?
                .map(|e| e.map(|e| e.path()))
                .collect::<io::Result<Vec<_>>>()?;
            entries.retain(|p| {
                p.is_file()
                    && p.extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("bpk"))
            });
            if entries.is_empty() {
                return Err(format!("no .bpk files in {}", path.display()).into());
            }
            entries.sort();
            files.extend(entries);
        } else {
            files.push(path.clone())
        }
    }
    Ok(files)
}

impl Args {
    fn cases(&self) -> Result<Vec<Case>> {
        let mode = self.mode.unwrap_or(Mode::Predict);
        let training = mode == Mode::Train;
        if !training
            && (self.suite
                || !self.architecture.is_empty()
                || self.data.is_some()
                || self.imgsz.is_some()
                || self.steps.is_some()
                || self.workers.is_some())
        {
            return Err("use 'montgomery bench train' for training options".into());
        }
        let mut models = self
            .architecture
            .iter()
            .map(|&id| (id, None))
            .collect::<Vec<_>>();
        if self.suite {
            use ModelId::*;
            models.extend(
                [
                    YoloxNano,
                    Yolov8N,
                    Yolov10N,
                    Yolo11N,
                    Yolo12N,
                    Yolo26N,
                    Yolov8NSeg,
                    Yolo11NSeg,
                    Yolo26NSeg,
                    Yolov8NCls,
                    Yolo11NCls,
                    Yolo26NCls,
                    Yolo26NPoint,
                ]
                .map(|id| (id, None)),
            );
        }
        for path in expand(&self.model)? {
            models.push((
                ModelId::from_burnpack(&path).map_err(|e| format!("{}: {e}", path.display()))?,
                Some(path),
            ));
        }
        if models.is_empty() {
            if !training {
                return Err(
                    "provide --model FILE.bpk for inference or run 'montgomery bench train'".into(),
                );
            }
            models.push((ModelId::Yolo26N, None));
        }
        let mut cases = Vec::new();
        let defaults = [if training { 4 } else { 1 }];
        let batches = if self.batch.is_empty() {
            defaults.as_slice()
        } else {
            &self.batch
        };
        for (model, weights) in models {
            for &batch in batches {
                cases.push(Case {
                    mode,
                    model,
                    weights: weights.clone(),
                    device: self.device.unwrap_or(if training {
                        DeviceSelection::Gpu
                    } else {
                        DeviceSelection::Cpu
                    }),
                    batch,
                    warmup: self.warmup.unwrap_or(if training { 2 } else { 3 }),
                    runs: self.runs.unwrap_or(if training { 5 } else { 20 }),
                    data: self.data.clone(),
                    imgsz: self.imgsz,
                    steps: self.steps.unwrap_or(16),
                    workers: self.workers.unwrap_or(4),
                });
            }
        }
        Ok(cases)
    }
}

#[derive(Serialize, Deserialize)]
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

fn predict(case: &Case) -> Result<BenchReport> {
    let path = case.weights.as_ref().ok_or("missing weights")?;
    let started = Instant::now();
    let adapter = match case.device {
        DeviceSelection::Cpu => None,
        #[cfg(feature = "gpu")]
        DeviceSelection::Gpu => Some(montgomery::default_wgpu_device().1),
        #[cfg(not(feature = "gpu"))]
        DeviceSelection::Gpu => return Err("GPU unavailable".into()),
    };
    let device_setup_ms = started.elapsed().as_secs_f64() * 1e3;
    let load = Instant::now();
    let predictor = match case.device {
        DeviceSelection::Cpu => Predictor::new_on_device(path, burn::tensor::Device::flex())?,
        #[cfg(feature = "gpu")]
        DeviceSelection::Gpu => Predictor::new_on_gpu(path)?,
        #[cfg(not(feature = "gpu"))]
        DeviceSelection::Gpu => return Err("GPU unavailable".into()),
    };
    let model_load_host_ms = load.elapsed().as_secs_f64() * 1e3;
    let inference = predictor.benchmark_batch(
        BenchmarkOptions {
            warmup_runs: case.warmup,
            timed_runs: case.runs,
        },
        case.batch,
    )?;
    Ok(BenchReport {
        model: predictor.model_id().to_string(),
        task: predictor.task(),
        device: case.device,
        adapter,
        input_size_px: predictor.input_size(),
        device_setup_ms,
        model_load_host_ms,
        cold_start_ms: device_setup_ms + model_load_host_ms + inference.first_inference_ms,
        inference,
    })
}

#[derive(Serialize, Deserialize)]
struct Training {
    model: ModelId,
    adapter: String,
    input_size_px: usize,
    dataset: String,
    images_per_epoch: usize,
    epoch_ms: Vec<f64>,
    losses: Vec<f32>,
}

// Use the median to limit the effect of one-off shader compilation and OS stalls.
fn epoch_timings(samples: &[f64]) -> (f64, f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let last = sorted.len() - 1;
    let median = (sorted[last / 2] + sorted[sorted.len() / 2]) / 2.0;
    (median, sorted[0], sorted[last])
}

#[test]
fn epoch_statistics_resist_a_slow_first_sample() {
    assert_eq!(epoch_timings(&[800., 2., 1.]), (2., 1., 800.));
    assert_eq!(epoch_timings(&[4., 1., 2., 6.]), (3., 1., 6.));
    assert_eq!(epoch_timings(&[1.]), (1., 1., 1.));
}

#[test]
fn training_plan_sweeps_each_selected_task() {
    use clap::Parser;
    let args = crate::Args::try_parse_from([
        "montgomery",
        "bench",
        "train",
        "--architecture",
        "yolo26n,yolo26n-seg",
        "--batch",
        "2,8",
    ])
    .unwrap();
    let crate::Command::Bench(args) = args.command else {
        panic!()
    };
    let cases = args.cases().unwrap();
    assert_eq!(
        cases.iter().map(|c| (c.model, c.batch)).collect::<Vec<_>>(),
        [
            (ModelId::Yolo26N, 2),
            (ModelId::Yolo26N, 8),
            (ModelId::Yolo26NSeg, 2),
            (ModelId::Yolo26NSeg, 8)
        ]
    );
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Measurement {
    Predict(BenchReport),
    Train(Training),
}
#[derive(Serialize, Deserialize)]
struct Row {
    case: Case,
    weights_sha256: Option<String>,
    measurement: Measurement,
    images_per_second: f64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    change_percent: Option<f64>,
}
#[derive(Serialize, Deserialize)]
struct Report {
    schema: u32,
    release: bool,
    version: String,
    platform: String,
    rows: Vec<Row>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    failures: Vec<Failure>,
}

#[derive(Serialize, Deserialize)]
struct Failure {
    case: Case,
    error: String,
}

fn measure(case: Case) -> Result<Row> {
    case.validate()?;
    let weights_sha256 = if let Some(path) = &case.weights {
        let mut hash = Sha256::new();
        io::copy(&mut fs::File::open(path)?, &mut hash)?;
        Some(format!("{:x}", hash.finalize()))
    } else {
        None
    };
    let measurement = match case.mode {
        Mode::Predict => Measurement::Predict(predict(&case)?),
        #[cfg(feature = "training")]
        Mode::Train => Measurement::Train(train::measure(&case)?),
        #[cfg(not(feature = "training"))]
        Mode::Train => return Err("training unavailable".into()),
    };
    let images_per_second = match &measurement {
        Measurement::Predict(p) => p.inference.inferences_per_second,
        Measurement::Train(t) => {
            let (median, ..) = epoch_timings(&t.epoch_ms[case.warmup..]);
            t.images_per_epoch as f64 * 1000. / median
        }
    };
    if !images_per_second.is_finite() || images_per_second <= 0. {
        return Err("invalid benchmark timing".into());
    }
    Ok(Row {
        case,
        measurement,
        images_per_second,
        weights_sha256,
        change_percent: None,
    })
}

pub(super) fn worker() -> Result<()> {
    let case = serde_json::from_reader(io::stdin().lock())?;
    serde_json::to_writer(io::stdout().lock(), &measure(case)?)?;
    Ok(())
}

fn isolated(case: &Case) -> Result<Row> {
    let mut child = Command::new(std::env::current_exe()?)
        .arg("__bench-case")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().ok_or("missing worker input")?, case)?;
    let output = child.wait_with_output()?;
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(format!(
            "{} batch {} failed ({}) {}",
            case.model,
            case.batch,
            output.status,
            diagnostics.trim()
        )
        .into());
    }
    eprint!("{diagnostics}");
    Ok(serde_json::from_slice(&output.stdout)?)
}

impl Row {
    fn compare(&mut self, old: &Self) -> Result<()> {
        let same = match (&self.measurement, &old.measurement) {
            (Measurement::Train(t), Measurement::Train(b)) => {
                t.model == b.model
                    && t.input_size_px == b.input_size_px
                    && t.dataset == b.dataset
                    && t.images_per_epoch == b.images_per_epoch
            }
            (Measurement::Predict(p), Measurement::Predict(b)) => {
                p.model == b.model && p.input_size_px == b.input_size_px && p.task == b.task
            }
            _ => false,
        };
        if !same || old.weights_sha256 != self.weights_sha256 || old.images_per_second <= 0. {
            return Err(format!(
                "{}: baseline weights, data or workload differ, or baseline speed is invalid",
                self.case.model
            )
            .into());
        }
        self.change_percent =
            Some((self.images_per_second - old.images_per_second) * 100. / old.images_per_second);
        Ok(())
    }
    fn display(&self, baseline: Option<&Self>) {
        let c = &self.case;
        let (model, px, ms, detail) = match &self.measurement {
            Measurement::Predict(p) => (
                p.model.clone(),
                p.input_size_px,
                p.inference.mean_ms,
                format!(
                    "p50 {:.2} ms   p95 {:.2} ms",
                    p.inference.p50_ms, p.inference.p95_ms
                ),
            ),
            Measurement::Train(t) => {
                let (epoch, min, max) = epoch_timings(&t.epoch_ms[c.warmup..]);
                (
                    t.model.to_string(),
                    t.input_size_px,
                    epoch / t.images_per_epoch.div_ceil(c.batch) as f64,
                    format!(
                        "{:.3} s / {} images   range {:.3}–{:.3} s",
                        epoch / 1000.,
                        t.images_per_epoch,
                        min / 1000.,
                        max / 1000.
                    ),
                )
            }
        };
        print!(
            "{model:<20} {px:>5} {:>6} {:>11.2} {:>10.2}",
            c.batch, self.images_per_second, ms
        );
        if let Some((b, delta)) = baseline.zip(self.change_percent) {
            print!(" {:>11.2} {delta:>+8.2}%", b.images_per_second);
        }
        println!("   {detail}");
    }
}

pub(super) fn run(args: Args) -> Result<ExitCode> {
    if args
        .fail_on_regression
        .is_some_and(|p| !(0.0..=100.0).contains(&p))
    {
        return Err("--fail-on-regression expects a percentage from 0 to 100".into());
    }
    if let Some(path) = &args.save
        && path.try_exists()?
    {
        return Err(format!(
            "{} already exists. Choose a new --save file",
            path.display()
        )
        .into());
    }
    let release = !cfg!(debug_assertions);
    let mut report = Report {
        schema: 1,
        release,
        version: env!("CARGO_PKG_VERSION").into(),
        platform: format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH),
        rows: Vec::new(),
        failures: Vec::new(),
    };
    let baseline = if let Some(path) = &args.compare {
        let old: Report = serde_json::from_slice(&fs::read(path)?)?;
        if !old.failures.is_empty() {
            return Err("baseline has failed cases. Save a complete run before comparing".into());
        }
        if old.schema != report.schema || old.release != release || old.rows.is_empty() {
            return Err(
                "comparison requires a nonempty report of the same format and build profile".into(),
            );
        }
        Some(old)
    } else {
        None
    };
    let cases = match &baseline {
        Some(b) => b.rows.iter().map(|r| r.case.clone()).collect(),
        None => args.cases()?,
    };
    for c in &cases {
        c.validate()?;
    }
    if !release {
        eprintln!("Warning: debug build. Use --release for performance measurements.")
    }
    if let [case] = cases.as_slice()
        && case.mode == Mode::Predict
        && case.batch == 1
        && baseline.is_none()
        && args.save.is_none()
    {
        print_bench_report(&predict(case)?, args.json)?;
        return Ok(ExitCode::SUCCESS);
    }
    let mut failed = false;
    for (i, c) in cases.iter().enumerate() {
        if !args.json && std::io::IsTerminal::is_terminal(&io::stderr()) {
            eprintln!(
                "[{}/{}] {:?} {}  batch {}  ({} warmup, {} timed)",
                i + 1,
                cases.len(),
                c.mode,
                c.model,
                c.batch,
                c.warmup,
                c.runs
            );
        }
        let old = baseline.as_ref().map(|b| &b.rows[i]);
        let result = isolated(c).and_then(|mut row| {
            if let Some(b) = old {
                row.compare(b)?;
            }
            Ok(row)
        });
        let row = match result {
            Ok(row) => row,
            Err(error) => {
                eprintln!("{error}");
                report.failures.push(Failure {
                    case: c.clone(),
                    error: error.to_string(),
                });
                failed = true;
                continue;
            }
        };
        if !args.json {
            if report.rows.is_empty() {
                let adapter = match &row.measurement {
                    Measurement::Train(t) => &t.adapter,
                    Measurement::Predict(p) => p.adapter.as_deref().unwrap_or("CPU"),
                };
                println!("{:?}   {adapter}   {}", c.mode, report.platform);
                let extra = if old.is_some() {
                    "   base im/s    change"
                } else {
                    ""
                };
                println!(
                    "Model                   px  batch    images/s   ms/batch{extra}   Details"
                );
            }
            row.display(old);
        }
        if let Some((delta, limit)) = row.change_percent.zip(args.fail_on_regression)
            && delta < -limit
        {
            failed = true;
            eprintln!(
                "{} batch {} throughput fell {:.2}% (limit {limit}%)",
                c.model, c.batch, -delta
            );
        }
        report.rows.push(row);
    }
    if let Some(path) = args.save {
        serde_json::to_writer_pretty(fs::File::create_new(&path)?, &report)?;
        eprintln!("Saved {}", path.display());
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    Ok(if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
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
