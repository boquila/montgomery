"""Measure batch-2 training and inference, then publish with the recorded larger-dataset trials.

    uv run --locked --project tools tools/benchmark_performance.py

Optional machine-specific Cargo settings go in target/performance-comparison/cargo.local.toml.
"""

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import asdict
from importlib.metadata import distribution
from pathlib import Path
from urllib.request import urlretrieve

from PIL import Image

from bench_training_matrix import ROOT, selected_scenarios, sha256, training_weight_hashes
from performance_data import write_csv, write_measurements
from prepare_training_benchmark_data import link_or_copy, main as prepare_data

TOOLS = ROOT / "tools"
CACHE = ROOT / "target/performance-comparison"
INPUTS = json.loads((TOOLS / "benchmark_inputs.json").read_text(encoding="utf-8"))
ARCHIVES = {"coco8": "detect-data", "coco8-seg": "segment-data", "imagenet10": "imagenet10-data"}


def release_asset(release, name, digest):
    cache = CACHE / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    for path in (cache / name, ROOT / "target" / name):
        if path.is_file() and sha256(path) == digest:
            return path
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        path = Path(directory) / name
        urlretrieve(f"https://github.com/ultralytics/assets/releases/download/{release}/{name}", path)
        if sha256(path) != digest:
            raise ValueError(f"official asset checksum mismatch for {name}")
        return path.replace(cache / name)


def prepare_inputs(directory, binary):
    source = directory / "datasets"
    weights = directory / "weights"
    images = directory / "images"
    packs = CACHE / "burnpacks" / sha256(binary)
    packs.mkdir(parents=True, exist_ok=True)
    weights.mkdir()
    images.mkdir()
    for release, assets in INPUTS.items():
        for name, digest in assets.items():
            path = release_asset(release, name, digest)
            if path.suffix == ".zip":
                with zipfile.ZipFile(path) as archive:
                    archive.extractall(source / ARCHIVES[path.stem])
                continue
            link_or_copy(path, weights / name)
            pack = packs / f"{digest}.bpk"
            if not pack.is_file():
                with tempfile.TemporaryDirectory(dir=packs) as work:
                    state = Path(work) / "state.pt"
                    built = Path(work) / "weights.bpk"
                    subprocess.run([sys.executable, TOOLS / "export_checkpoint_state.py", path, state], check=True)
                    subprocess.run([binary, "pack-weights", "--architecture", path.stem, "--state", state,
                                    "--output", built], check=True)
                    built.replace(pack)
            link_or_copy(pack, weights / (path.stem + ".bpk"))
    configs = distribution("ultralytics").locate_file("ultralytics/cfg/datasets")
    for name in ("coco8", "coco8-seg"):
        shutil.copyfile(configs / f"{name}.yaml", source / f"{name}-local.yaml")
    prepare_data(source, directory / "data")
    photos = sorted((source / "detect-data/coco8/images").glob("*/*.jpg"))
    if len(photos) != 8:
        raise ValueError("expected the eight COCO8 photos")
    for photo in photos:
        with Image.open(photo) as image:
            image.convert("RGB").save(images / (photo.stem + ".png"))


def validate(train, infer):
    rows, models = train["scenarios"], infer["models"]
    expected = selected_scenarios([], docs_matrix=True)
    train_models = {s.model for s in expected}
    expected_models = train_models | {"yolo26n-depth", "yolo26n-sem"}
    expected_scenarios = {s.id: asdict(s) for s in expected}
    if (train["failures"] or len(rows) != len(expected_scenarios)
            or {r["scenario"]["id"]: r["scenario"] for r in rows} != expected_scenarios
            or sorted(m["model"] for m in models) != sorted(expected_models)):
        raise ValueError("incomplete benchmark matrices")
    if (train["source"]["revision"] != infer["source"]["revision"]
            or train["source"]["checkout_cargo_lock_sha256"] != infer["source"]["cargo_lock_sha256"]
            or train["host"]["platform"] != infer["host"]["platform"]):
        raise ValueError("the two matrices were measured on different checkouts or hosts")
    gpu = (infer["host"].get("gpu") or "").split(",")[0]
    source = infer["source"]
    for entry in rows:
        for key in ("native", "ultralytics"):
            times = [trial["wall_seconds"] for trial in entry["trials"][key]]
            memory = entry["resource_trials"][key]
            if (len(times) != 2 or not all(t > 0 and math.isfinite(t) for t in times)
                    or statistics.median(times) != entry["summary"][key]["median_seconds"]
                    or len(memory) != 1 or not memory[0]["resources"]["process_tree"]["peak_rss_bytes"]):
                raise ValueError(f"incomplete training samples for {entry['scenario']['id']}")
        for trial in entry["trials"]["ultralytics"] + entry["resource_trials"]["ultralytics"]:
            trainer = trial["framework_metadata"]
            if (trainer["torch"] != source["torch"] or trainer["ultralytics"] != source["ultralytics"]
                    or (gpu and trainer["device"] != gpu)):
                raise ValueError("training and inference used different software or GPUs")
    count_differences = []
    for model in models:
        if model["weights_sha256"]["ultralytics"] != INPUTS["v8.4.0"][model["model"] + ".pt"]:
            raise ValueError(f"checkpoint mismatch for {model['model']}")
        if model["model"] in train_models:
            if "weights_sha256" in train:
                weights_match = train["weights_sha256"][model["model"]] == model["weights_sha256"]
            else:
                measured = train["inputs"]["burnpacks_sha256"]
                weights_match = measured[model["model"] + ".bpk"] == model["weights_sha256"]["native"]
            if not weights_match:
                raise ValueError(f"training and inference weights differ for {model['model']}")
        for key in ("native", "ultralytics"):
            trials = model["trials"][key]
            if len(trials) != 2 or not model["resources"][key]["process_tree"]["peak_rss_bytes"]:
                raise ValueError(f"incomplete inference samples for {model['model']}")
            for trial in trials:
                priming, measured = trial["priming_ms"], trial["measured_ms"]
                if (len(priming) != 8 or len(measured) != 16 or trial["imgsz"] != model["imgsz"]
                        or not all(0 < ms < math.inf for ms in [trial.get("load_ms", 0), *priming, *measured])):
                    raise ValueError(f"invalid inference samples for {model['model']}")
            if trials[0]["output_counts"] != trials[1]["output_counts"]:
                raise ValueError(f"inconsistent output counts for {model['model']}")
        if model["task"] in {"detect", "segment"}:
            native, ultra = (model["trials"][k][0]["output_counts"] for k in ("native", "ultralytics"))
            for image, m, u in zip(infer["inputs"], native, ultra, strict=True):
                if m != u:
                    count_differences.append(dict(model=model["model"], image=image["name"], native=m, ultralytics=u))
    return count_differences


def larger_training_section(measurements):
    host = measurements["hardware"]
    lines = [
        "### Larger datasets",
        "",
        f"Both frameworks trained on the same images with four workers on {host['gpu']} ({host['os']}). "
        "Warm epoch time averages epochs 2 and 3. Total time includes startup and checkpoints. "
        "Each column shows the median across runs. Peak RAM sums process working sets. "
        "Peak VRAM is dedicated GPU memory. Both were sampled every 120 ms.",
        "",
        "| Task · model | Training images | Input / batch | Framework | Warm epoch | 3 epochs | Peak RAM | Peak VRAM |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    tasks = {"classify": "Classification", "detect": "Detection", "segment": "Instance segmentation"}
    for row in measurements["featured_workloads"]:
        workload = [f"{tasks[row['task']]} · `{row['model']}`", f"{row['training_images']:,} {row['dataset']}",
                    f"{row['input_px']} px / {row['batch']}"]
        for framework, label in (("montgomery", "Montgomery"), ("ultralytics", "Ultralytics")):
            revision = measurements.get("featured_software", {}).get(framework, {}).get("revision")
            trials = [t for t in measurements["training_trials"] if t["comparison"] == "larger-datasets"
                      and (revision is None or t.get("training_revision", t.get("revision")) == revision)
                      and (t["framework"], t["model"], t["images"], t["batch"], t["input_px"], t["dataset"]) ==
                      (framework, row["model"], row["training_images"], row["batch"], row["input_px"], row["dataset"])]
            timing = [t for t in trials if t.get("measurement", "timing") == "timing"]
            values = [f"{statistics.median(t[key] for t in timing):.2f} s"
                      for key in ("warm_epoch_seconds", "wall_seconds")]
            for key in ("peak_rss_bytes", "peak_dedicated_vram_bytes"):
                samples = [t[key] for t in trials if t.get(key) is not None]
                if not samples or not all(peak > 0 for peak in samples):
                    raise ValueError(f"missing or invalid {key} for {label} {row['model']}")
                values.append(f"{statistics.median(samples) / 2**30:.2f} GiB")
            lines.append("| " + " | ".join([*workload, label, *values]) + " |")
    return "\n".join(lines)


def batch_inference_section(scaling):
    if "batch_inference" not in scaling:
        return ""
    rows = scaling["batch_inference"]["rows"]
    indexed = {(r["model"], r["batch"], r["framework"]): r for r in rows}
    lines = [
        "### Batch throughput",
        "",
        "Both frameworks processed the same eight predecoded 640 × 480 COCO val2017 photos and returned boxes and "
        "source-resolution masks for segmentation to CPU memory. Throughput uses the median of three warm passes. "
        "Peak memory includes startup.",
        "",
        "| Model | Batch | Montgomery img/s | Ultralytics img/s | Montgomery RAM / VRAM | Ultralytics RAM / VRAM |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, batch in sorted({(r["model"], r["batch"]) for r in rows}):
        pair = [indexed[model, batch, engine] for engine in ("montgomery", "ultralytics")]
        rate = [f"{r['images_per_second']:.1f}" for r in pair]
        memory = [f"{r['peak_rss_bytes'] / 2**30:.2f} / {r['peak_vram_bytes'] / 2**30:.2f} GiB" for r in pair]
        lines.append("| " + " | ".join([f"`{model}`", str(batch), *rate, *memory]) + " |")
    return "\n".join(lines) + "\n\n"


def cpu_latency_section(scaling):
    if "cpu_inference" not in scaling:
        return ""
    data = scaling["cpu_inference"]
    lines = [
        "### CPU inference", "",
        f"Batch 1 on {data['processor']}. Median of six warm predictions per model on the same three COCO8 photos.", "",
        "| Model | Montgomery (Burn Flex) | Ultralytics (PyTorch CPU) |",
        "| --- | ---: | ---: |",
    ]
    for model, runs in data["models"].items():
        medians = [statistics.median(runs[engine]["measured_ms"]) for engine in ("montgomery", "ultralytics")]
        lines.append(f"| `{model}` | {medians[0]:.2f} ms | {medians[1]:.2f} ms |")
    return "\n".join(lines) + "\n\n"


def publish(directory):
    train = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    infer = json.loads((directory / "inference.json").read_text(encoding="utf-8"))
    if "weights_sha256" not in train:
        train["weights_sha256"] = training_weight_hashes(directory / "weights", (r["scenario"]["model"] for r in train["scenarios"]))
    infer["object_count_differences"] = validate(train, infer)
    from plot_performance_comparison import comparison_charts

    rows, models = train["scenarios"], infer["models"]
    stage = directory / "report"
    assets = stage / "assets"
    infer_rows = comparison_charts(rows, models, assets)
    table = []
    for size, name in ((224, "classification"), (640, "detection / instance segmentation"),
                       (1280, "detection / instance segmentation")):
        pairs = [(r["summary"]["native"]["median_seconds"], r["summary"]["ultralytics"]["median_seconds"])
                 for r in rows if r["scenario"]["imgsz"] == size]
        native, ultra = map(statistics.mean, zip(*pairs))
        wins = sum(m < u for m, u in pairs)
        table.append(f"| {size} px {name} | {native:.2f} s | {ultra:.2f} s | {wins}/{len(pairs)} |")

    gpu = infer["host"].get("gpu") or "GPU"
    revision = train["source"]["revision"]
    measured_build = revision[:7] + ("+dirty" if train["source"]["dirty"] or infer["source"]["dirty"] else "")
    ultra = infer["source"]["ultralytics"]
    origin = infer["source"].get("ultralytics_origin") or {}
    ultra_commit = origin.get("vcs_info", {}).get("commit_id")
    ultra_url = (f"https://github.com/ultralytics/ultralytics/commit/{ultra_commit}"
                 if ultra_commit else f"https://pypi.org/project/ultralytics/{ultra}/")
    latency = sum(r["native"]["median"] < r["ultralytics"]["median"] for r in infer_rows)
    p95 = sum(r["native"]["p95"] < r["ultralytics"]["p95"] for r in infer_rows)
    counted = len(infer["inputs"]) * sum(m["task"] in {"detect", "segment"} for m in models)
    matched = counted - len(infer["object_count_differences"])
    scaling = json.loads((ROOT / "docs/performance-comparison.json").read_text(encoding="utf-8"))["scaling"]
    report = f"""# Montgomery vs Ultralytics

On GPU, Montgomery uses Burn with WGPU and Ultralytics uses PyTorch with CUDA. All workloads use FP32 tensors. The GPU charts use {gpu.split(",")[0]} ({infer["host"]["platform"].split("-")[0]}).

[Plot data (CSV)](performance-comparison.csv) · [Raw measurements (JSON)](performance-comparison.json). Each CSV row identifies the build used for that trial.

## Training

{larger_training_section(scaling)}

### Batch 2 on small datasets

Three epochs at batch 2 with four workers, including startup and resumable checkpoints. Each epoch uses 48 classification images or 32 detection/segmentation images, including repeats. The table averages the two-run median for each workload.

| Training workload | Montgomery | Ultralytics | Montgomery faster |
| --- | ---: | ---: | ---: |
{chr(10).join(table)}

![Montgomery vs Ultralytics training the same model on the same dataset and GPU at matching input and batch sizes. Bars show median seconds for three epochs. Whiskers span two runs.](assets/trial-repeatability.png)

![Peak RAM and dedicated VRAM in GiB for Montgomery vs Ultralytics across 21 matched training workloads on the same GPU.](assets/training-memory.png)

## Inference

{batch_inference_section(scaling)}### Single-image GPU latency

Batch 1 on eight predecoded COCO8 photos. Each framework timed 32 predictions per model through delivery to CPU memory. Montgomery had lower median latency on {latency}/14 models and lower p95 on {p95}/14. Object counts matched on {matched}/{counted} detection and instance segmentation model/image pairs.

![Montgomery vs Ultralytics predicting on the same images, one at a time, with matching models, input sizes and GPU. Median and p95 latency in milliseconds, load plus first prediction in seconds.](assets/inference-latency.png)

![Peak RAM and dedicated VRAM in GiB for Montgomery vs Ultralytics running the same 14 models on the same images and GPU.](assets/inference-memory.png)

Memory peaks in the charts come from separate runs sampled every 100 ms. Shared pages can count toward more than one process's RAM.

{cpu_latency_section(scaling)}Batch-2 training and batch-1 chart builds · [Montgomery `{measured_build}`](https://github.com/boquila/montgomery/commit/{revision}) · [Ultralytics `{ultra}`]({ultra_url})

Rerun batch-2 training and inference with `uv run --locked --project tools tools/benchmark_performance.py`.
"""
    tags = subprocess.check_output(["git", "tag", "--points-at", revision], cwd=ROOT, text=True).splitlines()
    train["host"]["gpu"] = infer["host"].get("gpu")
    train["inputs"] = {"ultralytics_release_assets_sha256": INPUTS, "burnpacks_sha256": {
        model + ".bpk": weights["native"] for model, weights in train.pop("weights_sha256").items()
    }}
    train["source"]["native_binary"] = train["source"]["native_binary"].replace("\\", "/").rsplit("/", 1)[-1]
    train["source"]["runtime_tree"] = infer["source"]["runtime_tree"]
    train["source"]["cubecl_environment"] = infer["source"]["cubecl_environment"]
    for result in (train, infer):
        result["source"]["tags"] = tags
        result["source"]["uv_lock_sha256"] = infer["source"]["uv_lock_sha256"]
        result["source"]["ultralytics_origin"] = infer["source"]["ultralytics_origin"]
        result["source"]["build_features"] = ["training"]
    raw = stage / "performance-comparison.json"
    csv = stage / "performance-comparison.csv"
    data = {"training": train, "inference": infer, "scaling": scaling}
    write_measurements(raw, data)
    write_csv(csv, data)
    document = stage / "performance-comparison.MD"
    document.write_text(report, encoding="utf-8")
    charts = ("trial-repeatability.png", "training-memory.png", "inference-latency.png", "inference-memory.png")
    outputs = [raw, csv, *(assets / name for name in charts)]
    if not all(path.is_file() for path in outputs):
        raise ValueError("the report is missing a measured chart or results file")
    for file in [*outputs, document]:
        target = ROOT / "docs" / file.relative_to(stage)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as copy:
            temporary = Path(copy.name)
        try:
            shutil.copyfile(file, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, help="publish a completed pair of matrices without rerunning the GPU")
    args = parser.parse_args()
    if args.from_run:
        publish(args.from_run.resolve())
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=CACHE))
    print(f"Benchmark outputs: {directory}", flush=True)
    config = CACHE / "cargo.local.toml"
    cargo = ["cargo", "--config", str(config)] if config.is_file() else ["cargo"]
    subprocess.run([*cargo, "build", "--locked", "--release", "-j", "2", "--features", "training",
                    "--bin", "montgomery", "--example", "bench_dense_predict"], cwd=ROOT, check=True)
    metadata = subprocess.check_output([*cargo, "metadata", "--locked", "--format-version", "1", "--no-deps"], cwd=ROOT)
    release = Path(json.loads(metadata)["target_directory"]) / "release"
    suffix = ".exe" if os.name == "nt" else ""
    binary = release / ("montgomery" + suffix)
    prepare_inputs(directory, binary)
    subprocess.run([sys.executable, TOOLS / "bench_inference_matrix.py", "--native-binary",
                    release / "examples" / ("bench_dense_predict" + suffix), "--images", directory / "images",
                    "--weights", directory / "weights", "--output", directory / "inference.json"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, TOOLS / "bench_training_matrix.py", "--native-binary", binary,
                    "--docs-matrix", "--inputs", directory, "--repeats", "2", "--segmentation-repeats", "2",
                    "--output", directory / "training.json"], cwd=ROOT, check=True)
    publish(directory)


if __name__ == "__main__":
    main()
