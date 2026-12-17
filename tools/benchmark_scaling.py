"""Measure every scaling table in the performance report using the release CLI."""

import csv
import json
import math
import platform
import statistics
import subprocess
import sys

from bench_inference_matrix import observe
from bench_training_matrix import ROOT, Scenario, command_for, find_native_run, read_curve, run_observed, sha256

ENGINES = ("montgomery", "ultralytics")
CLASSIFIER = "yolo26n-cls"
FEATURED = (("classify", CLASSIFIER, 9440, 128), ("detect", "yolo26n", 2048, 32),
            ("segment", "yolo26n-seg", 512, 16))
# Only the three-epoch comparison varies batch size. Accuracy runs keep the original schedule.
BATCH_SIZES = {"classify": (16, 32, 128), "detect": (8, 16, 32), "segment": (2, 4, 16)}
BATCH_COMPARISON = tuple(
    (task, model, images, batch)
    for task, model, images, _ in FEATURED
    for batch in BATCH_SIZES[task]
)
SCALING = (("classify", CLASSIFIER, 320, 32), ("classify", CLASSIFIER, 9440, 32),
           ("classify", CLASSIFIER, 9440, 2), ("detect", "yolo26n", 512, 4), ("segment", "yolo26n-seg", 512, 4),
           ("detect", "yolo26n", 64, 4), ("segment", "yolo26n-seg", 64, 4))
CPU_MODELS = ("yolov8n", "yolo26n", "yolo26n-cls")
BASE_LEARNING_RATE = 0.001
FINE_TUNING_RATE = 0.0001
VRAM_UNAVAILABLE = "Per-process GPU memory counters were unavailable. A dash indicates missing VRAM data."


def read(path):
    return json.loads(path.read_bytes())


def evaluate_weights(binary, weights, model, data, result_file, images=192):
    metrics = json.loads(subprocess.check_output([binary, "val", "--model", weights, "--data", data, "--json"]))
    result_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    values = {"heldout_box_map50_95": metrics["box_metrics"]["map_50_95"]}
    if model.endswith("-seg"):
        values["heldout_mask_map50_95"] = metrics["mask_metrics"]["map_50_95"]
    if metrics["images"] != images or not all(0 <= v <= 1 for v in values.values()):
        raise ValueError(f"invalid held-out results for {model} in {result_file}")
    return dict(heldout_images=metrics["images"], **values)


def pretrained_accuracy(binary, weights, data, output):
    return {model: dict(weights_sha256=sha256(weights / f"{model}.bpk"), **evaluate_weights(
        binary, weights / f"{model}.bpk", model, data, output / f"pretrained-{model}.json"))
        for _, model, _, _ in FEATURED[1:]}


def evaluate_checkpoint(binary, run, engine, model, data, output):
    weights = output / "ema.bpk"
    if engine == "montgomery":
        args = ["export-checkpoint", "--checkpoint", run / "checkpoints/last", "--output", weights]
    else:
        state = output / "ema.pt"
        digest = output / "ema.sha256"
        subprocess.run([sys.executable, ROOT / "tools/export_checkpoint_state.py", run / "weights/last.pt", state,
                        "--state-sha256", digest],
                       check=True)
        args = ["pack-weights", "--architecture", model, "--state", state, "--output", weights]
    subprocess.run([binary, *args], check=True)
    values = evaluate_weights(binary, weights, model, data, output / "validation.json")
    values["ema_burnpack_sha256"] = sha256(weights)
    if engine == "ultralytics":
        values["ema_state_sha256"] = digest.read_text(encoding="ascii").strip()
    return values


def training_trial(directory, binary, scaling_data, software, series, workload, group, engine, repeat, seed=0,
                   evaluator=None, learning_rate=None):
    task, model, images, batch = workload
    epochs = 12 if group in ("twelve-epochs", "accuracy-seeds", "fine-tuning") else 3
    side = 224 if task == "classify" else 640
    label = f"{group}-{engine}-{model}-{images}-b{batch}-{repeat}"
    project = directory / "scaling-runs" / label
    project.mkdir(parents=True)
    native = engine == "montgomery"
    key = "native" if native else engine
    weights = directory / "weights" / (model + (".bpk" if native else ".pt"))
    data = (scaling_data / (f"photos-{images}.yaml" if native else f"photos-{images}") if task == "classify"
            else scaling_data / f"coco-{images}/data.yaml")
    spec = Scenario(label, group, model, task, side, batch, epochs)
    cmd = command_for(key, spec, project, "training", binary=binary, weights=weights, data=data, seed=seed)
    if learning_rate is not None:
        cmd += ["--learning-rate", str(learning_rate)]
    print(label, flush=True)
    ends = []
    proc, wall, resources = run_observed(cmd, 0.12, epoch_ends=ends if native else None)
    (project / "command.json").write_text(json.dumps(cmd), encoding="utf-8")
    (project / "training.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    proc.check_returncode()
    run = find_native_run(proc.stdout) if native else project / "training"
    results = run / "results.csv"
    loss, _ = read_curve(results, key, task, epochs)
    if native:
        manifest = read(run / "dataset.json")
        initial_lr = read(run / "config.resolved.json")["initial_lr"]
        if len(manifest["train_images"]) != images or read(run / "environment.json")["tensor_storage"] != "f32":
            raise ValueError(f"unexpected native training data or precision in {run}")
    else:
        with results.open(encoding="utf-8", newline="") as stream:
            ends = [float(row["time"]) for row in csv.DictReader(stream)]
        meta = read(run / "benchmark.json")
        initial_lr = meta["initial_lr"]
        expected = dict(epochs=epochs, batch=batch, imgsz=side, seed=seed, amp=False, validation=False, workers=4,
                        torch=software[engine]["torch"], ultralytics=software[engine]["version"],
                        cudnn_conv_fp32_precision=software[engine]["cudnn_conv_fp32_precision"])
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Ultralytics settings differ from the paired workload in {run}")
    durations = [end - start for end, start in zip(ends, [0, *ends[:-1]], strict=True)]
    if initial_lr != (learning_rate if learning_rate is not None else BASE_LEARNING_RATE):
        raise ValueError(f"unexpected initial learning rate in {run}")
    if len(durations) != epochs or not all(0 < t < math.inf for t in durations):
        raise ValueError(f"missing or invalid epoch times in {run}")
    warm = statistics.mean(durations[1:])
    record = dict(run_id=f"{series}/{label}", series=series, comparison=group, framework=engine,
                  revision=software[engine]["revision"], task=task, model=model,
                  dataset="Imagenette" if task == "classify" else "COCO val2017", images=images, input_px=side,
                  batch=batch, workers=4, seed=seed, epochs=epochs, initial_lr=initial_lr,
                  weights_sha256=sha256(weights), train_losses=loss,
                  wall_seconds=wall, warm_epoch_seconds=warm, warm_images_per_second=images / warm,
                  peak_rss_bytes=resources["process_tree"]["peak_rss_bytes"],
                  peak_dedicated_vram_bytes=resources["gpu"]["peak_dedicated_bytes"])
    if native:
        record.update(binary_sha256=software[engine]["binary_sha256"], dataset_fingerprint=manifest["fingerprint"])
    if epochs == 12:
        record["epoch_seconds"] = durations
        record.update(evaluate_checkpoint(evaluator or binary, run, engine, model, scaling_data / "coco-192/data.yaml", project))
    else:
        record["epoch_2_3_seconds"] = durations[1:]
    (project / "trial.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    return record


def confirm_fine_tuning(directory, evaluator, data, checkpoints):
    results = []
    for (model, framework, rate), checkpoint in checkpoints.items():
        metrics = evaluate_weights(evaluator, checkpoint, model, data / "coco-384/data.yaml",
                                   directory / f"confirm-{model}-{framework}-{rate}.json", images=384)
        results.append(dict(model=model, framework=framework, initial_lr=rate,
                            checkpoint_sha256=sha256(checkpoint), **metrics))
    return results


def validate_classifiers(directory, binary, data, trials):
    """Score each timed classifier's last EMA after all throughput measurements finish."""
    from ultralytics import YOLO

    for t in trials:
        if t["task"] != "classify" or t["comparison"] != "larger-datasets":
            continue
        project = directory / "scaling-runs" / t["run_id"].split("/")[-1]
        dataset = data / f"photos-{t['images']}"
        if t["framework"] == "montgomery":
            run = find_native_run((project / "training.log").read_text(encoding="utf-8"))
            checkpoint = run / "checkpoints/last"
            score = json.loads(subprocess.check_output([binary, "val", "--checkpoint", checkpoint, "--json"]))
            images, top1, top5 = score["images"], score["top1_accuracy"], score["top5_accuracy"]
            digest = sha256(checkpoint / "ema.bin")
        else:
            checkpoint = project / "training/weights/last.pt"
            model = YOLO(checkpoint)
            classes = sorted(p.name for p in (dataset / "val").iterdir() if p.is_dir())
            # The public names property translates ImageNet synsets into display names.
            if [model.model.names[i] for i in range(len(model.model.names))] != classes:
                raise ValueError(f"classifier label order differs from {dataset}")
            score = model.val(data=str(dataset), split="val", imgsz=t["input_px"], device=0, half=False,
                              workers=0, plots=False, verbose=False, project=str(project), name="validation")
            images = int(score.confusion_matrix.matrix.sum())
            top1, top5 = float(score.top1), float(score.top5)
            digest = sha256(checkpoint)
        if images != 200 or not 0 <= top1 <= top5 <= 1:
            raise ValueError(f"invalid classifier validation for {t['run_id']}")
        t.update(heldout_images=images, heldout_top1=top1, heldout_top5=top5, validation_checkpoint_sha256=digest)


def fine_tuning_experiment(directory, binary, data, software, series, controls, evaluator=None):
    checkpoints = {(model, "pretrained", None): directory / "weights" / (model + ".bpk")
                   for _, model, _, _ in FEATURED[1:]}
    checkpoints.update({(model, engine, BASE_LEARNING_RATE): weights for (model, engine), weights in controls.items()})
    trials = []
    for work in FEATURED[1:]:
        for engine in ENGINES:
            row = training_trial(directory, binary, data, software, series, work, "fine-tuning", engine, 1,
                                 evaluator=evaluator, learning_rate=FINE_TUNING_RATE)
            trials.append(row)
            checkpoints[work[1], engine, row["initial_lr"]] = directory / "scaling-runs" / row["run_id"].split("/")[-1] / "ema.bpk"
    return dict(trials=trials, confirmation=confirm_fine_tuning(directory, evaluator or binary, data, checkpoints))


def inference_tables(directory, example, data, scaling, inference):
    source = inference["source"]
    software = {"montgomery": dict(revision=source["revision"], binary_sha256=sha256(example),
                                   example_sha256=source["rust_harness_sha256"]),
                "ultralytics": dict(scaling["featured_software"]["ultralytics"])}
    batch = scaling["batch_inference"]
    cpu = scaling["cpu_inference"]
    batch.pop("vram_unavailable", None)
    if check := batch.pop("batch1_vs_4_output_check", None):
        batch["historical_output_check"] = dict(revision=batch["software"]["montgomery"]["revision"], associations=check)
    for profile in (cpu, batch):
        profile.update(software=software, recorded_utc=inference["created_utc"])
    for old in ("rustc", "driver"):
        batch.pop(old, None)
    batch["rows"] = []
    photos = [data / "batch-images" / (p["image_id"] + ".png") for p in batch["inputs"]]
    if [sha256(p) for p in photos] != [p["png_sha256"] for p in batch["inputs"]]:
        raise ValueError("batched inference input hashes differ")
    cpu["inputs"] = [{k: p[k] for k in ("name", "sha256")} for p in inference["inputs"][:3]]
    cpu["processor"] = scaling["hardware"]["cpu"]
    cpu["models"] = {model: {} for model in CPU_MODELS}
    for engine in ENGINES:
        native = engine == "montgomery"
        prefix = [str(example)] if native else [sys.executable, str(ROOT / "tools/bench_dense_predict.py")]
        for model in ("yolo26n", "yolo26n-seg"):
            weights = directory / "weights" / (model + (".bpk" if native else ".pt"))
            for size in (1, 4):
                cmd = [*prefix, "--batch", str(size), str(weights), "-", *map(str, photos)]
                proc, _, resources = run_observed(cmd, 0.12)
                proc.check_returncode()
                result = json.loads(proc.stdout.splitlines()[-1])
                times = result["pass_ms"]
                if (result["images"] != len(photos) or result["batch"] != size or len(times) != 3
                        or len(result["output_counts"]) != len(photos) or not all(0 < t < math.inf for t in times)
                        or not math.isclose(result["images_per_second"], 1000 * len(photos) / statistics.median(times))):
                    raise ValueError(f"invalid batched inference result for {model}")
                batch["rows"].append(dict(framework=engine, model=model, batch=size, source_images=len(photos),
                    input=[480, 640], images_per_second=result["images_per_second"], pass_ms=times,
                    median_ms_per_image=statistics.median(times) / len(photos), warmup_ms=result["warmup_ms"],
                    counts=result["output_counts"], weights=weights.name, weights_sha256=sha256(weights),
                    peak_rss_bytes=resources["process_tree"]["peak_rss_bytes"],
                    peak_vram_bytes=resources["gpu"]["peak_dedicated_bytes"]))
        for model in cpu["models"]:
            weights = directory / "weights" / (model + (".bpk" if native else ".pt"))
            images = [directory / "images" / p["name"] for p in cpu["inputs"]]
            size = 224 if model.endswith("-cls") else 640
            pixels = [w * h for w, h in (p["size"] for p in inference["inputs"][:3])]
            sample = observe([*prefix, "--cpu", str(weights), "-", *map(str, images)], pixels,
                             "classify" if size == 224 else "detect", size, env={"RAYON_NUM_THREADS": "8"})
            cpu["models"][model][engine] = dict(input_px=size, weights_sha256=sha256(weights),
                                                measured_ms=sample["measured_ms"], output_counts=sample["output_counts"])
    if all(r["peak_vram_bytes"] is None for r in batch["rows"]):
        batch["vram_unavailable"] = VRAM_UNAVAILABLE


def measure(directory, binary, example, data, scaling):
    # Keep prior trials in the archive when replacing the three-epoch comparison.
    if previous := scaling.pop("paired_training", None):
        for trial in previous["training_trials"]:
            scaling["training_trials"].append(dict(trial, gpu=previous["hardware"]["gpu"]))
    scaling.pop("vram_unavailable", None)
    inference = read(directory / "inference.json")
    train = read(directory / "training.json")
    source = inference["source"]
    revision = source["revision"]
    series = f"{revision[:7]}-{directory.name}"
    gpu = inference["host"]["gpu"].split(",")[0]
    # Historical rows retain the GPU on which they were measured if this run uses another machine.
    for table in ("training_trials", "inference_trials", "inference_memory_trials"):
        for row in scaling[table]:
            row.setdefault("gpu", scaling["hardware"]["gpu"])
    scaling["hardware"] = dict(os=platform.system(), cpu=platform.processor() or platform.machine(), gpu=gpu)
    software = dict(montgomery=dict(backend="Burn/WGPU", revision=revision, binary_sha256=sha256(binary)),
                    ultralytics=dict(backend="PyTorch/CUDA", revision=source["ultralytics_origin"]["vcs_info"]["commit_id"],
                        version=source["ultralytics"], torch=source["torch"], cudnn_conv_fp32_precision=
                        train["scenarios"][0]["trials"]["ultralytics"][0]["framework_metadata"]["cudnn_conv_fp32_precision"]))
    scaling.update(featured_software=software, featured_training_series=series)
    scaling["pretrained_accuracy"] = pretrained_accuracy(binary, directory / "weights", data / "coco-192/data.yaml", directory)
    trials = []
    other = [work for work in SCALING if work not in BATCH_COMPARISON]
    for group, workloads, repeats in (("larger-datasets", BATCH_COMPARISON, 3), ("twelve-epochs", FEATURED[1:], 1),
                                      ("pr-scaling", other, 1), ("accuracy-seeds", FEATURED[1:], 2)):
        for workload in workloads:
            if group == "larger-datasets":
                for engine in ENGINES:
                    training_trial(directory, binary, data, software, series, workload, "prime", engine, 1)
            for repeat in range(1, repeats + 1):
                for engine in ENGINES if repeat % 2 else reversed(ENGINES):
                    trials.append(training_trial(directory, binary, data, software, series, workload, group, engine, repeat,
                                                 seed=repeat if group == "accuracy-seeds" else 0))
    scaling["featured_workloads"] = []
    for task, model, images, batch in BATCH_COMPARISON:
        pair = [r for r in trials if r["comparison"] == "larger-datasets"
                and (r["model"], r["images"], r["batch"]) == (model, images, batch)]
        native = next(r for r in pair if r["framework"] == "montgomery")
        scaling["featured_workloads"].append(dict(task=task, model=model, training_images=images, batch=batch,
            dataset=native["dataset"], input_px=native["input_px"], dataset_fingerprint=native["dataset_fingerprint"],
            weights_sha256={r["framework"]: r["weights_sha256"] for r in pair}))
    scaling["training_trials"].extend(trials)
    if all(t["peak_dedicated_vram_bytes"] is None for t in trials if t["comparison"] == "larger-datasets"):
        scaling["vram_unavailable"] = VRAM_UNAVAILABLE
    controls = {(t["model"], t["framework"]): directory / "scaling-runs" / t["run_id"].split("/")[-1] / "ema.bpk"
                for t in trials if t["comparison"] == "twelve-epochs"}
    scaling["fine_tuning"] = fine_tuning_experiment(directory, binary, data, software, series, controls)
    scaling["methods"]["warm_epoch_seconds"] = "Mean of epochs 2–3 for three-epoch trials and epochs 2–12 for twelve-epoch trials."
    scaling["methods"]["larger_dataset_memory"] = "The featured timings include process-tree memory sampling every 120 ms."
    scaling["methods"]["twelve_epoch_validation"] = dict(images=192, split="disjoint COCO val2017",
        weights="final EMA", evaluator="Montgomery", revision=revision, binary_sha256=sha256(binary), iou="0.50:0.95")
    inference_tables(directory, example, data, scaling, inference)
    validate_classifiers(directory, binary, data, trials)
    (directory / "scaling.json").write_text(json.dumps(scaling, allow_nan=False), encoding="utf-8")
