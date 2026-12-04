"""Build, check correctness, measure training and inference, and publish the comparison.

    uv run --locked --project tools tools/benchmark_performance.py

Runs, downloads and optional cargo.local.toml live under .montgomery-local/performance-comparison.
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
from collections import Counter
from dataclasses import asdict
from importlib.metadata import distribution
from pathlib import Path
from urllib.request import urlretrieve

from filelock import FileLock
from PIL import Image

import benchmark_correctness
import benchmark_scaling
import prepare_scaling_data
from bench_training_matrix import ROOT, selected_scenarios, sha256, training_weight_hashes
from performance_data import larger_training_rows, write_csv, write_measurements
from prepare_training_benchmark_data import link_or_copy, main as prepare_data

TOOLS = ROOT / "tools"
CACHE = ROOT / ".montgomery-local/performance-comparison"
INPUTS = json.loads((TOOLS / "benchmark_inputs.json").read_text(encoding="utf-8"))
ARCHIVES = {"coco8": "detect-data", "coco8-seg": "segment-data", "imagenet10": "imagenet10-data"}


def cached_asset(url, name, digest):
    cache = CACHE / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    for path in (cache / name, ROOT / "target" / name):
        if path.is_file() and sha256(path) == digest:
            return path
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        path = Path(directory) / name
        urlretrieve(url, path)
        if sha256(path) != digest:
            raise ValueError(f"official asset checksum mismatch for {name}")
        return path.replace(cache / name)


def release_asset(release, name, digest):
    return cached_asset(f"https://github.com/ultralytics/assets/releases/download/{release}/{name}", name, digest)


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
    convolution_precisions = set()
    for entry in rows:
        for key in ("native", "ultralytics"):
            times = [trial["wall_seconds"] for trial in entry["trials"][key]]
            memory = entry["resource_trials"][key]
            if (len(times) != 2 or not all(t > 0 and math.isfinite(t) for t in times)
                    or statistics.median(times) != entry["summary"][key]["median_seconds"]
                    or len(memory) != 1 or not memory[0]["resources"]["process_tree"]["peak_rss_bytes"]):
                raise ValueError(f"incomplete training samples for {entry['scenario']['id']}")
        for trial in [entry["prime"]["native"], *entry["trials"]["native"], *entry["resource_trials"]["native"]]:
            meta = trial["framework_metadata"]
            if (meta["tensor_storage"] != "f32" or meta["backend"] != "burn-wgpu"
                    or (gpu and meta["adapter"].split(" (")[0] != gpu)):
                raise ValueError("the Montgomery trainer used a different GPU or tensor precision")
        for trial in [entry["prime"]["ultralytics"], *entry["trials"]["ultralytics"], *entry["resource_trials"]["ultralytics"]]:
            trainer = trial["framework_metadata"]
            if (trainer["torch"] != source["torch"] or trainer["ultralytics"] != source["ultralytics"]
                    or (gpu and trainer["device"] != gpu)):
                raise ValueError("training and inference used different software or GPUs")
            spec = entry["scenario"]
            if any(trainer[k] != v for k, v in dict(batch=spec["batch"], imgsz=spec["imgsz"], epochs=spec["epochs"],
                       task=spec["task"], workers=train["methodology"]["workers"], seed=train["methodology"]["seed"],
                       validation=False, checkpoints_remain_resumable=True).items()):
                raise ValueError(f"unmatched training settings in {spec['id']}")
            convolution_precisions.add(trainer.get("cudnn_conv_fp32_precision"))
            if trainer.get("amp") is not False or len(convolution_precisions) != 1:
                raise ValueError("training trials used different precision settings")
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
            counts = trials[0]["output_counts"]
            if (len(counts) != len(infer["inputs"]) or any(type(n) is not int or n < 0 for n in counts)
                    or (model["task"] == "classify" and counts != [5] * len(counts))
                    or (model["task"] in ("depth", "semantic") and
                        counts != [math.prod(photo["size"]) for photo in infer["inputs"]])):
                raise ValueError(f"invalid output shapes for {model['model']}")
        if model["task"] in {"detect", "segment"}:
            native, ultra = (model["trials"][k][0]["output_counts"] for k in ("native", "ultralytics"))
            for image, m, u in zip(infer["inputs"], native, ultra, strict=True):
                if m != u:
                    count_differences.append(dict(model=model["model"], image=image["name"], native=m, ultralytics=u))
    return count_differences


def larger_training_section(measurements):
    host = measurements["hardware"]
    rows = list(larger_training_rows(measurements))
    runs = {row[key]["timing_runs"] for row in rows for key in ("native", "ultralytics")}
    count = next(iter(runs)) if len(runs) == 1 else None
    counts = (f"Each framework ran each workload {count} times. " if count and count > 1 else "")
    lines = [
        "### Larger datasets",
        "",
        f"Both frameworks trained on the same images with four workers on {host['gpu']} ({host['os']}). "
        "Warm epoch time averages epochs 2 and 3. Total time includes startup and checkpoints. "
        f"{counts}Each column shows the median across runs. Peak RAM sums process working sets. "
        "Peak VRAM is dedicated GPU memory. Both were sampled every 120 ms. "
        "The GPU had already run these workloads. First-use shader compilation can add to startup time.",
        "",
        "| Task · model | Training images | Input / batch | Framework | Warm epoch | Images/s | 3 epochs | Peak RAM | Peak VRAM |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    tasks = {"classify": "Classification", "detect": "Detection", "segment": "Instance segmentation"}
    for row in rows:
        workload = [f"{tasks[row['task']]} · `{row['model']}`", f"{row['training_images']:,} {row['dataset']}",
                    f"{row['input_px']} px / {row['batch']}"]
        for key, label in (("native", "Montgomery"), ("ultralytics", "Ultralytics")):
            metrics = row[key]
            values = [f"{metrics['warm_epoch_seconds']:.2f} s",
                      f"{row['training_images'] / metrics['warm_epoch_seconds']:.1f}", f"{metrics['wall_seconds']:.2f} s",
                      f"{metrics['ram']:.2f} GiB", f"{metrics['vram']:.2f} GiB"]
            lines.append("| " + " | ".join([*workload, label, *values]) + " |")
    lines.extend([
        "",
        "![Warm epoch and three-epoch training times for Montgomery and Ultralytics on matched Imagenette and COCO "
        "workloads.](assets/larger-training-time.png)",
        "",
        "![Peak RAM and dedicated VRAM for Montgomery and Ultralytics on the same larger training "
        "workloads.](assets/larger-training-memory.png)",
    ])
    return "\n".join(lines)


def classifier_accuracy_section(scaling):
    task, model, images, batch = benchmark_scaling.FEATURED[0]
    rows = [t for t in scaling["training_trials"] if t.get("series") == scaling["featured_training_series"]
            and t["comparison"] == "larger-datasets" and (t["task"], t["model"], t["images"], t["batch"]) ==
            (task, model, images, batch)]
    scores = []
    for engine in benchmark_scaling.ENGINES:
        runs = [r for r in rows if r["framework"] == engine]
        if len(runs) != 3 or any(r["heldout_images"] != 200 or not 0 <= r["heldout_top1"] <= r["heldout_top5"] <= 1
                                or len(r["validation_checkpoint_sha256"]) != 64 for r in runs):
            raise ValueError(f"incomplete held-out classification results for {model} with {engine}")
        scores.append(tuple(statistics.median(r[k] for r in runs) * 100 for k in ("heldout_top1", "heldout_top5")))
    (m1, m5), (u1, u5) = scores
    return (f"After three epochs, `{model}` reached {m1:.1f}% top-1 and {m5:.1f}% top-5 accuracy in Montgomery "
            f"versus {u1:.1f}% and {u5:.1f}% in Ultralytics. Each framework used its own validator to score its final "
            "EMA checkpoint on the same 200 held-out Imagenette photos. Values are medians across the three timed runs. "
            "Validation ran separately from timing.")


def extended_training_section(scaling):
    series = scaling.get("featured_training_series")
    trials = [t for t in scaling["training_trials"] if t["comparison"] == "twelve-epochs" and t.get("series") == series]
    if not trials:
        return ""
    expected = {(w["model"], engine) for w in scaling["featured_workloads"] if w["task"] in {"detect", "segment"}
                for engine in ("montgomery", "ultralytics")}
    if len(trials) != len(expected) or {(t["model"], t["framework"]) for t in trials} != expected:
        raise ValueError("incomplete twelve-epoch training comparison")
    lines = [
        "### Twelve epochs on COCO",
        "",
        "The detector and instance segmenter also trained for 12 epochs at the same image counts and batch sizes. "
        "Mosaic augmentation ran for the first two epochs. Wall time includes startup and resumable checkpoints. "
        "After training, the same Montgomery evaluator scored both frameworks’ EMA weights on 192 disjoint COCO "
        "photos. Each row represents one run at seed 0 and initial learning rate 0.001. "
        "Accuracy is mAP averaged over IoU thresholds 0.50–0.95, expressed on a 0–100 scale.",
        "",
        "| Model | Framework | Epoch 2 with mosaic | 12 epochs | Box mAP | Mask mAP |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for trial in sorted(trials, key=lambda t: (t["model"], t["framework"])):
        engine = {"montgomery": "Montgomery", "ultralytics": "Ultralytics"}[trial["framework"]]
        mask = f"{100 * trial['heldout_mask_map50_95']:.2f}" if trial["task"] == "segment" else "—"
        lines.append(f"| `{trial['model']}` | {engine} | {trial['epoch_seconds'][1]:.2f} s | "
                     f"{trial['wall_seconds']:.2f} s | {100 * trial['heldout_box_map50_95']:.2f} | {mask} |")
    return "\n".join(lines) + "\n\n"


def paired_accuracy_section(scaling):
    rows = [r for r in scaling["training_trials"] if r.get("series") == scaling["featured_training_series"]
            and r["comparison"] in ("twelve-epochs", "accuracy-seeds")]
    indices = {(r["task"], r["framework"], r["seed"]): r for r in rows}
    expected = {(task, engine, seed) for task in ("detect", "segment")
                for engine in benchmark_scaling.ENGINES for seed in range(3)}
    if len(rows) != len(expected) or indices.keys() != expected:
        raise ValueError("the accuracy comparison requires paired seeds 0, 1, and 2 for both tasks")
    lines = ["### Held-out accuracy across three seeds", "",
             "Both trainers started from the same pretrained weights at learning rate 0.001 for each seed. The same evaluator scored "
             "all 12 final checkpoints against the annotated boxes and instance masks on 192 held-out images. "
             "The pretrained column gives the starting score. Paired cells give Montgomery / Ultralytics "
             "mAP50–95 on a 0–100 scale. Higher is better.", "",
             "| Output | Pretrained | Seed 0 | Seed 1 | Seed 2 | Mean |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for task, metric, name in (("detect", "box", "Detector boxes"), ("segment", "box", "Segmenter boxes"),
                               ("segment", "mask", "Instance masks")):
        values = []
        for seed in range(3):
            pair = []
            for framework in benchmark_scaling.ENGINES:
                r = indices[task, framework, seed]
                score = r[f"heldout_{metric}_map50_95"]
                if r["epochs"] != 12 or r["heldout_images"] != 192 or not 0 <= score <= 1:
                    raise ValueError(f"invalid held-out {metric} score for {r['run_id']}")
                pair.append(score)
            values.append(pair)
        values.append([statistics.mean(v) for v in zip(*values)])
        cells = [f"{100 * m:.2f} / {100 * u:.2f}" for m, u in values]
        start = scaling["pretrained_accuracy"][indices[task, "montgomery", 0]["model"]][f"heldout_{metric}_map50_95"]
        lines.append("| " + " | ".join([name, f"{100 * start:.2f}", *cells]) + " |")
    identical = [task for task in ("detect", "segment")
                 if len({indices[task, "ultralytics", seed]["ema_state_sha256"] for seed in range(3)}) == 1]
    if identical:
        tasks = " and ".join({"detect": "detection", "segment": "instance segmentation"}[task] for task in identical)
        lines += ["", f"For {tasks}, all three Ultralytics processes produced identical final EMA tensor values. "
                  "Its pinned data loader seeds the sampling generator from the process rank. "
                  "The repeated scores therefore describe one distinct trained checkpoint per task. "
                  "[Ultralytics data loader](https://github.com/ultralytics/ultralytics/blob/461196cf09175b64c9b9bd8babebf081c0540520/ultralytics/data/build.py#L365)."]
    return "\n".join(lines) + "\n\n"


def fine_tuning_section(scaling):
    results = scaling["fine_tuning"]
    engines = benchmark_scaling.ENGINES
    base, lower = benchmark_scaling.BASE_LEARNING_RATE, benchmark_scaling.FINE_TUNING_RATE
    controls = {(t["model"], t["framework"]): t for t in scaling["training_trials"]
                if t.get("series") == scaling["featured_training_series"] and t["comparison"] == "twelve-epochs"}
    low_rate = {(t["model"], t["framework"]): t for t in results["trials"]}
    if len(results["trials"]) != 4 or low_rate.keys() != controls.keys():
        raise ValueError("the fine-tuning comparison requires both trainers and tasks")
    scores = {(r["model"], r["framework"], r["initial_lr"]): r for r in results["confirmation"]}
    expected = {}
    for (model, framework), reference in controls.items():
        alternative = low_rate[model, framework]
        if (reference["initial_lr"] != base or alternative["initial_lr"] != lower or alternative["seed"] != 0 or reference["seed"] != 0
                or alternative["heldout_images"] != 192 or alternative["epochs"] != 12
                or any(alternative[k] != reference[k] for k in ("images", "batch", "input_px", "workers", "weights_sha256"))):
            raise ValueError("the fine-tuning trials must have matching workloads and the specified learning rates")
        expected[model, framework, base] = reference["ema_burnpack_sha256"]
        expected[model, framework, lower] = alternative["ema_burnpack_sha256"]
        expected[model, "pretrained", None] = scaling["pretrained_accuracy"][model]["weights_sha256"]
    if (len(results["confirmation"]) != len(expected) or scores.keys() != expected.keys()
            or any(scores[k]["checkpoint_sha256"] != digest or scores[k]["heldout_images"] != 384 for k, digest in expected.items())):
        raise ValueError("the confirmation set requires the same ten checkpoints scored on all 384 images")
    lines = ["### Fine-tuning accuracy on 384 held-out images", "",
             "We chose one lower initial learning rate before scoring a fresh set of 384 COCO val2017 photos. "
             "These photos were excluded from training, the in-training validation split and the 192-image evaluation. "
             "Both trainers used seed 0, the same starting weights and 12 epochs for each rate. "
             "Detection used 2,048 training images and instance segmentation used 512. "
             "The same Montgomery evaluator scored all ten checkpoints. mAP50–95 measures how well predictions find and "
             "localize labeled objects over ten overlap thresholds. Scores range from 0 to 100. Higher is better.", "",
             f"| Output | Pretrained | Montgomery {base} | Ultralytics {base} | Montgomery {lower} | Ultralytics {lower} |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    changes = []
    starting_weights_lead = True
    for name, model, metric in (("Detector boxes", "yolo26n", "box"), ("Segmenter boxes", "yolo26n-seg", "box"),
                                ("Instance masks", "yolo26n-seg", "mask")):
        keys = [("pretrained", None), *((engine, rate) for rate in (base, lower) for engine in engines)]
        values = [scores[model, framework, rate][f"heldout_{metric}_map50_95"] for framework, rate in keys]
        if not all(0 <= score <= 1 for score in values):
            raise ValueError(f"invalid confirmation score for {name}")
        lines.append("| " + " | ".join([name, *(f"{100 * v:.2f}" for v in values)]) + " |")
        changes.append(f"{name.lower()} by {100 * (values[3] - values[1]):+.2f} points")
        starting_weights_lead &= values[0] > max(values[1:])
    summary = f"Changing Montgomery’s initial learning rate from {base} to {lower} shifted mAP for " + ", ".join(changes[:-1]) + ", and " + changes[-1] + "."
    if starting_weights_lead:
        summary += " The original pretrained checkpoint scored highest on all three outputs."
    lines += ["", summary]
    trainer_revision = low_rate["yolo26n", "montgomery"]["revision"]
    evaluator_revision = scaling["methods"]["twelve_epoch_validation"]["revision"]
    lines += ["", f"To use the lower rate on a new Montgomery run, pass `train --learning-rate {lower}`. "
              "The table measures one training seed per rate on polygon-labeled subsets. YOLO labels use the longest "
              "polygon of each non-crowd instance. The full COCO benchmark uses its original annotations. "
              "Montgomery warmed up the learning rate over the first tenth of training. The Ultralytics benchmark used zero "
              "warmup epochs. Both used AdamW and cosine decay, with each trainer’s own augmentation pipeline. "
              f"[Lower-rate trainer `{trainer_revision[:7]}`](https://github.com/boquila/montgomery/commit/{trainer_revision}) · "
              f"[Common evaluator `{evaluator_revision[:7]}`](https://github.com/boquila/montgomery/commit/{evaluator_revision})."]
    return "\n".join(lines) + "\n\n"


def validate_featured(scaling, train, infer, correctness):
    series = scaling["featured_training_series"]
    revision = train["source"]["revision"]
    software = scaling["featured_software"]
    inputs = scaling["dataset_sources"]["pinned_inputs"]
    if (inputs["split_filenames_sha256"] != prepare_scaling_data.SPLIT_HASHES
            or inputs["archives_sha256"] != {k: v[1] for k, v in prepare_scaling_data.ARCHIVES.items()}):
        raise ValueError("the larger workloads used different archives or split membership")
    if (software["montgomery"]["revision"] != revision or
            software["montgomery"]["binary_sha256"] != train["source"]["native_binary_sha256"] or
            software["ultralytics"]["revision"] != infer["source"]["ultralytics_origin"]["vcs_info"]["commit_id"] or
            scaling["hardware"]["gpu"] != infer["host"]["gpu"].split(",")[0]):
        raise ValueError("the scaling trials and matrices used different builds or hardware")
    groups = {"larger-datasets": (benchmark_scaling.FEATURED, 3), "pr-scaling": (benchmark_scaling.SCALING, 1),
              "accuracy-seeds": (benchmark_scaling.FEATURED[1:], 2), "twelve-epochs": (benchmark_scaling.FEATURED[1:], 1)}
    expected = {(group, engine, task, model, size, batch): n for group, (work, n) in groups.items()
                for task, model, size, batch in work for engine in benchmark_scaling.ENGINES}
    models = {w["model"] for w in scaling["featured_workloads"]}
    if models != {model for _, model, _, _ in benchmark_scaling.FEATURED}:
        raise ValueError("the featured models differ from the benchmark workloads")
    counts = Counter()
    for t in (t for t in scaling["training_trials"] if t.get("series") == series and t["model"] in models):
        counts[tuple(t[k] for k in ("comparison", "framework", "task", "model", "images", "batch"))] += 1
        native = t["framework"] == "montgomery"
        measured = next(m["weights_sha256"] for m in infer["models"] if m["model"] == t["model"])
        if (t["revision"] != software[t["framework"]]["revision"]
                or t["weights_sha256"] != measured["native" if native else "ultralytics"]
                or (native and t["binary_sha256"] != software["montgomery"]["binary_sha256"])
                or len(t["train_losses"]) != t["epochs"] or not all(map(math.isfinite, t["train_losses"]))):
            raise ValueError(f"unmatched source, weights or loss curve for {t['run_id']}")
        if not native and t["epochs"] == 12:
            digest = t.get("ema_state_sha256", "")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"missing final EMA tensor digest for {t['run_id']}")
    if counts != expected:
        raise ValueError("incomplete set of scaling trials")
    if (correctness["weights_sha256"].keys() != models or correctness["passed"].keys() != benchmark_correctness.CHECKS.keys()
            or not all(count > 0 for count in correctness["passed"].values())):
        raise ValueError("missing hardware or Ultralytics reference checks")
    if correctness["source_image_sha256"] != sha256(ROOT / "docs/dog_bike_man.jpg") or len(correctness["test_binary_sha256"]) != 64:
        raise ValueError("incorrect reference photo or missing test executable digest")
    for model, digest in correctness["weights_sha256"].items():
        if digest != INPUTS["v8.4.0"][model + ".pt"]:
            raise ValueError(f"incorrect parity checkpoint for {model}")
    pairs = {(r["model"], r["image"]) for r in infer["object_count_differences"]}
    if {(r["model"], r["image"]) for r in correctness["unmatched_predictions"]} != pairs:
        raise ValueError("the prediction audit does not cover the observed count differences")


def correctness_section(checks):
    masks = checks["reference_masks"]
    details = ", ".join(f"{r['class']} {r['iou']:.4f}" for r in masks)
    lines = ["### Reference checks", "",
             "The YOLO26n classifier matched the Ultralytics reference for backbone features, logits, probabilities "
             "and the end-to-end top-five predictions.",
             f"The YOLO26n detector passed the Ultralytics reference checks on backbone, head and decoded tensors. "
             f"YOLO26n-seg matched all {len(masks)} reference objects on the dog, bike and person photo. "
             f"Source-image mask IoUs were {details}.",
             "", f"The release build passed {checks['passed']['training::loss::']} loss tests and "
             f"{checks['passed']['training::assign::']} target-assignment tests. These cover Ultralytics reference "
             "values and gradients for box regression and segmentation. "
             f"{checks['passed']['training::metrics::']} metric tests checked scoring, including the precision "
             "envelope, class and image matching, and box and mask overlap. "
             f"It also passed {checks['passed']['wgpu_']} WGPU tests, including loss gradients, "
             "convolution gradients, and AdamW weights and moments. Two additional checks covered large-offset "
             "batch-normalization statistics and overflowing gradients."]
    if differences := checks["unmatched_predictions"]:
        lines += ["", "For each image with unequal object counts, we matched predictions by class and box IoU "
                  "at 0.50 or higher. The table shows each unmatched prediction at the published confidence "
                  "threshold of 0.25, the other framework’s score for the corresponding box down to 0.10, and "
                  "its best box IoU with a COCO8 annotation of the same class. A dash means no corresponding box. "
                  "For each framework, an annotation can be claimed once, in descending confidence order, at IoU ≥ 0.50.",
                  "", "| Model | Image | Extra prediction | Class | Score | Other score | Label IoU | Label result |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | --- |"]
        for r in differences:
            engine = {"montgomery": "Montgomery", "ultralytics": "Ultralytics"}[r["framework"]]
            other = "—" if r["other_score"] is None else f"{r['other_score']:.4f}"
            lines.append(f"| `{r['model']}` | `{r['image']}` | {engine} | {r['class_name']} | "
                         f"{r['confidence']:.4f} | {other} | {r['best_same_class_label_iou']:.3f} | {r['label_result']} |")
    return "\n".join(lines)


def pr_performance(scaling, inference, training_summary, correctness):
    rows = list(larger_training_rows(scaling))
    lines = [f"### Training on {scaling['hardware']['gpu']}", "",
             "FP32, four workers, and a resumable checkpoint every epoch. Values are median images/s over epochs "
             "2–3 from three runs per framework.", "",
             "| Model | Images | Batch | Montgomery img/s | Ultralytics img/s |",
             "| --- | ---: | ---: | ---: | ---: |"]
    if note := scaling["hardware"].get("load_note"):
        lines[2] += f" {note}"
    for r in rows:
        rates = [r["training_images"] / r[k]["warm_epoch_seconds"] for k in ("native", "ultralytics")]
        lines.append(f"| `{r['model']}` | {r['training_images']:,} | {r['batch']} | {rates[0]:,.1f} | {rates[1]:,.1f} |")
    lines += ["", classifier_accuracy_section(scaling), "", extended_training_section(scaling).strip(), "", paired_accuracy_section(scaling).strip(), "",
              "### Small-batch training", "", "| Three epochs, batch 2 | Montgomery | Ultralytics | Montgomery faster |",
              "| --- | ---: | ---: | ---: |", *training_summary, "",
              "<details><summary>Training at the other published batch sizes</summary>", "",
              "Images/s averaged over epochs 2–3 of one run per framework.", "",
              "| Model | Images | Batch | Montgomery img/s | Ultralytics img/s |", "| --- | ---: | ---: | ---: | ---: |"]
    trials = {(t["model"], t["images"], t["batch"], t["framework"]): t for t in scaling["training_trials"]
              if t.get("series") == scaling["featured_training_series"] and t["comparison"] == "pr-scaling"}
    for _, model, n, batch in benchmark_scaling.SCALING:
        rates = [trials[model, n, batch, k]["warm_images_per_second"] for k in benchmark_scaling.ENGINES]
        lines.append(f"| `{model}` | {n:,} | {batch} | {rates[0]:,.1f} | {rates[1]:,.1f} |")
    lines += ["", "</details>", "", "<details><summary>Single-image GPU inference</summary>", "",
              "Two timed passes over eight photos in each of two fresh processes per framework.", "",
              "| Model | Montgomery median | Ultralytics median |",
              "| --- | ---: | ---: |"]
    for m in inference["models"]:
        rates = [statistics.median(v for t in m["trials"][k] for v in t["measured_ms"]) for k in ("native", "ultralytics")]
        lines.append(f"| `{m['model']}` | {rates[0]:.2f} ms | {rates[1]:.2f} ms |")
    lines += ["", "</details>", "", batch_inference_section(scaling).strip(), "", correctness_section(correctness)]
    return fine_tuning_section(scaling) + "\n".join(lines) + "\n"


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
    scaling = json.loads((directory / "scaling.json").read_bytes())
    correctness = json.loads((directory / "correctness.json").read_bytes())
    validate_featured(scaling, train, infer, correctness)
    infer_rows = comparison_charts(rows, models, assets, scaling=scaling)
    table = []
    for size, name in ((224, "classification"), (640, "detection / instance segmentation"),
                       (1280, "detection / instance segmentation")):
        pairs = [(r["summary"]["native"]["median_seconds"], r["summary"]["ultralytics"]["median_seconds"])
                 for r in rows if r["scenario"]["imgsz"] == size]
        native, ultra = map(statistics.mean, zip(*pairs))
        wins = sum(m < u for m, u in pairs)
        table.append(f"| {size} px {name} | {native:.2f} s | {ultra:.2f} s | {wins}/{len(pairs)} |")

    gpu = infer["host"].get("gpu") or "GPU"
    precision = rows[0]["trials"]["ultralytics"][0]["framework_metadata"].get("cudnn_conv_fp32_precision")
    cudnn = f" and cuDNN convolution precision set to `{precision}`" if precision else ""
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
    load_note = scaling["hardware"].get("load_note", "Other system activity can affect elapsed times.")
    report = f"""# Montgomery vs Ultralytics

Montgomery uses Burn/WGPU and Ultralytics {ultra} uses PyTorch {infer["source"]["torch"]} with CUDA on {gpu.split(",")[0]} ({infer["host"]["platform"].split("-")[0]}). All workloads used FP32 tensors. Ultralytics training ran with AMP disabled{cudnn}.

{load_note}

[Plot data (CSV)](performance-comparison.csv) · [Raw measurements (JSON)](performance-comparison.json) · [Rerun the benchmark](#reproduce-the-comparison). Each CSV row identifies the build used for that trial.

## Training

{fine_tuning_section(scaling)}{larger_training_section(scaling)}

{classifier_accuracy_section(scaling)}

{extended_training_section(scaling)}{paired_accuracy_section(scaling)}### Batch 2 on small datasets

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

Memory peaks in the batch-2 training and single-image GPU charts come from separate runs sampled every 100 ms. Shared pages can count toward more than one process's RAM.

{cpu_latency_section(scaling)}{correctness_section(correctness)}

Measured builds · [Montgomery `{measured_build}`](https://github.com/boquila/montgomery/commit/{revision}) · [Ultralytics `{ultra}`]({ultra_url})

## Reproduce the comparison

From the repository root on a CUDA-capable machine with Rust and uv installed, run

```console
uv run --locked --project tools tools/benchmark_performance.py
```

The command downloads checksum-pinned inputs, builds the release binaries, and checks detector tensors and instance masks against the pinned Ultralytics release. It runs the WGPU gradient and optimizer tests before collecting timings. It then measures every table above and regenerates this document, the charts, CSV, and JSON. The run directory under `.montgomery-local/performance-comparison/` contains the logs and a generated `pr-performance.md` for the PR description.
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
    data = {"training": train, "inference": infer, "correctness": correctness, "scaling": scaling}
    write_measurements(raw, data)
    write_csv(csv, data)
    document = stage / "performance-comparison.MD"
    document.write_text(report, encoding="utf-8")
    (directory / "pr-performance.md").write_text(pr_performance(scaling, infer, table, correctness), encoding="utf-8")
    charts = ("larger-training-time.png", "larger-training-memory.png", "trial-repeatability.png",
              "training-memory.png", "inference-latency.png", "inference-memory.png")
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
    parser.add_argument("--from-run", type=Path, help="republish a complete run including scaling and correctness data")
    args = parser.parse_args()
    if args.from_run:
        publish(args.from_run.resolve())
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with FileLock(CACHE / "benchmark.lock"):
        run_full()


def run_full():
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=CACHE))
    print(f"Benchmark outputs: {directory}", flush=True)
    config = CACHE / "cargo.local.toml"
    if not config.is_file():
        config = ROOT / "target/performance-comparison/cargo.local.toml"
    cargo = ["cargo", "--config", str(config)] if config.is_file() else ["cargo"]
    subprocess.run([*cargo, "build", "--locked", "--release", "-j", "2", "--features", "training",
                    "--bin", "montgomery", "--example", "bench_dense_predict"], cwd=ROOT, check=True)
    metadata = subprocess.check_output([*cargo, "metadata", "--locked", "--format-version", "1", "--no-deps"], cwd=ROOT)
    release = Path(json.loads(metadata)["target_directory"]) / "release"
    suffix = ".exe" if os.name == "nt" else ""
    binary = release / ("montgomery" + suffix)
    example = release / "examples" / ("bench_dense_predict" + suffix)
    prepare_inputs(directory, binary)
    checks = benchmark_correctness.build_test_binary(cargo)
    benchmark_correctness.check(directory, checks)
    scaling = json.loads((ROOT / "docs/performance-comparison.json").read_bytes())["scaling"]
    prepare_larger_inputs(directory, scaling)
    subprocess.run([sys.executable, TOOLS / "bench_inference_matrix.py", "--native-binary",
                    example, "--images", directory / "images",
                    "--weights", directory / "weights", "--output", directory / "inference.json"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, TOOLS / "bench_training_matrix.py", "--native-binary", binary,
                    "--docs-matrix", "--inputs", directory, "--repeats", "2", "--segmentation-repeats", "2",
                    "--output", directory / "training.json"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, TOOLS / "benchmark_correctness.py", binary, directory, directory],
                   cwd=ROOT, check=True)
    benchmark_scaling.measure(directory, binary, example, directory / "larger-data", scaling)
    publish(directory)


def prepare_larger_inputs(directory, scaling):
    data = directory / "larger-data"
    archives = {name: cached_asset(url, name, sha) for name, (url, sha) in prepare_scaling_data.ARCHIVES.items()}
    prepare_scaling_data.prepare_coco(data, archives["val2017.zip"], archives["annotations_trainval2017.zip"],
                                      scaling["batch_inference"]["inputs"])
    prepare_scaling_data.prepare_imagenette(data, archives["imagenette2-320.tgz"])
    scaling["dataset_sources"]["pinned_inputs"] = prepare_scaling_data.verify_splits(data)


if __name__ == "__main__":
    main()
