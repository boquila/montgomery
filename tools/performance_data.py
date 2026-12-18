"""Write the benchmark archive and its one-row-per-trial CSV."""

import csv
import json
import statistics


def write_measurements(path, data):
    # Keep one line per archived scaling trial so adding a run produces a readable diff.
    scaling = data["scaling"]
    tables = ("training_trials", "inference_trials", "inference_memory_trials")
    metadata = {k: v for k, v in scaling.items() if k not in tables}
    header = json.dumps(metadata, indent=2, allow_nan=False)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write("{\n")
        for key, value in data.items():
            if key != "scaling":
                encoded = json.dumps(value, indent=2, allow_nan=False).replace("\n", "\n  ")
                out.write(f"  {json.dumps(key)}: {encoded},\n")
        out.write('  "scaling": ' + header.removesuffix("\n}").replace("\n", "\n  "))
        for key in tables:
            out.write(f',\n    "{key}": [\n')
            out.write(",\n".join("      " + json.dumps(row, allow_nan=False) for row in scaling[key]))
            out.write("\n    ]")
        out.write("\n  }\n}\n")


def memory(resources):
    return {
        "peak_rss_bytes": resources["process_tree"]["peak_rss_bytes"],
        "peak_dedicated_vram_bytes": resources["gpu"].get("peak_dedicated_bytes"),
    }


def latency(trial):
    values = trial["measured_ms"]
    return {
        "predictions": len(values),
        "median_ms": statistics.median(values),
        "p95_ms": statistics.quantiles(values, n=100, method="inclusive")[94],
        "load_first_ms": trial["load_ms"] + trial["priming_ms"][0],
    }


def larger_training_rows(scaling):
    """Summarize the three-epoch comparison independently of the 12-epoch study."""
    scaling = scaling.get("paired_training", scaling)
    series = scaling.get("featured_training_series")
    for workload in scaling["featured_workloads"]:
        row = dict(workload)
        for framework, key in (("montgomery", "native"), ("ultralytics", "ultralytics")):
            revision = scaling.get("featured_software", {}).get(framework, {}).get("revision")
            trials = [t for t in scaling["training_trials"] if t["comparison"] == "larger-datasets"
                      and (series is None or t.get("series") == series)
                      and (revision is None or t.get("training_revision", t.get("revision")) == revision)
                      and (t["framework"], t["model"], t["images"], t["batch"], t["input_px"], t["dataset"]) ==
                      (framework, row["model"], row["training_images"], row["batch"], row["input_px"], row["dataset"])]
            timing = [t for t in trials if t.get("measurement", "timing") == "timing"]
            if not timing:
                raise ValueError(f"missing timing trials for {framework} {row['model']} at batch {row['batch']}")
            metrics = {name: statistics.median(t[name] for t in timing) for name in ("warm_epoch_seconds", "wall_seconds")}
            rates = [row["training_images"] / t["warm_epoch_seconds"] for t in timing]
            metrics["throughput_range"] = min(rates), max(rates)
            metrics["timing_runs"] = len(timing)
            for name, field in (("ram", "peak_rss_bytes"), ("vram", "peak_dedicated_vram_bytes")):
                peaks = [t[field] for t in trials if t.get(field) is not None]
                if name == "vram" and not peaks and scaling.get("vram_unavailable"):
                    metrics[name] = None
                    continue
                if not peaks or not all(peak > 0 for peak in peaks):
                    raise ValueError(f"missing or invalid {field} for {framework} {row['model']}")
                metrics[name] = statistics.median(peaks) / 2**30
            row[key] = metrics
        yield row


def plot_rows(data):
    train, infer, scaling = data["training"], data["inference"], data["scaling"]
    source = infer["source"]
    ultra = ((source.get("ultralytics_origin") or {}).get("vcs_info") or {}).get("commit_id")
    datasets = {"classify": ("ImageNet10", 48), "detect": ("COCO8", 32), "segment": ("COCO8-seg", 32)}
    for key, framework, revision in (("native", "montgomery", source["revision"]), ("ultralytics", "ultralytics", ultra)):
        base = dict(comparison="report-matrix", framework=framework, revision=revision,
                    gpu=(infer["host"].get("gpu") or "").split(",")[0])
        for entry in train["scenarios"]:
            spec = entry["scenario"]
            dataset, images = datasets[spec["task"]]
            row = dict(base, operation="training", model=spec["model"], task=spec["task"],
                       binary_sha256=train["source"]["native_binary_sha256"] if key == "native" else None,
                       input_px=spec["imgsz"], batch=spec["batch"], epochs=spec["epochs"], dataset=dataset,
                       images=images, workers=train["methodology"]["workers"], seed=train["methodology"]["seed"])
            for kind, trials in (("timing", entry["trials"][key]), ("memory", entry["resource_trials"][key]),
                                 ("prime", [entry["prime"][key]])):
                for t in trials:
                    yield dict(row, measurement=kind, run_id=f"{spec['id']}/{key}/{t['label']}",
                               wall_seconds=t["wall_seconds"], **(memory(t["resources"]) if t.get("resources") else {}))
        for entry in infer["models"]:
            model = entry["model"]
            row = dict(base, operation="inference", model=model, task=entry["task"], input_px=entry["imgsz"],
                       binary_sha256=source["native_example_sha256"] if key == "native" else None,
                       batch=1, dataset="COCO8", images=len(infer["inputs"]))
            for i, t in enumerate(entry["trials"][key], 1):
                yield dict(row, measurement="timing", run_id=f"{model}/{key}/{i}", **latency(t))
            yield dict(row, measurement="memory", run_id=f"{model}/{key}/memory", **memory(entry["resources"][key]))

    gpu = scaling["hardware"]["gpu"]
    for trial in scaling["training_trials"]:
        yield dict(trial, gpu=trial.get("gpu", gpu), operation="training", measurement=trial.get("measurement", "timing"))
    if paired := scaling.get("paired_training"):
        for trial in paired["training_trials"]:
            yield dict(trial, gpu=paired["hardware"]["gpu"], operation="training", measurement="timing")
    if fine := scaling.get("fine_tuning"):
        for trial in fine["trials"]:
            yield dict(trial, gpu=gpu, operation="training", measurement="fine-tuning")
        for trial in fine["confirmation"]:
            model, engine, rate = trial["model"], trial["framework"], trial["initial_lr"]
            yield dict(trial, comparison="fine-tuning", operation="validation", measurement="accuracy",
                       run_id=f"confirmation/{model}/{engine}/{rate}", gpu=gpu, dataset="COCO val2017",
                       task="segment" if model.endswith("-seg") else "detect",
                       revision=scaling["methods"]["twelve_epoch_validation"]["revision"],
                       binary_sha256=scaling["methods"]["twelve_epoch_validation"]["binary_sha256"])
    for trial in scaling["inference_trials"]:
        yield dict(trial, gpu=trial.get("gpu", gpu), operation="inference", measurement="timing", **latency(trial))
    for trial in scaling["inference_memory_trials"]:
        yield dict(trial, gpu=trial.get("gpu", gpu), operation="inference", measurement="memory")

    if comparison := scaling.get("batch_inference"):
        for trial in comparison["rows"]:
            model, engine, batch = trial["model"], trial["framework"], trial["batch"]
            yield dict(comparison="batch-inference", measurement="throughput", operation="inference",
                       run_id=f"batch-inference/{model}/{engine}/b{batch}", framework=engine,
                       revision=comparison["software"][engine]["revision"],
                       binary_sha256=comparison["software"][engine].get("binary_sha256"), gpu=gpu,
                       task="segment" if model.endswith("-seg") else "detect", model=model,
                       dataset="COCO val2017", images=trial["source_images"], input_px=max(trial["input"]), batch=batch,
                       warm_images_per_second=trial["images_per_second"], peak_rss_bytes=trial["peak_rss_bytes"],
                       peak_dedicated_vram_bytes=trial["peak_vram_bytes"])

    if comparison := scaling.get("cpu_inference"):
        for model, runs in comparison["models"].items():
            for engine, trial in runs.items():
                yield dict(comparison="cpu-inference", measurement="timing", operation="inference",
                           run_id=f"cpu-inference/{model}/{engine}", framework=engine,
                           revision=comparison["software"][engine]["revision"],
                           binary_sha256=comparison["software"][engine].get("binary_sha256"),
                           task="classify" if model.endswith("-cls") else "detect", model=model,
                           dataset="COCO8", images=len(comparison["inputs"]), input_px=trial["input_px"], batch=1,
                           predictions=len(trial["measured_ms"]), median_ms=statistics.median(trial["measured_ms"]))


def write_csv(path, data):
    fields = ("comparison", "operation", "measurement", "run_id", "framework", "build", "revision", "binary_sha256",
              "gpu", "task", "model", "dataset", "images", "input_px", "batch", "epochs", "workers", "seed",
              "wall_seconds", "warm_epoch_seconds", "warm_images_per_second", "peak_rss_bytes",
              "peak_dedicated_vram_bytes", "predictions", "median_ms", "p95_ms", "load_first_ms",
              "accumulation", "heldout_images", "heldout_box_map50_95", "heldout_mask_map50_95", "ema_state_sha256",
              "series", "initial_lr", "checkpoint_sha256", "heldout_top1", "heldout_top5", "validation_checkpoint_sha256")
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(plot_rows(data))
