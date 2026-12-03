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
        yield dict(trial, gpu=gpu, operation="training", measurement=trial.get("measurement", "timing"))
    for trial in scaling["inference_trials"]:
        yield dict(trial, gpu=gpu, operation="inference", measurement="timing", **latency(trial))
    for trial in scaling["inference_memory_trials"]:
        yield dict(trial, gpu=gpu, operation="inference", measurement="memory")


def write_csv(path, data):
    fields = ("comparison", "operation", "measurement", "run_id", "framework", "build", "revision", "binary_sha256",
              "gpu", "task", "model", "dataset", "images", "input_px", "batch", "epochs", "workers", "seed",
              "wall_seconds", "warm_epoch_seconds", "warm_images_per_second", "peak_rss_bytes",
              "peak_dedicated_vram_bytes", "predictions", "median_ms", "p95_ms", "load_first_ms",
              "accumulation", "heldout_images", "heldout_box_map50_95")
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(plot_rows(data))
