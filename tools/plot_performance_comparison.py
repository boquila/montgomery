"""Redraw the comparison charts from recorded measurements.

    uv run --locked --project tools tools/plot_performance_comparison.py docs/performance-comparison.json docs/assets
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

if __package__:
    from .performance_data import larger_training_rows
else:
    from performance_data import larger_training_rows

FRAMEWORKS = {
    "native": ("Montgomery (Burn / WGPU)", "#33DA72"),
    "ultralytics": ("Ultralytics (PyTorch / CUDA)", "#5754a5"),
}
TASKS = {"classify": "Classification", "detect": "Detection", "segment": "Instance segmentation",
         "semantic": "Semantic segmentation", "depth": "Depth estimation"}
MEMORY = [("ram", "Peak RAM · GiB"), ("vram", "Peak dedicated VRAM · GiB")]
TRAINING_SUBTITLE = "Same model, dataset, input resolution, batch size and epoch count for both frameworks"


def gib(value):
    return value / 2**30 if value is not None else None


def chart_rows(entries):
    ordered = sorted(entries, key=lambda e: (e["imgsz"], list(TASKS).index(e["task"]), e.get("batch", 1)))
    rows = []
    groups = []
    y = 0
    for entry in ordered:
        group = entry.get("group_label", f'{entry["imgsz"]} px · {TASKS[entry["task"]]}')
        if not groups or groups[-1][1] != group:
            groups.append((y, group))
            y += 0.9
        rows.append((y, entry))
        y += 1
    return rows, groups


def canvas(rows, groups, titles, title, subtitle):
    height = 1.43 + 0.40 * (rows[-1][0] + 1)
    fig, axes = plt.subplots(1, len(titles), figsize=(10.5, height), sharey=True, squeeze=False)
    axes = list(axes[0])
    fig.subplots_adjust(left=0.235, right=0.98, top=1 - 1.24 / height, bottom=0.36 / height, wspace=0.17)
    fig.patch.set_facecolor("white")
    fig.text(0.012, 1 - 0.12 / height, title, fontsize=16, fontweight="bold", va="top", color="#172633")
    fig.text(0.012, 1 - 0.48 / height, subtitle, fontsize=11, va="top", color="#354659")
    fig.legend(handles=[Patch(color=color, label=name) for name, color in FRAMEWORKS.values()],
               loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 1 - 0.08 / height))
    for axis, heading in zip(axes, titles):
        axis.set_facecolor("white")
        axis.set_title(heading, fontsize=11, loc="left", fontweight="bold", pad=6)
        axis.set_ylim(rows[-1][0] + 0.5, -0.5)
        axis.spines[:].set_visible(False)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        axis.tick_params(length=0, labelsize=9)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e2e8eb", lw=0.7)
        axis.grid(axis="y", visible=False)
        axis.set_yticks([])
        for y, _ in groups:
            axis.axhline(y, color="#e7edee", lw=0.8)
    for y, group in groups:
        axes[0].text(-0.02, y, group, va="center", ha="right", fontsize=9.5, fontweight="bold",
                     transform=axes[0].get_yaxis_transform(), clip_on=False, color="#172633")
    for y, entry in rows:
        label = entry["model"].replace("yolo", "YOLO")
        axes[0].text(-0.02, y, label, va="center", ha="right", fontsize=10,
                     transform=axes[0].get_yaxis_transform(), clip_on=False, color="#354659")
    return fig, axes


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def paired_metrics(entries, columns, path, title, subtitle, *, show_range=False):
    rows, groups = chart_rows(entries)
    fig, axes = canvas(rows, groups, [heading for _, heading in columns], title, subtitle)
    for axis, (metric, _) in zip(axes, columns):
        maximum = 0
        for y, row in rows:
            for offset, (key, (_, color)) in zip((-0.19, 0.19), FRAMEWORKS.items()):
                value = row[key][metric]
                if value is None:
                    axis.text(0, y + offset, "n/a", va="center", color=color, fontsize=8)
                    continue
                row_y = y + offset
                axis.barh(row_y, value, height=0.32, color=color)
                label_x = value
                if show_range:
                    low, high = row[key]["range"]
                    axis.hlines(row_y, low, high, color="#263742", linewidth=1)
                    axis.vlines([low, high], row_y - 0.07, row_y + 0.07, color="#263742", linewidth=1)
                    label_x = high
                maximum = max(maximum, label_x)
                axis.annotate(f"{value:.2f}", (label_x, row_y), (3, 0),
                              textcoords="offset points", va="center", fontsize=8)
        axis.set_xlim(0, maximum * 1.23 if maximum else 1)
    save(fig, path)


def training_charts(training, output):
    if not training:
        return
    train_rows = []
    memory_rows = []
    for entry in training:
        row = dict(entry["scenario"])
        if row["group"] == "batch":
            row["model"] += f' · batch {row["batch"]}'
        elif row["group"] == "convergence":
            row["model"] += f' · {row["epochs"]} epochs'
        for key in FRAMEWORKS:
            times = [trial["wall_seconds"] for trial in entry["trials"][key]]
            resources = entry["summary"][key].get("resources", {})
            row[key] = {
                name: gib((resources.get(metric) or {}).get("median"))
                for name, metric in (("ram", "peak_rss_bytes"), ("vram", "peak_gpu_dedicated_bytes"))
            }
            row[key]["seconds"] = statistics.median(times)
            row[key]["range"] = (min(times), max(times))
        train_rows.append(row)
        if any(row[key][metric] is not None for key in FRAMEWORKS for metric, _ in MEMORY):
            memory_rows.append(row)
    batches = {row["batch"] for row in train_rows}
    label = f" · batch {next(iter(batches))}" if len(batches) == 1 else ""
    paired_metrics(train_rows, [("seconds", "Median wall time · seconds (whiskers show min–max)")], output / "trial-repeatability.png",
                   "Training time" + label, TRAINING_SUBTITLE, show_range=True)
    if memory_rows:
        paired_metrics(memory_rows, MEMORY, output / "training-memory.png", "Training memory" + label, TRAINING_SUBTITLE)


def larger_training_charts(scaling, output):
    rows = [dict(row, imgsz=row["input_px"], group_label=f'{row["dataset"]} · {row["training_images"]:,} images',
                 model=f'{row["model"]} · {row["input_px"]} px · batch {row["batch"]}')
            for row in larger_training_rows(scaling)]
    timing = [("warm_epoch_seconds", "Warm epoch · seconds"), ("wall_seconds", "Three epochs · seconds")]
    paired_metrics(rows, timing, output / "yolo26-training-time.png", "YOLO26 training time", TRAINING_SUBTITLE)
    memory = [column for column in MEMORY if any(row[key][column[0]] is not None for row in rows for key in FRAMEWORKS)]
    paired_metrics(rows, memory, output / "yolo26-training-memory.png", "YOLO26 training memory", TRAINING_SUBTITLE)


def comparison_charts(training, inference, output, *, scaling=None):
    training_charts(training, output)
    if scaling is not None:
        larger_training_charts(scaling, output)
    infer_rows = []
    for entry in inference:
        row = dict(entry)
        for key in FRAMEWORKS:
            trials = entry["trials"][key]
            times = [ms for trial in trials for ms in trial["measured_ms"]]
            resources = entry["resources"][key]
            row[key] = {"median": statistics.median(times), "p95": np.percentile(times, 95),
                        "first": statistics.median(trial["load_ms"] + trial["priming_ms"][0] for trial in trials) / 1000,
                        "ram": gib(resources["process_tree"]["peak_rss_bytes"]),
                        "vram": gib(resources["gpu"]["peak_dedicated_bytes"])}
        infer_rows.append(row)
    latency = [("median", "Median · ms"), ("p95", "95th percentile · ms"), ("first", "Load + first image · s")]
    subtitle = "Montgomery vs Ultralytics (1:1) · Same model, images, input size and GPU, one image at a time"
    paired_metrics(infer_rows, latency, output / "inference-latency.png", "Inference latency", subtitle)
    paired_metrics(infer_rows, MEMORY, output / "inference-memory.png", "Inference memory", subtitle)
    return infer_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="published comparison JSON or training run JSON")
    parser.add_argument("inference", type=Path, nargs="?", help="inference run JSON when plotting separate runs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = json.loads(args.results.read_text(encoding="utf-8"))
    if args.inference:
        inference = json.loads(args.inference.read_text(encoding="utf-8"))
        comparison_charts(source["scenarios"], inference["models"], args.output)
    else:
        comparison_charts(source["training"]["scenarios"], source["inference"]["models"], args.output, scaling=source["scaling"])


if __name__ == "__main__":
    main()
