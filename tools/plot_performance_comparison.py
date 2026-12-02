"""Plot inference and training wall time and memory from the two measured matrices."""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


FRAMEWORKS = {"native": ("Montgomery", "#16796d"), "ultralytics": ("Ultralytics", "#5754a5")}
TASKS = {"classify": "Classification", "detect": "Detection", "segment": "Instance segmentation",
         "semantic": "Semantic segmentation", "depth": "Depth estimation"}
MEMORY = [("ram", "Peak RAM · GiB"), ("vram", "Peak dedicated VRAM · GiB")]


def gib(value):
    return value / 2**30 if value is not None else None


def chart_rows(entries):
    ordered = sorted(entries, key=lambda e: (e["imgsz"], list(TASKS).index(e["task"])))
    rows = []
    groups = []
    y = 0
    for entry in ordered:
        group = f'{entry["imgsz"]} px · {TASKS[entry["task"]]}'
        if not groups or groups[-1][1] != group:
            groups.append((y, group))
            y += 0.9
        rows.append((y, entry))
        y += 1
    return rows, groups


def canvas(rows, groups, titles, title, *, legend):
    height = 1.15 + 0.40 * (rows[-1][0] + 1)
    fig, axes = plt.subplots(1, len(titles), figsize=(10.5, height), sharey=True, squeeze=False)
    axes = list(axes[0])
    fig.subplots_adjust(left=0.235, right=0.98, top=1 - 0.96 / height, bottom=0.36 / height, wspace=0.17)
    fig.patch.set_facecolor("white")
    fig.text(0.012, 1 - 0.12 / height, title, fontsize=16, fontweight="bold", va="top", color="#172633")
    if legend:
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


def training_times(entries, path):
    if not entries:
        return
    rows, groups = chart_rows([dict(e["scenario"], trials=e["trials"]) for e in entries])
    fig, axes = canvas(rows, groups, [f"{name} · seconds" for name, _ in FRAMEWORKS.values()],
                       "Training time · individual runs", legend=False)
    maximum = 0
    for axis, (key, (_, color)) in zip(axes, FRAMEWORKS.items()):
        for y, row in rows:
            times = [trial["wall_seconds"] for trial in row["trials"][key]]
            low, high = min(times), max(times)
            maximum = max(maximum, high)
            axis.barh(y, statistics.median(times), height=0.32, color=color, alpha=0.25)
            axis.hlines(y, low, high, color=color, lw=2)
            axis.scatter(times, [y] * len(times), color=color, s=12, zorder=3)
            label = f"{low:.2f}–{high:.2f}" if len(times) > 1 else f"{low:.2f}"
            axis.annotate(label, (high, y), (4, 0), textcoords="offset points", va="center", fontsize=8.5)
    for axis in axes:
        axis.set_xlim(0, maximum * 1.30)
    save(fig, path)


def paired_metrics(entries, columns, path, title):
    rows, groups = chart_rows(entries)
    fig, axes = canvas(rows, groups, [heading for _, heading in columns], title, legend=True)
    for axis, (metric, _) in zip(axes, columns):
        maximum = 0
        for y, row in rows:
            for offset, (key, (_, color)) in zip((-0.19, 0.19), FRAMEWORKS.items()):
                value = row[key][metric]
                if value is None:
                    axis.text(0, y + offset, "n/a", va="center", color=color, fontsize=8)
                    continue
                maximum = max(maximum, value)
                axis.barh(y + offset, value, height=0.32, color=color)
                axis.annotate(f"{value:.2f}", (value, y + offset), (3, 0),
                              textcoords="offset points", va="center", fontsize=8)
        axis.set_xlim(0, maximum * 1.23 if maximum else 1)
    save(fig, path)


def training_charts(training, output):
    training_times(training, output / "trial-repeatability.png")
    train_rows = []
    for entry in training:
        row = dict(entry["scenario"])
        for key in FRAMEWORKS:
            resources = entry["summary"][key].get("resources", {})
            row[key] = {
                name: gib((resources.get(metric) or {}).get("median"))
                for name, metric in (("ram", "peak_rss_bytes"), ("vram", "peak_gpu_dedicated_bytes"))
            }
        if any(value is not None for key in FRAMEWORKS for value in row[key].values()):
            train_rows.append(row)
    if train_rows:
        paired_metrics(train_rows, MEMORY, output / "training-memory.png", "Training memory")


def comparison_charts(training, inference, output):
    training_charts(training, output)
    infer_rows = []
    for entry in inference:
        row = dict(entry)
        for key in FRAMEWORKS:
            trials = entry["trials"][key]
            times = [ms for trial in trials for ms in trial["measured_ms"]]
            resources = entry["resources"][key]
            row[key] = {"median": statistics.median(times), "p95": np.percentile(times, 95),
                        "first": statistics.median(trial["priming_ms"][0] for trial in trials) / 1000,
                        "ram": gib(resources["process_tree"]["peak_rss_bytes"]),
                        "vram": gib(resources["gpu"]["peak_dedicated_bytes"])}
        infer_rows.append(row)
    latency = [("median", "Median · ms"), ("p95", "95th percentile · ms"), ("first", "First image · s")]
    paired_metrics(infer_rows, latency, output / "inference-latency.png", "Inference latency")
    paired_metrics(infer_rows, MEMORY, output / "inference-memory.png", "Inference memory")
    return infer_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("inference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    training = json.loads(args.training.read_text(encoding="utf-8"))["scenarios"]
    inference = json.loads(args.inference.read_text(encoding="utf-8"))["models"]
    comparison_charts(training, inference, args.output)


if __name__ == "__main__":
    main()
