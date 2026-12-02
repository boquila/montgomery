"""Plot time, memory, and any convergence trials from a local training matrix."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

if __package__:
    from .plot_performance_comparison import FRAMEWORKS, save, training_charts
else:
    from plot_performance_comparison import FRAMEWORKS, save, training_charts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    entries = json.loads(args.results.read_text(encoding="utf-8"))["scenarios"]
    training_charts(entries, args.output)

    convergence = [entry for entry in entries if entry["scenario"]["group"] == "convergence"]
    if convergence:
        fig, axes = plt.subplots(1, len(convergence), squeeze=False, figsize=(4.5 * len(convergence), 3.5))
        for axis, entry in zip(axes[0], convergence):
            for key, (label, color) in FRAMEWORKS.items():
                curve = entry["trials"][key][0]["loss_curve"]
                axis.plot(range(1, len(curve) + 1), curve, marker="o", label=label, color=color)
            axis.set(title=entry["scenario"]["model"], xlabel="Epoch", ylabel="Reported training loss")
            axis.legend(frameon=False)
        fig.tight_layout()
        save(fig, args.output / "training-loss.png")


if __name__ == "__main__":
    main()
