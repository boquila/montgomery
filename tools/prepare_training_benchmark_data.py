"""Prepare deterministic, matched local datasets for the training benchmark matrix.

The source fixtures are intentionally small. This script repeats their real images and labels with
hard links (copy fallback) so each timed run performs enough optimizer steps to measure training
rather than only process startup. Generated data belongs under .montgomery-local/ and is not committed.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".montgomery-local" / "training-quality"
OUTPUT = ROOT / ".montgomery-local" / "performance-comparison" / "data"


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def prepare_classification(source_root: Path, output: Path) -> None:
    source = source_root / "imagenet10-data"
    destination = output / "imagenet10"
    for split, repetitions in (("train", 4), ("val", 1)):
        for class_dir in sorted((source / split).iterdir()):
            if not class_dir.is_dir():
                continue
            for image in sorted(path for path in class_dir.iterdir() if path.is_file()):
                for repetition in range(repetitions):
                    name = f"{image.stem}-r{repetition:02d}{image.suffix.lower()}"
                    link_or_copy(image, destination / split / class_dir.name / name)
    manifest = output / "imagenet10.yaml"
    manifest.write_text(
        "path: imagenet10\n"
        "train: train\n"
        "val: val\n"
        "format: classification-folders\n",
        encoding="utf-8",
    )


def prepare_yolo(source_root: Path, output: Path, source_name: str, output_name: str) -> None:
    source = source_root / source_name
    destination = output / output_name
    for split, repetitions in (("train", 8), ("val", 1)):
        for image in sorted(path for path in (source / "images" / split).iterdir() if path.is_file()):
            label = source / "labels" / split / f"{image.stem}.txt"
            for repetition in range(repetitions):
                stem = f"{image.stem}-r{repetition:02d}"
                link_or_copy(image, destination / "images" / split / f"{stem}{image.suffix.lower()}")
                if label.exists():
                    link_or_copy(label, destination / "labels" / split / f"{stem}.txt")
    source_manifest = source_root / f"{output_name}-local.yaml"
    manifest_lines = source_manifest.read_text(encoding="utf-8").splitlines()
    names_index = next(
        index for index, line in enumerate(manifest_lines) if line.startswith("names:")
    )
    names_lines = [manifest_lines[names_index]]
    if manifest_lines[names_index].strip() == "names:":
        for line in manifest_lines[names_index + 1 :]:
            if line and not line[0].isspace():
                break
            if line.strip():
                names_lines.append(line)
    names_block = "\n".join(names_lines)
    manifest = output / f"{output_name}.yaml"
    manifest.write_text(
        f"path: {destination.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "format: yolo\n"
        f"{names_block}\n",
        encoding="utf-8",
    )


def main(source: Path = SOURCE, output: Path = OUTPUT) -> None:
    prepare_classification(source, output)
    prepare_yolo(source, output, "detect-data/coco8", "coco8")
    prepare_yolo(source, output, "segment-data/coco8-seg", "coco8-seg")
    train_counts = {
        "classify": len(list((output / "imagenet10" / "train").glob("*/*"))),
        "detect": len(list((output / "coco8" / "images" / "train").glob("*"))),
        "segment": len(list((output / "coco8-seg" / "images" / "train").glob("*"))),
    }
    print(", ".join(f"{task}={count}" for task, count in train_counts.items()))


if __name__ == "__main__":
    main()
