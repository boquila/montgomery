"""Compare batch-one GPU prediction on predecoded PNGs, including transfer to host memory.

Build the example with cargo build --locked --release --example bench_dense_predict --features gpu,pretrained.
For COCO8, convert its train and val JPEGs into one directory with Pillow's
Image.open(jpg).convert("RGB").save(png). The runners read the same PNGs in filename order.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import distribution, version
from pathlib import Path

from PIL import Image

from bench_training_matrix import ROOT, SCENARIOS, run_observed


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def observe(command, pixels, task, size, monitor=False):
    process, _, resources = run_observed(command, 0.1 if monitor else None)
    if process.returncode:
        raise RuntimeError(process.stdout + process.stderr)
    times = json.loads(process.stdout.splitlines()[-1])
    metadata = {}
    for line in process.stderr.splitlines():
        name, _, value = line.partition(" ")
        if name in {"imgsz", "load_ms", "priming_ms", "output_counts"}:
            metadata[name] = json.loads(value)
    if metadata["imgsz"] != size:
        raise ValueError(f"expected input size {size}, got {metadata['imgsz']}")
    priming, counts = metadata["priming_ms"], metadata["output_counts"]
    if len(priming) != len(pixels) or len(times) != 2 * len(pixels):
        raise ValueError("unexpected number of timing samples")
    if not all(math.isfinite(ms) and ms > 0 for ms in [metadata["load_ms"], *priming, *times]):
        raise ValueError("invalid inference duration")
    if len(counts) != len(pixels) or (task in {"depth", "semantic"} and counts != pixels):
        raise ValueError("unexpected source-resolution output")
    if task == "classify" and counts != [5] * len(pixels):
        raise ValueError("expected five classes per image")
    if monitor:
        if not resources["process_tree"]["peak_rss_bytes"]:
            raise RuntimeError("no process memory samples")
        return resources
    return {**metadata, "measured_ms": times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-binary", type=Path, required=True, help="release bench_dense_predict example")
    parser.add_argument("--images", type=Path, required=True, help="directory of PNGs in sorted input order")
    parser.add_argument("--weights", type=Path, help="directory containing matched .pt and .bpk weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="skip completed models from the same setup")
    args = parser.parse_args()
    native = args.native_binary.resolve(strict=True)
    images = sorted(args.images.resolve().glob("*.png"))
    if not images:
        parser.error("no PNG inputs")
    inputs = []
    for path in images:
        with Image.open(path) as image:
            inputs.append(dict(name=path.name, size=list(image.size), sha256=sha256(path)))
    pixels = [width * height for width, height in (image["size"] for image in inputs)]
    source = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "runtime_tree": subprocess.check_output(["git", "rev-parse", "HEAD:src"], cwd=ROOT, text=True).strip(),
        "native_example_sha256": sha256(native),
        "rust_harness_sha256": sha256(ROOT / "tools/bench_dense_predict.rs"),
        "python_harness_sha256": sha256(ROOT / "tools/bench_dense_predict.py"),
        "cargo_lock_sha256": sha256(ROOT / "Cargo.lock"),
        "uv_lock_sha256": sha256(ROOT / "tools/uv.lock"),
        "ultralytics": version("ultralytics"),
        "ultralytics_origin": json.loads(distribution("ultralytics").read_text("direct_url.json") or "null"),
        "torch": version("torch"),
        "cubecl_environment": os.getenv("CUBECL_ENVIRONMENT"),
    }
    scenarios = [(s.model, s.task, s.imgsz) for s in SCENARIOS if s.group == "family-task"]
    scenarios += [("yolo26n-sem", "semantic", 1024), ("yolo26n-depth", "depth", 768)]
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"platform": platform.platform(), "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip() if shutil.which("nvidia-smi") else None},
        "source": source,
        "inputs": inputs,
        "method": "FP32, batch 1. Load and first prediction timed separately, excluding image decode and process startup. "
                  "Each process primes every image, then times two passes. "
                  "Two timing pairs in opposite order. Separate process-tree memory pass at 100 ms.",
        "models": [],
    }
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        for field in ("host", "source", "inputs", "method"):
            if previous[field] != result[field]:
                raise ValueError(f"cannot resume with different {field}")
        result = previous
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for index, (model, task, size) in enumerate(scenarios, 1):
        base = args.weights.resolve() if args.weights else ROOT / "target"
        weights = {"native": base / f"{model}.bpk", "ultralytics": base / f"{model}.pt"}
        if not args.weights and not weights["native"].is_file():
            weights["native"] = ROOT / f"{model}.bpk"
        hashes = {framework: sha256(path) for framework, path in weights.items()}
        done = next((entry for entry in result["models"] if entry["model"] == model), None)
        if done:
            if done["weights_sha256"] != hashes:
                raise ValueError(f"weights changed for {model}")
            continue
        prefix = {"native": [str(native)], "ultralytics": [sys.executable, str(ROOT / "tools/bench_dense_predict.py")]}
        commands = {key: prefix[key] + [str(path), "-", *map(str, images)] for key, path in weights.items()}
        entry = dict(model=model, task=task, imgsz=size, weights_sha256=hashes,
                     trials={"native": [], "ultralytics": []}, resources={})
        print(f"[{index}/{len(scenarios)}] {model}", flush=True)
        for framework in ("native", "ultralytics", "ultralytics", "native"):
            entry["trials"][framework].append(observe(commands[framework], pixels, task, size))
        for framework, command in commands.items():
            entry["resources"][framework] = observe(command, pixels, task, size, monitor=True)
        result["models"].append(entry)
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
