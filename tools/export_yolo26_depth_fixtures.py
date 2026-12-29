"""Export reproducible YOLO26-depth preprocessing and tensor parity fixtures.

Covers every depth scale (n/s/m/l/x): pass ``--model yolo26n-depth`` with the matching
official checkpoint. The generated files belong in ``.montgomery-local/`` and are intentionally not
committed: they are derived from an external Ultralytics checkpoint. The Rust ignored tests
consume them to distinguish image preprocessing drift from model-graph drift.

The depth graph reuses the detect body's layers 0-22, so the hooked body indices match the
detect fixtures; the head is ``model.23`` (``Depth``) and emits calibrated stride-4 depth
in meters (no argmax -- parity compares the float map at 2e-4).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(tensor: torch.Tensor) -> dict[str, object]:
    flat = tensor.detach().float().cpu().contiguous().view(-1)
    sample_count = min(128, flat.numel())
    indices = torch.linspace(0, flat.numel() - 1, sample_count).round().long().unique()
    values = flat.double()
    return {
        "shape": list(tensor.shape),
        "mean": values.mean().item(),
        "rms": values.square().mean().sqrt().item(),
        "min": values.min().item(),
        "max": values.max().item(),
        "samples": [[int(index), float(flat[index])] for index in indices],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--model", default="yolo26n-depth", help="depth scale being exported")
    parser.add_argument("--imgsz", type=int, default=768, help="square letterbox size")
    args = parser.parse_args()
    if not args.model.startswith("yolo26") or not args.model.endswith("-depth"):
        raise ValueError(f"{args.model} is not a YOLO26 depth scale")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source_bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if source_bgr is None:
        raise FileNotFoundError(args.image)
    source_rgb = source_bgr[..., ::-1]
    prepared_bgr = LetterBox((args.imgsz, args.imgsz), auto=True, stride=32)(image=source_bgr)
    prepared_rgb = prepared_bgr[..., ::-1].copy()

    source_path = args.output_dir / f"{args.model}-source-reference.png"
    input_path = args.output_dir / f"{args.model}-preprocessed-reference.png"
    Image.fromarray(source_rgb).save(source_path)
    Image.fromarray(prepared_rgb).save(input_path)

    model = YOLO(args.checkpoint).model.eval().float()
    captured: dict[str, torch.Tensor] = {}

    def capture(name: str):
        def hook(_module, _inputs, output):
            captured[name] = output.detach()

        return hook

    hooks = [
        model.model[16].register_forward_hook(capture("body_p3")),
        model.model[19].register_forward_hook(capture("body_p4")),
        model.model[22].register_forward_hook(capture("body_p5")),
    ]
    input_tensor = torch.from_numpy(prepared_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    with torch.inference_mode():
        raw = model(input_tensor)
    for hook in hooks:
        hook.remove()

    # Eval-mode Depth returns the calibrated stride-4 map; training mode would return a dict.
    depth = raw[0] if isinstance(raw, (tuple, list)) else raw
    if not torch.is_tensor(depth) or depth.ndim != 4 or depth.shape[1] != 1:
        raise TypeError(f"unexpected depth head output: {type(raw)}")
    tensors = {
        **captured,
        "depth": depth,
    }
    fixture = {
        "format": "montgomery-ultralytics-golden-v1",
        "model": args.model,
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "input_sha256": file_sha256(input_path),
        "tensors": {name: summarize(tensor) for name, tensor in tensors.items()},
    }
    fixture_path = args.output_dir / f"{args.model}-golden-v1.json"
    fixture_path.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {fixture_path}")
    for name, tensor in tensors.items():
        print(f"{name}: {tuple(tensor.shape)}")


if __name__ == "__main__":
    main()
