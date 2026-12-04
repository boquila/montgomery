"""Time the Ultralytics predictor with the same input and host output as bench_dense_predict.rs."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def host_output(result, task):
    if task == "classify":
        probs = result.probs.cpu()
        return probs.top5, probs.top5conf.numpy()
    if task in ("detect", "segment"):
        boxes = result.boxes.data.cpu().numpy()
        masks = result.masks.data.cpu().numpy() if result.masks is not None else None
        return boxes, masks
    output = result.semantic_mask if task == "semantic" else result.depth
    return output.data.detach().cpu().numpy(), None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="run on the CPU (default: CUDA)")
    parser.add_argument("--batch", type=int, help="time one warmup and three full detection or segmentation passes")
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", help="directory for reference maps, or - to skip writing")
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    loading = time.perf_counter()
    model = YOLO(args.weights)
    print("load_ms", (time.perf_counter() - loading) * 1000, file=sys.stderr)
    sizes = {"classify": 224, "detect": 640, "segment": 640, "semantic": 1024, "depth": 768}
    size = sizes[model.task]
    print("imgsz", size, file=sys.stderr)
    images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in args.images]
    if any(image is None for image in images):
        raise ValueError("could not decode an input image")
    options = dict(imgsz=size, rect=True, half=False, device="cpu" if args.cpu else 0, verbose=False,
                   conf=0.25, iou=0.45, retina_masks=True)
    if args.batch is not None:
        import torch

        if args.batch < 1 or args.output != "-" or model.task not in ("detect", "segment"):
            parser.error("--batch requires a positive size, a detector or instance segmenter, and - for output")
        passes, counts = [], []
        for repeat in range(4):
            elapsed = 0.0
            for i in range(0, len(images), args.batch):
                chunk = images[i:i + args.batch]
                start = time.perf_counter()
                results = model.predict(chunk, **options)
                outputs = [host_output(result, model.task) for result in results]
                if not args.cpu:
                    torch.cuda.synchronize()
                elapsed += (time.perf_counter() - start) * 1000
                if repeat == 0:
                    counts.extend(len(boxes) for boxes, _ in outputs)
                del outputs, results
            passes.append(elapsed)
        print(json.dumps({
            "batch": args.batch, "images": len(images), "output_counts": counts,
            "warmup_ms": passes[0], "pass_ms": passes[1:],
            "images_per_second": len(images) * 1000 / statistics.median(passes[1:]),
        }))
        return
    if args.output != "-":
        if model.task not in ("semantic", "depth"):
            parser.error("reference map output requires a semantic or depth model")
        Path(args.output).mkdir(parents=True, exist_ok=True)
    priming = []
    counts = []
    times = []
    for repeat in range(3):
        for index, image in enumerate(images):
            start = time.perf_counter()
            result = model.predict(image, **options)[0]
            data, extra = host_output(result, model.task)
            elapsed = (time.perf_counter() - start) * 1000
            if repeat == 0:
                dense = model.task in ("semantic", "depth")
                if dense and data.shape != image.shape[:2]:
                    raise ValueError(f"unexpected map shape {data.shape} for {image.shape}")
                if model.task == "segment" and len(data) and (
                    extra is None or extra.shape != (len(data), *image.shape[:2])
                ):
                    raise ValueError("expected one source-resolution mask per box")
                counts.append(data.size if dense else len(data))
            (times if repeat else priming).append(elapsed)
            if repeat == 2 and args.output != "-":
                dtype = "<u4" if model.task == "semantic" else "<f4"
                np.asarray(data, dtype=dtype).tofile(Path(args.output) / f"{index}.bin")
            del result, data, extra
    print("priming_ms", json.dumps(priming, allow_nan=False), file=sys.stderr)
    print("output_counts", json.dumps(counts), file=sys.stderr)
    print(json.dumps(times, allow_nan=False))


if __name__ == "__main__":
    main()
