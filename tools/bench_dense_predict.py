"""Time the Ultralytics GPU predictor with the same input and host output as bench_dense_predict.rs."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", help="directory for reference maps, or - to skip writing")
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    model = YOLO(args.weights)
    sizes = {"semantic": 1024, "depth": 768}
    size = sizes[model.task]
    images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in args.images]
    if any(image is None for image in images):
        raise ValueError("could not decode an input image")
    if args.output != "-":
        Path(args.output).mkdir(parents=True, exist_ok=True)
    priming = []
    times = []
    for repeat in range(3):
        for index, image in enumerate(images):
            start = time.perf_counter()
            result = model.predict(image, imgsz=size, rect=True, half=False, device=0, verbose=False)[0]
            output = result.semantic_mask if model.task == "semantic" else result.depth
            data = output.data.detach().cpu().numpy()
            elapsed = (time.perf_counter() - start) * 1000
            if data.shape != image.shape[:2]:
                raise ValueError(f"unexpected map shape {data.shape} for {image.shape}")
            (times if repeat else priming).append(elapsed)
            if repeat == 2 and args.output != "-":
                dtype = "<u4" if model.task == "semantic" else "<f4"
                np.asarray(data, dtype=dtype).tofile(Path(args.output) / f"{index}.bin")
            del result, data, output
    print("priming_ms", json.dumps(priming, allow_nan=False), file=sys.stderr)
    print(json.dumps(times, allow_nan=False))


if __name__ == "__main__":
    main()
