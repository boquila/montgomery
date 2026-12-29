"""Run hardware and upstream reference checks outside the timed benchmark processes."""

import json
import re
import subprocess
import sys
from pathlib import Path

from bench_training_matrix import ROOT, sha256
from prepare_training_benchmark_data import link_or_copy

CHECKS = {
    "training::loss::": False,
    "training::assign::": False,
    "training::metrics::": False,
    "wgpu_": True,
    "channel_moments_preserve_small_variance_at_large_offsets": True,
    "constant_batch_has_zero_input_gradient_when_beta_gradient_overflows": True,
    "yolo26n_cls_matches_ultralytics_golden_tensors": True,
    "yolo26n_cls_matches_ultralytics_end_to_end": True,
    "yolo26n_matches_ultralytics_golden_tensors": True,
    "yolo26n_seg_matches_ultralytics_end_to_end": True,
}


def build_test_binary(cargo):
    output = subprocess.check_output([*cargo, "test", "--locked", "--release", "--features", "training",
                                      "--lib", "--no-run", "--message-format", "json"], cwd=ROOT, text=True)
    binaries = [m["executable"] for m in map(json.loads, output.splitlines())
                if m.get("executable") and m["profile"]["test"] and "lib" in m["target"]["kind"]]
    if len(binaries) != 1:
        raise RuntimeError("Cargo did not return the training library test executable")
    return binaries[0]


def reference_mask_ious(log):
    results = [{"class": name, "iou": float(iou)} for name, iou in
               re.findall(r"(\S+)\s+conf=[\d.]+\s+mask_px=\d+\s+mask_IoU=([\d.]+)", log)]
    if not results or not all(0 <= item["iou"] <= 1 for item in results):
        raise ValueError("the upstream reference check produced no valid mask IoUs")
    return results


def check(directory, binary):
    # These existing Rust tests look for fixtures relative to the process working directory.
    # Give this run its own .montgomery-local/ and docs/ so existing developer fixtures are preserved.
    work = directory / "correctness"
    fixtures = work / ".montgomery-local"
    photo = work / "docs/dog_bike_man.jpg"
    link_or_copy(ROOT / "docs/dog_bike_man.jpg", photo)
    references = (("yolo26n-cls", "export_classification_fixtures.py", "yolo26n_cls_matches_ultralytics_golden_tensors"),
                  ("yolo26n", "export_yolo26_fixtures.py", "yolo26n_matches_ultralytics_golden_tensors"),
                  ("yolo26n-seg", "export_yolo11_seg_e2e.py", "yolo26n_seg_matches_ultralytics_end_to_end"))
    for model, exporter, _ in references:
        weights = directory / "weights" / (model + ".pt")
        link_or_copy(weights.with_suffix(".bpk"), fixtures / (model + ".bpk"))
        subprocess.run([sys.executable, ROOT / "tools" / exporter, weights, photo, fixtures, "--model", model],
                       check=True, cwd=work)
    checks = {}
    for name, ignored in CHECKS.items():
        log = work / (name.strip(":").replace("::", "-") + ".log")
        proc = subprocess.run([binary, name, *(["--ignored"] if ignored else []), "--test-threads", "1", "--nocapture"], cwd=work,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace")
        log.write_text(proc.stdout, encoding="utf-8")
        passed = re.search(r"test result: ok\. (\d+) passed", proc.stdout)
        if proc.returncode or not passed or int(passed[1]) == 0:
            raise RuntimeError(f"correctness check failed or matched no tests: {log}")
        checks[name] = int(passed[1])
    mask_log = (work / f"{references[-1][2]}.log").read_text(encoding="utf-8")
    record = dict(passed=checks, test_binary_sha256=sha256(Path(binary)), source_image_sha256=sha256(photo),
                  reference_masks=reference_mask_ious(mask_log),
                  exporter_sha256={script: sha256(ROOT / "tools" / script) for _, script, _ in references},
                  weights_sha256={model: sha256(directory / "weights" / (model + ".pt")) for model, *_ in references})
    (directory / "correctness.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def box_iou(a, b):
    def area(x):
        return max(0, x[2] - x[0]) * max(0, x[3] - x[1])

    intersection = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


def unmatched_predictions(native, ultra):
    accepted = [[p for p in items if p["score"] >= 0.25] for items in (native, ultra)]
    pairs = sorted(((box_iou(a["box"], b["box"]), i, j) for i, a in enumerate(accepted[0])
                    for j, b in enumerate(accepted[1]) if a["class"] == b["class"]), reverse=True)
    used = [set(), set()]
    for iou, i, j in pairs:
        if iou >= 0.5 and i not in used[0] and j not in used[1]:
            used[0].add(i)
            used[1].add(j)
    return [(engine, p) for engine, items in enumerate(accepted) for i, p in enumerate(items) if i not in used[engine]]


def score_annotations(predictions, labels):
    used = set()
    scored = []
    for prediction in sorted(predictions, key=lambda p: p["score"], reverse=True):
        overlaps = [(box_iou(prediction["box"], box), i) for i, (cls, box) in enumerate(labels)
                    if cls == prediction["class"]]
        best = max((iou for iou, _ in overlaps), default=0.0)
        iou, index = max(((iou, i) for iou, i in overlaps if i not in used), default=(0.0, None))
        if prediction["score"] < 0.25:
            result = "below threshold"
        elif iou >= 0.5:
            used.add(index)
            result = "matched"
        else:
            result = "duplicate" if best >= 0.5 else "no label match"
        scored.append(dict(prediction, label_result=result, label_iou=best))
    return scored


def audit_counts(binary, inputs, output):
    import cv2
    from ultralytics import YOLO

    matrix = json.loads((output / "inference.json").read_bytes())
    record = json.loads((output / "correctness.json").read_bytes())
    audit = []
    for m in matrix["models"]:
        if m["task"] not in ("detect", "segment"):
            continue
        counts = [m["trials"][k][0]["output_counts"] for k in ("native", "ultralytics")]
        for im, n, u in zip(matrix["inputs"], *counts, strict=True):
            if n == u:
                continue
            image = inputs / "images" / im["name"]
            weights = inputs / "weights" / (m["model"] + ".bpk")
            model = YOLO(weights.with_suffix(".pt"))
            # Retain low-score candidates to see whether a small confidence difference crossed 0.25.
            ref = model.predict(cv2.imread(str(image)), imgsz=640, rect=True, half=False, device=0, verbose=False,
                                retina_masks=True, conf=0.1, iou=0.45)[0].boxes.data.cpu().tolist()
            ultra = [dict(box=b[:4], score=b[4], **{"class": int(b[5])}) for b in ref]
            command = [binary, "predict", "--device", "gpu", "--model", weights, "--source", image,
                       "--confidence", "0.1", "--json", "--output", output / "correctness" / im["name"]]
            if m["task"] == "segment":
                command.append("--masks")
            stdout = subprocess.check_output(command, text=True, encoding="utf-8")
            native = []
            for det in json.JSONDecoder().raw_decode(stdout[stdout.index("{"):])[0]["detections"]:
                box = det.get("box_xyxy_px") or [det[k] for k in ("xmin", "ymin", "xmax", "ymax")]
                native.append(dict(box=box, score=det["confidence"], **{"class": det["class_id"]}))
            if [sum(p["score"] >= 0.25 for p in items) for items in (native, ultra)] != [n, u]:
                raise ValueError(f"could not reproduce the observed counts for {m['model']} on {image.name}")
            label, = (inputs / "datasets/detect-data/coco8/labels").glob(f"*/{image.stem}.txt")
            labels = []
            w, h = im["size"]
            for line in label.read_text().splitlines():
                cls, x, y, width, height = map(float, line.split())
                labels.append((int(cls), [(x - width / 2) * w, (y - height / 2) * h,
                                          (x + width / 2) * w, (y + height / 2) * h]))
            native, ultra = (score_annotations(items, labels) for items in (native, ultra))
            for index, obj in unmatched_predictions(native, ultra):
                matches = [(box_iou(obj["box"], p["box"]), p["score"]) for p in (native if index else ultra)
                           if p["class"] == obj["class"]]
                overlap, other_score = max(matches, default=(0, None))
                audit.append(dict(model=m["model"], image=image.name, framework=("montgomery", "ultralytics")[index],
                                  class_name=model.names[obj["class"]], confidence=obj["score"], box=obj["box"],
                                  other_score=other_score if overlap >= 0.5 else None, other_box_iou=overlap,
                                  best_same_class_label_iou=obj["label_iou"], label_result=obj["label_result"]))
    record["unmatched_predictions"] = audit
    (output / "correctness.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Diagnose published object-count differences on the labeled photos")
    parser.add_argument("binary", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit_counts(args.binary, args.inputs, args.output)
