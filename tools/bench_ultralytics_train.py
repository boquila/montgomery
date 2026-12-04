"""Benchmark an Ultralytics training command used by the performance comparison.

The timer covers model construction, checkpoint loading, training, and epoch checkpoint writes.
Python import time is intentionally outside the internal timer; the matrix harness also records
process wall time, which includes imports for both framework commands.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

def no_validation_trainer(base_trainer: type) -> type:
    """Keep the benchmark's no-validation contract despite forced final-epoch validation.

    Ultralytics validates the final epoch even when ``val=False`` and then validates ``best.pt``
    again in ``final_eval``. It also strips optimizer state there. The benchmark needs neither:
    validation is measured separately, and each timed epoch must leave a resumable checkpoint.
    """

    class NoValidationTrainer(base_trainer):
        def validate(self):
            return {}, 0.0

        def final_eval(self) -> None:
            return None

    NoValidationTrainer.__name__ = f"NoValidation{base_trainer.__name__}"
    return NoValidationTrainer


def main() -> None:
    import torch
    from ultralytics import YOLO, __version__ as ultralytics_version

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--name", default="imagenet10-loss")
    parser.add_argument("--task", choices=("classify", "detect", "segment"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--val", action="store_true")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--save-period", type=int, default=1)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the GPU training comparison")

    project = args.project.resolve()
    torch.cuda.synchronize()
    started = time.perf_counter()
    model = YOLO(args.checkpoint)
    trainer = None if args.val else no_validation_trainer(model._smart_load("trainer"))
    model.train(
        trainer=trainer,
        data=args.dataset,
        epochs=args.epochs,
        batch=args.batch,
        nbs=args.batch,
        imgsz=args.imgsz,
        device=0,
        workers=args.workers,
        optimizer="AdamW",
        lr0=args.learning_rate,
        lrf=0.05,
        momentum=0.9,
        weight_decay=0.0005,
        warmup_epochs=0.0,
        cos_lr=True,
        seed=args.seed,
        deterministic=True,
        pretrained=True,
        amp=False,
        auto_augment="randaugment",
        erasing=0.4,
        fliplr=0.5,
        scale=0.5,
        # Montgomery closes mosaic for the final ten epochs, including every epoch of a
        # shorter run. Ultralytics skips its close trigger when the trigger epoch is negative.
        mosaic=0.0 if args.epochs < 10 else 1.0,
        val=args.val,
        save=True,
        save_period=args.save_period,
        plots=args.plots,
        project=project,
        name=args.name,
        exist_ok=True,
        verbose=False,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    output = project / args.name / "benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "ultralytics": ultralytics_version,
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0),
                "task": args.task,
                "epochs": args.epochs,
                "batch": args.batch,
                "imgsz": args.imgsz,
                "workers": args.workers,
                "seed": args.seed,
                "initial_lr": model.trainer.args.lr0,
                "amp": bool(model.trainer.amp),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "cudnn_conv_fp32_precision": torch.backends.cudnn.conv.fp32_precision,
                "validation": args.val,
                "forced_final_validation_disabled": not args.val,
                "checkpoints_remain_resumable": not args.val,
                "seconds": elapsed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"benchmark_seconds={elapsed:.3f}")


if __name__ == "__main__":
    main()
