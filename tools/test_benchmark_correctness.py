import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_correctness as correctness
import benchmark_scaling as scaling
from prepare_scaling_data import coco_splits


class BenchmarkCorrectnessTests(unittest.TestCase):
    def test_splits_are_disjoint_nested_and_independent_of_annotation_order(self):
        population = [{"id": i} for i in range(5000)]
        splits = coco_splits(population)
        self.assertEqual(tuple(map(len, splits)), (2048, 16, 192, 384))
        self.assertEqual(len({im["id"] for split in splits for im in split}), 2640)
        self.assertEqual(splits, coco_splits(reversed(population)))
        with self.assertRaises(ValueError):
            coco_splits(population[:1024])

    def test_same_class_matching_is_one_to_one_and_uses_the_threshold(self):
        box = [0.0, 0.0, 32.0, 32.0]
        native = [{"class": 12, "score": 0.25, "box": box}, {"class": 7, "score": 0.24, "box": box}]
        ultra = [dict(native[0]), dict(native[0], score=0.3), dict(native[1], score=0.26)]
        unmatched = correctness.unmatched_predictions(native, ultra)
        self.assertCountEqual([(side, p["class"]) for side, p in unmatched], [(1, 12), (1, 7)])
        self.assertEqual(correctness.box_iou([0, 0, 0, 0], [1, 1, 3, 3]), 0)
        self.assertAlmostEqual(correctness.box_iou([1, 0, 3, 2], [0, 0, 2, 2]), 1 / 3)

    def test_annotation_credit_is_class_aware_and_each_label_is_claimed_once(self):
        box = [1, 1, 4, 4]
        predictions = [{"class": c, "score": s, "box": box} for c, s in [(0, .3), (0, .8), (1, .6), (0, .2)]]
        scored = correctness.score_annotations(predictions, [(0, box)])
        self.assertEqual([p["label_result"] for p in scored], ["matched", "no label match", "duplicate", "below threshold"])

    def test_common_evaluator_uses_last_ema_and_requires_valid_box_and_mask_scores(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "ema.sha256").write_text("a" * 64)
            (root / "ema.bpk").write_bytes(b"test checkpoint")
            metrics = {"images": 192, "box_metrics": {"map_50_95": 0.3}, "mask_metrics": {"map_50_95": 0.2}}
            for engine in scaling.ENGINES:
                with patch.object(scaling.subprocess, "run") as run, patch.object(
                        scaling.subprocess, "check_output", return_value=json.dumps(metrics)) as evaluate:
                    scores = scaling.evaluate_checkpoint("binary", root, engine, "yolo26n-seg", root / "data.yaml", root)
                    self.assertEqual(scores["heldout_mask_map50_95"], 0.2)
                    ck = root / ("checkpoints/last" if engine == "montgomery" else "weights/last.pt")
                    self.assertIn(ck, run.call_args_list[0].args[0])
                    self.assertEqual(evaluate.call_args.args[0],
                                     ["binary", "val", "--model", root / "ema.bpk", "--data", root / "data.yaml", "--json"])
            for bad in [dict(metrics, images=191), dict(metrics, mask_metrics={"map_50_95": float("nan")})]:
                with patch.object(scaling.subprocess, "run"), patch.object(
                        scaling.subprocess, "check_output", return_value=json.dumps(bad)), self.assertRaises(ValueError):
                    scaling.evaluate_checkpoint("binary", root, "montgomery", "yolo26n-seg", root / "data.yaml", root)

    def test_reference_check_rejects_an_empty_mask_comparison(self):
        with self.assertRaises(ValueError):
            correctness.reference_mask_ious("test result: ok. 0 passed")
        self.assertEqual(correctness.reference_mask_ious("dog   conf=0.9 mask_px=30 mask_IoU=0.99"),
                         [{"class": "dog", "iou": 0.99}])
