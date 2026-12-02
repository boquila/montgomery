from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_training_matrix as matrix  # noqa: E402


class BenchmarkTrainingTests(unittest.TestCase):
    def test_loss_curve_includes_all_reported_training_components(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            for regression in ("dfl_loss", "l1_loss"):
                with self.subTest(regression=regression):
                    path.write_text(
                        f"epoch,train/box_loss,train/seg_loss,train/cls_loss,train/{regression},"
                        "train/sem_loss,metrics/mAP50(B)\n1,2,3,4,0.25,0.5,0.1\n",
                        encoding="utf-8",
                    )
                    total, parts = matrix.read_curve(path, "ultralytics", "segment", 1)
                    self.assertEqual(total, [9.75])
                    self.assertEqual(parts[f"train/{regression}"], [0.25])
                    self.assertEqual(parts["train/sem_loss"], [0.5])
            path.write_text(
                "epoch,train/loss,train/cls_loss,train/mask_loss\n1,2.5,0.6,\n",
                encoding="utf-8",
            )
            total, parts = matrix.read_curve(path, "native", "detect", 1)
            self.assertEqual(total, [2.5])
            self.assertEqual(parts, {"train/cls_loss": [0.6]})

    def test_loss_curve_rejects_missing_incomplete_or_nonfinite_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with self.assertRaises(FileNotFoundError):
                matrix.read_curve(path, "native", "classify", 1)
            for csv_data, epochs in [
                ("epoch,train/loss\n1,nan\n", 1),
                ("epoch,train/loss\n1,inf\n", 1),
                ("epoch,train/loss\n1,\n", 1),
                ("epoch,other\n1,0.5\n", 1),
                ("epoch,train/loss\n1,0.5\n", 2),
                ("epoch,train/loss\n1,0.5\n1,0.5\n", 2),
            ]:
                with self.subTest(csv_data=csv_data, epochs=epochs):
                    path.write_text(csv_data, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        matrix.read_curve(path, "native", "classify", epochs)

    def test_observer_shutdown_is_outside_command_wall_time(self) -> None:
        class SlowStopMonitor:
            def __init__(self, _pid: int, _interval: float) -> None:
                pass

            def start(self) -> None:
                pass

            def stop(self) -> dict:
                time.sleep(0.15)
                return {}

        with patch.object(matrix, "ResourceMonitor", SlowStopMonitor):
            started = time.perf_counter()
            _, wall_seconds, _ = matrix.run_observed(
                [sys.executable, "-c", "import time; time.sleep(0.05)"], 0.1
            )
            total_seconds = time.perf_counter() - started
        self.assertGreater(total_seconds - wall_seconds, 0.12)

    def test_failed_command_resources_are_persisted(self) -> None:
        scenario = matrix.SCENARIOS[0]
        command = [
            sys.executable,
            "-c",
            "import sys,time; x=bytearray(1024*1024); time.sleep(.2); sys.exit(7)",
        ]
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as directory:
            output_root = Path(directory)
            with patch.object(matrix, "command_for", return_value=command):
                with self.assertRaises(matrix.ObservedCommandError) as raised:
                    matrix.run_once(
                        "native",
                        scenario,
                        output_root,
                        "failure-test",
                        resource_interval_seconds=0.05,
                    )
            result = {"schema": "test", "scenarios": [], "failures": []}
            output = output_root / "results.json"
            matrix.persist_failure(result, output, raised.exception)
            failure = json.loads(output.read_text(encoding="utf-8"))["failures"][0]
            self.assertEqual(failure["returncode"], 7)
            self.assertGreaterEqual(failure["resources"]["sampling"]["sample_count"], 2)
            self.assertTrue(list((output_root / "logs").glob("*.resources.json")))

    def test_successful_command_output_failure_retains_resources(self) -> None:
        scenario = matrix.SCENARIOS[0]
        command = [sys.executable, "-c", "import time; time.sleep(.2)"]
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as directory:
            with patch.object(matrix, "command_for", return_value=command):
                with self.assertRaises(matrix.ObservedCommandError) as raised:
                    matrix.run_once(
                        "native",
                        scenario,
                        Path(directory),
                        "output-failure-test",
                        resource_interval_seconds=0.05,
                    )
            self.assertEqual(raised.exception.record["phase"], "training-output")
            self.assertIsNotNone(raised.exception.record["resources"])

    def test_resume_rejects_different_telemetry_settings(self) -> None:
        existing = {
            "schema": "v3",
            "methodology": {"resource_monitoring": {"target_sample_interval_ms": 100.0}},
        }
        requested = {
            "schema": "v3",
            "methodology": {"resource_monitoring": {"target_sample_interval_ms": 200.0}},
        }
        with self.assertRaisesRegex(ValueError, "different benchmark settings"):
            matrix.validate_resume_compatibility(existing, requested)

    def test_resume_requires_the_same_native_executable(self) -> None:
        requested = {
            "schema": "v5",
            "methodology": {},
            "source": {"native_binary_sha256": "first"},
        }
        matrix.validate_resume_compatibility(requested, requested)
        for source in ({}, {"native_binary_sha256": "second"}):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "SHA-256"):
                matrix.validate_resume_compatibility({**requested, "source": source}, requested)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            matrix.validate_resume_compatibility(requested, {**requested, "source": {}})

    def test_resume_can_add_a_model_but_must_match_previous_weights(self) -> None:
        weights = {"native": "burnpack", "ultralytics": "checkpoint"}
        existing = {
            "schema": "v6", "methodology": {}, "source": {"native_binary_sha256": "binary"},
            "scenarios": [{"scenario": {"model": "yolo11n"}}], "weights_sha256": {"yolo11n": weights},
        }
        extended = {**existing, "weights_sha256": {"yolo11n": weights, "yolo26n": weights}}
        matrix.validate_resume_compatibility(existing, extended)
        with self.assertRaisesRegex(ValueError, "different weights"):
            matrix.validate_resume_compatibility(existing, {**extended, "weights_sha256": {"yolo11n": {}}})


if __name__ == "__main__":
    unittest.main()
