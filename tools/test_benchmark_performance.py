import csv
import json
import re
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_performance as benchmark
import plot_performance_comparison
import plot_training_comparison


class PerformanceReportTests(unittest.TestCase):
    def test_batch_inference_table_matches_the_recorded_passes(self):
        docs = benchmark.ROOT / "docs"
        scaling = json.loads((docs / "performance-comparison.json").read_bytes())["scaling"]
        report = (docs / "performance-comparison.MD").read_text(encoding="utf-8")
        self.assertIn(benchmark.batch_inference_section(scaling).strip(), report)
        self.assertIn(benchmark.cpu_latency_section(scaling).strip(), report)
        for row in scaling["batch_inference"]["rows"]:
            rate = 1000 * row["source_images"] / statistics.median(row["pass_ms"])
            self.assertAlmostEqual(row["images_per_second"], rate)
            self.assertGreater(row["peak_rss_bytes"], 0)
            self.assertGreater(row["peak_vram_bytes"], 0)

    def test_larger_dataset_table_uses_separate_memory_runs(self):
        workload = dict(model="yolo26n", dataset="COCO", training_images=2048, input_px=640, batch=32, task="detect")
        common = dict(comparison="larger-datasets", model="yolo26n", dataset="COCO", images=2048, input_px=640, batch=32)
        measurements = dict(hardware={"gpu": "RTX 5080", "os": "Windows"}, featured_workloads=[workload],
                            training_trials=[
                                dict(common, framework="montgomery", warm_epoch_seconds=15, wall_seconds=51),
                                dict(common, framework="montgomery", measurement="memory", wall_seconds=75,
                                     peak_rss_bytes=2**29, peak_dedicated_vram_bytes=4 * 2**30),
                                dict(common, framework="ultralytics", warm_epoch_seconds=10, wall_seconds=42,
                                     peak_rss_bytes=6 * 2**30, peak_dedicated_vram_bytes=8 * 2**30),
                            ])
        measurements["featured_software"] = {"montgomery": {"revision": "current"}}
        measurements["training_trials"][0]["revision"] = "current"
        measurements["training_trials"][1].update(revision="report-only", training_revision="current")
        measurements["training_trials"].append(dict(common, framework="montgomery", revision="previous",
                                                  warm_epoch_seconds=70, wall_seconds=220,
                                                  peak_rss_bytes=2**32, peak_dedicated_vram_bytes=2**33))
        section = benchmark.larger_training_section(measurements)
        self.assertIn("| Montgomery | 15.00 s | 51.00 s | 0.50 GiB | 4.00 GiB |", section)
        self.assertIn("| Ultralytics | 10.00 s | 42.00 s | 6.00 GiB | 8.00 GiB |", section)
        measurements["training_trials"][1]["peak_dedicated_vram_bytes"] = None
        with self.assertRaisesRegex(ValueError, "peak_dedicated_vram_bytes"):
            benchmark.larger_training_section(measurements)

    def test_larger_dataset_table_matches_recorded_trials(self):
        docs = benchmark.ROOT / "docs"
        raw = json.loads((docs / "performance-comparison.json").read_bytes())
        scaling = raw["scaling"]
        self.assertEqual({w["task"] for w in scaling["featured_workloads"]}, {"classify", "detect", "segment"})
        for trial in scaling["training_trials"]:
            times = trial.get("epoch_2_3_seconds")
            if times is not None:
                self.assertEqual(len(times), 2)
                self.assertTrue(all(t > 0 for t in times))
                self.assertGreater(trial["wall_seconds"], sum(times))
                self.assertAlmostEqual(trial["warm_images_per_second"], 2 * trial["images"] / sum(times))
        report = (docs / "performance-comparison.MD").read_text(encoding="utf-8")
        self.assertIn(benchmark.larger_training_section(scaling), report)

    def test_published_archive_redraws_every_linked_chart(self):
        docs = benchmark.ROOT / "docs"
        report = (docs / "performance-comparison.MD").read_text(encoding="utf-8")
        linked = set(re.findall(r"!\[[^\]]*\]\(assets/([^)]*\.png)\)", report))
        self.assertTrue({"larger-training-time.png", "larger-training-memory.png"} <= linked)
        with tempfile.TemporaryDirectory() as output:
            argv = ["plot_performance_comparison", str(docs / "performance-comparison.json"), output]
            with patch.object(sys, "argv", argv):
                plot_performance_comparison.main()
            self.assertEqual({p.name for p in Path(output).glob("*.png")}, linked)
        self.assertTrue(all((docs / "assets" / name).is_file() for name in linked))

    def test_csv_reproduces_the_published_data(self):
        docs = benchmark.ROOT / "docs"
        data = json.loads((docs / "performance-comparison.json").read_bytes())
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "measurements.csv"
            benchmark.write_csv(path, data)
            self.assertEqual(path.read_text(encoding="utf-8"), (docs / "performance-comparison.csv").read_text(encoding="utf-8"))
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        keys = {(r["operation"], r["comparison"], r["run_id"], r["measurement"]) for r in rows}
        self.assertEqual(len(keys), len(rows))
        by_id = {r["run_id"]: r for r in rows if r["comparison"] == "pr-scaling" and r["operation"] == "training"}
        self.assertAlmostEqual(float(by_id["final/classify-9440-b2-a"]["warm_images_per_second"]), 150.06, places=2)
        self.assertAlmostEqual(float(by_id["ultra/classify-9440-b32-matched"]["wall_seconds"]), 36.7456161)

    def test_published_samples_and_rejected_mismatches(self):
        raw = json.loads((benchmark.ROOT / "docs/performance-comparison.json").read_text(encoding="utf-8"))
        train, infer = raw["training"], raw["inference"]
        self.assertEqual(benchmark.validate(train, infer), infer["object_count_differences"])

        model = infer["models"][0]
        with patch.dict(model["weights_sha256"], native="different"):
            with self.assertRaisesRegex(ValueError, "weights differ"):
                benchmark.validate(train, infer)
        trainer = train["scenarios"][0]["trials"]["ultralytics"][0]["framework_metadata"]
        with patch.dict(trainer, torch="different"):
            with self.assertRaisesRegex(ValueError, "different software"):
                benchmark.validate(train, infer)
        trial = model["trials"]["native"][1]
        with patch.dict(trial, measured_ms=[-1.0] * 16):
            with self.assertRaisesRegex(ValueError, "invalid inference samples"):
                benchmark.validate(train, infer)
        with patch.dict(trial, output_counts=[]):
            with self.assertRaisesRegex(ValueError, "inconsistent output counts"):
                benchmark.validate(train, infer)

    def test_single_workload_generates_only_measured_charts(self):
        result = {"scenarios": [{
            "scenario": {"group": "batch", "model": "yolo26n", "imgsz": 640, "task": "detect", "batch": 4},
            "trials": {key: [{"wall_seconds": 1.0}] for key in ("native", "ultralytics")},
            "summary": {key: {} for key in ("native", "ultralytics")},
        }]}
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "results.json"
            path.write_text(json.dumps(result), encoding="utf-8")
            output = Path(work) / "charts"
            with patch.object(sys, "argv", ["plot_training_comparison", str(path), str(output)]):
                plot_training_comparison.main()
            self.assertEqual([p.name for p in output.iterdir()], ["trial-repeatability.png"])

    def test_incomplete_measurements_preserve_published_report(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "training.json").write_text('{"scenarios": [], "failures": []}')
            (root / "inference.json").write_text('{"models": []}')
            report = root / "docs/performance-comparison.MD"
            report.parent.mkdir()
            report.write_text("published")
            with patch.object(benchmark, "ROOT", root), self.assertRaisesRegex(ValueError, "incomplete"):
                benchmark.publish(root)
            self.assertEqual(report.read_text(), "published")

    def test_one_invocation_uses_a_fresh_directory_for_both_matrices(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            with (patch.object(benchmark, "CACHE", root), patch.object(sys, "argv", ["benchmark_performance"]),
                  patch.object(benchmark, "prepare_inputs") as prepare, patch.object(benchmark, "publish") as publish,
                  patch.object(benchmark.subprocess, "run") as run,
                  patch.object(benchmark.subprocess, "check_output", return_value=json.dumps({"target_directory": work}))):
                benchmark.main()
                benchmark.main()
                first, second = [call.args[0] for call in prepare.call_args_list]
                self.assertNotEqual(first, second)
                self.assertEqual([call.args[0] for call in publish.call_args_list], [first, second])
                for directory, start in ((first, 0), (second, 3)):
                    inference, training = [c.args[0] for c in run.call_args_list[start + 1:start + 3]]
                    self.assertEqual(inference[-1], directory / "inference.json")
                    self.assertEqual(training[-1], directory / "training.json")
                    self.assertIn("--docs-matrix", training)
                    self.assertNotIn("--resume", inference + training)


if __name__ == "__main__":
    unittest.main()
