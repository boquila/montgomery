import csv
import json
import re
import statistics
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_performance as benchmark
import plot_performance_comparison
import plot_training_comparison


class PerformanceReportTests(unittest.TestCase):
    def test_pr_throughput_matches_epoch_times_in_the_archive(self):
        raw = json.loads((benchmark.ROOT / "docs/performance-comparison.json").read_bytes())
        pr = benchmark.pr_performance(raw["scaling"])
        scaling = raw["scaling"].get("paired_training", raw["scaling"])
        expected = {"classify": [16, 32, 128], "detect": [8, 16, 32], "segment": [2, 4, 16]}
        for task, batches in expected.items():
            measured = sorted(w["batch"] for w in scaling["featured_workloads"] if w["task"] == task)
            self.assertEqual(measured, batches)
        for task, model, images, batch in benchmark.benchmark_scaling.BATCH_COMPARISON:
            trials = [t for t in scaling["training_trials"] if t.get("series") == scaling["featured_training_series"]
                      and t["comparison"] == "larger-datasets" and t["model"] == model and t["batch"] == batch]
            self.assertEqual(len(trials), 6)
            native, ultra = (statistics.median(images / statistics.mean(t["epoch_2_3_seconds"])
                                              for t in trials if t["framework"] == engine)
                             for engine in ("montgomery", "ultralytics"))
            self.assertIn(f"| `{model}` | {images:,} | {batch} | {native:,.1f} | {ultra:,.1f} | "
                          f"{100 * (native / ultra - 1):+.1f}% |", pr)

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
            if row["peak_vram_bytes"] is None:
                self.assertTrue(scaling["batch_inference"]["vram_unavailable"])
            else:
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
        self.assertIn("| 32 | Detection · `yolo26n` | 640 px | COCO | 2,048 | 136.5 | 204.8 | -33.3% |", section)
        self.assertIn("| Montgomery | 15.00 s | 51.00 s | 0.50 GiB | 4.00 GiB |", section)
        self.assertIn("| Ultralytics | 10.00 s | 42.00 s | 6.00 GiB | 8.00 GiB |", section)
        # A fresh comparison can use the same Ultralytics revision as the archived runs.
        measurements["featured_training_series"] = "latest"
        for trial in measurements["training_trials"]:
            trial["series"] = "latest"
        measurements["training_trials"].append(dict(measurements["training_trials"][2], series="older", wall_seconds=120))
        self.assertEqual(benchmark.larger_training_section(measurements), section)
        measurements["training_trials"][1]["peak_dedicated_vram_bytes"] = None
        with self.assertRaisesRegex(ValueError, "peak_dedicated_vram_bytes"):
            benchmark.larger_training_section(measurements)

    def test_larger_dataset_table_matches_recorded_trials(self):
        docs = benchmark.ROOT / "docs"
        raw = json.loads((docs / "performance-comparison.json").read_bytes())
        scaling = raw["scaling"]
        self.assertEqual({w["task"] for w in scaling["featured_workloads"]}, {"classify", "detect", "segment"})
        paired = scaling.get("paired_training", scaling)
        for trial in paired["training_trials"]:
            times = trial.get("epoch_2_3_seconds")
            if times is not None:
                self.assertEqual(len(times), 2)
                self.assertTrue(all(t > 0 for t in times))
                self.assertGreater(trial["wall_seconds"], sum(times))
                self.assertAlmostEqual(trial["warm_images_per_second"], 2 * trial["images"] / sum(times))
        report = (docs / "performance-comparison.MD").read_text(encoding="utf-8")
        self.assertIn(benchmark.larger_training_section(scaling), report)
        self.assertIn(benchmark.classifier_accuracy_section(scaling), report)
        classifier = next(w for w in paired["featured_workloads"] if w["task"] == "classify")
        self.assertEqual(classifier["model"], "yolo26n-cls")
        validation = next(t for t in paired["training_trials"] if t.get("series") == paired["featured_training_series"]
                          and t["model"] == classifier["model"] and t["batch"] == classifier["batch"]
                          and t["comparison"] == "larger-datasets")
        with patch.dict(validation, heldout_images=199), self.assertRaisesRegex(ValueError, "held-out classification"):
            benchmark.classifier_accuracy_section(scaling)
        extended = [t for t in scaling["training_trials"] if t["comparison"] == "twelve-epochs"
                    and t["series"] == scaling["featured_training_series"]]
        self.assertCountEqual([(t["task"], t["framework"]) for t in extended],
                              [(task, engine) for task in ("detect", "segment")
                               for engine in ("montgomery", "ultralytics")])
        for trial in extended:
            self.assertEqual(len(trial["epoch_seconds"]), 12)
            self.assertEqual(trial["heldout_images"], 192)
            self.assertAlmostEqual(trial["warm_epoch_seconds"], statistics.mean(trial["epoch_seconds"][1:]))
            self.assertTrue(0 <= trial["heldout_box_map50_95"] <= 1)
            if trial["task"] == "segment":
                self.assertTrue(0 <= trial["heldout_mask_map50_95"] <= 1)
        self.assertIn(benchmark.extended_training_section(scaling), report)
        self.assertIn(benchmark.paired_accuracy_section(scaling).strip(), report)
        self.assertIn(benchmark.fine_tuning_section(scaling).strip(), report)
        alternative = scaling["fine_tuning"]["trials"][0]
        with patch.dict(alternative, initial_lr=0.001), self.assertRaisesRegex(ValueError, "learning rates"):
            benchmark.fine_tuning_section(scaling)
        confirmation = scaling["fine_tuning"]["confirmation"][0]
        with patch.dict(confirmation, checkpoint_sha256="wrong"), self.assertRaisesRegex(ValueError, "ten checkpoints"):
            benchmark.fine_tuning_section(scaling)
        latest = [r for r in scaling["training_trials"] if r.get("series") == scaling["featured_training_series"]]
        missing_seed = next(r for r in latest if r["comparison"] == "accuracy-seeds")
        with patch.dict(missing_seed, seed=0), self.assertRaisesRegex(ValueError, "paired seeds"):
            benchmark.paired_accuracy_section(scaling)
        with patch.dict(missing_seed, weights_sha256="wrong"), self.assertRaisesRegex(ValueError, "unmatched"):
            benchmark.validate_featured(scaling, raw["training"], raw["inference"], raw["correctness"])

    def test_published_archive_redraws_every_linked_chart(self):
        docs = benchmark.ROOT / "docs"
        report = (docs / "performance-comparison.MD").read_text(encoding="utf-8")
        linked = set(re.findall(r"!\[[^\]]*\]\(assets/([^)]*\.png)\)", report))
        self.assertTrue({"yolo26-training-time.png", "yolo26-training-memory.png"} <= linked)
        with tempfile.TemporaryDirectory() as output:
            argv = ["plot_performance_comparison", str(docs / "performance-comparison.json"), output]
            with patch.object(sys, "argv", argv):
                plot_performance_comparison.main()
            self.assertEqual({p.name for p in Path(output).glob("*.png")}, linked)
        self.assertTrue(all((docs / "assets" / name).is_file() for name in linked))

    def test_published_report_matches_archive(self):
        docs = benchmark.ROOT / "docs"
        data = json.loads((docs / "performance-comparison.json").read_bytes())
        with tempfile.TemporaryDirectory() as output:
            report = benchmark.render_report(data["training"], data["inference"], data["scaling"],
                                             data["correctness"], Path(output))
        self.assertEqual(report, (docs / "performance-comparison.MD").read_text(encoding="utf-8"))
        self.assertNotRegex(report.lower(), r"\b(?:small|large|larger|big) datasets?\b")
        matrix = report.split("### Batch 2 · three-epoch wall time by model", 1)[1].split("## Inference", 1)[0]
        self.assertEqual(len(re.findall(r"^\| 2 \| `", matrix, re.MULTILINE)), 21)
        if paired := data["scaling"].get("paired_training"):
            trial = paired["training_trials"][0]
            with patch.dict(trial, warm_epoch_seconds=0), self.assertRaisesRegex(ValueError, "unmatched"):
                benchmark.validate_paired_training(paired, data["scaling"])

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
        with patch.dict(trainer, amp=True):
            with self.assertRaisesRegex(ValueError, "precision"):
                benchmark.validate(train, infer)
        with patch.dict(trainer, workers=1):
            with self.assertRaisesRegex(ValueError, "unmatched training settings"):
                benchmark.validate(train, infer)
        native_meta = train["scenarios"][0]["prime"]["native"]["framework_metadata"]
        with patch.dict(native_meta, adapter="different"):
            with self.assertRaisesRegex(ValueError, "different GPU"):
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
                  patch.object(benchmark.benchmark_correctness, "build_test_binary", return_value="test-binary"),
                  patch.object(benchmark.benchmark_correctness, "check") as check,
                  patch.object(benchmark, "prepare_larger_inputs") as larger,
                  patch.object(benchmark.benchmark_scaling, "measure") as scaling,
                  patch.object(benchmark.subprocess, "run") as run,
                  patch.object(benchmark.subprocess, "check_output", return_value=json.dumps({"target_directory": work}))):
                benchmark.main()
                benchmark.main()
                first, second = [call.args[0] for call in prepare.call_args_list]
                self.assertNotEqual(first, second)
                self.assertEqual([call.args[0] for call in publish.call_args_list], [first, second])
                self.assertEqual(larger.call_count, 2)
                self.assertEqual([call.args[3] for call in scaling.call_args_list], [larger.return_value] * 2)
                for stage in (check, scaling):
                    self.assertEqual([call.args[0] for call in stage.call_args_list], [first, second])
                for directory, start in ((first, 0), (second, 4)):
                    inference, training = [c.args[0] for c in run.call_args_list[start + 1:start + 3]]
                    self.assertEqual(inference[-1], directory / "inference.json")
                    self.assertEqual(training[-1], directory / "training.json")
                    self.assertIn("--docs-matrix", training)
                    self.assertNotIn("--resume", inference + training)
                    self.assertEqual(run.call_args_list[start + 3].args[0][-2:], [directory, directory])


class ScalingCacheTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = self.work / "performance-comparison"
        self.cache.mkdir()
        self.scaling = {"dataset_sources": {}, "batch_inference": {"inputs": []}}
        self.image = benchmark.ROOT / "docs/dog_bike_man.jpg"
        with zipfile.ZipFile(self.work / "val2017.zip", "w") as archive:
            archive.write(self.image, "val2017/1.jpg")
        with zipfile.ZipFile(self.work / "annotations_trainval2017.zip", "w") as archive:
            labels = {"categories": [{"id": 1, "name": "dog"}], "images": [], "annotations": []}
            archive.writestr("annotations/instances_val2017.json", json.dumps(labels))

        # Run the production COCO manifest writer on a single image in each split.
        sample = [{"id": 1, "file_name": "1.jpg"}]
        self.enterContext(patch.object(benchmark, "CACHE", self.cache))
        self.assets = self.enterContext(patch.object(benchmark, "cached_asset",
                                                    side_effect=lambda local, url, name, sha: self.work / name))
        self.enterContext(patch.object(benchmark.prepare_scaling_data, "coco_splits", return_value=(sample,) * 4))
        self.enterContext(patch.object(benchmark.prepare_scaling_data, "prepare_imagenette"))
        self.enterContext(patch.object(benchmark.prepare_scaling_data, "verify_splits", return_value={}))

    def test_interrupted_trial_keeps_a_reusable_manifest(self):
        data = benchmark.prepare_larger_inputs(self.scaling)
        stopped = subprocess.CompletedProcess(["train"], 1, "", "interrupted")
        with patch.object(benchmark.benchmark_scaling, "run_observed", return_value=(stopped, 0, {})):
            with self.assertRaises(subprocess.CalledProcessError):
                benchmark.benchmark_scaling.training_trial(
                    self.work, "montgomery", data, {}, "trial", ("detect", "yolo26n", 64, 2),
                    "larger-datasets", "montgomery", 1)
        command = json.loads(next(self.work.glob("scaling-runs/*/command.json")).read_bytes())
        manifest = Path(command[command.index("--data") + 1])
        index = manifest.parent / "labels/train.cache"
        index.touch()
        self.assets.side_effect = AssertionError("cache hit reloaded archives")
        self.assertEqual(benchmark.prepare_larger_inputs(self.scaling), data)
        self.assertFalse(index.exists())
        spec = json.loads(manifest.read_bytes())
        self.assertNotIn("path", spec)
        for split in ("train", "val"):
            self.assertTrue((manifest.parent / spec[split] / "1.jpg").is_file())

    def test_extra_loader_input_blocks_reuse_without_deleting_it(self):
        data = benchmark.prepare_larger_inputs(self.scaling)
        extra = data / "coco-64/images/train/1.npy"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "Cached benchmark inputs changed"):
            benchmark.prepare_larger_inputs(self.scaling)
        self.assertTrue(extra.exists())

    def test_bad_batch_image_is_rejected_before_publication(self):
        self.scaling["batch_inference"]["inputs"] = [
            {"image_id": "1", "source_sha256": benchmark.sha256(self.image), "png_sha256": "wrong"}
        ]
        with self.assertRaisesRegex(ValueError, "Unexpected batch PNG"):
            benchmark.prepare_larger_inputs(self.scaling)
        self.assertEqual(list(self.cache.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
