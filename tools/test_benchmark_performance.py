import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_performance as benchmark


class PerformanceReportTests(unittest.TestCase):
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
