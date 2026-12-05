"""Integration test for PyTorch state import and portable ONNX point export."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnxruntime as ort
import torch

from environment import verify_ultralytics
from point import PointGraph
from ultralytics_adapter import _import_source


class PointExportTest(unittest.TestCase):
    def test_imported_weights_predict_the_same_heatmap_and_offsets(self):
        root = Path(__file__).resolve().parents[2]
        exe = root / "target/release" / ("montgomery.exe" if os.name == "nt" else "montgomery")
        detection_model, *_ = _import_source(verify_ultralytics(root.parent / "ultralytics"))
        torch.manual_seed(7)
        torch.set_num_threads(2)
        graph = PointGraph(detection_model("yolo26n.yaml", verbose=False).model, stride=2).eval()
        # Burnpacks store FP16. Use exactly representable parameters for the comparison.
        graph.half().float()
        image = torch.rand(1, 3, 96, 96)
        with torch.no_grad():
            reference = graph(image)

        with tempfile.TemporaryDirectory(dir=root / "target") as tmp:
            directory = Path(tmp)
            torch.save({"model": graph.state_dict()}, directory / "state.pt")
            subprocess.run(
                [exe, "pack-weights", "--architecture", "yolo26n-point", "--point-stride", "2",
                 "--imgsz", "96", "--state", "state.pt", "--output", "point.bpk"], cwd=directory, check=True,
            )
            result = subprocess.run(
                [exe, "export", "--format", "onnx", "--model", "point.bpk",
                 "--python", sys.executable, "--json"], cwd=directory, check=True, stdout=subprocess.PIPE,
            )
            artifact = json.loads(result.stdout)
            sidecar = json.loads(Path(artifact["sidecar"]).read_bytes())
            self.assertTrue(sidecar["validation"]["burn_reference"])
            self.assertEqual(sidecar["point_stride"], 2)
            session = ort.InferenceSession(artifact["path"], providers=["CPUExecutionProvider"])
            self.assertEqual([o.name for o in session.get_outputs()], ["heatmap", "offsets"])
            outputs = session.run(None, {"images": image.numpy()})
            for channels, actual, expected in zip((1, 2), outputs, reference, strict=True):
                self.assertEqual(actual.shape, (1, channels, 48, 48))
                np.testing.assert_allclose(actual, expected.numpy(), atol=2e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()
