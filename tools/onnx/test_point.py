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

from common import _metadata
from dinov3_adapter import Block
from dinov3_specs import EncoderSpec
from environment import verify_ultralytics
from point import PointGraph
from ultralytics_adapter import _import_source


class PointExportTest(unittest.TestCase):
    def test_dinov3_ignores_stored_key_bias(self):
        torch.manual_seed(7)
        block = Block(EncoderSpec(64, 1, 64))
        x = torch.randn(1, 11, 64)
        angles = torch.randn(6, 64)
        with torch.no_grad():
            block.scale1.fill_(1)
            block.qkv.bias[64:128].zero_()
            expected = block(x, angles.sin(), angles.cos())
            block.qkv.bias[64:128].fill_(4)
            actual = block(x, angles.sin(), angles.cos())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_graph_source_credits_each_point_graph_provider_once(self):
        manifest = {
            "task": "point-detect", "point_stride": 2, "profile": "portable",
            "input": {"layout": "NCHW", "color": "RGB", "range": [0, 1],
                      "shape": [1, 3, 32, 32], "preprocessing": "letterbox"},
            "stride": 32, "class_names": ["point"], "nms": False,
            "montgomery_git_commit": "native", "checkpoint_sha256": "", "weights_sha256": "",
            "license": "", "notice": "", "reproducible": True,
        }
        cases = [
            ("dinov3", "dinov3-vits16-point", "montgomery", "native", "montgomery@native"),
            ("yolo26", "yolo26n-point", "ultralytics", "upstream", "ultralytics@upstream+montgomery@native"),
        ]
        for family, model_id, kind, revision, expected in cases:
            with self.subTest(model=model_id):
                source = {"kind": kind, "expected_revision": revision}
                metadata = _metadata(dict(manifest, family=family, model_id=model_id, graph_source=source))
                self.assertEqual(metadata["montgomery.graph_source"], expected)
                self.assertEqual(metadata["montgomery.point-stride"], "2")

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
