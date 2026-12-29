"""Exercise both consumers of the pinned checkpoint cache without network or PyTorch."""

import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asset_cache


class SharedAssetTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.local = self.repo / ".montgomery-local"
        self.shared = self.local / "yolo26n.pt"
        self.download = self.local / "performance-comparison/downloads/yolo26n.pt"
        self.digest = hashlib.sha256(b"official").hexdigest()
        self.network = self.enterContext(patch.object(asset_cache, "urlopen"))

    def test_web_packs_the_verified_benchmark_copy_offline(self):
        script = Path(__file__).resolve().parents[1] / "examples/web/scripts/prepare-models.py"
        spec = importlib.util.spec_from_file_location("prepare_models", script)
        web = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", sys.path.copy()):
            spec.loader.exec_module(web)
        web.REPO = web.DEMO = self.repo
        web.TARGET = self.repo / "target"
        model = {"name": "yolo26n", "sha256": self.digest}
        (self.repo / "models.json").write_text(json.dumps({"release_url": "offline", "models": [model]}))
        self.download.parent.mkdir(parents=True)
        self.download.write_bytes(b"official")
        self.shared.write_bytes(b"custom")
        self.network.side_effect = AssertionError("unexpected download")

        def pack(*args):
            if args[1] != "pack-weights":
                self.assertEqual(args[2], self.download)
            args[-1].touch()

        with patch.object(sys, "argv", [str(script), "--packer", sys.executable]), patch.object(web, "run", pack):
            web.main()
        self.assertTrue((web.TARGET / "models/yolo26n.bpk").is_file())
        self.assertEqual(self.shared.read_bytes(), b"custom")
        self.assertCountEqual(self.local.rglob("*.pt"), [self.download, self.shared])

    def test_checkpoint_download_is_shared_and_verified_before_publication(self):
        self.network.side_effect = [io.BytesIO(b"wrong"), io.BytesIO(b"official")]
        args = (self.local, "offline", self.shared.name, self.digest)
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            asset_cache.cached_asset(*args)
        self.assertFalse(self.shared.exists())
        self.assertEqual(asset_cache.cached_asset(*args), self.shared)
        self.assertEqual(asset_cache.cached_asset(*args), self.shared)
        self.assertEqual(self.network.call_count, 2)
        self.assertFalse(self.download.exists())

    def test_concurrent_requests_preserve_a_new_local_model(self):
        def custom_model_appears(*args, **kwargs):
            self.shared.write_bytes(b"custom")
            return io.BytesIO(b"official")

        self.network.side_effect = custom_model_appears
        with ThreadPoolExecutor(max_workers=2) as pool:
            requests = [pool.submit(asset_cache.cached_asset, self.local, "offline", self.shared.name, self.digest)
                        for _ in range(2)]
            self.assertEqual([request.result() for request in requests], [self.download, self.download])
        self.network.assert_called_once()
        self.assertEqual(self.shared.read_bytes(), b"custom")
        self.assertEqual(self.download.read_bytes(), b"official")

    def test_stale_download_is_preserved_and_the_correct_version_reused(self):
        stale = self.download.with_name("images.zip")
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"old")
        self.network.return_value = io.BytesIO(b"official")
        args = (self.local, "offline", stale.name, self.digest)
        current = asset_cache.cached_asset(*args)
        self.assertEqual(current.read_bytes(), b"official")
        self.assertEqual(asset_cache.cached_asset(*args), current)
        self.network.assert_called_once()
        self.assertEqual(stale.read_bytes(), b"old")
