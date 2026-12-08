"""Compare a verified Montgomery embedding export to a local Meta DINOv3 encoder."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch
from safetensors.torch import load_file

from common import _cases
from dinov3_adapter import ENCODERS, EmbeddingGraph, PointGraph, build


REVISION = "6876159a11b4df116f30f667f8c9888617df0751"


def load_reference(source):
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"expected DINOv3 source at {REVISION}, found {revision}")
    sys.path.insert(0, str(source.resolve()))
    from dinov3.hub import backbones

    return backbones


@torch.inference_mode()
def verify_catalog(backbones):
    # Meta tensors exercise even the 7B graph without allocating parameter storage.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from export_checkpoint_state import dinov3_state

    for scale, spec in ENCODERS.items():
        init = getattr(backbones, "dinov3_" + scale.replace("-", "_"))
        with torch.device("meta"):
            state = init(pretrained=False).state_dict()
            graph = EmbeddingGraph(scale)
            rgb = torch.empty(1, 3, 64, 96)
            global_features, grid = graph(rgb)
            assert global_features.shape == (1, spec.width)
            assert grid.shape == (1, spec.width, 64 // spec.stride, 96 // spec.stride)
            for stride in (1, 2, 4, 8, 16):
                heatmap, offsets = PointGraph(stride, scale)(rgb)
                assert heatmap.shape == (1, 1, 64 // stride, 96 // stride)
                assert offsets.shape == (1, 2, 64 // stride, 96 // stride)
        # Conversion validates bias mask values and the duplicate final norm by value.
        for key in list(state):
            if key.endswith(".qkv.bias_mask"):
                state[key] = torch.ones(state[key].shape)
            elif key.endswith(".qkv.bias"):
                state[key] = torch.zeros(state[key].shape)
            elif key.startswith("norms.3."):
                state[key] = state[key.replace("norms.3.", "norm.")] = torch.ones(state[key].shape)
        shapes = {key: value.shape for key, value in dinov3_state(state).items()}
        assert shapes == {key: value.shape for key, value in graph.state_dict().items()}, scale
        print(f"{scale}: Meta tensor layout, embeddings and five point strides match")


@torch.inference_mode()
def verify(backbones, checkpoint, manifest, satellite):
    config = json.loads(manifest.read_text())
    if config["family"] != "dinov3" or config["task"] != "embeddings" or not config["burn_references"]:
        raise ValueError("use an embedding export with Burn references and --keep-intermediate")
    graph, _ = build(config, manifest.parent)
    init = getattr(backbones, "dinov3_" + config["scale"].replace("-", "_"))
    with torch.device("meta"):
        reference = init(pretrained=False, weights=backbones.Weights.SAT493M if satellite else backbones.Weights.LVD1689M)
    state = torch.load(checkpoint, mmap=True, weights_only=True, map_location="cpu")
    # Burnpack compresses Linear, Conv2d and LayerNorm parameters. Layer scales,
    # storage/CLS tokens and rotary periods retain their source precision.
    state = {k: (v.half().float() if k.endswith((".weight", ".bias")) else v.float()) for k, v in state.items()}
    reference.load_state_dict(state, strict=True, assign=True)
    reference.eval()
    convnext = config["scale"].startswith("convnext-")
    if not convnext:
        depth = len(reference.blocks)
        taps = list(range(depth // 4 - 1, depth, depth // 4))
    mean = torch.tensor([0.430, 0.411, 0.296] if satellite else [0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = torch.tensor([0.213, 0.156, 0.143] if satellite else [0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)

    def compare(actual, expected):
        if satellite:
            # The SAT input transform is folded into the patch projection before FP16 storage.
            # Compare directions per spatial location along the feature dimension.
            cos = torch.nn.functional.cosine_similarity(actual, expected, dim=1)
            torch.testing.assert_close(cos, torch.ones_like(cos), atol=1e-4, rtol=0)
        else:
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)

    for case, values in _cases(config["input"]["shape"]):
        rgb = torch.from_numpy(values)
        normalized = (rgb - mean) / std
        expected = reference.forward_features(normalized)
        native = load_file(str(manifest.parent / f"burn-reference-{case}.safetensors"))
        expected_grid = expected["x_norm_patchtokens"].transpose(1, 2).reshape_as(native["patch_embeddings"])
        compare(native["image_embedding"], expected["x_norm_clstoken"])
        compare(native["patch_embeddings"], expected_grid)
        if convnext:
            spatial = []
            x = normalized
            for down, stage in zip(reference.downsample_layers, reference.stages):
                x = stage(down(x))
                spatial.append(x)
        else:
            spatial = reference.get_intermediate_layers(normalized, n=taps, reshape=True, norm=True)
        for actual, expected_tap in zip(graph.encoder(rgb, True), spatial, strict=True):
            compare(actual, expected_tap)
        print(f"{config['scale']} {case}: image, patch grid and four decoder taps match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--catalog", action="store_true", help="check the ten published encoder layouts and point strides")
    parser.add_argument("--checkpoint", type=Path, help="original Meta tensor state")
    parser.add_argument("--manifest", type=Path, help="retained input-manifest.json")
    parser.add_argument("--satellite", action="store_true", help="use the SAT-493M RGB transform")
    args = parser.parse_args()
    reference = load_reference(args.source)
    if args.catalog:
        verify_catalog(reference)
    elif not args.checkpoint or not args.manifest:
        parser.error("provide --catalog or both --checkpoint and --manifest")
    else:
        verify(reference, args.checkpoint, args.manifest, args.satellite)
