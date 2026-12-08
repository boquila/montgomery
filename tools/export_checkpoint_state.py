#!/usr/bin/env python3
"""Convert a trusted upstream model checkpoint into tensor-only state for Burn import.

The bridge handles Ultralytics, YOLOX, Meta DINOv3, TorchVision EfficientNetV2 and SpeciesNet. Python and
PyTorch are development-time dependencies only; Montgomery runtime commands consume ``.bpk``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import torch


def tensor_state(value: object) -> Mapping[str, torch.Tensor]:
    if hasattr(value, "state_dict"):
        value = value.state_dict()
    if not isinstance(value, Mapping) or not value:
        raise TypeError("checkpoint model payload is not a non-empty state dict or module")
    invalid = [name for name, tensor in value.items() if not isinstance(name, str) or not torch.is_tensor(tensor)]
    if invalid:
        raise TypeError("checkpoint model payload contains non-tensor state entries")
    return value


def dinov3_state(state: Mapping[str, torch.Tensor], satellite: bool = False) -> dict[str, torch.Tensor]:
    """Translate the public Meta encoder layout into Montgomery's graph layout."""
    state = dict(state)
    if "downsample_layers.0.0.weight" in state:
        if satellite:
            raise ValueError("SAT-493M is only available for ViT-L/16 and ViT-7B/16")
        for suffix in ("weight", "bias"):
            alias = state.pop(f"norms.3.{suffix}", None)
            if alias is not None and not torch.equal(alias, state[f"norm.{suffix}"]):
                raise ValueError("ConvNeXt final norm aliases disagree")
        result = {}
        for key, tensor in state.items():
            if key.startswith("downsample_layers."):
                _, stage, position, suffix = key.split(".")
                layer = "conv" if (stage == "0") == (position == "0") else "norm"
                key = f"downsample.{stage}.{layer}.{suffix}"
            result["convnext." + key] = tensor
        return result

    width = state.pop("mask_token").shape[-1]
    # Used only for the local-crop student in Meta's self-supervised pretraining.
    for suffix in ("weight", "bias"):
        local_norm = state.pop(f"local_cls_norm.{suffix}", None)
        if local_norm is not None and local_norm.shape != (width,):
            raise ValueError("invalid local-crop norm")
    if satellite:
        if width not in (1024, 4096):
            raise ValueError("SAT-493M is only available for ViT-L/16 and ViT-7B/16")
        # Fold the SAT RGB transform into the non-overlapping patch projection.
        # All runtime graphs can then accept the same RGB [0,1] inputs.
        weight = state["patch_embed.proj.weight"].float()
        web_mean = weight.new_tensor([0.485, 0.456, 0.406])
        web_std = weight.new_tensor([0.229, 0.224, 0.225])
        sat_mean = weight.new_tensor([0.430, 0.411, 0.296])
        sat_std = weight.new_tensor([0.213, 0.156, 0.143])
        state["patch_embed.proj.weight"] = weight * (web_std / sat_std).view(1, 3, 1, 1)
        shift = ((web_mean - sat_mean) / sat_std).view(1, 3, 1, 1)
        state["patch_embed.proj.bias"] = state["patch_embed.proj.bias"].float() + (weight * shift).sum((1, 2, 3))

    for key in list(state):
        if key.endswith(".qkv.bias"):
            mask = state.pop(key + "_mask")
            bias = state[key]
            if mask.shape != bias.shape or not torch.all((mask == 0) | (mask == 1)):
                raise ValueError(f"invalid attention bias mask for {key}")
            state[key] = bias * mask
    names = (("patch_embed.proj.", "patch_embed."), ("rope_embed.periods", "periods"),
             (".attn.", "."), (".mlp.w1.", ".fc1."), (".mlp.w2.", ".gate."),
             (".mlp.w3.", ".fc2."), (".mlp.", "."), (".ls1.gamma", ".scale1"),
             (".ls2.gamma", ".scale2"))
    result = {}
    for key, tensor in state.items():
        for source, target in names:
            key = key.replace(source, target)
        result["body." + key] = tensor
    return result


def state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(json.dumps([name, list(value.shape)]).encode() + b"\n")
        digest.update(value.contiguous().numpy().astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="trusted upstream .pt/.pth checkpoint or unpacked SpeciesNet release directory")
    parser.add_argument("output", type=Path, help="tensor-only .pt state for pack-weights")
    parser.add_argument("--state-sha256", type=Path, help="write a digest of sorted FP32 tensor names, shapes and values")
    parser.add_argument("--dinov3-weights", choices=["lvd1689m", "sat493m"],
                        help="RGB normalization profile (default: inferred from the official checkpoint filename)")
    args = parser.parse_args()

    # Official checkpoints contain pickled model classes. Only run this converter on trusted files.
    classifier = None
    if args.input.is_dir():
        from efficientnet_state import import_species
        if args.dinov3_weights:
            parser.error("--dinov3-weights requires a Meta DINOv3 encoder state")
        tensors, classifier = import_species(args.input)
    else:
        checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping):
            raise TypeError("checkpoint root is not a mapping")
        payload = checkpoint.get("ema") or checkpoint.get("model")
        tensors = tensor_state(checkpoint if payload is None else payload)
        if ("features.1.0.block.0.0.weight" in tensors
                and tensors["features.1.0.block.0.0.weight"].shape in ((24, 24, 3, 3), (32, 32, 3, 3))):
            if args.dinov3_weights:
                parser.error("--dinov3-weights requires a Meta DINOv3 encoder state")
            from efficientnet_state import torchvision_state, metadata
            tensors, weights, architecture = torchvision_state(tensors)
            classifier = metadata(args.input, architecture, weights.meta["categories"], args.input.name)
            # Credit official TorchVision weights even if the downloaded file has been renamed.
            hash_prefix = Path(weights.url).stem.rsplit("-", 1)[-1]
            if classifier["sha256"].startswith(hash_prefix):
                classifier["source"] = f"torchvision {weights} ({weights.url})"
        elif "rope_embed.periods" in tensors or "downsample_layers.0.0.weight" in tensors:
            satellite = (args.dinov3_weights == "sat493m" if args.dinov3_weights else "sat493m" in args.input.name.lower())
            tensors = dinov3_state(tensors, satellite=satellite)
        elif args.dinov3_weights:
            raise ValueError("--dinov3-weights requires a Meta DINOv3 encoder state")
    state = {name: tensor.detach().float().cpu() for name, tensor in tensors.items()}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": state}
    if classifier is not None:
        payload["classifier"] = classifier
    torch.save(payload, args.output)
    if args.state_sha256:
        args.state_sha256.write_text(state_sha256(state) + "\n", encoding="ascii")
    parameters = sum(tensor.numel() for tensor in state.values())
    print(f"wrote {len(state)} tensors / {parameters:,} values to {args.output}")


if __name__ == "__main__":
    main()
