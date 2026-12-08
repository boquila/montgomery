"""Import TorchVision and the released Google SpeciesNet PyTorch FX classifiers."""
from pathlib import Path
import hashlib
import json
import sys

import torch
from torch import nn
from torchvision import models
from torchvision.ops import SqueezeExcitation

sys.path.insert(0, str(Path(__file__).resolve().parent / "onnx"))
from efficientnet_adapter import graph, key_map, layers


def torchvision_state(state):
    # The final feature index distinguishes S from M/L. The stem width separates M and L.
    scale = "s" if "features.7.0.weight" in state else "l" if state["features.0.0.weight"].shape[0] == 32 else "m"
    weights = getattr(models, f"EfficientNet_V2_{scale.upper()}_Weights").IMAGENET1K_V1
    with torch.device("meta"):
        model = graph(scale, len(weights.meta["categories"]))
    model.load_state_dict(state, strict=True, assign=True)
    names = key_map(model)
    return {dst: state[src] for src, dst in names.items()}, weights, f"efficientnetv2-{scale}"


def species_state(module, classes):
    """Unfold the fused bias into identity batch norm and retain the TF padding in the graph."""
    with torch.device("meta"):
        model = graph("m", len(classes))
    result = {}
    root = "SpeciesNet/efficientnetv2-m/"
    remaining = set(module.state_dict())
    nodes = {n.target: n for n in module.graph.nodes if n.op == "call_module"}

    def constant(op):
        node = nodes[op].args[1]
        if node.op != "get_attr":
            raise ValueError(f"expected a constant input to {op}")
        remaining.remove(node.target)
        return module.get_buffer(node.target)

    gain, offset = 1.0, 0.0
    for prefix in ("SpeciesNet/", root):
        if prefix + "rescaling/mul" in nodes:
            factor = constant(prefix + "rescaling/mul").item()
            gain *= factor
            offset = offset * factor + constant(prefix + "rescaling/add").item()
    if (gain, offset) != (255 / 128, -1):
        raise ValueError(f"unsupported SpeciesNet input rescaling: {gain}, {offset}")

    def copy_conv(path, dest, reference, folded):
        actual = module.get_submodule(root + path)
        prefix = root + path
        if reference.stride == (2, 2):
            pad, actual = actual
            if pad.pads != [0, 1, 0, 1] or pad.constant_value != 0:
                raise ValueError(f"unexpected stride-two padding in {path}")
            prefix += ".1"
        expected_padding = (0, 0) if reference.stride == (2, 2) else reference.padding
        if (actual.weight.shape != reference.weight.shape or actual.stride != reference.stride
                or actual.groups != reference.groups or actual.padding != expected_padding):
            raise ValueError(f"unsupported SpeciesNet convolution: {path}")
        remaining.difference_update((prefix + ".weight", prefix + ".bias"))
        w, b = actual.weight, actual.bias
        if folded:
            result[dest + ".conv.weight"] = w
            # At evaluation: (x - 0) / sqrt((1-eps) + eps) + bias.
            for key, value in (("weight", torch.ones_like(b)), ("bias", b),
                               ("running_mean", torch.zeros_like(b)), ("running_var", torch.full_like(b, 1-0.001))):
                result[dest + ".bn." + key] = value
        else:
            result[dest + ".weight"], result[dest + ".bias"] = w, b

    for tv, dest, layer in layers(model):
        if dest in ("stem", "top"):
            copy_conv(dest + "_conv/Conv2D", dest, layer[0], True)
            continue
        _, stage, repeat, _, _ = tv.split(".")
        prefix = f"block{stage}{chr(ord('a')+int(repeat))}_"
        if isinstance(layer, SqueezeExcitation):
            copy_conv(prefix + "se_reduce/BiasAdd", dest + ".reduce", layer.fc1, False)
            copy_conv(prefix + "se_expand/BiasAdd", dest + ".expand", layer.fc2, False)
        else:
            role = dest.split(".")[-1]
            op = "dwconv2/depthwise" if role == "depthwise" else role + "_conv/Conv2D"
            copy_conv(prefix + op, dest, layer[0], True)

    result["head.linear.weight"] = constant("SpeciesNet/dense/MatMul").T.contiguous()
    result["head.linear.bias"] = constant("SpeciesNet/dense/BiasAdd")
    if result["head.linear.weight"].shape != (len(classes), 1280) or result["head.linear.bias"].shape != (len(classes),):
        raise ValueError("classifier and vocabulary sizes differ")
    # Remaining FX buffers specify reshape dimensions and squeeze axes around the SE gates.
    for key in remaining:
        value = module.get_buffer(key)
        if not key.startswith("initializers.") or value.is_floating_point() or value.numel() not in (2, 4):
            raise ValueError(f"unused SpeciesNet tensor {key}")
    return result


def import_species(directory):
    info = json.loads((directory / "info.json").read_text(encoding="utf-8"))
    path = directory / info["classifier"]
    mode = {"always_crop": "crop", "full_image": "full"}[info["type"]]
    classes = [s.strip() for s in (directory / info["classifier_labels"]).read_text(encoding="utf-8").splitlines()]
    if not all(classes) or len(set(classes)) != len(classes):
        raise ValueError("expected one unique label per classifier output")
    model = torch.load(path, weights_only=False, map_location="cpu").eval()
    state = species_state(model, classes)
    return state, metadata(path, f"speciesnet-{mode}", classes, f"google/speciesnet {info['version']}")


def metadata(path: Path, architecture, classes, source):
    with path.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    return dict(architecture=architecture, classes=classes, source=source, sha256=sha256)
