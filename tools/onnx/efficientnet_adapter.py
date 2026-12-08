"""TorchVision layout shared by checkpoint conversion and the portable ONNX bridge."""
import torch
from torch import nn
from torchvision import models
from torchvision.ops import SqueezeExcitation


def graph(scale, classes):
    return getattr(models, "efficientnet_v2_" + scale)(weights=None, num_classes=classes)


def layers(model):
    """Yield the PyTorch prefix, Montgomery prefix and module in execution order."""
    yield "features.0", "stem", model.features[0]
    index = 0
    for stage, group in enumerate(model.features[1:-1], 1):
        for repeat, block in enumerate(group):
            for i, layer in enumerate(block.block):
                if isinstance(layer, SqueezeExcitation):
                    name = "se"
                elif i == len(block.block) - 1:
                    name = "project"
                elif i == 0:
                    name = "expand"
                else:
                    name = "depthwise"
                prefix = f"features.{stage}.{repeat}.block.{i}"
                yield prefix, f"blocks.{index}.{name}", layer
            index += 1
    yield f"features.{len(model.features)-1}", "top", model.features[-1]


def key_map(model):
    names = {}
    for prefix, native, module in layers(model):
        for key in module.state_dict():
            if key.endswith("num_batches_tracked"):
                continue
            child, suffix = key.split(".", 1)
            part = {"0": "conv", "1": "bn", "fc1": "reduce", "fc2": "expand"}[child]
            names[f"{prefix}.{key}"] = f"{native}.{part}.{suffix}"
    for suffix in ("weight", "bias"):
        names["classifier.1." + suffix] = "head.linear." + suffix
    return names


class Portable(nn.Module):
    def __init__(self, model, architecture):
        super().__init__()
        self.model = model
        self.species = architecture.startswith("speciesnet-")
        self.large = architecture == "efficientnetv2-l"

    def forward(self, rgb):
        if self.species:
            rgb = rgb * (255.0 / 128.0) - 1
        elif self.large:
            rgb = rgb * 2 - 1
        else:
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            rgb = (rgb - mean) / std
        logits = self.model(rgb)
        return logits, logits.softmax(dim=1)


def build(manifest, workdir):
    from contracts import output_names
    from safetensors.torch import load_file

    with torch.device("meta"):
        model = graph(manifest["scale"], manifest["num_classes"])
    state = load_file(str(workdir / manifest["weights_file"]))
    named = {up: state.pop(native) for up, native in key_map(model).items()}
    if state:
        raise ValueError(f"unmapped classifier tensors: {list(state)}")
    model.load_state_dict(named, strict=True, assign=True)
    if manifest["model_id"].startswith("speciesnet-"):
        for _, _, layer in layers(model):
            if isinstance(layer, nn.Sequential) and layer[0].stride == (2, 2):
                conv = layer[0]
                conv.padding = (0, 0)
                layer[0] = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), conv)
    return Portable(model, manifest["model_id"]).eval(), output_names("classify", "portable", "efficientnetv2")
