"""Generate independent stage, logit and end-to-end references from an official classifier."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from torchvision import models
from torchvision.transforms import functional as F


def sample(tensor):
    flat = tensor.detach().reshape(-1).cpu()
    return flat[torch.arange(64) * (flat.numel() - 1) // 63].tolist()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("architecture", choices=["efficientnetv2-s", "efficientnetv2-m", "efficientnetv2-l",
                                                 "speciesnet-full", "speciesnet-crop"])
    parser.add_argument("checkpoint", type=Path, help="TorchVision checkpoint or unpacked SpeciesNet release")
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    name = args.architecture
    image = Image.open(args.image).convert("RGB")
    image.save(args.output / f"{name}-source.png")
    references = {}
    if name.startswith("speciesnet-"):
        info = json.loads((args.checkpoint / "info.json").read_text())
        full = info["type"] == "full_image"
        if full != (name == "speciesnet-full"):
            raise ValueError("fixture architecture differs from SpeciesNet release")
        classes = (args.checkpoint / info["classifier_labels"]).read_text(encoding="utf-8").splitlines()
        model = torch.load(args.checkpoint / info["classifier"], weights_only=False, map_location="cpu").eval()
        pixels = F.convert_image_dtype(F.pil_to_tensor(image), torch.float32)
        if full:
            pixels = F.center_crop(pixels, [max(int(image.height * 0.7), image.height - 400), image.width])
        pixels = F.convert_image_dtype(F.resize(pixels, [480, 480], antialias=False), torch.uint8)
        inputs = (pixels.float() / 255).permute(1, 2, 0).unsqueeze(0)
        prefix = "SpeciesNet/efficientnetv2-m/"
        taps = [model.get_submodule(prefix + stage) for stage in
                ("stem_activation/mul_1", "block3e_add/add", "top_activation/mul_1")]
    else:
        scale = name[-1]
        weights = getattr(models, f"EfficientNet_V2_{scale.upper()}_Weights").IMAGENET1K_V1
        model = getattr(models, "efficientnet_v2_" + scale)().eval()
        model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
        transform = weights.transforms()
        classes = weights.meta["categories"]
        inputs = transform(image).unsqueeze(0)
        resized = F.resize(image, transform.resize_size, transform.interpolation)
        pixels = F.pil_to_tensor(F.center_crop(resized, transform.crop_size))
        taps = [model.features[0], model.features[3], model.features[-1]]
    F.to_pil_image(pixels).save(args.output / f"{name}-input.png")
    for key, layer in zip(("stem", "stage3", "top"), taps):
        def capture(_, __, value, key=key):
            references[key] = sample(value)
            if key == "top":
                references["pooled"] = sample(value.mean((2, 3)))
        layer.register_forward_hook(capture)
    logits = model(inputs)[0]
    probs = logits.softmax(0)
    references["logits"] = logits.tolist()
    references["classes"] = [dict(class_id=i, class_name=classes[i], confidence=probs[i].item())
                             for i in probs.topk(5).indices.tolist()]
    (args.output / f"{name}-reference.json").write_text(json.dumps(references), encoding="utf-8")


if __name__ == "__main__":
    main()
