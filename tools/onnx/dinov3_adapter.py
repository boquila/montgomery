"""Portable inference graph for Montgomery's DINOv3 embedding and point artifacts."""
from pathlib import Path

import torch
from safetensors.torch import load_file
from contracts import output_names
from dinov3_specs import ENCODERS
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, spec):
        super().__init__()
        width = spec.width
        self.head_dim = spec.head_dim
        hidden = width * (2 if spec.head_dim == 128 else 4)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=spec.head_dim != 128)
        self.proj = nn.Linear(width, width)
        self.scale1 = nn.Parameter(torch.full((width,), 1e-5))
        self.norm2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, hidden)
        self.gate = nn.Linear(width, hidden) if spec.gated else None
        self.fc2 = nn.Linear(hidden, width)
        self.scale2 = nn.Parameter(torch.full((width,), 1e-5))

    @staticmethod
    def rotate(x, sin, cos):
        prefix, patch = x[:, :, :5], x[:, :, 5:]
        a, b = patch.chunk(2, dim=-1)
        return torch.cat((prefix, patch * cos + torch.cat((-b, a), dim=-1) * sin), dim=2)

    def forward(self, x, sin, cos):
        b, n, width = x.shape
        bias = self.qkv.bias
        if bias is not None:
            query, key, value = bias.chunk(3)
            bias = torch.cat((query, torch.zeros_like(key), value))
        projected = F.linear(self.norm1(x), self.qkv.weight, bias)
        q, k, v = projected.reshape(b, n, 3, width // self.head_dim, self.head_dim).permute(2, 0, 3, 1, 4).unbind()
        q, k = self.rotate(q, sin, cos), self.rotate(k, sin, cos)
        attention = ((q @ k.transpose(-2, -1)) / self.head_dim**0.5).softmax(dim=-1)
        x = x + self.proj((attention @ v).transpose(1, 2).reshape(b, n, width)) * self.scale1
        y = self.norm2(x)
        hidden = self.fc1(y)
        hidden = F.gelu(hidden) if self.gate is None else F.silu(hidden) * self.gate(y)
        return x + self.fc2(hidden) * self.scale2


def normalize(x):
    mean = x.new_tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    return (x - mean) / std


class Encoder(nn.Module):
    def __init__(self, spec):
        super().__init__()
        width = spec.width
        self.patch_embed = nn.Conv2d(3, width, 16, stride=16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.storage_tokens = nn.Parameter(torch.zeros(1, 4, width))
        self.register_buffer("periods", 100 ** (torch.arange(spec.head_dim // 4) / (spec.head_dim // 4)))
        self.blocks = nn.ModuleList(Block(spec) for _ in range(spec.depth))
        self.norm = nn.LayerNorm(width)

    def forward(self, x, intermediate):
        patches = self.patch_embed(normalize(x))
        b, c, h, w = patches.shape
        yy = (torch.arange(h, device=x.device, dtype=x.dtype) + 0.5) * 2 / h - 1
        xx = (torch.arange(w, device=x.device, dtype=x.dtype) + 0.5) * 2 / w - 1
        coords = torch.stack(torch.meshgrid(yy, xx, indexing="ij"), dim=-1).reshape(h*w, 2, 1)
        angles = ((coords * (2 * torch.pi) / self.periods).reshape(h*w, -1)).repeat(1, 2)
        x = torch.cat((self.cls_token.expand(b, -1, -1), self.storage_tokens.expand(b, -1, -1),
                       patches.flatten(2).transpose(1, 2)), dim=1)
        sin, cos = angles.sin().to(x.dtype), angles.cos().to(x.dtype)
        taps = []
        for i, block in enumerate(self.blocks):
            x = block(x, sin, cos)
            if intermediate and (i + 1) % (len(self.blocks) // 4) == 0:
                taps.append(self.norm(x)[:, 5:].transpose(1, 2).reshape(b, c, h, w))
        if intermediate:
            return taps
        x = self.norm(x)
        return x[:, 0], x[:, 5:].transpose(1, 2).reshape(b, c, h, w)


class ConvBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dwconv = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, 4 * width)
        self.pwconv2 = nn.Linear(4 * width, width)
        self.gamma = nn.Parameter(torch.full((width,), 1e-6))

    def forward(self, x):
        y = self.norm(self.dwconv(x).permute(0, 2, 3, 1))
        y = self.pwconv2(F.gelu(self.pwconv1(y))) * self.gamma
        return x + y.permute(0, 3, 1, 2)


class Downsample(nn.Module):
    def __init__(self, input_width, output_width, stem):
        super().__init__()
        self.stem = stem
        k = 4 if stem else 2
        self.conv = nn.Conv2d(input_width, output_width, k, stride=k)
        self.norm = nn.LayerNorm(output_width if stem else input_width, eps=1e-6)

    def forward(self, x):
        if self.stem:
            x = self.conv(x)
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x if self.stem else self.conv(x)


class ConvNext(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.downsample = nn.ModuleList()
        self.stages = nn.ModuleList()
        self.norm = nn.LayerNorm(spec.width, eps=1e-6)
        prev = 3
        for i, depth in enumerate((3, 3, spec.depth, 3)):
            width = spec.width // (8 >> i)
            self.downsample.append(Downsample(prev, width, i == 0))
            self.stages.append(nn.Sequential(*(ConvBlock(width) for _ in range(depth))))
            prev = width

    def forward(self, x, intermediate):
        x = normalize(x)
        taps = []
        for down, stage in zip(self.downsample, self.stages):
            x = stage(down(x))
            if intermediate:
                taps.append(x)
        if intermediate:
            return taps
        return self.norm(x.mean(dim=(-2, -1))), self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class EmbeddingGraph(nn.Module):
    def __init__(self, scale):
        super().__init__()
        spec = ENCODERS[scale]
        self.body = Encoder(spec) if spec.head_dim else None
        self.convnext = None if spec.head_dim else ConvNext(spec)

    @property
    def encoder(self):
        return self.body if self.body is not None else self.convnext

    def forward(self, images):
        return self.encoder(images, False)


class Fusion(nn.Module):
    def __init__(self, width, channels, factor):
        super().__init__()
        self.factor = factor
        self.project = nn.Conv2d(width, channels * factor**2, 1)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, tap, context, size):
        x = F.pixel_shuffle(self.project(tap), self.factor)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=True)
        if context is not None:
            x = x + F.interpolate(context, size=size, mode="bilinear", align_corners=True)
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class PointGraph(EmbeddingGraph):
    def __init__(self, stride, scale):
        super().__init__(scale)
        spec = ENCODERS[scale]
        channels = 96 if spec.width <= 384 or scale == "convnext-tiny" else 256
        self.stride = stride
        self.fusion = nn.ModuleList()
        for i, r in enumerate((32, 16, 8, 4)):
            width = spec.width if spec.head_dim else spec.width >> i
            factor = max(1, 16 // max(stride, r)) if spec.head_dim else 1
            self.fusion.append(Fusion(width, channels, factor))
        self.refine = nn.ModuleList()
        width = channels
        for r in (2, 1):
            if stride <= r:
                self.refine.append(nn.Conv2d(width, width // 2, 3, padding=1))
                width //= 2
        self.heatmap = nn.Conv2d(width, 1, 1)
        self.offsets = nn.Conv2d(width, 2, 1)

    def forward(self, images):
        h, w = images.shape[-2:]
        taps = self.encoder(images, True)
        x = None
        for stage, tap, r in zip(self.fusion, reversed(taps), (32, 16, 8, 4)):
            stride = max(r, self.stride)
            x = stage(tap, x, ((h + stride - 1) // stride, (w + stride - 1) // stride))
        for conv, r in zip(self.refine, (2, 1)):
            x = F.relu(conv(F.interpolate(x, size=(h // r, w // r), mode="bilinear", align_corners=True)))
        return self.heatmap(x), self.offsets(x)


def build(manifest: dict, workdir: Path):
    scale = manifest["scale"]
    with torch.device("meta"):
        if manifest["task"] == "embeddings":
            model = EmbeddingGraph(scale)
        else:
            model = PointGraph(manifest["point_stride"], scale)
    model.load_state_dict(load_file(str(workdir / manifest["weights_file"])), strict=True, assign=True)
    return model.eval(), output_names(manifest["task"], manifest["profile"], manifest["family"])
