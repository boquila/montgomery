"""Width, transformer depth and attention head dimension of the released DINOv3 encoders."""

from typing import NamedTuple


class EncoderSpec(NamedTuple):
    width: int
    depth: int
    head_dim: int = 0
    gated: bool = False

    @property
    def stride(self):
        return 16 if self.head_dim else 32


ENCODERS = {
    "vits16": EncoderSpec(384, 12, 64),
    "vits16plus": EncoderSpec(384, 12, 64, True),
    "vitb16": EncoderSpec(768, 12, 64),
    "vitl16": EncoderSpec(1024, 24, 64),
    "vith16plus": EncoderSpec(1280, 32, 64, True),
    "vit7b16": EncoderSpec(4096, 40, 128, True),
    "convnext-tiny": EncoderSpec(768, 9),
    "convnext-small": EncoderSpec(768, 27),
    "convnext-base": EncoderSpec(1024, 27),
    "convnext-large": EncoderSpec(1536, 27),
}
