"""PyTorch export graph for the native point head on the pinned YOLO26 backbone."""

import torch
from torch import nn
from torch.nn import functional as F


class PointRefinement(nn.Module):
    def __init__(self, conv, width: int, skip: int):
        super().__init__()
        self.project = conv(width, width // 2, 1)
        self.fuse = conv(width // 2 + skip, width // 2, 3)

    def forward(self, x, lateral):
        context = F.interpolate(self.project(x), scale_factor=2, mode="nearest")
        return self.fuse(torch.cat((context, lateral), dim=1))


class PointGraph(nn.Module):
    def __init__(self, layers: nn.Sequential, stride: int):
        super().__init__()
        # The adapter verifies the source checkout before constructing the layers.
        from ultralytics.nn.modules import Conv
        from ultralytics.utils.torch_utils import initialize_weights

        if stride not in (1, 2, 4, 8, 16):
            raise ValueError(f"unsupported point stride {stride}")
        self.model = layers[:17]
        width = self.model[-1].cv2.conv.out_channels
        self.tower = Conv(width, width, 3, 2 if stride == 16 else 1)
        self.refinement = nn.ModuleList()
        for resolution, skip in ((4, self.model[2].cv2.conv.out_channels),
                                 (2, self.model[0].conv.out_channels), (1, 3)):
            if stride <= resolution:
                self.refinement.append(PointRefinement(Conv, width, skip))
                width //= 2
        self.heatmap = nn.Conv2d(width, 1, 1)
        self.offsets = nn.Conv2d(width, 2, 1)
        initialize_weights(self)  # YOLO batch-normalization epsilon for the decoder too.

    def forward(self, images):
        x = images
        features = []
        for layer in self.model:
            if isinstance(layer.f, list):
                x = [x if i == -1 else features[i] for i in layer.f]
            elif layer.f != -1:
                x = features[layer.f]
            x = layer(x)
            features.append(x)
        x = self.tower(x)
        for stage, lateral in zip(self.refinement, (features[2], features[0], images)):
            x = stage(x, lateral)
        return self.heatmap(x), self.offsets(x)
