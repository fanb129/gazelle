"""Reuse native dense/sparse DINOv3 paths with device-independent weight loading."""
from pathlib import Path
import torch
from torch import nn

from gazelle.routing.backbone import RoutedDinoV3Backbone


class GazeSpotBackbone(RoutedDinoV3Backbone):
    def __init__(self):
        # The legacy constructor restores saved CUDA locations before model.to().
        # Build the same native architecture and load its frozen weights on CPU.
        nn.Module.__init__(self)
        self.model = torch.hub.load("dinov3", "dinov3_vitb16", source="local", pretrained=False)
        path = Path("checkpoints/dinov3_vitb16_pretrain.pth")
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.out_indices = [2, 5, 8, 11]
        self.requires_grad_(False).eval()
