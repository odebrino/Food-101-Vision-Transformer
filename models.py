"""Frozen ImageNet feature extractors for the Food-101 linear classifiers."""

from pathlib import Path

import timm
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

DEIT = "deit_tiny_patch16_224.fb_in1k"
RESNET = "resnet18"
DEIT_WEIGHTS = Path("local-data/pretrained/deit_tiny.safetensors")
RESNET_WEIGHTS = Path("local-data/pretrained/resnet18-f37072fd.pth")


class DishClassifier(nn.Module):
    def __init__(self, backbone, feature_count, class_count):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.head = nn.Linear(feature_count, class_count)

    def train(self, mode=True):
        super().train(mode)
        # Keep batch-normalization statistics fixed during head training.
        self.backbone.eval()
        return self

    @torch.no_grad()
    def extract_features(self, images):
        return self.backbone(images)

    def forward(self, images):
        return self.head(self.extract_features(images))


def build_classifier(name, class_count, pretrained=True, *, deit_weights=None):
    if name == DEIT:
        if pretrained and deit_weights is None and DEIT_WEIGHTS.exists():
            deit_weights = DEIT_WEIGHTS
        config = {"file": str(deit_weights)} if pretrained and deit_weights is not None else None
        backbone = timm.create_model(
            DEIT, pretrained=pretrained, pretrained_cfg_overlay=config, num_classes=0
        )
        feature_count = backbone.num_features
    elif name == RESNET:
        local_weights = pretrained and RESNET_WEIGHTS.is_file()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained and not local_weights else None
        backbone = resnet18(weights=weights)
        if local_weights:
            backbone.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu", weights_only=True))
        feature_count = backbone.fc.in_features
        backbone.fc = nn.Identity()
    else:
        raise ValueError(f"Unknown model: {name}")
    return DishClassifier(backbone, feature_count, class_count)


def image_transform():
    return ResNet18_Weights.IMAGENET1K_V1.transforms()
