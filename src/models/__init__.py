"""Model registry for Milestone 2 classifiers (extensible to EfficientNet, ViT, etc.)."""
from __future__ import annotations

from typing import Any

import torch.nn as nn

from src.models.resnet import BasicBlock, ResNet64, count_parameters, summarize_resnet

MODEL_REGISTRY = {
    "resnet64": ResNet64,
}


def build_model(arch: str, **kwargs: Any) -> nn.Module:
    """Instantiate a registered model architecture from scratch."""
    key = arch.lower().strip()
    if key not in MODEL_REGISTRY:
        supported = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown architecture '{arch}'. Supported: {supported}")
    return MODEL_REGISTRY[key](**kwargs)


__all__ = [
    "BasicBlock",
    "ResNet64",
    "MODEL_REGISTRY",
    "build_model",
    "count_parameters",
    "summarize_resnet",
]
