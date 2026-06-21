"""
Models registry — factory functions that return PyTorch model instances
with a consistent API (`test_model()` for victims, plain `nn.Module` for surrogates).

Many of the inline model classes in the original scripts (`WideResNetVictim`,
`ConvNeXtVictim`, `ResNet50Victim`, etc.) are thin wrappers around stock
architectures from `pytorch_ood`, `timm`, or `torchvision.models` plus a
custom `test_model()` method. Instead of lifting each wrapper as its own
file, this module provides factory functions.

For surrogates with substantial custom code (e.g., `ResNetCIFARSurrogate`,
`ResNet50CIFARSurrogate`), those live in their own files (`models/resnet_cifar.py`).

Usage::

    from models.registry import build_victim, build_surrogate
    victim = build_victim("wideresnet_cifar100", checkpoint_path="/path/to/wrn.pth")
    surrogate_cls = build_surrogate("resnet_cifar_surrogate")  # class, not instance
"""
from pathlib import Path
from typing import Optional, Type

import torch
import torch.nn as nn


def build_victim(arch: str, checkpoint_path: Optional[str] = None,
                 num_classes: Optional[int] = None,
                 device: Optional[torch.device] = None) -> nn.Module:
    """Build a victim model. Loads checkpoint if provided."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if arch in ("alexnet",):
        # CIFAR-10 AlexNet — already in models/alexnet.py
        from models.alexnet import Alexnet
        nc = num_classes or 10
        m = Alexnet("victim", nc)
    elif arch == "wideresnet_cifar100":
        from pytorch_ood.model import WideResNet
        m = WideResNet(num_classes=num_classes or 100, pretrained=None)
    elif arch == "convnext_base_food101":
        import timm
        m = timm.create_model("convnext_base", pretrained=False,
                              num_classes=num_classes or 10)
    elif arch == "resnet50_oxford_pets":
        from torchvision.models import resnet50
        m = resnet50(weights=None)
        if num_classes:
            m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "resnet18_pathmnist":
        from torchvision.models import resnet18
        m = resnet18(weights=None)
        if num_classes:
            m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown victim arch: {arch!r}")

    if checkpoint_path and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            m.load_state_dict(ckpt["model_state_dict"])
        else:
            m.load_state_dict(ckpt)

    return m.to(device)


def build_surrogate(arch: str) -> Type[nn.Module]:
    """Return the surrogate CLASS (not instance) — caller instantiates it."""
    if arch == "alexnet_surrogate":
        from models.alexnet_surrogate import AlexnetSurrogate
        return AlexnetSurrogate
    if arch == "alexnet_surrogate_scalable":
        from models.alexnet_surrogate_scalable import AlexnetSurrogateScalable
        return AlexnetSurrogateScalable
    if arch == "alexnet_surrogate_food101":
        from models.alexnet_surrogate_food101 import AlexnetSurrogateFood101
        return AlexnetSurrogateFood101
    if arch == "resnet_cifar_surrogate":
        from models.resnet_cifar import ResNetCIFARSurrogate
        return ResNetCIFARSurrogate
    if arch == "resnet50_surrogate":
        # Use torchvision's stock resnet50 as a fallback class.
        # Paper-specific tweaks (input adaptation, etc.) happen in the train_surrogate scripts.
        from torchvision.models import resnet50
        # Return a callable factory wrapped to look like a class
        class ResNet50Surrogate(nn.Module):
            def __init__(self, name="surrogate", num_classes=10):
                super().__init__()
                self.name = name
                self.model = resnet50(weights=None)
                self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
            def forward(self, x):
                return self.model(x)
        return ResNet50Surrogate
    if arch == "resnet18_surrogate":
        from torchvision.models import resnet18
        class ResNet18Surrogate(nn.Module):
            def __init__(self, name="surrogate", num_classes=10):
                super().__init__()
                self.name = name
                self.model = resnet18(weights=None)
                self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
            def forward(self, x):
                return self.model(x)
        return ResNet18Surrogate

    raise ValueError(f"Unknown surrogate arch: {arch!r}")
