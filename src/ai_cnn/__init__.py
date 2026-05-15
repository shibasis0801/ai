"""Tiny PyTorch CUDA CNN smoke-test package."""

from .device import describe_device, get_device
from .model import TinyCNN
from .train import SmokeResult, train_smoke_test

__all__ = [
    "SmokeResult",
    "TinyCNN",
    "describe_device",
    "get_device",
    "train_smoke_test",
]

