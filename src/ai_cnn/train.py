from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .data import make_toy_batch
from .device import describe_device, get_device
from .model import TinyCNN


@dataclass(frozen=True)
class SmokeResult:
    device: str
    torch_version: str
    torch_cuda_runtime: str | None
    cuda_available: bool
    cuda_device_name: str | None
    num_parameters: int
    initial_loss: float
    final_loss: float
    eval_accuracy: float


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def train_smoke_test(
    *,
    steps: int = 30,
    batch_size: int = 128,
    learning_rate: float = 0.03,
    require_cuda: bool = True,
    seed: int = 7,
) -> SmokeResult:
    """Train a tiny CNN long enough to prove PyTorch + CUDA are working."""
    torch.manual_seed(seed)
    device = get_device(prefer_cuda=True)
    if require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA was required, but torch.cuda.is_available() is false")

    model = TinyCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []

    for step in range(steps):
        images, labels = make_toy_batch(
            batch_size=batch_size,
            device=device,
            seed=seed + step,
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))

    model.eval()
    with torch.no_grad():
        images, labels = make_toy_batch(
            batch_size=batch_size,
            device=device,
            seed=seed + 10_000,
        )
        eval_logits = model(images)
        accuracy = _accuracy(eval_logits, labels)

    if device.type == "cuda":
        torch.cuda.synchronize()

    if accuracy < 0.95:
        raise RuntimeError(f"Toy CNN accuracy was too low: {accuracy:.3f}")

    device_info = describe_device()
    return SmokeResult(
        device=str(device),
        torch_version=torch.__version__,
        torch_cuda_runtime=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        cuda_device_name=device_info.get("cuda_device_name"),
        num_parameters=sum(parameter.numel() for parameter in model.parameters()),
        initial_loss=losses[0],
        final_loss=losses[-1],
        eval_accuracy=accuracy,
    )


def main() -> int:
    result = train_smoke_test()
    print(json.dumps(asdict(result), indent=2))
    return 0

