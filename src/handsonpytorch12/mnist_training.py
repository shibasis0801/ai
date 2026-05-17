from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


@dataclass(frozen=True)
class Metrics:
    loss: float
    accuracy: float


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_mnist_loaders(
    data_dir: str | Path = "data/mnist",
    batch_size: int = 128,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=True,
        transform=transform,
    )
    test_data = datasets.MNIST(
        root=str(data_dir),
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def _metrics(total_loss: float, correct: int, seen: int) -> Metrics:
    return Metrics(loss=total_loss / seen, accuracy=correct / seen)


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> Metrics:
    model.train()
    total_loss = 0.0
    correct = 0
    seen = 0

    for batch_index, (features, labels) in enumerate(data_loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.detach().cpu()) * batch_size
        correct += int((logits.argmax(dim=1) == labels).sum().detach().cpu())
        seen += batch_size

    return _metrics(total_loss, correct, seen)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> Metrics:
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0

    for batch_index, (features, labels) in enumerate(data_loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(features)
        loss = loss_fn(logits, labels)

        batch_size = labels.size(0)
        total_loss += float(loss.detach().cpu()) * batch_size
        correct += int((logits.argmax(dim=1) == labels).sum().detach().cpu())
        seen += batch_size

    return _metrics(total_loss, correct, seen)


def train_mnist(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module | None = None,
    device: torch.device | None = None,
    epochs: int = 3,
    max_train_batches: int | None = None,
    max_eval_batches: int | None = None,
) -> list[dict[str, float | int]]:
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    device = device or get_device()
    model.to(device)

    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            max_batches=max_train_batches,
        )
        test_metrics = evaluate(
            model,
            test_loader,
            loss_fn,
            device,
            max_batches=max_eval_batches,
        )
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_metrics.loss,
            "train_accuracy": train_metrics.accuracy,
            "test_loss": test_metrics.loss,
            "test_accuracy": test_metrics.accuracy,
        }
        history.append(row)
        print(
            f"epoch {epoch:02d} | "
            f"train loss {train_metrics.loss:.4f}, acc {train_metrics.accuracy:.3f} | "
            f"test loss {test_metrics.loss:.4f}, acc {test_metrics.accuracy:.3f}"
        )

    return history
