from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .graph_data import make_toy_graph


@dataclass(frozen=True)
class MessagePassingResult:
    device: str
    initial_loss: float
    final_loss: float
    accuracy: float
    predictions: list[int]


class MeanMessagePassingLayer(nn.Module):
    """A tiny GraphSAGE-style mean aggregation layer."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(in_features, out_features)
        self.neighbor_linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        source, target = edge_index
        neighbor_sum = torch.zeros_like(x)
        neighbor_sum.index_add_(0, target, x[source])

        degree = torch.bincount(target, minlength=x.size(0)).clamp_min(1)
        neighbor_mean = neighbor_sum / degree.unsqueeze(1)
        return self.self_linear(x) + self.neighbor_linear(neighbor_mean)


class TinyMessagePassingGNN(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, num_classes: int) -> None:
        super().__init__()
        self.layer1 = MeanMessagePassingLayer(in_features, hidden_features)
        self.layer2 = MeanMessagePassingLayer(hidden_features, hidden_features)
        self.classifier = nn.Linear(hidden_features, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.layer1(x, edge_index))
        x = F.relu(self.layer2(x, edge_index))
        return self.classifier(x)


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def train_message_passing_demo(epochs: int = 250, seed: int = 11) -> MessagePassingResult:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, edge_index, labels = make_toy_graph(device=device)

    model = TinyMessagePassingGNN(
        in_features=x.size(1),
        hidden_features=8,
        num_classes=2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.01)

    losses: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, edge_index)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))

    with torch.no_grad():
        logits = model(x, edge_index)
        accuracy = _accuracy(logits, labels)
        predictions = logits.argmax(dim=1).detach().cpu().tolist()

    if device.type == "cuda":
        torch.cuda.synchronize()

    if accuracy < 1.0:
        raise RuntimeError(f"Message-passing GNN did not fit the toy graph: accuracy={accuracy:.3f}")

    return MessagePassingResult(
        device=str(device),
        initial_loss=losses[0],
        final_loss=losses[-1],
        accuracy=accuracy,
        predictions=predictions,
    )


def main() -> int:
    result = train_message_passing_demo()
    print(json.dumps(asdict(result), indent=2))
    return 0

