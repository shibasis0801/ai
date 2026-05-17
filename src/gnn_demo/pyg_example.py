from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from .graph_data import make_toy_graph


@dataclass(frozen=True)
class PyGResult:
    device: str
    torch_geometric_version: str
    initial_loss: float
    final_loss: float
    accuracy: float
    predictions: list[int]


class TinyPyGGCN(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, num_classes: int) -> None:
        super().__init__()
        self.conv1 = GCNConv(in_features, hidden_features)
        self.conv2 = GCNConv(hidden_features, num_classes)

    def forward(self, data: Data) -> torch.Tensor:
        x = F.relu(self.conv1(data.x, data.edge_index))
        return self.conv2(x, data.edge_index)


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def train_pyg_demo(epochs: int = 250, seed: int = 17) -> PyGResult:
    import torch_geometric

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, edge_index, labels = make_toy_graph()
    data = Data(x=x, edge_index=edge_index, y=labels).to(device)

    model = TinyPyGGCN(
        in_features=data.num_node_features,
        hidden_features=8,
        num_classes=2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.01)

    losses: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(data)
        loss = F.cross_entropy(logits, data.y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))

    with torch.no_grad():
        logits = model(data)
        accuracy = _accuracy(logits, data.y)
        predictions = logits.argmax(dim=1).detach().cpu().tolist()

    if device.type == "cuda":
        torch.cuda.synchronize()

    if accuracy < 1.0:
        raise RuntimeError(f"PyTorch Geometric GCN did not fit the toy graph: accuracy={accuracy:.3f}")

    return PyGResult(
        device=str(device),
        torch_geometric_version=torch_geometric.__version__,
        initial_loss=losses[0],
        final_loss=losses[-1],
        accuracy=accuracy,
        predictions=predictions,
    )


def main() -> int:
    result = train_pyg_demo()
    print(json.dumps(asdict(result), indent=2))
    return 0

