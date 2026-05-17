from __future__ import annotations

import torch


def make_toy_graph(device: torch.device | str | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a tiny two-community graph for node classification."""
    x = torch.tensor(
        [
            [1.00, 0.05, 0.10],
            [0.90, 0.10, 0.00],
            [0.82, 0.20, 0.10],
            [0.55, 0.45, 0.20],
            [0.45, 0.55, 0.20],
            [0.15, 0.85, 0.10],
            [0.05, 0.95, 0.00],
            [0.10, 0.90, 0.10],
        ],
        dtype=torch.float32,
    )
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)

    undirected_edges = [
        (0, 1),
        (0, 2),
        (1, 2),
        (1, 3),
        (2, 3),
        (3, 4),
        (4, 5),
        (4, 6),
        (5, 6),
        (5, 7),
        (6, 7),
    ]
    edges = undirected_edges + [(dst, src) for src, dst in undirected_edges]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    if device is not None:
        x = x.to(device)
        y = y.to(device)
        edge_index = edge_index.to(device)

    return x, edge_index, y

