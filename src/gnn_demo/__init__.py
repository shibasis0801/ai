"""Small graph neural network demos."""

from .message_passing import MessagePassingResult, train_message_passing_demo
from .pyg_example import PyGResult, train_pyg_demo

__all__ = [
    "MessagePassingResult",
    "PyGResult",
    "train_message_passing_demo",
    "train_pyg_demo",
]

