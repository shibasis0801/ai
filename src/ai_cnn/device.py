from __future__ import annotations

import torch


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_device() -> dict[str, object]:
    device = get_device()
    info: dict[str, object] = {
        "torch_version": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "selected_device": str(device),
    }

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            {
                "cuda_device_name": props.name,
                "cuda_capability": f"{props.major}.{props.minor}",
                "cuda_memory_gb": round(props.total_memory / 1024**3, 2),
            }
        )

    return info

