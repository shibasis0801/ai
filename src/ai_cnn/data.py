from __future__ import annotations

import torch


def make_toy_batch(
    batch_size: int = 128,
    image_size: int = 16,
    noise: float = 0.08,
    device: torch.device | str | None = None,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a tiny two-class image batch with an obvious left/right cue."""
    if image_size < 12:
        raise ValueError("image_size must be at least 12 for the toy pattern")

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    images = torch.randn(
        batch_size,
        1,
        image_size,
        image_size,
        generator=generator,
    ) * noise
    labels = torch.randint(0, 2, (batch_size,), generator=generator)

    top = image_size // 4
    bottom = image_size - top
    left_start = image_size // 4
    left_end = image_size // 2
    right_start = image_size // 2
    right_end = image_size - image_size // 4

    left_mask = labels == 0
    right_mask = ~left_mask
    images[left_mask, 0, top:bottom, left_start:left_end] += 1.0
    images[right_mask, 0, top:bottom, right_start:right_end] += 1.0

    if device is not None:
        images = images.to(device)
        labels = labels.to(device)

    return images, labels

