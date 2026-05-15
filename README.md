# ai

Tiny uv + PyTorch CUDA project for checking that the local GPU stack works.

## Setup

```powershell
uv sync
```

## Run the CUDA CNN check

```powershell
uv run python -m ai_cnn
```

The check builds a tiny CNN, creates synthetic image batches, trains for a few
steps on CUDA, and verifies that the final accuracy is high enough for the toy
task.

## Run the notebook

```powershell
uv run python scripts/execute_notebook.py
```

The notebook is intentionally thin: it imports project code and orchestrates the
same check instead of holding implementation details inline.

