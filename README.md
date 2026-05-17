# ai

A single uv-based workspace for AI study notebooks, exercises, and small
reusable PyTorch/CUDA code.

The shape is deliberately flat:

- `notebooks/` holds study notebooks directly.
- `src/` holds importable Python code when a notebook needs reusable helpers.
- `cpp/` holds native C++ extensions when Python notebooks need faster or lower-level code.
- `scripts/` holds small repo utilities.

Use one short slug for an exercise or book section, then mirror it only if you
need code:

```text
notebooks/
  handsonpytorch12.ipynb
  grokking_deep_rl_01.ipynb
  neuroscience_spikes_01.ipynb

src/
  handsonpytorch12/
    __init__.py
```

Notebooks should orchestrate: import code, set parameters, run experiments, and
record observations. When a notebook cell becomes long or reusable, move it into
`src/<same_slug>/`.

## Setup

```powershell
uv sync
```

## Quick Checks And Demos

```powershell
uv run ai-check
uv run gnn-demo
uv run pyg-demo
uv run neuro-demo
uv run cpp-smoke
```

- `ai-check` trains a tiny CNN on synthetic images and requires CUDA.
- `gnn-demo` trains a tiny from-scratch message-passing GNN in PyTorch.
- `pyg-demo` trains a similar tiny GNN using PyTorch Geometric.
- `neuro-demo` simulates a leaky integrate-and-fire neuron in Brian2.
- `cpp-smoke` imports a C++ pybind11 extension and runs a small 2D cross-correlation.

## C++ From Notebooks

Native experiments live under `cpp/` and expose small Python modules through
pybind11. The current C++ demo is `cpp/ai_cpp`, which builds `cpp_demos._ai_cpp`
and exposes:

- `Matrix`, a tiny row-major C++ matrix struct.
- `cross_correlate2d`, a 2D cross-correlation function with stride and zero padding.

In ordinary Python or notebooks, just import the package:

```python
from cpp_demos import Matrix, cross_correlate2d
```

The extension auto-builds on first import if it is missing, or if the C++ source
is newer than the compiled module. For an explicit rebuild:

```powershell
uv run python scripts\build_cpp_extensions.py
```

Set `AI_CPP_AUTO_BUILD=0` to disable import-time builds, or
`AI_CPP_FORCE_BUILD=1` to force one import-time rebuild in a fresh Python process.
After changing C++ in an already-running notebook kernel, restart the kernel
before importing again; compiled extension modules are not safely hot-reloadable.

`litgen` is installed too, so larger future C++ APIs can move from hand-written
pybind11 bindings to generated bindings when that becomes worth it.

## Run Notebooks

Run the default CUDA smoke-test notebook:

```powershell
uv run python scripts\execute_notebook.py
```

Run any specific notebook:

```powershell
uv run python scripts\execute_notebook.py notebooks\handsonpytorch12.ipynb
uv run python scripts\execute_notebook.py notebooks\cpp_extension_demo.ipynb
```

Generated datasets, model weights, build outputs, and run artifacts should stay
in ignored folders like `data/`, `outputs/`, `runs/`, `checkpoints/`, or `build/`.
