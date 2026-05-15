from __future__ import annotations

import asyncio
import subprocess
import sys
import warnings
from pathlib import Path

import nbformat
from nbclient import NotebookClient


KERNEL_NAME = "ai-cnn"


if sys.platform == "win32":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def ensure_local_kernel() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ipykernel",
            "install",
            "--prefix",
            sys.prefix,
            "--name",
            KERNEL_NAME,
            "--display-name",
            "Python (ai-cnn)",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    notebook_path = project_root / "notebooks" / "cnn_smoke_test.ipynb"
    ensure_local_kernel()

    notebook = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=300,
        kernel_name=KERNEL_NAME,
        resources={"metadata": {"path": str(project_root)}},
    )
    client.execute()
    print(f"Executed {notebook_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
