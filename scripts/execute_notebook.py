from __future__ import annotations

import asyncio
import subprocess
import sys
import warnings
from pathlib import Path

import nbformat
from nbclient import NotebookClient


KERNEL_NAME = "ai"
DEFAULT_NOTEBOOK = Path("notebooks/cnn_smoke_test.ipynb")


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
            "Python (ai)",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def resolve_notebook(project_root: Path, argv: list[str]) -> Path:
    notebook_path = Path(argv[0]) if argv else DEFAULT_NOTEBOOK
    if not notebook_path.is_absolute():
        notebook_path = project_root / notebook_path
    return notebook_path


def execute_notebook(notebook_path: Path, project_root: Path) -> None:
    ensure_local_kernel()
    notebook = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=300,
        kernel_name=KERNEL_NAME,
        resources={"metadata": {"path": str(project_root)}},
    )
    client.execute()


def main(argv: list[str] | None = None) -> int:
    project_root = Path(__file__).resolve().parents[1]
    notebook_path = resolve_notebook(project_root, list(argv or sys.argv[1:]))
    execute_notebook(notebook_path, project_root)
    print(f"Executed {notebook_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

