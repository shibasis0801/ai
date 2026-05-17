from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

_NATIVE_MODULE = "cpp_demos._ai_cpp"
_NATIVE_SUFFIXES = {".pyd", ".so", ".dylib"}
_SOURCE_SUFFIXES = {".cpp", ".cxx", ".cc", ".hpp", ".hxx", ".hh", ".h"}
_TRUE_VALUES = {"1", "true", "yes", "on"}


def load_native() -> ModuleType:
    root = _project_root()
    built = False

    if _NATIVE_MODULE in sys.modules:
        return sys.modules[_NATIVE_MODULE]

    if root is None:
        return importlib.import_module(_NATIVE_MODULE)

    if root is not None and _needs_build(root):
        _build_extension(root)
        built = True

    try:
        return _load_from_cache(root)
    except ImportError:
        if root is not None and not built and _auto_build_enabled():
            _build_extension(root)
            importlib.invalidate_caches()
            return _load_from_cache(root)

        raise ImportError(
            "Could not import cpp_demos._ai_cpp. "
            "Run `uv run python scripts/build_cpp_extensions.py`, or keep "
            "AI_CPP_AUTO_BUILD enabled so the extension can build on first import."
        )


def _project_root() -> Path | None:
    start = Path(__file__).resolve()
    for path in [start.parent, *start.parents]:
        if (path / "pyproject.toml").exists() and (path / "cpp" / "ai_cpp").exists():
            return path
    return None


def _auto_build_enabled() -> bool:
    return os.environ.get("AI_CPP_AUTO_BUILD", "1").strip().lower() not in {"0", "false", "no", "off"}


def _force_build_enabled() -> bool:
    return os.environ.get("AI_CPP_FORCE_BUILD", "0").strip().lower() in _TRUE_VALUES


def _needs_build(root: Path) -> bool:
    if not _auto_build_enabled():
        return False
    if _force_build_enabled():
        return True

    built_modules = _cached_modules(root)
    if not built_modules:
        return True

    sources = _source_files(root)
    if not sources:
        return False

    newest_source = max(path.stat().st_mtime for path in sources)
    newest_module = max(path.stat().st_mtime for path in built_modules)
    return newest_source > newest_module


def _cached_modules(root: Path) -> list[Path]:
    package_dir = root / "src" / "cpp_demos"
    cache_dir = package_dir / "_native_cache"
    return sorted(
        (
            path
            for path in cache_dir.rglob("_ai_cpp*")
            if path.is_file() and path.suffix.lower() in _NATIVE_SUFFIXES
        ),
        key=lambda path: path.stat().st_mtime,
    )


def _source_files(root: Path) -> list[Path]:
    source_root = root / "cpp" / "ai_cpp"
    if not source_root.exists():
        return []

    return sorted(
        path
        for path in source_root.rglob("*")
        if path.is_file() and (path.suffix.lower() in _SOURCE_SUFFIXES or path.name == "CMakeLists.txt")
    )


def _build_extension(root: Path) -> None:
    script = root / "scripts" / "build_cpp_extensions.py"
    if not script.exists():
        raise ImportError(f"Missing C++ build script: {script}")

    completed = subprocess.run(
        [sys.executable, str(script), "--quiet"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise ImportError(
            "C++ extension auto-build failed.\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )


def _load_from_cache(root: Path) -> ModuleType:
    candidates = _cached_modules(root)
    if not candidates:
        raise ImportError("No cached C++ extension module exists yet.")

    return _load_extension(candidates[-1])


def _load_extension(path: Path) -> ModuleType:
    loader = importlib.machinery.ExtensionFileLoader(_NATIVE_MODULE, str(path))
    spec = importlib.util.spec_from_file_location(_NATIVE_MODULE, path, loader=loader)
    if spec is None:
        raise ImportError(f"Could not create import spec for {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[_NATIVE_MODULE] = module

    try:
        loader.exec_module(module)
    except Exception:
        sys.modules.pop(_NATIVE_MODULE, None)
        raise

    return module
