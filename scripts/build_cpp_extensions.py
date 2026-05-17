from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


def run(command: list[str], *, quiet: bool = False) -> None:
    if not quiet:
        print("+", " ".join(command))

    completed = subprocess.run(command, capture_output=quiet, text=True)
    if completed.returncode != 0:
        if quiet:
            sys.stdout.write(completed.stdout)
            sys.stderr.write(completed.stderr)
        raise subprocess.CalledProcessError(completed.returncode, command)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def cmake_executable() -> str:
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("CMake is not on PATH. Run `uv sync` and retry with `uv run python ...`.")
    return cmake


def pybind11_cmake_dir() -> str:
    return subprocess.check_output([sys.executable, "-m", "pybind11", "--cmakedir"], text=True).strip()


def ninja_executable() -> str | None:
    try:
        import ninja

        candidate = Path(ninja.BIN_DIR) / ("ninja.exe" if os.name == "nt" else "ninja")
        if candidate.exists():
            return str(candidate)
    except Exception:
        pass
    return shutil.which("ninja")


def configure(cmake: str, source_dir: Path, build_dir: Path, *, quiet: bool = False) -> None:
    command = [
        cmake,
        "-S",
        str(source_dir),
        "-B",
        str(build_dir),
        f"-Dpybind11_DIR={pybind11_cmake_dir()}",
        f"-DPython_EXECUTABLE={sys.executable}",
    ]

    ninja = ninja_executable()
    if os.name == "nt" and shutil.which("cl") is None:
        command.extend(["-G", "Visual Studio 17 2022", "-A", "x64"])
    elif ninja is not None:
        command.extend(["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}", "-DCMAKE_BUILD_TYPE=Release"])

    run(command, quiet=quiet)


def find_built_module(build_dir: Path) -> Path:
    suffixes = (".pyd", ".so", ".dylib")
    candidates = sorted(
        path
        for path in build_dir.rglob("_ai_cpp*")
        if path.is_file() and path.suffix.lower() in suffixes
    )
    if not candidates:
        raise FileNotFoundError(f"Could not find built _ai_cpp module under {build_dir}.")
    return candidates[-1]


def source_files(source_dir: Path) -> list[Path]:
    suffixes = {".cpp", ".cxx", ".cc", ".hpp", ".hxx", ".hh", ".h"}
    return sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file() and (path.suffix.lower() in suffixes or path.name == "CMakeLists.txt")
    )


def source_fingerprint(source_dir: Path) -> str:
    digest = hashlib.sha256()
    digest.update(sys.version.encode())
    digest.update(str(sysconfig.get_config_var("EXT_SUFFIX")).encode())
    digest.update(metadata.version("pybind11").encode())

    for path in source_files(source_dir):
        digest.update(path.relative_to(source_dir).as_posix().encode())
        digest.update(path.read_bytes())

    return digest.hexdigest()[:16]


def copy_module(module_path: Path, package_dir: Path, source_dir: Path) -> Path:
    cache_dir = package_dir / "_native_cache" / source_fingerprint(source_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / module_path.name

    if destination.exists():
        return destination

    shutil.copy2(module_path, destination)
    return destination


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build local C++ extensions for the AI study repo.")
    parser.add_argument("--quiet", action="store_true", help="Only print output when the build fails.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = project_root()
    source_dir = root / "cpp" / "ai_cpp"
    build_dir = root / "build" / "cpp" / "ai_cpp"
    package_dir = root / "src" / "cpp_demos"

    cmake = cmake_executable()
    configure(cmake, source_dir, build_dir, quiet=args.quiet)
    run([cmake, "--build", str(build_dir), "--config", "Release", "--parallel"], quiet=args.quiet)
    destination = copy_module(find_built_module(build_dir), package_dir, source_dir)
    if not args.quiet:
        print(f"Built native extension: {destination}")


if __name__ == "__main__":
    main()
