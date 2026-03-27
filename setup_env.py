"""Setup helper for venv310 dependencies and Re-ID readiness."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from typing import Iterable


def run_cmd(cmd: list[str]) -> None:
    """Run command and raise if it fails."""
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def is_installed(import_name: str) -> bool:
    """Check if an import can be resolved without importing it."""
    return importlib.util.find_spec(import_name) is not None


def validate_env() -> None:
    """Ensure setup runs inside Python 3.10 and venv310."""
    print(f"Using Python: {sys.executable}")
    version_ok = (sys.version_info.major, sys.version_info.minor) == (3, 10)
    venv_ok = "venv310" in str(sys.executable).lower()
    if version_ok and venv_ok:
        return

    print("Please activate venv310 before running the project")
    print("Expected Python version: 3.10")
    print(f"Detected Python version: {sys.version_info.major}.{sys.version_info.minor}")
    raise SystemExit(1)


def install_missing_packages(packages: Iterable[tuple[str, str]]) -> None:
    """Install package only if import is missing."""
    for import_name, pip_name in packages:
        if is_installed(import_name):
            print(f"OK: {pip_name}")
            continue
        run_cmd([sys.executable, "-m", "pip", "install", pip_name])


def install_torch_cpu_if_needed() -> None:
    """Install torch family from CPU index only when missing."""
    missing_torch = [name for name in ("torch", "torchvision", "torchaudio") if not is_installed(name)]
    if not missing_torch:
        print("OK: torch/torchvision/torchaudio")
        return

    run_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "torch",
            "torchvision",
            "torchaudio",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        ]
    )


def ensure_torchreid() -> None:
    """Install torchreid with fallback source install for compatibility."""
    if is_installed("torchreid"):
        print("OK: torchreid")
        return

    try:
        run_cmd([sys.executable, "-m", "pip", "install", "torchreid"])
    except subprocess.CalledProcessError:
        run_cmd([sys.executable, "-m", "pip", "install", "Cython", "gdown", "tensorboard", "setuptools<82"])
        run_cmd(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-build-isolation",
                "git+https://github.com/KaiyangZhou/deep-person-reid.git",
            ]
        )


def validate_torchreid_runtime() -> None:
    """Required validation before running main pipeline."""
    try:
        import torchreid  # noqa: F401

        print("torchreid loaded successfully")
    except ImportError:
        print("ERROR: torchreid not installed. Re-ID will not work.")
        raise SystemExit(1)


def main() -> None:
    validate_env()
    run_cmd([sys.executable, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])

    install_torch_cpu_if_needed()
    install_missing_packages(
        [
            ("ultralytics", "ultralytics"),
            ("cv2", "opencv-python"),
            ("numpy", "numpy"),
            ("sklearn", "scikit-learn"),
            ("deep_sort_realtime", "deep-sort-realtime"),
            ("gdown", "gdown"),
            ("tensorboard", "tensorboard"),
        ]
    )

    ensure_torchreid()
    validate_torchreid_runtime()
    print("Environment setup complete.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"Setup failed while running: {exc.cmd}")
        raise SystemExit(exc.returncode)
