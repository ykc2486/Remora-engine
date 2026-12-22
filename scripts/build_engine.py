#!/usr/bin/env python3
"""Build the Remora engine (`engine/`) in Release mode and print the binary's path.

    uv run python scripts/build_engine.py

Needs CMake and a C++20 compiler: GCC or Clang on Linux, Visual Studio Build Tools on Windows.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from draw_chess.analyzer import REMORA_BUILD_DIR, find_remora_binary

ENGINE_DIR = REMORA_BUILD_DIR.parent
INSTALL_HINT = (
    "Install CMake and a C++20 compiler.\n"
    "  Linux (Debian/Ubuntu): sudo apt install build-essential cmake\n"
    "  Windows: winget install Kitware.CMake, plus Visual Studio Build Tools with the\n"
    '           "Desktop development with C++" workload'
)


class ToolchainError(RuntimeError):
    """CMake or a usable compiler is missing."""


def build() -> Path:
    cmake = shutil.which("cmake")
    if cmake is None:
        raise ToolchainError(f"CMake was not found on PATH. {INSTALL_HINT}")
    # No -G: CMake's default is Make on Linux and Visual Studio on Windows.
    configure = [cmake, "-S", str(ENGINE_DIR), "-B", str(REMORA_BUILD_DIR), "-DCMAKE_BUILD_TYPE=Release"]
    if subprocess.run(configure, stdout=sys.stderr).returncode != 0:
        raise ToolchainError(
            f"CMake could not configure the build (see its messages above). {INSTALL_HINT}"
        )
    env = {**os.environ}
    env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", str(os.cpu_count() or 1))
    subprocess.run(
        [cmake, "--build", str(REMORA_BUILD_DIR), "--config", "Release", "--target", "remora"],
        env=env,
        stdout=sys.stderr,
        check=True,
    )
    binary = find_remora_binary()
    if binary is None:
        raise RuntimeError(f"The build succeeded but no binary appeared in {REMORA_BUILD_DIR}")
    return binary


def main() -> int:
    try:
        print(build())
    except ToolchainError as exc:
        print(exc, file=sys.stderr)
        return 1
    except subprocess.CalledProcessError:
        print("The engine did not compile (see the compiler messages above).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
