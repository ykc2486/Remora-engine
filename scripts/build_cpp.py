#!/usr/bin/env python3
"""Fetch matching ONNX Runtime C/C++ headers and build `cpp/build/draw-chess-cpp`."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADERS_DIR = REPO_ROOT / ".cache" / "ort_headers"
CPP_DIR = REPO_ROOT / "cpp"
BUILD_DIR = CPP_DIR / "build"

ORT_HEADERS = [
    "onnxruntime_c_api.h",
    "onnxruntime_cxx_api.h",
    "onnxruntime_cxx_inline.h",
    "onnxruntime_float16.h",
    "onnxruntime_ep_c_api.h",
    "onnxruntime_ep_device_ep_metadata_keys.h",
    "onnxruntime_run_options_config_keys.h",
    "onnxruntime_session_options_config_keys.h",
    "onnxruntime_lite_custom_op.h",
    "cpu_provider_factory.h",
    "tensorrt_provider_options.h",
]

OPTIONAL_HEADERS = {
    "onnxruntime_ep_c_api.h",
    "onnxruntime_ep_device_ep_metadata_keys.h",
    "onnxruntime_lite_custom_op.h",
    "cpu_provider_factory.h",
    "tensorrt_provider_options.h",
}


def detect_ort_version() -> str:
    """Read installed ONNX Runtime version from .venv site-packages."""
    info_py = (
        REPO_ROOT
        / ".venv"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "onnxruntime"
        / "capi"
        / "build_and_package_info.py"
    )
    if info_py.is_file():
        m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", info_py.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    try:
        import onnxruntime as ort

        return str(ort.__version__)
    except Exception:
        return "1.32.0"


def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "draw-chess-build-cpp/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _resolve_ref(version: str) -> str:
    """Verify tag `v<version>` exists on microsoft/onnxruntime, else fall back to closest tag/main."""
    candidates = [f"v{version}", f"rel-{version}", "main"]
    for ref in candidates:
        test_url = (
            f"https://raw.githubusercontent.com/microsoft/onnxruntime/{ref}"
            "/include/onnxruntime/core/session/onnxruntime_c_api.h"
        )
        try:
            _http_get(test_url, timeout=15)
            print(f"[build_cpp] Using microsoft/onnxruntime ref: {ref}")
            return ref
        except urllib.error.HTTPError as exc:
            print(f"[build_cpp] ref {ref} unavailable (HTTP {exc.code})")
    # Query latest release as final fallback
    try:
        data = json.loads(
            _http_get("https://api.github.com/repos/microsoft/onnxruntime/releases?per_page=10").decode()
        )
        for rel in data:
            tag = rel.get("tag_name", "")
            if tag:
                print(f"[build_cpp] Fallback release tag: {tag}")
                return tag
    except Exception as exc:
        print(f"[build_cpp] Release query failed: {exc}", file=sys.stderr)
    return "main"


def _extract_includes(header_text: str) -> list[str]:
    return re.findall(r'^\s*#include\s+"([^"]+)"', header_text, flags=re.MULTILINE)


def fetch_headers(version: str, force: bool = False) -> None:
    HEADERS_DIR.mkdir(parents=True, exist_ok=True)
    required_core = ["onnxruntime_c_api.h", "onnxruntime_cxx_api.h", "onnxruntime_cxx_inline.h"]
    if not force and all((HEADERS_DIR / h).is_file() for h in required_core):
        print(f"[build_cpp] ORT headers already cached in {HEADERS_DIR}")
        return

    ref = _resolve_ref(version)
    base_url = f"https://raw.githubusercontent.com/microsoft/onnxruntime/{ref}/include/onnxruntime/core/session"

    # Also check provider header location if needed
    alt_bases = [
        base_url,
        f"https://raw.githubusercontent.com/microsoft/onnxruntime/{ref}/include/onnxruntime/core/providers/cpu",
        f"https://raw.githubusercontent.com/microsoft/onnxruntime/{ref}/include/onnxruntime/core/providers/tensorrt",
        f"https://raw.githubusercontent.com/microsoft/onnxruntime/{ref}/include/onnxruntime/core/providers/cuda",
    ]

    fetched: set[str] = set()
    queue: list[str] = list(ORT_HEADERS)

    while queue:
        name = queue.pop(0)
        if name in fetched or "/" in name:
            continue
        out_path = HEADERS_DIR / name
        downloaded = False
        for base in alt_bases:
            url = f"{base}/{name}"
            try:
                raw = _http_get(url, timeout=30)
                out_path.write_bytes(raw)
                fetched.add(name)
                downloaded = True
                print(f"[build_cpp] Downloaded {name} ({len(raw):,} bytes) from {base.rsplit('/', 1)[-1]}")
                # Follow local quoted includes automatically
                for inc in _extract_includes(raw.decode("utf-8", errors="ignore")):
                    if inc not in fetched and inc not in queue and "/" not in inc:
                        queue.append(inc)
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    continue
                raise
        if not downloaded and name not in OPTIONAL_HEADERS:
            raise RuntimeError(f"Failed to download required ONNX Runtime header: {name}")

    # Report ORT_API_VERSION from downloaded onnxruntime_c_api.h
    c_api_text = (HEADERS_DIR / "onnxruntime_c_api.h").read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"#define\s+ORT_API_VERSION\s+(\d+)", c_api_text)
    if m:
        print(f"[build_cpp] Header ORT_API_VERSION = {m.group(1)} (installed libonnxruntime version = {version})")


def build_cpp() -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cfg_cmd = [
        "cmake",
        "-S",
        str(CPP_DIR),
        "-B",
        str(BUILD_DIR),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    print(f"[build_cpp] Configuring: {' '.join(cfg_cmd)}")
    subprocess.run(cfg_cmd, check=True)

    bld_cmd = ["cmake", "--build", str(BUILD_DIR), "-j", str(os.cpu_count() or 4)]
    print(f"[build_cpp] Building: {' '.join(bld_cmd)}")
    subprocess.run(bld_cmd, check=True)

    exe = BUILD_DIR / "draw-chess-cpp"
    if not exe.is_file():
        raise RuntimeError(f"Expected binary not found: {exe}")
    print(f"[build_cpp] Built successfully: {exe} ({exe.stat().st_size:,} bytes)")
    return exe


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch ORT C++ headers and build draw-chess-cpp.")
    parser.add_argument("--headers-only", action="store_true", help="Only fetch ORT headers")
    parser.add_argument("--force-headers", action="store_true", help="Re-download ORT headers")
    parser.add_argument("--version", default=None, help="Override ORT version tag")
    args = parser.parse_args()

    version = args.version or detect_ort_version()
    fetch_headers(version, force=args.force_headers)
    if not args.headers_only:
        build_cpp()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
