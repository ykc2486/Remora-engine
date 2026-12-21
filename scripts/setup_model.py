#!/usr/bin/env python3
"""Download Lc0 network, convert .pb.gz -> .onnx, inspect metadata, and optionally benchmark."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import stat
import struct
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from tqdm import tqdm

DEFAULT_PB_URL = (
    "https://storage.lczero.org/files/networks-contrib/"
    "t1-256x10-distilled-swa-2432500.pb.gz"
)
DEFAULT_PB_SHA256 = (
    "bc27a6cae8ad36f2b9a80a6ad9dabb0d6fda25b1e7f481a79bc359e14f563406"
)
DEFAULT_LC0_TAG = "v0.31.2"
DEFAULT_WIN_FALLBACK_URL = (
    f"https://github.com/LeelaChessZero/lc0/releases/download/"
    f"{DEFAULT_LC0_TAG}/lc0-{DEFAULT_LC0_TAG}-windows-cpu-dnnl.zip"
)

INPUT_FORMAT_NAMES: dict[int, str] = {
    0: "INPUT_UNKNOWN",
    1: "INPUT_CLASSICAL_112_PLANE",
    2: "INPUT_112_WITH_CASTLING_PLANE",
    3: "INPUT_112_WITH_CANONICALIZATION",
    4: "INPUT_112_WITH_CANONICALIZATION_HECTOPLIES",
    5: "INPUT_112_WITH_CANONICALIZATION_V2",
    132: "INPUT_112_WITH_CANONICALIZATION_HECTOPLIES_ARMAGEDDON",
    133: "INPUT_112_WITH_CANONICALIZATION_V2_ARMAGEDDON",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, desc: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".tmp")
    req = urllib.request.Request(
        url, headers={"User-Agent": "draw-chess-setup/0.1"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None
        with tmp_path.open("wb") as out, tqdm(
            total=total_bytes,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=desc or dest.name,
        ) as pbar:
            while True:
                chunk = resp.read(128 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                pbar.update(len(chunk))
    os.replace(tmp_path, dest)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("Unexpected EOF while reading protobuf varint")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _skip_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire_type={wire_type}")


def _parse_proto_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    fields: list[tuple[int, int, Any]] = []
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 1:
            fields.append((field_num, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, buf[pos : pos + length]))
            pos += length
        elif wire_type == 5:
            fields.append((field_num, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire_type={wire_type}")
    return fields


def inspect_pb_gz(pb_path: Path) -> dict[str, Any]:
    """Read Lc0 Net protobuf header (magic, format.encoding, network_format.*)."""
    with gzip.open(pb_path, "rb") as f:
        raw = f.read()

    # Parse top-level Net message without reading the large weights payload:
    # 1=magic (fixed32), 2=license (string), 3=min_version (EngineVersion),
    # 4=format (Format), 5=training_params, 10=weights (Weights).
    pos = 0
    magic: int | None = None
    format_bytes: bytes | None = None
    while pos < len(raw):
        tag, pos = _read_varint(raw, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 5:
            magic = struct.unpack("<I", raw[pos : pos + 4])[0]
            pos += 4
        elif field_num == 4 and wire_type == 2:
            length, pos = _read_varint(raw, pos)
            format_bytes = raw[pos : pos + length]
            pos += length
        elif field_num == 10 and wire_type == 2:
            length, pos = _read_varint(raw, pos)
            pos += length
        else:
            pos = _skip_field(raw, pos, wire_type)
        if format_bytes is not None and magic is not None:
            break

    encoding_val = None
    network_format: dict[str, int] = {}
    if format_bytes is not None:
        for fnum, wtype, val in _parse_proto_fields(format_bytes):
            if fnum == 1 and wtype == 0:
                encoding_val = int(val)
            elif fnum == 2 and wtype == 2:
                nf_map = {
                    1: "input",
                    2: "output",
                    3: "network",
                    4: "policy",
                    5: "value",
                    6: "moves_left",
                    7: "default_activation",
                }
                for nf_num, nf_wt, nf_val in _parse_proto_fields(val):
                    if nf_wt == 0 and nf_num in nf_map:
                        network_format[nf_map[nf_num]] = int(nf_val)

    input_fmt = network_format.get("input", 0)
    return {
        "magic": hex(magic) if magic is not None else None,
        "encoding": encoding_val,
        "input_format": input_fmt,
        "input_format_name": INPUT_FORMAT_NAMES.get(
            input_fmt, f"UNKNOWN_{input_fmt}"
        ),
        "network_format": network_format,
    }


def _find_cached_lc0(cache_tools: Path) -> Path | None:
    if sys.platform.startswith("win"):
        candidates = [
            cache_tools / "lc0.exe",
            cache_tools / "lc0" / "lc0.exe",
        ]
        for p in cache_tools.glob("**/lc0.exe"):
            candidates.append(p)
    else:
        candidates = [cache_tools / "lc0"]
    for c in candidates:
        if c.is_file() and (sys.platform.startswith("win") or os.access(c, os.X_OK)):
            return c
    return None


def _fetch_windows_lc0(cache_tools: Path) -> Path:
    lc0_dir = cache_tools / "lc0"
    lc0_dir.mkdir(parents=True, exist_ok=True)
    asset_url = DEFAULT_WIN_FALLBACK_URL
    asset_name = f"lc0-{DEFAULT_LC0_TAG}-windows-cpu-dnnl.zip"
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/LeelaChessZero/lc0/releases/latest",
            headers={"User-Agent": "draw-chess-setup/0.1"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            release = json.loads(resp.read().decode("utf-8"))
        for asset in release.get("assets", []):
            name = asset.get("name", "")
            if name.endswith("windows-cpu-dnnl.zip"):
                asset_url = asset["browser_download_url"]
                asset_name = name
                break
    except Exception as exc:
        print(
            f"[setup_model] Warning: GitHub latest release lookup failed ({exc}); "
            f"using fallback {DEFAULT_WIN_FALLBACK_URL}",
            file=sys.stderr,
        )

    zip_path = cache_tools / asset_name
    if not zip_path.exists():
        download_file(asset_url, zip_path, desc=asset_name)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(lc0_dir)
    for exe in lc0_dir.glob("**/lc0.exe"):
        return exe
    raise RuntimeError(f"lc0.exe not found after extracting {zip_path}")


def _build_linux_lc0(cache_tools: Path, lc0_tag: str) -> Path:
    for tool in ("git", "meson", "ninja", "g++"):
        if shutil.which(tool) is None:
            raise RuntimeError(
                f"Required build tool '{tool}' not found on PATH. "
                f"Install git, meson, ninja, and g++ (or pass --lc0-bin)."
            )

    src_dir = cache_tools / "lc0-src"
    if not src_dir.exists():
        src_dir.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"[setup_model] Shallow-cloning LeelaChessZero/lc0 ({lc0_tag}) into {src_dir}..."
        )
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                lc0_tag,
                "--recurse-submodules",
                "--shallow-submodules",
                "https://github.com/LeelaChessZero/lc0.git",
                str(src_dir),
            ],
            check=True,
        )

    build_dir = src_dir / "build-cli"
    built_bin = build_dir / "lc0"
    if not built_bin.is_file():
        if not (build_dir / "build.ninja").exists():
            subprocess.run(
                [
                    "meson",
                    "setup",
                    str(build_dir),
                    str(src_dir),
                    "-Dbuild_backends=false",
                    "-Dgtest=false",
                    "-Dbuildtype=release",
                ],
                check=True,
            )
        subprocess.run(
            ["ninja", "-C", str(build_dir), "lc0"],
            check=True,
        )

    dest_bin = cache_tools / "lc0"
    dest_bin.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_bin, dest_bin)
    dest_bin.chmod(dest_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return dest_bin


def resolve_lc0_binary(
    lc0_bin_arg: str | None, cache_tools: Path, lc0_tag: str
) -> Path:
    if lc0_bin_arg:
        p = Path(lc0_bin_arg).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--lc0-bin does not exist: {p}")
        return p

    env_bin = shutil.which("lc0")
    if env_bin:
        return Path(env_bin)

    cached = _find_cached_lc0(cache_tools)
    if cached is not None:
        return cached

    if sys.platform.startswith("win"):
        return _fetch_windows_lc0(cache_tools)
    if sys.platform.startswith("linux"):
        return _build_linux_lc0(cache_tools, lc0_tag)
    raise RuntimeError(
        f"Automatic lc0 provisioning is unsupported on {platform.system()}; "
        f"install lc0 and pass --lc0-bin."
    )


def convert_with_lczerolens(pb_path: Path, onnx_path: Path) -> None:
    import lczerolens  # type: ignore[import-not-found]  # noqa: F401
    from lczerolens import LczeroModel  # type: ignore[import-not-found]

    model = LczeroModel.from_path(str(pb_path))
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "to_onnx"):
        model.to_onnx(str(onnx_path))
    else:
        raise RuntimeError("Installed lczerolens does not expose LczeroModel.to_onnx")


def _trace_output_op_types(model_proto: Any, output_name: str) -> list[str]:
    producer: dict[str, Any] = {}
    for node in model_proto.graph.node:
        for out in node.output:
            producer[out] = node

    ops: list[str] = []
    cur = output_name
    visited: set[str] = set()
    while cur in producer and cur not in visited:
        visited.add(cur)
        node = producer[cur]
        ops.append(node.op_type)
        if node.op_type not in {"Identity", "Cast", "Reshape", "Flatten", "Squeeze"}:
            break
        if not node.input:
            break
        cur = node.input[0]
    return ops


def inspect_onnx_model(onnx_path: Path) -> dict[str, Any]:
    import numpy as np
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(onnx_path), load_external_data=False)
    graph = model.graph

    if not graph.input:
        raise RuntimeError(f"ONNX graph has no inputs: {onnx_path}")
    inp = graph.input[0]
    inp_shape = [
        d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else d.dim_param or -1
        for d in inp.type.tensor_type.shape.dim
    ]

    outputs_info: list[dict[str, Any]] = []
    wdl_output: dict[str, Any] | None = None
    policy_output: dict[str, Any] | None = None

    for out in graph.output:
        shape = [
            d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else d.dim_param or -1
            for d in out.type.tensor_type.shape.dim
        ]
        op_trace = _trace_output_op_types(model, out.name)
        info = {
            "name": out.name,
            "shape": shape,
            "terminal_ops": op_trace,
            "has_softmax": any(op in {"Softmax", "LogSoftmax"} for op in op_trace),
        }
        outputs_info.append(info)
        last_dim = shape[-1] if shape else None
        lname = out.name.lower()
        if last_dim == 3 or "wdl" in lname:
            wdl_output = info
        elif last_dim == 1858 or "policy" in lname:
            policy_output = info

    if wdl_output is None or policy_output is None:
        raise RuntimeError(
            f"Could not identify WDL and Policy outputs in {onnx_path}: {outputs_info}"
        )

    # Verify numerically with ONNX Runtime on a zero tensor
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    dummy = np.zeros((1, 112, 8, 8), dtype=np.float32)
    res_map = dict(
        zip(
            [o.name for o in sess.get_outputs()],
            sess.run(None, {inp.name: dummy}),
        )
    )
    wdl_sample = res_map[wdl_output["name"]][0]
    pol_sample = res_map[policy_output["name"]][0]

    wdl_sum = float(np.sum(wdl_sample))
    wdl_in_01 = bool(np.all(wdl_sample >= -1e-5) and np.all(wdl_sample <= 1.0 + 1e-5))
    wdl_is_probs = bool(wdl_output["has_softmax"] or (wdl_in_01 and abs(wdl_sum - 1.0) < 1e-3))

    pol_sum = float(np.sum(pol_sample))
    pol_in_01 = bool(np.all(pol_sample >= -1e-5) and np.all(pol_sample <= 1.0 + 1e-5))
    policy_is_probs = bool(
        ("Softmax" in policy_output["terminal_ops"])
        or (pol_in_01 and abs(pol_sum - 1.0) < 1e-3)
    )

    return {
        "input_name": inp.name,
        "input_shape": inp_shape,
        "wdl_output_name": wdl_output["name"],
        "wdl_output_shape": wdl_output["shape"],
        "wdl_terminal_ops": wdl_output["terminal_ops"],
        "wdl_is_probs": wdl_is_probs,
        "policy_output_name": policy_output["name"],
        "policy_output_shape": policy_output["shape"],
        "policy_terminal_ops": policy_output["terminal_ops"],
        "policy_is_probs": policy_is_probs,
        "all_outputs": outputs_info,
    }


def benchmark_onnx(onnx_path: Path, num_threads: int = 4) -> dict[str, float]:
    import time
    import numpy as np
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(42)

    def _run_bench(batch_size: int, warmup: int, iters: int) -> tuple[float, float]:
        x = (rng.random((batch_size, 112, 8, 8)) > 0.85).astype(np.float32)
        for _ in range(warmup):
            sess.run(None, {input_name: x})
        t0 = time.perf_counter()
        for _ in range(iters):
            sess.run(None, {input_name: x})
        dt = time.perf_counter() - t0
        pos_per_sec = (batch_size * iters) / dt
        ms_per_batch = (dt * 1000.0) / iters
        return pos_per_sec, ms_per_batch

    s_pos, s_ms = _run_bench(1, warmup=15, iters=100)
    b16_pos, b16_ms = _run_bench(16, warmup=5, iters=30)
    b64_pos, b64_ms = _run_bench(64, warmup=3, iters=15)

    print(f"\n[benchmark] CPUExecutionProvider (intra_op_num_threads={num_threads}):")
    print(f"  Batch= 1 : {s_pos:8.1f} pos/s  ({s_ms:6.2f} ms/batch)")
    print(f"  Batch=16 : {b16_pos:8.1f} pos/s  ({b16_ms:6.2f} ms/batch)")
    print(f"  Batch=64 : {b64_pos:8.1f} pos/s  ({b64_ms:6.2f} ms/batch)")
    return {
        "single_pos_per_sec": s_pos,
        "single_ms": s_ms,
        "batch16_pos_per_sec": b16_pos,
        "batch16_ms": b16_ms,
        "batch64_pos_per_sec": b64_pos,
        "batch64_ms": b64_ms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download Lc0 .pb.gz network, convert to ONNX, and inspect metadata."
    )
    parser.add_argument("--pb-url", default=DEFAULT_PB_URL)
    parser.add_argument("--pb-sha256", default=DEFAULT_PB_SHA256)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/tools"))
    parser.add_argument("--lc0-bin", default=None, help="Explicit path to lc0 binary")
    parser.add_argument("--lc0-tag", default=DEFAULT_LC0_TAG)
    parser.add_argument(
        "--onnx-url",
        default=None,
        help="Optional direct ONNX download URL (skips lc0 conversion)",
    )
    parser.add_argument(
        "--use-lczerolens",
        action="store_true",
        help="Fallback to lczerolens if lc0 conversion is skipped/unavailable",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()

    models_dir: Path = args.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    pb_filename = Path(args.pb_url.split("?")[0]).name
    stem = pb_filename[:-6] if pb_filename.endswith(".pb.gz") else pb_filename
    pb_path = models_dir / pb_filename
    onnx_path = models_dir / f"{stem}.onnx"
    meta_path = models_dir / f"{stem}.meta.json"

    # 1. Download & verify .pb.gz
    need_download = args.force or not pb_path.exists()
    if not need_download:
        actual = sha256_file(pb_path)
        if args.pb_sha256 and actual.lower() != args.pb_sha256.lower():
            print(
                f"[setup_model] Existing {pb_path} SHA-256 mismatch ({actual}); re-downloading."
            )
            need_download = True
        else:
            print(f"[setup_model] Verified existing {pb_path} (sha256={actual[:16]}...).")

    if need_download:
        print(f"[setup_model] Downloading {args.pb_url} -> {pb_path}")
        download_file(args.pb_url, pb_path, desc=pb_filename)
        actual = sha256_file(pb_path)
        if args.pb_sha256 and actual.lower() != args.pb_sha256.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {pb_path}: expected {args.pb_sha256}, got {actual}"
            )
        print(f"[setup_model] Verified SHA-256: {actual}")

    pb_sha = sha256_file(pb_path)

    # 2. Inspect .pb.gz protobuf header
    pb_meta = inspect_pb_gz(pb_path)
    print(
        f"[setup_model] .pb.gz InputFormat: {pb_meta['input_format']} "
        f"({pb_meta['input_format_name']})"
    )

    # 3. Convert .pb.gz -> .onnx
    if args.force or not onnx_path.exists():
        if args.onnx_url:
            print(f"[setup_model] Downloading ONNX directly from {args.onnx_url}")
            download_file(args.onnx_url, onnx_path, desc=onnx_path.name)
        else:
            try:
                lc0_bin = resolve_lc0_binary(args.lc0_bin, args.cache_dir, args.lc0_tag)
                print(f"[setup_model] Converting with lc0 binary: {lc0_bin}")
                tmp_onnx = onnx_path.with_name(onnx_path.name + ".tmp")
                subprocess.run(
                    [
                        str(lc0_bin),
                        "leela2onnx",
                        f"--input={pb_path}",
                        f"--output={tmp_onnx}",
                    ],
                    check=True,
                )
                os.replace(tmp_onnx, onnx_path)
            except Exception as exc:
                if args.use_lczerolens:
                    print(
                        f"[setup_model] lc0 conversion failed ({exc}); trying lczerolens..."
                    )
                    convert_with_lczerolens(pb_path, onnx_path)
                else:
                    raise
    else:
        print(f"[setup_model] Using existing ONNX model: {onnx_path}")

    onnx_sha = sha256_file(onnx_path)

    # 4. Inspect ONNX graph and write .meta.json
    onnx_meta = inspect_onnx_model(onnx_path)
    meta = {
        "model_stem": stem,
        "pb_file": str(pb_path),
        "onnx_file": str(onnx_path),
        "pb_sha256": pb_sha,
        "onnx_sha256": onnx_sha,
        **pb_meta,
        **onnx_meta,
    }
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    print(f"[setup_model] Wrote metadata sidecar: {meta_path}")
    print(json.dumps(meta, indent=2))

    if args.benchmark:
        benchmark_onnx(onnx_path, num_threads=args.num_threads)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
