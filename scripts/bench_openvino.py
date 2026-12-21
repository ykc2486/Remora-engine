"""Benchmark ONNX model throughput using OpenVINO EP (Arc 140V GPU vs NPU 4.0 vs CPU).

Usage on Windows (Intel Core Ultra 7 256V):
    uv pip install onnxruntime-openvino onnx
    uv run --no-sync python scripts/bench_openvino.py --model models/t1-256x10-distilled-swa-2432500.fp16.onnx --batch-sizes 1 16 32
    uv run --no-sync python scripts/bench_openvino.py --model models/t1-256x10-distilled-swa-2432500.fp16.onnx --devices NPU --static-batch 16
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def make_static_batch_onnx(src: Path, batch_size: int) -> Path:
    """Create a static-batch copy of an ONNX model (helpful for NPU compilers)."""
    import onnx

    dst = src.with_name(f"{src.stem}.b{batch_size}{src.suffix}")
    if dst.is_file():
        return dst
    model = onnx.load(str(src))
    for inp in model.graph.input:
        dims = inp.type.tensor_type.shape.dim
        if dims:
            dims[0].dim_value = batch_size
    for out in model.graph.output:
        dims = out.type.tensor_type.shape.dim
        if dims:
            dims[0].dim_value = batch_size
    onnx.save(model, str(dst))
    return dst


def bench_device(model_path: Path, device: str, batch_size: int, warmup: int, iters: int) -> None:
    import onnxruntime as ort

    providers = [
        (
            "OpenVINOExecutionProvider",
            {
                "device_type": device,
                "precision": "FP16" if device in ("GPU", "NPU") else "FP32",
            },
        )
    ]
    print(f"\n=== device={device} batch={batch_size} model={model_path.name} ===", flush=True)
    try:
        sess = ort.InferenceSession(str(model_path), providers=providers)
    except Exception as exc:
        print(f"  [SKIP] Failed to create session: {exc}")
        return

    print(f"  Active providers: {sess.get_providers()}")
    inp = sess.get_inputs()[0]
    inp_name = inp.name
    shape = (batch_size, 112, 8, 8)
    x = np.zeros(shape, dtype=np.float32)

    try:
        for _ in range(warmup):
            sess.run(None, {inp_name: x})
        t0 = time.perf_counter()
        for _ in range(iters):
            sess.run(None, {inp_name: x})
        dt = time.perf_counter() - t0
        pps = (iters * batch_size) / max(dt, 1e-9)
        print(f"  Throughput: {pps:.1f} pos/s ({dt * 1000 / (iters * batch_size):.2f} ms/pos)")
    except Exception as exc:
        print(f"  [FAIL] Inference failed: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="models/t1-256x10-distilled-swa-2432500.fp16.onnx",
        help="Path to ONNX model",
    )
    parser.add_argument("--devices", nargs="+", default=["GPU", "NPU", "CPU"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 16, 32])
    parser.add_argument("--static-batch", type=int, default=0, help="Export static batch ONNX for NPU")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    for dev in args.devices:
        for bs in args.batch_sizes:
            target = model_path
            if args.static_batch > 0 and dev == "NPU":
                if bs != args.static_batch:
                    continue
                target = make_static_batch_onnx(model_path, args.static_batch)
            bench_device(target, dev, bs, args.warmup, args.iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
