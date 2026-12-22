"""Evaluator protocol and ONNX Runtime (OpenVINO / CUDA / CPU) implementation for Lc0 networks."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Sequence

import chess
import numpy as np

from draw_chess.encoding import (
    POLICY_SIZE,
    InputFormat,
    encode_batch,
    move_to_policy_index,
)

_DLL_DIR_HANDLES: list[object] = []


if TYPE_CHECKING:
    import onnxruntime as ort


def _ensure_openvino_dlls_loaded() -> Path | None:
    """Ensure OpenVINO native DLLs (openvino.dll) are discoverable on Windows."""
    if sys.platform != "win32":
        return None

    candidates: list[Path] = []
    try:
        import openvino  # type: ignore[import-untyped]

        candidates.append(Path(openvino.__file__).resolve().parent / "libs")
    except Exception:
        pass

    candidates.append(
        Path(sys.prefix) / "Lib" / "site-packages" / "openvino" / "libs"
    )
    repo_venv_libs = (
        Path(__file__).resolve().parents[2]
        / ".venv"
        / "Lib"
        / "site-packages"
        / "openvino"
        / "libs"
    )
    candidates.append(repo_venv_libs)

    for libs_dir in candidates:
        if libs_dir.is_dir() and (libs_dir / "openvino.dll").is_file():
            libs_str = str(libs_dir)
            if hasattr(os, "add_dll_directory"):
                _DLL_DIR_HANDLES.append(os.add_dll_directory(libs_str))
            cur_path = os.environ.get("PATH", "")
            path_entries = cur_path.split(os.pathsep) if cur_path else []
            if libs_str not in path_entries:
                os.environ["PATH"] = (
                    f"{libs_str}{os.pathsep}{cur_path}" if cur_path else libs_str
                )
            return libs_dir
    return None


def _normalize_provider(provider: str | None) -> str:
    """Normalize provider name into canonical form."""
    if not provider or provider.strip().lower() == "auto":
        return "auto"
    p = provider.strip().lower()
    aliases = {
        "gpu": "openvino_gpu",
        "openvino": "openvino_gpu",
        "openvino:gpu": "openvino_gpu",
        "openvino_gpu": "openvino_gpu",
        "npu": "openvino_npu",
        "openvino:npu": "openvino_npu",
        "openvino_npu": "openvino_npu",
        "openvino:cpu": "openvino_cpu",
        "openvino_cpu": "openvino_cpu",
        "cuda": "cuda",
        "cpu": "cpu",
    }
    if p not in aliases:
        raise ValueError(
            f"Unsupported provider {provider!r}; expected one of: "
            "auto, openvino_gpu (gpu), openvino_npu (npu), openvino_cpu, cuda, cpu"
        )
    return aliases[p]


@dataclass(frozen=True)
class EvalResult:
    """Neural evaluation for a single position in White's WDL perspective."""

    wdl_white: tuple[float, float, float]  # (P_white_win, P_draw, P_black_win), sums to 1.0
    policy_logits: np.ndarray              # shape (1858,), float32
    transform: int                         # 3-bit canonical transform mask (0..7)


class Evaluator(Protocol):
    """Abstract evaluator backend interface."""

    def evaluate(self, board: chess.Board) -> EvalResult: ...

    def evaluate_batch(self, boards: Sequence[chess.Board]) -> list[EvalResult]: ...


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    ex = np.exp(x - m)
    s = float(np.sum(ex))
    if s <= 0.0 or not np.isfinite(s):
        return np.full_like(x, 1.0 / len(x), dtype=np.float32)
    return (ex / s).astype(np.float32)


def _softmax_2d(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    ex = np.exp(x - m)
    s = np.sum(ex, axis=-1, keepdims=True)
    return (ex / np.maximum(s, 1e-12)).astype(np.float32)


def _normalize_wdl(w: float, d: float, l: float) -> tuple[float, float, float]:
    w = max(0.0, float(w))
    d = max(0.0, float(d))
    l = max(0.0, float(l))
    total = w + d + l
    if total <= 0.0 or not np.isfinite(total):
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (w / total, d / total, l / total)


def legal_move_priors(
    board: chess.Board,
    eval_res: EvalResult,
    *,
    policy_is_probs: bool = False,
) -> dict[chess.Move, float]:
    """Compute normalized policy priors over all legal moves on `board`."""
    legal = list(board.legal_moves)
    if not legal:
        return {}

    scores = np.empty(len(legal), dtype=np.float64)
    logits = eval_res.policy_logits
    tr = eval_res.transform
    for i, mv in enumerate(legal):
        idx = move_to_policy_index(board, mv, transform=tr)
        scores[i] = float(logits[idx])

    if policy_is_probs:
        probs = np.maximum(scores, 0.0)
        total = float(np.sum(probs))
        if total <= 0.0 or not np.isfinite(total):
            probs = np.full(len(legal), 1.0 / len(legal), dtype=np.float64)
        else:
            probs /= total
    else:
        max_s = float(np.max(scores))
        ex = np.exp(scores - max_s)
        total = float(np.sum(ex))
        if total <= 0.0 or not np.isfinite(total):
            probs = np.full(len(legal), 1.0 / len(legal), dtype=np.float64)
        else:
            probs = ex / total

    return {mv: float(probs[i]) for i, mv in enumerate(legal)}


class Lc0OnnxEvaluator:
    """ONNX Runtime evaluator for converted Lc0 networks (OpenVINO GPU/NPU, CUDA, or CPU)."""

    def __init__(
        self,
        model_path: str | Path,
        num_threads: int = 4,
        input_format: InputFormat | None = None,
        meta_path: str | Path | None = None,
        provider: str = "auto",
        batch_size: int = 16,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.num_threads = max(1, int(num_threads))
        self.batch_size = max(1, int(batch_size))
        meta = self._load_meta(meta_path)

        if input_format is not None:
            self.input_format = InputFormat(input_format)
        elif meta and meta.get("input_format"):
            self.input_format = InputFormat(int(meta["input_format"]))
        else:
            self.input_format = InputFormat.INPUT_CLASSICAL_112_PLANE

        # Imported here so the default Stockfish backend never pays for a neural runtime.
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "The Lc0 backends need ONNX Runtime. Install it with `uv sync --extra nn`."
            ) from exc

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self.num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        requested = _normalize_provider(provider)
        avail = ort.get_available_providers()

        if requested == "auto":
            if sys.platform == "win32" and "OpenVINOExecutionProvider" in avail:
                requested = "openvino_gpu"
            elif "CUDAExecutionProvider" in avail:
                requested = "cuda"
            else:
                requested = "cpu"

        self.provider = requested
        require_openvino = False
        providers: list[str | tuple[str, dict[str, str]]]

        if requested in ("openvino_gpu", "openvino_npu", "openvino_cpu"):
            if "OpenVINOExecutionProvider" not in avail:
                raise RuntimeError(
                    f"Requested provider '{requested}', but OpenVINOExecutionProvider "
                    f"is not available (available={avail}). Refusing silent CPU fallback."
                )
            _ensure_openvino_dlls_loaded()
            ov_device = {
                "openvino_gpu": "GPU",
                "openvino_npu": "NPU",
                "openvino_cpu": "CPU",
            }[requested]
            ov_precision = {
                "GPU": "ACCURACY",
                "NPU": "FP16",
                "CPU": "FP32",
            }[ov_device]
            ov_cache_dir = (
                Path(__file__).resolve().parents[2] / ".cache" / "openvino_cache"
            )
            ov_cache_dir.mkdir(parents=True, exist_ok=True)
            providers = [
                (
                    "OpenVINOExecutionProvider",
                    {
                        "device_type": ov_device,
                        "precision": ov_precision,
                        "cache_dir": str(ov_cache_dir),
                    },
                )
            ]
            require_openvino = True
        elif requested == "cuda":
            if "CUDAExecutionProvider" not in avail:
                raise RuntimeError(
                    f"Requested provider 'cuda', but CUDAExecutionProvider "
                    f"is not available (available={avail})."
                )
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=providers,
        )
        self.active_providers: list[str] = self.session.get_providers()

        if require_openvino and "OpenVINOExecutionProvider" not in self.active_providers:
            raise RuntimeError(
                f"OpenVINOExecutionProvider failed to initialize for '{requested}' "
                f"(active_providers={self.active_providers}). Refusing silent CPU fallback."
            )

        inputs = self.session.get_inputs()
        if not inputs:
            raise RuntimeError(f"ONNX model has no inputs: {self.model_path}")
        self.input_name: str = (
            meta["input_name"]
            if meta and meta.get("input_name") in {i.name for i in inputs}
            else inputs[0].name
        )

        outputs = self.session.get_outputs()
        out_names = {o.name for o in outputs}

        wdl_name = meta.get("wdl_output_name") if meta else None
        pol_name = meta.get("policy_output_name") if meta else None

        if not wdl_name or wdl_name not in out_names:
            wdl_name = self._detect_output_name(outputs, expected_dim=3, keyword="wdl")
        if not pol_name or pol_name not in out_names:
            pol_name = self._detect_output_name(
                outputs, expected_dim=POLICY_SIZE, keyword="policy"
            )

        self.wdl_output_name: str = wdl_name
        self.policy_output_name: str = pol_name

        if meta and "wdl_is_probs" in meta:
            self.wdl_is_probs = bool(meta["wdl_is_probs"])
        else:
            self.wdl_is_probs = self._probe_wdl_is_probs()

        if meta and "policy_is_probs" in meta:
            self.policy_is_probs = bool(meta["policy_is_probs"])
        else:
            self.policy_is_probs = False

    def _load_meta(self, meta_path: str | Path | None) -> dict | None:
        candidates: list[Path] = []
        if meta_path is not None:
            candidates.append(Path(meta_path))
        else:
            candidates.append(self.model_path.with_suffix(".meta.json"))
            # Also handle quantized variants like <stem>.int8_qint8.onnx -> <stem>.meta.json
            stem_base = self.model_path.name.split(".")[0]
            candidates.append(self.model_path.with_name(f"{stem_base}.meta.json"))

        for cand in candidates:
            if cand.is_file():
                try:
                    return json.loads(cand.read_text(encoding="utf-8"))
                except Exception:
                    continue
        return None

    @staticmethod
    def _detect_output_name(
        outputs: Sequence[ort.NodeArg], expected_dim: int, keyword: str
    ) -> str:
        for o in outputs:
            if o.shape and o.shape[-1] == expected_dim:
                return o.name
        for o in outputs:
            if keyword in o.name.lower():
                return o.name
        raise RuntimeError(
            f"Unable to locate '{keyword}' output (dim={expected_dim}) among "
            f"{[(o.name, o.shape) for o in outputs]}"
        )

    def _probe_wdl_is_probs(self) -> bool:
        dummy = np.zeros((1, 112, 8, 8), dtype=np.float32)
        wdl_out = self.session.run(
            [self.wdl_output_name], {self.input_name: dummy}
        )[0][0]
        s = float(np.sum(wdl_out))
        return bool(
            np.all(wdl_out >= -1e-5)
            and np.all(wdl_out <= 1.0 + 1e-5)
            and abs(s - 1.0) < 1e-3
        )

    def evaluate(self, board: chess.Board) -> EvalResult:
        """Evaluate a single chess position."""
        return self.evaluate_batch([board])[0]

    def evaluate_batch(self, boards: Sequence[chess.Board]) -> list[EvalResult]:
        """Evaluate a batch of chess positions, chunking by `self.batch_size`."""
        if not boards:
            return []

        results: list[EvalResult] = []
        chunk_size = self.batch_size
        for start in range(0, len(boards), chunk_size):
            chunk = boards[start : start + chunk_size]
            batch_x, transforms = encode_batch(chunk, input_format=self.input_format)
            wdl_raw, pol_raw = self.session.run(
                [self.wdl_output_name, self.policy_output_name],
                {self.input_name: batch_x},
            )

            wdl_arr = np.asarray(wdl_raw, dtype=np.float32)
            if not self.wdl_is_probs:
                wdl_arr = _softmax_2d(wdl_arr)

            pol_arr = np.asarray(pol_raw, dtype=np.float32)

            for i, board in enumerate(chunk):
                p_win, p_draw, p_loss = _normalize_wdl(
                    wdl_arr[i, 0], wdl_arr[i, 1], wdl_arr[i, 2]
                )
                # Lc0 WDL is [P(stm_win), P(draw), P(stm_loss)]; convert to White perspective.
                if board.turn == chess.WHITE:
                    wdl_white = (p_win, p_draw, p_loss)
                else:
                    wdl_white = (p_loss, p_draw, p_win)

                results.append(
                    EvalResult(
                        wdl_white=wdl_white,
                        policy_logits=np.array(pol_arr[i], dtype=np.float32, copy=True),
                        transform=transforms[i],
                    )
                )
        return results

    def legal_move_priors(
        self, board: chess.Board, eval_res: EvalResult
    ) -> dict[chess.Move, float]:
        """Compute normalized policy priors over legal moves using model output format."""
        return legal_move_priors(
            board, eval_res, policy_is_probs=self.policy_is_probs
        )
