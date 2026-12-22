"""Shared pytest fixtures and deterministic mock evaluator helpers for draw-chess."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Sequence

import chess
import numpy as np
import pytest

from draw_chess.analyzer import find_remora_binary
from draw_chess.encoding import POLICY_SIZE, InputFormat, move_to_policy_index
from draw_chess.evaluator import EvalResult, Lc0OnnxEvaluator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "t1-256x10-distilled-swa-2432500.onnx"
DEFAULT_META_PATH = PROJECT_ROOT / "models" / "t1-256x10-distilled-swa-2432500.meta.json"
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


@pytest.fixture(scope="session")
def remora_binary() -> Path:
    """Build Remora (incrementally) so the tests never run against a stale binary."""
    from build_engine import ToolchainError, build

    try:
        return build()
    except ToolchainError as exc:
        if (binary := find_remora_binary()) is not None:
            return binary
        pytest.skip(f"Remora is not built and cannot be: {exc}")


def invert_board_colors(board: chess.Board) -> chess.Board:
    """Return a color-inverted, rank-mirrored copy of `board` (without move history)."""
    mirrored = board.mirror()
    return mirrored


class MockEvaluator:
    """Deterministic evaluator for black-box search unit tests.

    Accepts either:
    - `fen_map`: mapping 4-field FEN (or full FEN) -> (wdl_white, preferred_moves_dict)
      where `preferred_moves_dict` maps UCI string -> logit boost (default 0.0 for others).
    - `eval_fn`: callable `(board: chess.Board) -> EvalResult` overriding defaults.
    - `default_wdl`: fallback `(pw, pd, pb)` in White perspective.
    """

    def __init__(
        self,
        *,
        fen_map: dict[str, tuple[tuple[float, float, float], dict[str, float] | None]] | None = None,
        eval_fn: Callable[[chess.Board], EvalResult] | None = None,
        default_wdl: tuple[float, float, float] = (0.25, 0.50, 0.25),
    ) -> None:
        self.fen_map = fen_map or {}
        self.eval_fn = eval_fn
        self.default_wdl = default_wdl
        self.calls: int = 0
        self.batch_calls: int = 0

    @staticmethod
    def _fen4(board: chess.Board) -> str:
        return " ".join(board.fen().split()[:4])

    def evaluate(self, board: chess.Board) -> EvalResult:
        self.calls += 1
        if self.eval_fn is not None:
            return self.eval_fn(board)

        full_fen = board.fen()
        fen4 = self._fen4(board)
        entry = self.fen_map.get(full_fen) or self.fen_map.get(fen4)

        logits = np.zeros(POLICY_SIZE, dtype=np.float32)
        if entry is not None:
            wdl_white, boosts = entry
            if boosts:
                for uci, val in boosts.items():
                    try:
                        mv = chess.Move.from_uci(uci)
                    except ValueError:
                        continue
                    if mv in board.legal_moves:
                        idx = move_to_policy_index(board, mv, transform=0)
                        logits[idx] = float(val)
        else:
            wdl_white = self.default_wdl

        return EvalResult(
            wdl_white=wdl_white,
            policy_logits=logits,
            transform=0,
        )

    def evaluate_batch(self, boards: Sequence[chess.Board]) -> list[EvalResult]:
        self.batch_calls += 1
        return [self.evaluate(b) for b in boards]


@pytest.fixture(scope="session")
def model_path() -> Path:
    pytest.importorskip("onnxruntime", reason="needs `uv sync --extra nn`")
    if not DEFAULT_MODEL_PATH.is_file():
        pytest.fail(f"Expected converted ONNX model at {DEFAULT_MODEL_PATH}")
    return DEFAULT_MODEL_PATH


@pytest.fixture(scope="session")
def meta_path() -> Path:
    if not DEFAULT_META_PATH.is_file():
        pytest.fail(f"Expected model metadata sidecar at {DEFAULT_META_PATH}")
    return DEFAULT_META_PATH


@pytest.fixture(scope="session")
def onnx_evaluator(model_path: Path, meta_path: Path) -> Lc0OnnxEvaluator:
    return Lc0OnnxEvaluator(
        model_path=model_path,
        num_threads=4,
        meta_path=meta_path,
    )


@pytest.fixture
def make_mock_evaluator() -> Callable[..., MockEvaluator]:
    def _factory(
        *,
        fen_map: dict[str, tuple[tuple[float, float, float], dict[str, float] | None]] | None = None,
        eval_fn: Callable[[chess.Board], EvalResult] | None = None,
        default_wdl: tuple[float, float, float] = (0.25, 0.50, 0.25),
    ) -> MockEvaluator:
        return MockEvaluator(fen_map=fen_map, eval_fn=eval_fn, default_wdl=default_wdl)

    return _factory
