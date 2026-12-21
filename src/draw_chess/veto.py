"""Optional Stockfish shallow blunder-veto layer for draw-chess.

Keeps our Lc0 strict-draw engine in the driver's seat while vetoing tactical
blunders (free pieces, pins, forced mates) via a fast CPU Stockfish check.
"""

from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

logger = logging.getLogger(__name__)

_MATE_SCORE_CP = 100_000


def find_stockfish_binary(explicit_path: str | Path | None = None) -> Path | None:
    """Resolve a local Stockfish binary from an explicit path, cache, or PATH."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p

    # Common cached location created by scripts/benchmark.py
    cache_candidates = [
        Path(".cache/tools/stockfish/extracted/stockfish/stockfish-windows-x86-64-universal.exe"),
        Path(".cache/tools/stockfish/extracted/stockfish/stockfish-windows-x86-64-avx2.exe"),
        Path(".cache/tools/stockfish/extracted/stockfish/stockfish-linux-x86-64-universal"),
        Path("/home/ykc2486/draw-chess/.cache/tools/stockfish/extracted/stockfish/stockfish-linux-x86-64-universal"),
    ]
    for cand in cache_candidates:
        if cand.is_file():
            return cand

    which = shutil.which("stockfish")
    if which:
        return Path(which)
    return None


def _score_to_cp_our(score: chess.engine.PovScore, turn: chess.Color) -> int:
    """Convert a PovScore to an integer centipawn score from `turn`'s perspective."""
    rel = score.pov(turn)
    if rel.is_mate():
        m = rel.mate()
        if m is None:
            return 0
        if m > 0:
            return _MATE_SCORE_CP - m * 100
        return -_MATE_SCORE_CP - m * 100
    cp = rel.score()
    return 0 if cp is None else int(cp)


@dataclass(slots=True)
class VetoResult:
    move: chess.Move
    vetoed: bool
    reason: str
    elapsed_ms: float
    candidate_cp: int | None = None
    chosen_cp: int | None = None
    best_cp: int | None = None
    used_depth: int = 0


class StockfishVeto:
    """Lazy, reusable Stockfish shallow tactical safety checker."""

    def __init__(
        self,
        stockfish_path: str | Path | None = None,
        *,
        depth: int = 10,
        threshold_cp: int = 150,
        threads: int = 2,
        multipv: int = 5,
        time_limit_s: float = 0.25,
    ) -> None:
        self.stockfish_path = stockfish_path
        self.depth = max(1, int(depth))
        self.threshold_cp = max(0, int(threshold_cp))
        self.threads = max(1, int(threads))
        self.multipv = max(1, int(multipv))
        self.time_limit_s = max(0.05, float(time_limit_s))
        self._engine: chess.engine.SimpleEngine | None = None
        self._loaded_path: Path | None = None
        self._loaded_threads: int | None = None

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None
            self._loaded_path = None
            self._loaded_threads = None

    def _ensure_engine(self) -> chess.engine.SimpleEngine | None:
        path = find_stockfish_binary(self.stockfish_path)
        if path is None:
            logger.warning("Stockfish veto enabled but no binary found.")
            return None
        if (
            self._engine is not None
            and self._loaded_path == path
            and self._loaded_threads == self.threads
        ):
            return self._engine
        self.close()
        try:
            eng = chess.engine.SimpleEngine.popen_uci(str(path))
            eng.configure({"Threads": self.threads, "Hash": 32})
            self._engine = eng
            self._loaded_path = path
            self._loaded_threads = self.threads
            logger.info("Loaded Stockfish veto binary=%s threads=%d", path, self.threads)
            return eng
        except Exception:
            logger.exception("Failed to start Stockfish veto binary=%s", path)
            return None

    def compute_dynamic_depth(
        self,
        board: chess.Board,
        *,
        eval_cp: int | None = None,
        prev_eval_cp: int | None = None,
    ) -> tuple[int, float]:
        """Scale Stockfish Veto depth dynamically for endgames and drifting/tactical positions."""
        piece_count = len(board.piece_map())
        endgame_transition = 8 <= piece_count <= 14
        low_piece_endgame = piece_count <= 12
        eval_drift = (
            eval_cp is not None
            and prev_eval_cp is not None
            and abs(eval_cp - prev_eval_cp) >= 60
        )
        danger_zone = eval_cp is not None and eval_cp <= -50
        in_check = board.is_check()

        pawn_action = False
        if board.move_stack:
            last_mv = board.peek()
            piece = board.piece_at(last_mv.to_square)
            if last_mv.promotion is not None or (piece is not None and piece.piece_type == chess.PAWN):
                pawn_action = True

        # Critical low-piece endgame with tension/drift/pawn push -> depth 16
        if low_piece_endgame and (eval_drift or danger_zone or pawn_action or in_check):
            return max(self.depth, 16), max(self.time_limit_s, 0.70)

        # Endgame transition or eval drift/danger -> depth 14
        if endgame_transition or eval_drift or danger_zone or in_check:
            return max(self.depth, 14), max(self.time_limit_s, 0.45)

        return self.depth, self.time_limit_s

    def check(
        self,
        board: chess.Board,
        candidate: chess.Move,
        *,
        immediate_draw: bool = False,
        eval_cp: int | None = None,
        prev_eval_cp: int | None = None,
    ) -> VetoResult:
        """Return `candidate` if tactically safe; otherwise pick the most drawish safe move."""
        t0 = time.perf_counter()
        if immediate_draw or candidate not in board.legal_moves:
            return VetoResult(
                move=candidate,
                vetoed=False,
                reason="immediate_draw_or_invalid",
                elapsed_ms=0.0,
                used_depth=0,
            )

        eng = self._ensure_engine()
        if eng is None:
            return VetoResult(
                move=candidate,
                vetoed=False,
                reason="no_stockfish",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                used_depth=0,
            )

        use_depth, use_time_s = self.compute_dynamic_depth(
            board, eval_cp=eval_cp, prev_eval_cp=prev_eval_cp
        )
        turn = board.turn
        limit = chess.engine.Limit(depth=use_depth, time=use_time_s)
        try:
            infos = eng.analyse(board, limit, multipv=self.multipv)
            if isinstance(infos, dict):
                infos = [infos]
            best_cp = None
            candidates: list[tuple[chess.Move, int]] = []
            for info in infos:
                pv = info.get("pv")
                sc = info.get("score")
                if not pv or sc is None:
                    continue
                mv = pv[0]
                if mv not in board.legal_moves:
                    continue
                cp = _score_to_cp_our(sc, turn)
                if best_cp is None or cp > best_cp:
                    best_cp = cp
                candidates.append((mv, cp))

            if best_cp is None or not candidates:
                return VetoResult(
                    move=candidate,
                    vetoed=False,
                    reason="empty_analysis",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # Find candidate's score in MultiPV; if missing, score it directly.
            cand_cp: int | None = None
            for mv, cp in candidates:
                if mv == candidate:
                    cand_cp = cp
                    break

            if cand_cp is None:
                c_info = eng.analyse(
                    board,
                    chess.engine.Limit(depth=max(1, use_depth - 1), time=use_time_s * 0.6),
                    root_moves=[candidate],
                )
                if isinstance(c_info, list):
                    c_info = c_info[0] if c_info else {}
                c_sc = c_info.get("score") if isinstance(c_info, dict) else None
                if c_sc is not None:
                    cand_cp = _score_to_cp_our(c_sc, turn)

            if cand_cp is None:
                return VetoResult(
                    move=candidate,
                    vetoed=False,
                    reason="unscored_candidate",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )

            allows_forced_mate = cand_cp < -(_MATE_SCORE_CP // 2) and best_cp > -(_MATE_SCORE_CP // 2)
            # Keep candidate if it's tactically safe (within threshold of Stockfish best)
            # OR if it's safely "giving back" an advantage toward 0.00 (cand_cp >= -50 and no mate blunder).
            safely_equalizing = cand_cp >= -50 and not allows_forced_mate
            within_threshold = (best_cp - cand_cp) <= self.threshold_cp and not allows_forced_mate
            if within_threshold or safely_equalizing:
                return VetoResult(
                    move=candidate,
                    vetoed=False,
                    reason="safe",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    candidate_cp=cand_cp,
                    chosen_cp=cand_cp,
                    best_cp=best_cp,
                    used_depth=use_depth,
                )

            # Veto triggered! Pick the most drawish safe move from MultiPV:
            # Prefer moves close to 0.00 while staying within threshold of best_cp.
            safe_moves = [
                (mv, cp)
                for mv, cp in candidates
                if (best_cp - cp) <= self.threshold_cp and cp > -(_MATE_SCORE_CP // 2)
            ]
            if not safe_moves:
                safe_moves = [max(candidates, key=lambda x: x[1])]

            chosen_mv, chosen_cp = min(safe_moves, key=lambda x: (abs(x[1]), -x[1]))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "VETO (d=%d): %s (%+d cp) -> %s (%+d cp) [sf_best=%+d cp, %.0f ms]",
                use_depth,
                candidate.uci(),
                cand_cp,
                chosen_mv.uci(),
                chosen_cp,
                best_cp,
                elapsed_ms,
            )
            return VetoResult(
                move=chosen_mv,
                vetoed=True,
                reason="forced_mate" if allows_forced_mate else "blunder",
                elapsed_ms=elapsed_ms,
                candidate_cp=cand_cp,
                chosen_cp=chosen_cp,
                best_cp=best_cp,
                used_depth=use_depth,
            )
        except Exception:
            logger.exception("Stockfish veto check failed; keeping candidate move")
            return VetoResult(
                move=candidate,
                vetoed=False,
                reason="error",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
