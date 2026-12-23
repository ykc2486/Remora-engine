"""Turns engine scores into draws.

    1-ply draw available ........ play it, no search
    worse than equal ............ search deeper, play the best defence
    a safe repetition exists .... repeat
    balanced .................... play the best move (steering here only leaks strength)
    ahead ....................... survey every move, give the advantage back safely

Compute is budgeted in nodes and escalates only when the position is in danger or needs steering;
the clock is a cap, not a target.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Protocol, Sequence

import chess

from draw_chess.analyzer import REMORA, STOCKFISH, EngineKind, Line


class Analyzer(Protocol):
    nodes_searched: int

    def analyse(
        self,
        board: chess.Board,
        nodes: int,
        *,
        multipv: int = 1,
        root_moves: Sequence[chess.Move] | None = None,
        time_s: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> list[Line]: ...


@dataclass(frozen=True)
class PolicyConfig:
    """Centipawn thresholds (our point of view) and node budgets."""

    strict_draw: bool = True
    node_scale: float = 1.0

    worried_cp: int = -8  # below this: worried_nodes
    danger_cp: int = -40  # below this: danger_nodes
    floor_cp: int = -10  # never steer below this
    mate_dodge_floor_cp: int = -300  # ...except to dodge checkmate: who hangs mate in 1 is weak
    repeat_floor_cp: int = -10  # never repeat below this
    ahead_cp: int = 60  # above this: steer back
    target_cp: int = 25  # a small plus is a safer place to stop than exactly 0

    scan_nodes: int = 40_000
    worried_nodes: int = 120_000
    danger_nodes: int = 800_000
    survey_nodes: int = 60_000
    verify_nodes: int = 25_000
    max_verifications: int = 5


# Remora misjudges more positions than Stockfish and searches faster: spend more nodes, and give
# an advantage back only down to a score that still leaves room for a mistake.
CONFIGS: dict[EngineKind, PolicyConfig] = {
    STOCKFISH: PolicyConfig(),
    REMORA: PolicyConfig(
        worried_cp=0,
        danger_cp=-80,  # Black starts at about -60 on Remora's scale
        floor_cp=20,
        ahead_cp=100,
        target_cp=60,
        scan_nodes=100_000,
        worried_nodes=300_000,
        survey_nodes=150_000,
        verify_nodes=60_000,
    ),
}


@dataclass(frozen=True)
class Decision:
    move: chess.Move
    cp: int
    depth: int
    nodes: int
    stage: str
    immediate_draw: bool = False


def is_drawn(board: chess.Board) -> bool:
    """True only for draws that have already occurred on the board."""
    return (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_repetition(3)
        or board.is_fifty_moves()
    )


class _Budget:
    """Clock, node and stop limits for one move. The first search always completes."""

    def __init__(
        self,
        analyzer: Analyzer,
        scale: float,
        movetime_ms: int,
        max_nodes: int,
        stop_event: threading.Event | None,
    ) -> None:
        self._analyzer = analyzer
        self._scale = scale
        self._deadline = time.monotonic() + movetime_ms / 1000.0 if movetime_ms > 0 else None
        self._max_nodes = max_nodes
        self._stop = stop_event
        self._start_nodes = analyzer.nodes_searched
        self._started = False

    @property
    def spent(self) -> int:
        return self._analyzer.nodes_searched - self._start_nodes

    def search(
        self,
        board: chess.Board,
        nodes: int,
        multipv: int = 1,
        root_moves: Sequence[chess.Move] | None = None,
        max_time_s: float | None = None,
    ) -> list[Line]:
        """Search within what is left; an empty list means the budget is gone."""
        nodes = max(1, int(nodes * self._scale))
        time_s = None
        if self._max_nodes > 0:
            nodes = min(nodes, self._max_nodes - self.spent)
        if self._deadline is not None:
            time_s = self._deadline - time.monotonic()
        if max_time_s is not None:
            time_s = max_time_s if time_s is None else min(time_s, max_time_s)
        if self._started and (
            nodes <= 0
            or (time_s is not None and time_s <= 0)
            or (self._stop is not None and self._stop.is_set())
        ):
            return []
        interruptible = self._stop if self._started else None
        self._started = True
        if time_s is not None:
            time_s = max(time_s, 0.001)
        return self._analyzer.analyse(
            board,
            max(1, nodes),
            multipv=multipv,
            root_moves=root_moves,
            time_s=time_s,
            stop_event=interruptible,
        )


class DrawPolicy:
    def __init__(self, analyzer: Analyzer, config: PolicyConfig | None = None) -> None:
        self.analyzer = analyzer
        self.config = config or PolicyConfig()

    def choose(
        self,
        board: chess.Board,
        *,
        movetime_ms: int = 0,
        our_time_ms: int = 0,
        max_nodes: int = 0,
        stop_event: threading.Event | None = None,
    ) -> Decision:
        """Pick a move for the side to move. `board` must have at least one legal move."""
        cfg = self.config
        legal = list(board.legal_moves)
        repeats: list[chess.Move] = []

        if cfg.strict_draw:
            for move in legal:
                board.push(move)
                drawn, repeated = is_drawn(board), board.is_repetition(2)
                board.pop()
                if drawn:
                    return Decision(move, 0, 1, 0, "immediate_draw", immediate_draw=True)
                if repeated:
                    repeats.append(move)
        if len(legal) == 1:
            return Decision(legal[0], 0, 0, 0, "forced")

        budget = _Budget(self.analyzer, cfg.node_scale, movetime_ms, max_nodes, stop_event)

        def decide(line: Line, stage: str) -> Decision:
            return Decision(line.move, line.cp, line.depth, budget.spent, stage)

        # In real clock games (our_time_ms > 0), scale calm scans with remaining clock so we
        # don't play 14-ply blinders into strong tactics, escalate deeply only in recoverable
        # trouble (-600cp..threshold), and stop burning clock in already-hopeless (< -600cp) lines.
        scan_nodes = cfg.scan_nodes
        scan_cap_s: float | None = None
        worried_nodes, worried_cap_s = cfg.worried_nodes, None
        danger_nodes, danger_cap_s = cfg.danger_nodes, None
        hopeless_cp = -600
        if our_time_ms > 0 and movetime_ms > 0:
            scan_ms = max(50, min(our_time_ms // 120, int(movetime_ms * 0.35), 800))
            scan_cap_s = scan_ms / 1000.0
            scan_nodes = max(cfg.scan_nodes, scan_ms * 4_000)
            worried_ms = min(int(movetime_ms * 0.45), 3_500)
            danger_ms = min(movetime_ms, 8_000)
            if worried_ms >= 200:
                worried_cap_s = worried_ms / 1000.0
                worried_nodes = max(cfg.worried_nodes, worried_ms * 6_000)
            if danger_ms >= 300:
                danger_cap_s = danger_ms / 1000.0
                danger_nodes = max(cfg.danger_nodes, danger_ms * 8_000)

        found = budget.search(board, scan_nodes, max_time_s=scan_cap_s)
        if not found:  # Cut off before finishing depth 1
            return Decision(legal[0], 0, 0, budget.spent, "no_time")
        best = found[0]
        if not (our_time_ms > 0 and best.cp < hopeless_cp):
            for threshold, nodes, cap_s in (
                (cfg.worried_cp, worried_nodes, worried_cap_s),
                (cfg.danger_cp, danger_nodes, danger_cap_s),
            ):
                if best.cp < threshold:
                    best = (budget.search(board, nodes, max_time_s=cap_s) or [best])[0]

        if not cfg.strict_draw:
            return decide(best, "best")
        if best.cp <= cfg.repeat_floor_cp:
            return decide(best, "defend")

        if repeats:
            repeat = budget.search(board, cfg.verify_nodes, root_moves=repeats)
            if repeat and repeat[0].cp >= cfg.repeat_floor_cp:
                return decide(repeat[0], "repeat")

        if best.cp <= cfg.ahead_cp:
            return decide(best, "balanced")
        return decide(self._steer(board, best, len(legal), budget), "steer")

    def _steer(self, board: chess.Board, best: Line, n_legal: int, budget: _Budget) -> Line:
        """Pick the move closest to the target score that a focused search confirms is safe."""
        cfg = self.config
        survey = budget.search(board, cfg.survey_nodes, multipv=n_legal)
        survey.sort(key=lambda ln: abs(ln.cp - cfg.target_cp))

        safe = [ln for ln in survey if ln.cp >= cfg.floor_cp and not _mates(board, ln.move)]
        refuted: dict[chess.Move, Line] = {}
        for candidate in safe[: cfg.max_verifications]:
            checked = budget.search(board, cfg.verify_nodes, root_moves=[candidate.move])
            if not checked:
                # Out of budget: never trust an unverified shallow MultiPV score; fall back to best.
                break
            if checked[0].cp >= cfg.floor_cp:
                return checked[0]
            refuted[candidate.move] = checked[0]

        if not _mates(board, best.move):
            return best
        dodges = [refuted.get(ln.move, ln) for ln in survey if not _mates(board, ln.move)]
        dodges = [ln for ln in dodges if ln.cp >= cfg.mate_dodge_floor_cp]
        dodges.sort(key=lambda ln: ln.cp, reverse=True)
        for dodge in dodges[: cfg.max_verifications]:
            if dodge.move in refuted:
                return dodge
            checked = budget.search(board, cfg.verify_nodes, root_moves=[dodge.move])
            if checked and checked[0].cp >= cfg.mate_dodge_floor_cp:
                return checked[0]
        return best


def _mates(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    mate = board.is_checkmate()
    board.pop()
    return mate
