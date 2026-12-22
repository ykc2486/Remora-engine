"""Node-budgeted, single-threaded Stockfish analysis: the only compute the default backend uses."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chess
import chess.engine

from draw_chess.veto import find_stockfish_binary

logger = logging.getLogger(__name__)

MATE_CP = 30_000


@dataclass(frozen=True, slots=True)
class Line:
    """One analysed root move, scored in centipawns for the side to move."""

    move: chess.Move
    cp: int
    depth: int


class StockfishAnalyzer:
    """Lazily started Stockfish process that survives a crash by restarting once per call."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = path
        self.nodes_searched = 0
        self._engine: chess.engine.SimpleEngine | None = None
        self._game = object()

    @property
    def pid(self) -> int | None:
        return self._engine.transport.get_pid() if self._engine is not None else None

    def start(self) -> None:
        if self._engine is not None:
            return
        binary = find_stockfish_binary(self.path)
        if binary is None:
            raise FileNotFoundError(
                "Stockfish binary not found. Set the StockfishPath option or run "
                "`uv run python scripts/benchmark.py --fetch-only`."
            )
        engine = chess.engine.SimpleEngine.popen_uci(str(binary))
        # One thread is the most strength per joule; 16 MB is ample at these node budgets.
        engine.configure({"Threads": 1, "Hash": 16})
        self._engine = engine
        logger.info("Started Stockfish core: %s", binary)

    def new_game(self) -> None:
        self._game = object()

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except (chess.engine.EngineError, TimeoutError):
                self._engine.close()
            self._engine = None

    def analyse(
        self,
        board: chess.Board,
        nodes: int,
        *,
        multipv: int = 1,
        root_moves: Sequence[chess.Move] | None = None,
        time_s: float | None = None,
    ) -> list[Line]:
        """Return analysed root moves, best first."""
        limit = chess.engine.Limit(nodes=nodes, time=time_s)
        try:
            infos = self._run(board, limit, multipv, root_moves)
        except chess.engine.EngineTerminatedError:
            logger.warning("Stockfish process died; restarting it")
            self.close()
            infos = self._run(board, limit, multipv, root_moves)

        self.nodes_searched += max((info.get("nodes", 0) for info in infos), default=0)
        lines = [
            Line(
                move=info["pv"][0],
                cp=info["score"].relative.score(mate_score=MATE_CP),
                depth=info.get("depth", 0),
            )
            for info in infos
            if info.get("pv") and "score" in info
        ]
        # A node limit can stop mid-iteration and leave the MultiPV lines unsorted.
        lines.sort(key=lambda ln: ln.cp, reverse=True)
        return lines

    def _run(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        multipv: int,
        root_moves: Sequence[chess.Move] | None,
    ) -> list[chess.engine.InfoDict]:
        self.start()
        assert self._engine is not None
        return self._engine.analyse(
            board, limit, multipv=multipv, game=self._game, root_moves=root_moves
        )
