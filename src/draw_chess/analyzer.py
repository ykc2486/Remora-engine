"""Node-budgeted, single-threaded UCI engine analysis: the only compute the default backend uses."""

from __future__ import annotations

import logging
import os
import shutil
import threading
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import chess
import chess.engine

logger = logging.getLogger(__name__)

MATE_CP = 30_000

# python-chess cancels the request instead when the process dies just before it is submitted.
_CRASHED = (chess.engine.EngineError, CancelledError)


REMORA_BUILD_DIR = Path(__file__).resolve().parents[2] / "engine" / "build"


def find_stockfish_binary(explicit_path: str | Path | None = None) -> Path | None:
    """Resolve a local Stockfish binary from an explicit path, cache, or PATH."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p

    cache_candidates = [
        Path(".cache/tools/stockfish/extracted/stockfish/stockfish-windows-x86-64-universal.exe"),
        Path(".cache/tools/stockfish/extracted/stockfish/stockfish-windows-x86-64-avx2.exe"),
        Path(".cache/tools/stockfish/extracted/stockfish/stockfish-linux-x86-64-universal"),
    ]
    for cand in cache_candidates:
        if cand.is_file():
            return cand

    which = shutil.which("stockfish")
    return Path(which) if which else None


def find_remora_binary() -> Path | None:
    """The Remora binary that scripts/build_engine.py produces, if it has been built."""
    name = "remora.exe" if os.name == "nt" else "remora"
    # Multi-config generators (Visual Studio) add the Release directory.
    for candidate in (REMORA_BUILD_DIR / "Release" / name, REMORA_BUILD_DIR / name):
        if candidate.is_file():
            return candidate
    return None


@dataclass(frozen=True, slots=True)
class EngineKind:
    """A UCI engine the analyzer can drive: how to find it and what to tell the user without it."""

    name: str
    find: Callable[[], Path | None]
    path_option: str
    setup_command: str


REMORA = EngineKind(
    "Remora", find_remora_binary, "RemoraPath", "uv run python scripts/build_engine.py"
)
STOCKFISH = EngineKind(
    "Stockfish",
    lambda: find_stockfish_binary(),
    "StockfishPath",
    "install stockfish on PATH or set StockfishPath",
)


class EngineUnavailable(RuntimeError):
    """The engine did not start, or failed twice in a row."""


@dataclass(frozen=True, slots=True)
class Line:
    """One analysed root move, scored in centipawns for the side to move."""

    move: chess.Move
    cp: int
    depth: int


class EngineAnalyzer:
    """Lazily started engine process that survives a crash by restarting once per call."""

    def __init__(
        self,
        kind: EngineKind,
        path: str | Path | None = None,
        *,
        threads: int = 1,
        hash_mb: int = 16,
    ) -> None:
        self.kind = kind
        self.path = path
        self.threads = max(1, int(threads))
        self.hash_mb = max(1, int(hash_mb))
        self.nodes_searched = 0
        self._engine: chess.engine.SimpleEngine | None = None
        self._game = object()
        self._running: chess.engine.SimpleAnalysisResult | None = None

    @property
    def pid(self) -> int | None:
        return self._engine.transport.get_pid() if self._engine is not None else None

    def start(self) -> None:
        if self._engine is not None:
            return
        if self.path is not None and not Path(self.path).is_file():
            raise FileNotFoundError(f"{self.kind.path_option} is not a file: {self.path}")
        binary = self.path or self.kind.find()
        if binary is None:
            raise FileNotFoundError(
                f"{self.kind.name} binary not found. Run `{self.kind.setup_command}` "
                f"or set the {self.kind.path_option} option."
            )
        try:
            engine = chess.engine.SimpleEngine.popen_uci(str(binary))
            engine.configure({"Threads": self.threads, "Hash": self.hash_mb})
        except (OSError, *_CRASHED) as exc:
            raise EngineUnavailable(f"{self.kind.name} did not start: {binary} ({exc})") from exc
        self._engine = engine
        logger.info(
            "Started %s core: %s (threads=%d, hash=%dMB)",
            self.kind.name,
            binary,
            self.threads,
            self.hash_mb,
        )

    def new_game(self) -> None:
        self._game = object()

    def stop(self) -> None:
        """End the running search early, if it accepts being stopped. Safe from any thread."""
        running = self._running
        if running is not None:
            running.stop()

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except (chess.engine.EngineError, TimeoutError, CancelledError):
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
        stop_event: threading.Event | None = None,
    ) -> list[Line]:
        """Return analysed root moves, best first.

        With `stop_event`, setting it and calling `stop()` ends the search early.
        """
        limit = chess.engine.Limit(nodes=nodes, time=time_s)
        try:
            infos = self._run(board, limit, multipv, root_moves, stop_event)
        except _CRASHED:
            logger.warning("%s process died; restarting it", self.kind.name)
            self.close()
            try:
                infos = self._run(board, limit, multipv, root_moves, stop_event)
            except (OSError, *_CRASHED) as exc:
                raise EngineUnavailable(f"{self.kind.name} died and could not be restarted") from exc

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
        # Moves the limit cut off before their first search carry no score of their own.
        lines = [ln for ln in lines if ln.depth > 0] or lines
        # A node limit can stop mid-iteration and leave the MultiPV lines unsorted.
        lines.sort(key=lambda ln: ln.cp, reverse=True)
        return lines

    def _run(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        multipv: int,
        root_moves: Sequence[chess.Move] | None,
        stop_event: threading.Event | None,
    ) -> list[chess.engine.InfoDict]:
        self.start()
        assert self._engine is not None
        with self._engine.analysis(
            board, limit, multipv=multipv, game=self._game, root_moves=root_moves
        ) as analysis:
            if stop_event is not None:
                # Publish before checking, so a concurrent stop() cannot fall between the two.
                self._running = analysis
                if stop_event.is_set():
                    analysis.stop()
            try:
                analysis.wait()
            finally:
                self._running = None
            return analysis.multipv
