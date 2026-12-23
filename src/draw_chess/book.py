"""Built-in Polyglot opening book reader for curated drawish openings."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import chess
import chess.polyglot

logger = logging.getLogger(__name__)

DEFAULT_BOOK_PATH = Path(__file__).resolve().parent / "data" / "draw_book.bin"


class DrawBook:
    """Weighted-random Polyglot opening book lookup with safe lazy loading."""

    def __init__(self, path: str | Path | None = None, *, rng: random.Random | None = None) -> None:
        self.path: Path = Path(path) if path else DEFAULT_BOOK_PATH
        self._rng = rng or random.Random()
        self._reader: chess.polyglot.MemoryMappedReader | None = None
        self._failed: bool = False

    def _ensure_open(self) -> chess.polyglot.MemoryMappedReader | None:
        if self._reader is not None:
            return self._reader
        if self._failed:
            return None
        if not self.path.is_file():
            logger.warning("Opening book not found: %s", self.path)
            self._failed = True
            return None
        try:
            self._reader = chess.polyglot.open_reader(self.path)
        except OSError as exc:
            logger.warning("Failed to open opening book %s: %s", self.path, exc)
            self._failed = True
            return None
        return self._reader

    def choose(self, board: chess.Board) -> chess.Move | None:
        """Return a weighted-random legal book move for `board`, or None if out of book."""
        reader = self._ensure_open()
        if reader is None:
            return None
        entries = [e for e in reader.find_all(board) if e.move in board.legal_moves]
        if not entries:
            return None
        total = sum(max(1, e.weight) for e in entries)
        pick = self._rng.randrange(total)
        acc = 0
        for entry in entries:
            acc += max(1, entry.weight)
            if pick < acc:
                return entry.move
        return entries[0].move

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None
