"""Tests for the node-budgeted Stockfish analyzer."""

from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path

import chess
import pytest

from draw_chess.analyzer import MATE_CP, StockfishAnalyzer
from draw_chess.veto import find_stockfish_binary

needs_stockfish = pytest.mark.skipif(
    find_stockfish_binary() is None, reason="Stockfish binary not installed"
)


@pytest.fixture
def analyzer():
    a = StockfishAnalyzer()
    yield a
    a.close()


@needs_stockfish
class TestStockfishAnalyzer:
    def test_scores_are_from_side_to_move(self, analyzer: StockfishAnalyzer) -> None:
        # White is missing the queen
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR {} KQkq - 0 1"
        white = analyzer.analyse(chess.Board(fen.format("w")), 5_000)[0]
        black = analyzer.analyse(chess.Board(fen.format("b")), 5_000)[0]
        assert white.cp < -300
        assert black.cp > 300

    def test_mate_in_one_scores_just_below_mate_value(self, analyzer: StockfishAnalyzer) -> None:
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
        line = analyzer.analyse(board, 5_000)[0]
        assert line.move == chess.Move.from_uci("a1a8")
        assert line.cp == MATE_CP - 1

    def test_multipv_returns_distinct_moves_best_first(self, analyzer: StockfishAnalyzer) -> None:
        lines = analyzer.analyse(chess.Board(), 20_000, multipv=5)
        assert len({ln.move for ln in lines}) == 5
        assert [ln.cp for ln in lines] == sorted((ln.cp for ln in lines), reverse=True)

    def test_root_moves_restrict_the_search(self, analyzer: StockfishAnalyzer) -> None:
        only = chess.Move.from_uci("a2a3")
        assert analyzer.analyse(chess.Board(), 5_000, root_moves=[only])[0].move == only

    def test_node_budget_is_respected_and_counted(self, analyzer: StockfishAnalyzer) -> None:
        analyzer.analyse(chess.Board(), 20_000)
        assert 10_000 <= analyzer.nodes_searched <= 30_000

    def test_recovers_when_the_process_dies(self, analyzer: StockfishAnalyzer) -> None:
        analyzer.analyse(chess.Board(), 1_000)
        assert analyzer.pid is not None
        os.kill(analyzer.pid, signal.SIGTERM)
        assert analyzer.analyse(chess.Board(), 1_000)[0].move in chess.Board().legal_moves

    def test_stop_interrupts_a_running_search(self, analyzer: StockfishAnalyzer) -> None:
        analyzer.start()
        stop = threading.Event()

        def interrupt() -> None:
            stop.set()
            analyzer.stop()

        threading.Timer(0.2, interrupt).start()
        started = time.monotonic()
        lines = analyzer.analyse(chess.Board(), 50_000_000, stop_event=stop)
        assert time.monotonic() - started < 1.5
        assert lines[0].move in chess.Board().legal_moves


def test_wrong_explicit_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nowhere"):
        StockfishAnalyzer(tmp_path / "nowhere").start()


def test_missing_binary_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("draw_chess.analyzer.find_stockfish_binary", lambda _path: None)
    with pytest.raises(FileNotFoundError, match="Stockfish"):
        StockfishAnalyzer().analyse(chess.Board(), 1_000)
