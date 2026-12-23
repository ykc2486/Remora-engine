"""Tests for the node-budgeted engine analyzer, on Remora and on Stockfish."""

from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path

import chess
import pytest

from draw_chess.analyzer import MATE_CP, REMORA, STOCKFISH, EngineAnalyzer, EngineUnavailable
from draw_chess.veto import find_stockfish_binary

needs_stockfish = pytest.mark.skipif(
    find_stockfish_binary() is None, reason="Stockfish binary not installed"
)


@pytest.fixture(params=[REMORA, pytest.param(STOCKFISH, marks=needs_stockfish)], ids=lambda k: k.name)
def analyzer(request: pytest.FixtureRequest):
    if request.param is REMORA:
        request.getfixturevalue("remora_binary")
    a = EngineAnalyzer(request.param)
    yield a
    a.close()


def test_scores_are_from_side_to_move(analyzer: EngineAnalyzer) -> None:
    # White is missing the queen
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR {} KQkq - 0 1"
    white = analyzer.analyse(chess.Board(fen.format("w")), 5_000)[0]
    black = analyzer.analyse(chess.Board(fen.format("b")), 5_000)[0]
    assert white.cp < -300
    assert black.cp > 300


def test_mate_in_one_scores_just_below_mate_value(analyzer: EngineAnalyzer) -> None:
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    line = analyzer.analyse(board, 5_000)[0]
    assert line.move == chess.Move.from_uci("a1a8")
    assert line.cp == MATE_CP - 1


def test_multipv_returns_distinct_moves_best_first(analyzer: EngineAnalyzer) -> None:
    lines = analyzer.analyse(chess.Board(), 20_000, multipv=5)
    assert len({ln.move for ln in lines}) == 5
    assert [ln.cp for ln in lines] == sorted((ln.cp for ln in lines), reverse=True)


def test_root_moves_restrict_the_search(analyzer: EngineAnalyzer) -> None:
    only = chess.Move.from_uci("a2a3")
    assert analyzer.analyse(chess.Board(), 5_000, root_moves=[only])[0].move == only


def test_node_budget_limits_the_search(analyzer: EngineAnalyzer) -> None:
    small = analyzer.analyse(chess.Board(), 20_000)[0]
    assert 0 < analyzer.nodes_searched <= 30_000
    analyzer.new_game()
    assert analyzer.analyse(chess.Board(), 2_000_000)[0].depth > small.depth


def test_the_whole_budget_is_counted(analyzer: EngineAnalyzer) -> None:
    analyzer.analyse(chess.Board(), 200_000)
    assert 100_000 <= analyzer.nodes_searched <= 300_000


def test_new_game_forgets_the_hash_table(analyzer: EngineAnalyzer) -> None:
    board = chess.Board()
    first = analyzer.analyse(board, 20_000)
    analyzer.analyse(board, 200_000)  # Fill the table with deeper results
    analyzer.new_game()
    assert analyzer.analyse(board, 20_000) == first


def test_recovers_when_the_process_dies(analyzer: EngineAnalyzer) -> None:
    analyzer.analyse(chess.Board(), 1_000)
    first_pid = analyzer.pid
    assert first_pid is not None
    os.kill(first_pid, signal.SIGTERM)
    assert analyzer.analyse(chess.Board(), 1_000)[0].move in chess.Board().legal_moves
    assert analyzer.pid != first_pid


def test_stop_interrupts_a_running_search(analyzer: EngineAnalyzer) -> None:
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


@pytest.mark.parametrize("kind", [REMORA, STOCKFISH], ids=lambda k: k.name)
def test_wrong_explicit_path_raises(kind, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=f"{kind.path_option} is not a file.*nowhere"):
        EngineAnalyzer(kind, tmp_path / "nowhere").start()


@pytest.mark.skipif(os.name == "nt", reason="needs a shell script as the engine")
def test_an_engine_that_quits_at_once_is_unavailable(tmp_path: Path) -> None:
    broken = tmp_path / "broken"
    broken.write_text("#!/bin/sh\nexit 1\n")
    with pytest.raises(EngineUnavailable, match="broken"):
        EngineAnalyzer(REMORA, broken).analyse(chess.Board(), 1_000)  # not executable
    broken.chmod(0o755)
    with pytest.raises(EngineUnavailable, match="broken"):
        EngineAnalyzer(REMORA, broken).analyse(chess.Board(), 1_000)


def test_moves_the_engine_never_searched_are_left_out(remora_binary: Path) -> None:
    analyzer = EngineAnalyzer(REMORA)
    board = chess.Board("r5k1/5ppp/8/8/8/8/5PPP/1Q4K1 w - - 0 1")
    for nodes in range(1, 60):
        lines = analyzer.analyse(board, nodes, multipv=board.legal_moves.count())
        assert lines
        assert len({line.depth > 0 for line in lines}) == 1, nodes
        analyzer.new_game()
    analyzer.close()


def test_missing_remora_names_the_build_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("draw_chess.analyzer.REMORA_BUILD_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="scripts/build_engine.py"):
        EngineAnalyzer(REMORA).analyse(chess.Board(), 1_000)


def test_missing_stockfish_names_the_fetch_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("draw_chess.analyzer.find_stockfish_binary", lambda: None)
    with pytest.raises(FileNotFoundError, match="--fetch-only"):
        EngineAnalyzer(STOCKFISH).analyse(chess.Board(), 1_000)
