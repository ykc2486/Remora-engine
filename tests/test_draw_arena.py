"""Smoke test for the parallel arena script."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import chess
import pytest

from draw_chess.analyzer import find_stockfish_binary

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def test_outcome_is_from_our_side() -> None:
    from draw_arena import outcome

    assert outcome("1-0", we_are_white=True) == "win"
    assert outcome("1-0", we_are_white=False) == "loss"
    assert outcome("1/2-1/2", we_are_white=False) == "draw"
    assert outcome("*", we_are_white=True) == "unfinished"


def test_opponent_specs() -> None:
    from draw_arena import parse_opponent

    assert parse_opponent("1700") == ("Elo 1700", 1700, 60_000)
    assert parse_opponent("full:200000") == ("Full Stockfish, 200k nodes", None, 200_000)


def test_openings_are_legal_and_different() -> None:
    from draw_arena import OPENINGS

    positions = set()
    for line in OPENINGS:
        board = chess.Board()
        for san in line.split():
            board.push_san(san)
        positions.add(board.epd())
    assert len(positions) == len(OPENINGS) >= 48


def test_refuses_to_count_repeated_games() -> None:
    done = subprocess.run(
        [sys.executable, "scripts/draw_arena.py", "--opponents", "1350,full:2000", "--games", "97"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30,
    )
    assert done.returncode == 2
    assert "only 96 different games" in done.stderr


@pytest.mark.skipif(find_stockfish_binary() is None, reason="Stockfish binary not installed")
@pytest.mark.usefixtures("remora_binary")
def test_plays_games_and_prints_a_row_per_opponent(tmp_path: Path) -> None:
    pgn = tmp_path / "games.pgn"
    done = subprocess.run(
        [
            sys.executable, "scripts/draw_arena.py", "--opponents", "1350,full:2000",
            "--games", "2", "--max-plies", "16", "--pgn", str(pgn),
        ],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "| Elo 1350 | 2 | 0 | 0 | 0 | 2 |" in done.stdout
    assert "| Full Stockfish, 2k nodes | 2 | 0 | 0 | 0 | 2 |" in done.stdout
    assert pgn.read_text().count("[Event ") == 4
