"""Remora's move generation and FEN output agree with python-chess."""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

import chess
import pytest

# Castling both ways, en passant, promotions with and without capture, pins and checks.
SEEDS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
]
WALKS_PER_SEED = 6
PLIES = 40


def _special(board: chess.Board, move: chess.Move) -> str | None:
    if board.is_castling(move):
        return "castling"
    if board.is_en_passant(move):
        return "en passant"
    return "promotion" if move.promotion else None


class _Engine:
    def __init__(self, binary: Path) -> None:
        self.proc = subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )

    def send(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")

    def readline(self) -> str:
        line = self.proc.stdout.readline()
        assert line, "the engine exited"
        return line.strip()

    def describe(self) -> tuple[str, set[str]]:
        """The current position's FEN and legal moves."""
        self.send("d")
        fen = self.readline()
        self.send("go perft 1")
        moves = set()
        while not (line := self.readline()).startswith("nodes "):
            moves.add(line.split(":")[0])
        assert int(line.split()[1]) == len(moves)
        return fen, moves


@pytest.fixture
def engine(remora_binary: Path):
    e = _Engine(remora_binary)
    yield e
    e.proc.kill()
    e.proc.wait()


def test_random_walks_match_python_chess(engine: _Engine) -> None:
    rng = random.Random(20261222)
    seen: set[str] = set()
    for seed in SEEDS:
        for _ in range(WALKS_PER_SEED):
            board = chess.Board(seed)
            for _ in range(PLIES):
                history = " ".join(m.uci() for m in board.move_stack)
                engine.send(f"position fen {seed} moves {history}")
                fen, moves = engine.describe()
                legal = list(board.legal_moves)
                assert fen == board.fen(), history
                assert moves == {m.uci() for m in legal}, board.fen()
                if not legal:
                    break
                special = [m for m in legal if _special(board, m)]
                move = rng.choice(special if special and rng.random() < 0.5 else legal)
                if kind := _special(board, move):
                    seen.add(kind)
                board.push(move)
    assert seen == {"castling", "en passant", "promotion"}


@pytest.mark.parametrize("bad", ["fen 8/8/8/8/8/8/8/8 w - - 0 1", "startpos moves e2e4 e2e4"])
def test_does_not_answer_for_another_position(engine: _Engine, bad: str) -> None:
    engine.send(f"position {bad}")
    assert engine.readline().startswith("info string")
    engine.send("go nodes 1000")
    assert engine.readline() == "bestmove (none)"
    engine.send("position startpos")
    engine.send("go nodes 1000")
    while not (line := engine.readline()).startswith("bestmove"):
        pass
    assert chess.Move.from_uci(line.split()[1]) in chess.Board().legal_moves
