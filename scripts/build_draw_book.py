#!/usr/bin/env python3
"""Build a curated, draw-oriented Polyglot opening book (`src/draw_chess/data/draw_book.bin`).

Every line is chosen for structural solidity, symmetry, early simplification, and high grandmaster
draw rates — avoiding sharp gambits and theoretical razor edges where a draw-seeking engine can
exit book down -1.0.
"""

from __future__ import annotations

import struct
from collections import defaultdict
from pathlib import Path

import chess
import chess.polyglot

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "src" / "draw_chess" / "data" / "draw_book.bin"

# Each entry is (weight, SAN move sequence).
# Weights are summed per (zobrist_key, move) across all lines so core mainlines are picked most
# often while still offering controlled variety to prevent opponent anti-book prep.
DRAW_LINES: list[tuple[int, str]] = [
    # --- 1. e4 e5: Petrov / Russian Defense (highest GM draw rate) ---
    (60, "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 d4 d5 Bd3 Nc6 O-O Be7 c4 Nb4 Be2 O-O Nc3 Bf5"),
    (45, "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 d4 d5 Bd3 Bd6 O-O O-O c4 c6 Re1 Bf5 Qb3"),
    (40, "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 Nc3 Nxc3 dxc3 Be7 Be3 O-O Qd2 Nd7 O-O-O Ne5"),
    (35, "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 Qe2 Qe7 d3 Nf6 Bg5 Qxe2+ Bxe2 Be7 Nc3 c6 O-O-O"),
    (30, "e4 e5 Nf3 Nf6 d4 Nxe4 Bd3 d5 Nxe5 Nd7 Nxd7 Bxd7 O-O Bd6 c4 c6 Nc3 Nxc3 bxc3 O-O"),
    (25, "e4 e5 Nf3 Nf6 Nc3 Nc6 Bb5 Bb4 O-O O-O d3 d6 Bg5 Bxc3 bxc3 Qe7 Re1 Nd8 d4 Ne6"),
    # --- 1. e4 e5: Berlin Defense (Ruy Lopez) ---
    (55, "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4 d4 Nd6 Bxc6 dxc6 dxe5 Nf5 Qxd8+ Kxd8 Nc3 Ke8 h3"),
    (40, "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4 Re1 Nd6 Nxe5 Be7 Bf1 Nxe5 Rxe5 O-O d4 Bf6 Re1 Re8"),
    (35, "e4 e5 Nf3 Nc6 Bb5 Nf6 d3 Bc5 c3 O-O O-O d6 Re1 a6 Ba4 Ba7 h3 h6 Nbd2 Re8"),
    (25, "e4 e5 Nf3 Nc6 Bb5 a6 Bxc6 dxc6 O-O f6 d4 exd4 Nxd4 c5 Nb3 Qxd1 Rxd1 Bd7 Bf4 O-O-O"),
    # --- 1. e4 e5: Four Knights Symmetric ---
    (45, "e4 e5 Nf3 Nc6 Nc3 Nf6 Bb5 Bb4 O-O O-O d3 d6 Bg5 Bxc3 bxc3 Qe7 Re1 Nd8 d4 Bg4"),
    (30, "e4 e5 Nf3 Nc6 Nc3 Nf6 Bb5 Nd4 Nxd4 exd4 e5 dxc3 exf6 Qxf6 dxc3 Qe5+ Qe2 Qxe2+ Bxe2"),
    (25, "e4 e5 Nf3 Nc6 Nc3 Nf6 d4 exd4 Nxd4 Bb4 Nxc6 bxc6 Bd3 d5 exd5 cxd5 O-O O-O"),
    # --- 1. e4 e5: Italian Giuoco Pianissimo (quiet, solid) ---
    (35, "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6 O-O a6 a4 Ba7 Re1 O-O h3 h6 Nbd2 Re8"),
    (30, "e4 e5 Nf3 Nc6 Bc4 Nf6 d3 Bc5 c3 d6 O-O a6 a4 Ba7 Re1 O-O h3 h6 Nbd2"),
    (25, "e4 e5 Nf3 Nc6 Bc4 Nf6 d3 Be7 O-O O-O Re1 d6 c3 Na5 Bb5 c6 Ba4 b5 Bc2"),
    # --- 1. e4 e5: Scotch / Vienna / Bishop's Opening ---
    (30, "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5 Qe7 Qe2 Nd5 c4 Ba6 b3 g6 Bb2 Bg7"),
    (25, "e4 e5 Nc3 Nf6 Bc4 Nxe4 Qh5 Nd6 Bb3 Nc6 Nb5 g6 Qf3 f5 Qd5 Qe7 Nxc7+ Kd8 Nxa8"),
    (25, "e4 e5 Nc3 Nf6 Nf3 Nc6 Bb5 Bb4 O-O O-O d3 d6 Bg5 Bxc3 bxc3 Qe7"),
    (25, "e4 e5 Bc4 Nf6 d3 c6 Nf3 d5 Bb3 Bb4+ c3 Bd6 O-O O-O Re1 Re8 Nbd2"),
    # --- 1. e4 e6: Exchange French & Solid French ---
    (50, "e4 e6 d4 d5 exd5 exd5 Nf3 Nf6 Bd3 Bd6 O-O O-O Bg5 Bg4 Nbd2 Nbd7 c3 c6 Qc2 Qc7"),
    (35, "e4 e6 d4 d5 exd5 exd5 Bd3 Nc6 c3 Bd6 Nf3 Nge7 O-O Bg4 Re1 Qd7 Nbd2 O-O-O"),
    (30, "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 Bxe7 Qxe7 f4 O-O Nf3 c5 Qd2 Nc6"),
    (25, "e4 e6 d4 d5 Nd2 Nf6 e5 Nfd7 Bd3 c5 c3 Nc6 Ne2 cxd4 cxd4 f6 exf6 Nxf6 O-O Bd6"),
    (25, "e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Bd7 Be2 Nge7 O-O Ng6 Re1 Be7"),
    # --- 1. e4 c6: Exchange Caro-Kann & Solid Classical ---
    (40, "e4 c6 d4 d5 exd5 cxd5 Bd3 Nc6 c3 Nf6 Bf4 Bg4 Qb3 Qd7 Nd2 e6 Ngf3 Bxf3 Nxf3 Bd6"),
    (30, "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6 h4 h6 Nf3 Nd7 h5 Bh7 Bd3 Bxd3 Qxd3 e6"),
    (25, "e4 c6 d4 d5 e5 Bf5 Nf3 e6 Be2 c5 Be3 cxd4 Nxd4 Ne7 Nd2 Nbc6"),
    # --- 1. e4 c5: Solid Anti-Sicilians (Alapin & Rossolimo, no razor sharp Najdorf) ---
    (35, "e4 c5 c3 Nf6 e5 Nd5 d4 cxd4 Nf3 Nc6 cxd4 d6 Bc4 Nb6 Bb5 dxe5 Nxe5 Bd7 Nxd7 Qxd7"),
    (30, "e4 c5 c3 d5 exd5 Qxd5 d4 Nf6 Nf3 e6 Be2 Be7 O-O O-O c4 Qd6 Nc3 cxd4 Nxd4 Nc6"),
    (30, "e4 c5 Nf3 Nc6 Bb5 g6 Bxc6 dxc6 d3 Bg7 h3 Nf6 Nc3 O-O Be3 b6 Qd2 e5 O-O"),
    (25, "e4 c5 Nf3 d6 Bb5+ Bd7 Bxd7+ Qxd7 O-O Nc6 c3 Nf6 d4 cxd4 cxd4 d5 e5 Ne4"),
    (25, "e4 c5 Nf3 e6 c3 d5 exd5 exd5 d4 Nf6 Bb5+ Bd7 Bxd7+ Nbxd7 O-O Be7 Re1 O-O"),
    # --- 1. e4 other responses (Scandinavian, Pirc, Alekhine) ---
    (25, "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 Nf6 Nf3 c6 Bc4 Bf5 Bd2 e6 Qe2 Bb4 O-O-O"),
    (20, "e4 d6 d4 Nf6 Nc3 g6 Nf3 Bg7 Be2 O-O O-O c6 a4 Nbd7 Re1 e5"),
    (20, "e4 Nf6 e5 Nd5 d4 d6 Nf3 Bg4 Be2 e6 O-O Be7 c4 Nb6 exd6 cxd6"),
    # --- 1. d4 d5: Exchange Slav & Classical Slav (ultra-solid) ---
    (55, "d4 d5 c4 c6 cxd5 cxd5 Nc3 Nf6 Nf3 Nc6 Bf4 Bf5 e3 e6 Bb5 Nd7 O-O Be7 Rc1 O-O"),
    (40, "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4 a4 Bf5 e3 e6 Bxc4 Bb4 O-O O-O Qe2 Nbd7 e4 Bg6"),
    (35, "d4 d5 c4 c6 Nf3 Nf6 e3 Bf5 Nc3 e6 Nh4 Bg6 Nxg6 hxg6 Bd3 Nbd7 O-O"),
    # --- 1. d4 d5: QGD Exchange & Orthodox ---
    (45, "d4 d5 c4 e6 Nc3 Nf6 cxd5 exd5 Bg5 Be7 e3 c6 Bd3 Nbd7 Qc2 O-O Nf3 Re8 O-O Nf8"),
    (35, "d4 d5 c4 e6 Nf3 Nf6 Nc3 Be7 Bf4 O-O e3 Nbd7 c5 c6 Bd3 b6 b4 a5 a3 Ba6"),
    (30, "d4 d5 c4 e6 Nf3 Nf6 g3 Be7 Bg2 O-O O-O dxc4 Qc2 a6 a4 Bd7 Qxc4 Bc6"),
    (25, "d4 d5 c4 dxc4 Nf3 Nf6 e3 e6 Bxc4 c5 O-O a6 Bb3 Nc6 Nc3 cxd4 exd4 Be7"),
    # --- 1. d4 d5: London System (quiet, symmetrical) ---
    (35, "d4 d5 Bf4 Nf6 e3 c5 c3 Nc6 Nd2 e6 Ngf3 Bd6 Bg3 O-O Bd3 b6 O-O Bb7"),
    (30, "d4 d5 Nf3 Nf6 Bf4 e6 e3 c5 c3 Nc6 Nbd2 Bd6 Bg3 O-O Bd3 b6 O-O Bb7"),
    (25, "d4 Nf6 Bf4 d5 e3 e6 Nf3 Bd6 Bg3 O-O Nbd2 c5 c3 Nc6 Bd3 b6"),
    # --- 1. d4 Nf6: Solid QGD / Nimzo / QID / Grunfeld / KID ---
    (40, "d4 Nf6 c4 e6 Nf3 d5 Nc3 Be7 Bf4 O-O e3 c5 dxc5 Bxc5 Qc2 Nc6 a3 Qa5"),
    (35, "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Bd3 d5 Nf3 c5 O-O dxc4 Bxc4 cxd4 exd4 b6"),
    (30, "d4 Nf6 c4 e6 Nf3 b6 g3 Bb7 Bg2 Be7 O-O O-O Nc3 Ne4 Nxe4 Bxe4 Bf4 d6"),
    (30, "d4 Nf6 c4 g6 Nc3 d5 Nf3 Bg7 Bg5 Ne4 cxd5 Nxg5 Nxg5 e6 Nf3 exd5 e3 O-O Be2"),
    (25, "d4 Nf6 c4 g6 Nf3 Bg7 g3 O-O Bg2 d6 O-O Nc6 Nc3 a6 d5 Na5 Nd2 c5"),
    # --- 1. c4: Symmetric English & Reversed Sicilian ---
    (45, "c4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7 Nf3 Nf6 O-O O-O d3 d6 a3 a6 Rb1 Rb8"),
    (35, "c4 c5 Nf3 Nf6 Nc3 Nc6 d4 cxd4 Nxd4 e6 g3 Qb6 Nb3 Ne5 e4 Bb4 Qe2"),
    (30, "c4 e5 Nc3 Nf6 Nf3 Nc6 g3 Bb4 Bg2 O-O O-O Re8 d3 Bxc3 bxc3 d6 e4"),
    (25, "c4 Nf6 Nc3 e6 Nf3 d5 d4 Be7 Bg5 O-O e3 Nbd7 Rc1 c6 Bd3 dxc4 Bxc4"),
    # --- 1. Nf3: Reti / Symmetrical ---
    (40, "Nf3 Nf6 g3 g6 Bg2 Bg7 O-O O-O d3 d6 e4 e5 Nc3 Nc6 h3 h6 Be3"),
    (35, "Nf3 d5 d4 Nf6 c4 c6 cxd5 cxd5 Nc3 Nc6 Bf4 Bf5 e3 e6 Bb5 Nd7 O-O Be7"),
    (30, "Nf3 d5 g3 Nf6 Bg2 c6 O-O Bf5 d3 e6 Nbd2 h6 b3 Be7 Bb2 O-O"),
    # --- Flank / irregular first moves (Black replies) ---
    (25, "g3 d5 Bg2 Nf6 Nf3 c6 O-O Bf5 d3 e6 Nbd2 h6"),
    (25, "b3 e5 Bb2 Nc6 e3 Nf6 Bb5 Bd6 Na3 Na5 Be2 O-O"),
    (25, "f4 d5 Nf3 Nf6 e3 g6 b3 Bg7 Bb2 O-O Be2 c5"),
    (25, "Nc3 d5 d4 Nf6 Bf4 c6 e3 Bf5 Bd3 Bxd3 Qxd3 e6"),
]


def encode_polyglot_move(board: chess.Board, move: chess.Move) -> int:
    """Encode a python-chess Move into the 16-bit Polyglot book move format."""
    from_sq = move.from_square
    to_sq = move.to_square

    # Polyglot encodes castling as king-captures-own-rook.
    if board.is_castling(move):
        if move.to_square == chess.G1:
            to_sq = chess.H1
        elif move.to_square == chess.C1:
            to_sq = chess.A1
        elif move.to_square == chess.G8:
            to_sq = chess.H8
        elif move.to_square == chess.C8:
            to_sq = chess.A8

    promo = 0
    if move.promotion == chess.KNIGHT:
        promo = 1
    elif move.promotion == chess.BISHOP:
        promo = 2
    elif move.promotion == chess.ROOK:
        promo = 3
    elif move.promotion == chess.QUEEN:
        promo = 4

    return to_sq | (from_sq << 6) | (promo << 12)


def build_book(output_path: Path = OUTPUT_PATH) -> tuple[int, int]:
    """Generate the Polyglot book and verify every entry with python-chess."""
    weights: dict[tuple[int, int], int] = defaultdict(int)
    seen_boards: dict[int, str] = {}

    for line_weight, san_line in DRAW_LINES:
        board = chess.Board()
        for san in san_line.split():
            move = board.parse_san(san)
            key = chess.polyglot.zobrist_hash(board)
            raw_move = encode_polyglot_move(board, move)
            weights[(key, raw_move)] += line_weight
            seen_boards.setdefault(key, board.fen())
            board.push(move)

    entries = sorted(
        ((key, raw_move, min(0xFFFF, w)) for (key, raw_move), w in weights.items()),
        key=lambda item: (item[0], -item[2], item[1]),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        for key, raw_move, weight in entries:
            f.write(struct.pack(">QHHI", key, raw_move, weight, 0))

    # Round-trip verification via chess.polyglot
    with chess.polyglot.open_reader(output_path) as reader:
        for key, fen in seen_boards.items():
            board = chess.Board(fen)
            found = list(reader.find_all(board))
            assert found, f"Missing book entries for {fen}"
            for entry in found:
                assert entry.move in board.legal_moves, (
                    f"Illegal decoded book move {entry.move} for {fen}"
                )

    return len(seen_boards), len(entries)


def main() -> int:
    positions, entries = build_book()
    print(f"Built {OUTPUT_PATH}: {positions} positions, {entries} entries ({OUTPUT_PATH.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
