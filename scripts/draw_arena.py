#!/usr/bin/env python3
"""Play many draw-chess games in parallel and report draw rate against compute per move.

    uv run python scripts/draw_arena.py --opponents 1350,2000,2800,full:200000 --games 12
    uv run python scripts/draw_arena.py --option Backend=python --option Provider=cpu --concurrency 4

Opponents are Stockfish at a UCI_Elo (`1700`) or at full strength with a node budget (`full:200000`).
Opponents resign hopeless positions, as Lichess bots do, so winning by too much costs us the draw.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from draw_chess.analyzer import find_stockfish_binary


def resolve_draw_chess_cmd(explicit: str | None = None) -> list[str]:
    """Return command vector to launch the Remora draw-seeking UCI engine."""
    if explicit:
        import shlex

        return shlex.split(explicit)
    return [sys.executable, "-m", "draw_chess.uci"]


def resolve_stockfish(
    explicit: Path | str | None = None,
    _cache_dir: Path | None = None,
    _fetch: bool = False,
) -> Path:
    """Resolve Stockfish binary path for arena opponents."""
    found = find_stockfish_binary(explicit)
    if found is None:
        raise FileNotFoundError(
            "Stockfish binary not found. Install stockfish on PATH or pass --stockfish."
        )
    return found


def _adjudicate_terminal(board: chess.Board) -> tuple[str, str] | None:
    """Return `(pgn_result, termination_reason)` if `board` has reached a terminal state."""
    if board.is_checkmate():
        return ("0-1" if board.turn == chess.WHITE else "1-0", "checkmate")
    if board.is_stalemate():
        return ("1/2-1/2", "stalemate")
    if board.is_insufficient_material():
        return ("1/2-1/2", "insufficient_material")
    if board.is_repetition(3):
        return ("1/2-1/2", "threefold_repetition")
    if board.is_fifty_moves():
        return ("1/2-1/2", "fifty_moves")
    return None

# Short, balanced lines. Two consecutive games share one, with colours swapped. At full strength both sides
# search a fixed number of nodes, so once the lines run out the same games come again and prove nothing.
# Limited by UCI_Elo, Stockfish picks its weaker moves at random.
OPENINGS = [
    "e4 e5 Nf3 Nc6 Bb5 a6",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6",
    "d4 d5 c4 e6 Nc3 Nf6",
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6",
    "e4 e6 d4 d5 Nc3 Bb4",
    "e4 c6 d4 d5 e5 Bf5",
    "c4 e5 Nc3 Nf6 Nf3 Nc6",
    "Nf3 d5 g3 Nf6 Bg2 e6",
    "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6",
    "d4 Nf6 c4 e6 Nf3 b6 g3 Bb7",
    "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4",
    "e4 d5 exd5 Qxd5 Nc3 Qa5",
    "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4",
    "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6",
    "e4 e5 Nc3 Nf6 f4 d5",
    "e4 e5 Nf3 Nc6 Nc3 Nf6 Bb5 Bb4",
    "e4 e5 Nf3 d6 d4 exd4 Nxd4 Nf6",
    "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6",
    "e4 c5 Nf3 e6 d4 cxd4 Nxd4 a6",
    "e4 c5 Nf3 Nc6 Bb5 g6",
    "e4 c5 c3 d5 exd5 Qxd5 d4 Nf6",
    "e4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7",
    "e4 e6 d4 d5 Nd2 Nf6 e5 Nfd7",
    "e4 e6 d4 d5 e5 c5 c3 Nc6",
    "e4 e6 d4 d5 exd5 exd5 Nf3 Nf6",
    "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5",
    "e4 c6 d4 d5 exd5 cxd5 c4 Nf6",
    "e4 d6 d4 Nf6 Nc3 g6 Nf3 Bg7",
    "e4 g6 d4 Bg7 Nc3 d6 Be3 a6",
    "e4 Nf6 e5 Nd5 d4 d6 Nf3 Bg4",
    "e4 d5 exd5 Nf6 d4 Nxd5 Nf3 g6",
    "d4 d5 c4 e6 Nf3 Nf6 g3 Be7",
    "d4 d5 c4 dxc4 Nf3 Nf6 e3 e6",
    "d4 d5 c4 c6 cxd5 cxd5 Nc3 Nf6",
    "d4 d5 Nf3 Nf6 Bf4 c5 e3 Nc6",
    "d4 d5 c4 e6 Nc3 c5 cxd5 exd5",
    "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O",
    "d4 Nf6 c4 e6 Nc3 Bb4 Qc2 d5",
    "d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5",
    "d4 Nf6 c4 c5 d5 e6 Nc3 exd5 cxd5 d6",
    "d4 Nf6 c4 e6 g3 d5 Bg2 dxc4",
    "d4 Nf6 Bg5 e6 e4 h6 Bxf6 Qxf6",
    "d4 f5 g3 Nf6 Bg2 e6 Nf3 Be7",
    "c4 c5 Nf3 Nf6 Nc3 Nc6 g3 d5",
    "c4 e6 Nf3 d5 g3 Nf6 Bg2 Be7",
    "c4 Nf6 Nc3 e5 g3 d5 cxd5 Nxd5",
    "Nf3 d5 c4 c6 b3 Nf6 Bb2 Bf5",
    "Nf3 Nf6 c4 g6 b4 Bg7 Bb2 O-O",
]
RESIGN_AFTER_MOVES = 4


@dataclass(frozen=True)
class Job:
    label: str
    elo: int | None
    opponent_nodes: int
    index: int
    engine_cmd: list[str]
    options: dict[str, str]
    stockfish: str
    movetime_ms: int
    resign_cp: int
    max_plies: int


@dataclass(frozen=True)
class GameRecord:
    label: str
    outcome: str
    termination: str
    plies: int
    moves: int
    wall_s: float
    cpu_s: float | None
    pgn: str


def outcome(result: str, *, we_are_white: bool) -> str:
    if result == "1/2-1/2":
        return "draw"
    if result == "*":
        return "unfinished"
    return "win" if (result == "1-0") == we_are_white else "loss"


def parse_opponent(spec: str) -> tuple[str, int | None, int]:
    """Return (label, elo or None for full strength, nodes per move)."""
    if spec.startswith("full:"):
        nodes = int(spec.removeprefix("full:"))
        return f"Full Stockfish, {nodes // 1000}k nodes", None, nodes
    return f"Elo {spec}", int(spec), 60_000


def cpu_seconds(pid: int) -> float | None:
    """CPU time used by a process tree (Linux only)."""
    proc = Path("/proc") / str(pid)
    if not proc.is_dir():
        return None
    try:
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        total = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        children = [
            int(child)
            for task in (proc / "task").iterdir()
            for child in (task / "children").read_text().split()
        ]
    except OSError:
        return 0.0
    return total + sum(cpu_seconds(child) or 0.0 for child in children)


def play_game(job: Job) -> GameRecord:
    we_are_white = job.index % 2 == 0
    board = chess.Board()
    for san in OPENINGS[(job.index // 2) % len(OPENINGS)].split():
        board.push_san(san)

    ours = chess.engine.SimpleEngine.popen_uci(job.engine_cmd, timeout=60)
    theirs = chess.engine.SimpleEngine.popen_uci(job.stockfish)
    try:
        ours.configure(job.options)
        ours.ping()  # Load models and start subprocesses outside the timed section
        theirs.configure({"Threads": 1, "Hash": 16})
        if job.elo is not None:
            theirs.configure({"UCI_LimitStrength": True, "UCI_Elo": job.elo})

        our_limit = chess.engine.Limit(time=job.movetime_ms / 1000.0)
        their_limit = chess.engine.Limit(nodes=job.opponent_nodes)
        pid = ours.transport.get_pid()
        cpu_start = cpu_seconds(pid)
        wall_s, moves, hopeless = 0.0, 0, 0
        result, termination = "*", "max_plies"

        while board.ply() < job.max_plies:
            if (board.turn == chess.WHITE) == we_are_white:
                started = time.perf_counter()
                move = ours.play(board, our_limit, game=job).move
                wall_s += time.perf_counter() - started
                moves += 1
            else:
                reply = theirs.play(board, their_limit, game=job, info=chess.engine.INFO_SCORE)
                move = reply.move
                score = reply.info.get("score")
                losing = score is not None and score.relative.score(mate_score=30_000) < -job.resign_cp
                hopeless = hopeless + 1 if losing else 0
                if job.resign_cp > 0 and hopeless >= RESIGN_AFTER_MOVES:
                    result, termination = ("1-0" if we_are_white else "0-1"), "resignation"
                    break
            assert move is not None
            board.push(move)
            if (ended := _adjudicate_terminal(board)) is not None:
                result, termination = ended
                break
        cpu_end = cpu_seconds(pid)
    finally:
        ours.quit()
        theirs.quit()

    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = f"DrawChess vs {job.label}"
    game.headers["White"], game.headers["Black"] = (
        ("DrawChess", job.label) if we_are_white else (job.label, "DrawChess")
    )
    game.headers["Result"] = result
    game.headers["Termination"] = termination
    return GameRecord(
        label=job.label,
        outcome=outcome(result, we_are_white=we_are_white),
        termination=termination,
        plies=board.ply(),
        moves=moves,
        wall_s=wall_s,
        cpu_s=None if cpu_start is None or cpu_end is None else cpu_end - cpu_start,
        pgn=str(game),
    )


def table_row(label: str, games: list[GameRecord]) -> str:
    count = Counter(g.outcome for g in games)
    moves = max(1, sum(g.moves for g in games))
    cpu = [g.cpu_s for g in games if g.cpu_s is not None]
    cpu_ms = f"{1000 * sum(cpu) / moves:.0f}" if cpu else "n/a"
    endings = ", ".join(
        f"{name}={n}" for name, n in Counter(g.termination for g in games).most_common()
    )
    return (
        f"| {label} | {len(games)} | {count['win']} | {count['draw']} | {count['loss']} | "
        f"{count['unfinished']} | {100 * count['draw'] / len(games):.0f}% | "
        f"{sum(g.plies for g in games) / len(games):.0f} | "
        f"{1000 * sum(g.wall_s for g in games) / moves:.0f} | {cpu_ms} | {endings} |"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--opponents", default="1350,2000,2800,full:200000")
    parser.add_argument("--games", type=int, default=12, help="Games per opponent")
    parser.add_argument("--concurrency", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--movetime-ms", type=int, default=2000, help="Our cap per move")
    parser.add_argument("--resign-cp", type=int, default=800, help="0 disables resignation")
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--engine-cmd", default=None)
    parser.add_argument("--stockfish", default=None)
    parser.add_argument(
        "--option", action="append", default=[], metavar="NAME=VALUE", help="UCI option for draw-chess"
    )
    parser.add_argument("--pgn", type=Path, default=None)
    args = parser.parse_args()
    if args.games > 2 * len(OPENINGS) and "full:" in args.opponents:
        parser.error(f"--games: only {2 * len(OPENINGS)} different games against a full: opponent")

    stockfish = resolve_stockfish(args.stockfish, Path(".cache/tools/stockfish"), True).resolve()
    options = dict(item.split("=", 1) for item in args.option)
    opponents = [parse_opponent(spec.strip()) for spec in args.opponents.split(",")]
    jobs = [
        Job(
            label=label,
            elo=elo,
            opponent_nodes=nodes,
            index=index,
            engine_cmd=resolve_draw_chess_cmd(args.engine_cmd),
            options=options,
            stockfish=str(stockfish),
            movetime_ms=args.movetime_ms,
            resign_cp=args.resign_cp,
            max_plies=args.max_plies,
        )
        for index in range(args.games)
        for label, elo, nodes in opponents
    ]
    with mp.Pool(min(args.concurrency, len(jobs))) as pool:
        records = pool.map(play_game, jobs, chunksize=1)

    print(
        "| Opponent | Games | Win | Draw | Loss | Unfinished | Draw rate | Avg plies "
        "| Wall ms/move | CPU ms/move | Endings |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for label, _, _ in opponents:
        print(table_row(label, [r for r in records if r.label == label]))
    print(table_row("**Total**", records))
    if args.pgn is not None:
        args.pgn.parent.mkdir(parents=True, exist_ok=True)
        args.pgn.write_text("\n\n".join(r.pgn for r in records) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
