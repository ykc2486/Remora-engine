"""Empirical CPU comparison: Policy-guided Selective Asymmetric Minimax vs Batched MCTS."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import chess

from draw_chess.evaluator import Lc0OnnxEvaluator
from draw_chess.search import (
    MCTSSearchEngine,
    MinimaxSearchEngine,
    SearchConfig,
    score_our_position,
    material_diff_our,
)


@dataclass(frozen=True)
class BenchmarkPosition:
    name: str
    category: str
    fen: str
    moves: tuple[str, ...] = ()


POSITIONS: list[BenchmarkPosition] = [
    BenchmarkPosition(
        name="Opening (startpos)",
        category="opening",
        fen=chess.STARTING_FEN,
    ),
    BenchmarkPosition(
        name="Opening (Ruy Lopez 3.Bb5)",
        category="opening",
        fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "g1f3", "b8c6"),
    ),
    BenchmarkPosition(
        name="Ahead / Simplifying (White +Q)",
        category="ahead",
        fen="rnb1kbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1",
    ),
    BenchmarkPosition(
        name="Ahead / Endgame (+R, draw-seeking vs winning)",
        category="ahead",
        fen="6k1/5ppp/8/8/8/5N2/4RPPP/6K1 w - - 0 1",
    ),
    BenchmarkPosition(
        name="Behind / Defensive (White -B, counterplay)",
        category="behind",
        fen="r1bqk2r/pppp1ppp/2n2n2/2b1p3/4P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 5",
    ),
    BenchmarkPosition(
        name="Behind / Capturable Queen",
        category="behind",
        fen="4k3/8/8/4q3/2N5/8/4P3/4K3 w - - 0 1",
    ),
    BenchmarkPosition(
        name="Tactical (Fried Liver / active captures)",
        category="tactical",
        fen="r1bqkb1r/ppp2ppp/2n5/3np1N1/2B5/8/PPPP1PPP/RNBQK2R w KQkq - 0 6",
    ),
    BenchmarkPosition(
        name="Draw-forcing / Perpetual Check Candidate",
        category="tactical_draw",
        fen="6k1/5p1p/6p1/8/4Q3/8/5PPP/6K1 w - - 0 1",
    ),
]


def _build_board(pos: BenchmarkPosition) -> chess.Board:
    board = chess.Board(pos.fen)
    for uci in pos.moves:
        board.push_uci(uci)
    return board


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Selective Asymmetric Minimax vs Batched MCTS on CPU."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/t1-256x10-distilled-swa-2432500.onnx"),
        help="Path to ONNX model",
    )
    parser.add_argument("--threads", type=int, default=4, help="ORT intra-op threads")
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[500, 1000],
        help="Time budgets in ms",
    )
    args = parser.parse_args()

    evaluator = Lc0OnnxEvaluator(args.model, num_threads=args.threads)
    # Warmup ORT session before timed search comparison
    evaluator.evaluate(chess.Board())

    print(f"Model: {args.model} | Threads: {args.threads} | StrictDrawMode: True")
    print("=" * 108)

    agg: dict[tuple[str, int], dict[str, list[float] | int]] = {}
    moves_by_algo: dict[tuple[str, str], list[str]] = {}

    for budget_ms in args.budgets:
        print(f"\n--- Movetime Budget: {budget_ms} ms ---")
        header = (
            f"{'Position':<42} | {'Algo':<7} | {'Move':<6} | {'Depth':>5} | "
            f"{'Nodes':>6} | {'NPS':>7} | {'Time(ms)':>8} | {'OurScore':>8} | {'WDL (W/D/B)':<17}"
        )
        print(header)
        print("-" * len(header))

        for algo in ("minimax", "mcts"):
            agg[(algo, budget_ms)] = {
                "nodes": [],
                "nps": [],
                "depth": [],
                "time_ms": [],
                "our_score": [],
                "p_draw": [],
            }

        for pos in POSITIONS:
            board = _build_board(pos)
            root_is_white = board.turn == chess.WHITE

            for algo in ("minimax", "mcts"):
                cfg = SearchConfig(
                    strict_draw_mode=True,
                    max_depth=8 if algo == "minimax" else 16,
                    movetime_ms=budget_ms,
                    algorithm=algo,
                )
                engine = (
                    MinimaxSearchEngine(evaluator, cfg)
                    if algo == "minimax"
                    else MCTSSearchEngine(evaluator, cfg)
                )
                res = engine.search(board)
                nps = res.nodes / max(res.time_ms / 1000.0, 1e-4)
                board.push(res.best_move)
                mat_after = material_diff_our(board, root_is_white)
                board.pop()
                del mat_after

                wdl_str = f"{res.wdl_white[0]:.2f}/{res.wdl_white[1]:.2f}/{res.wdl_white[2]:.2f}"
                print(
                    f"{pos.name:<42} | {algo:<7} | {res.best_move.uci():<6} | "
                    f"{res.depth:>5d} | {res.nodes:>6d} | {nps:>7.1f} | "
                    f"{res.time_ms:>8.1f} | {res.score:>8.4f} | {wdl_str:<17}"
                )

                rec = agg[(algo, budget_ms)]
                rec["nodes"].append(float(res.nodes))  # type: ignore[union-attr]
                rec["nps"].append(float(nps))  # type: ignore[union-attr]
                rec["depth"].append(float(res.depth))  # type: ignore[union-attr]
                rec["time_ms"].append(float(res.time_ms))  # type: ignore[union-attr]
                rec["our_score"].append(float(res.score))  # type: ignore[union-attr]
                rec["p_draw"].append(float(res.wdl_white[1]))  # type: ignore[union-attr]
                moves_by_algo.setdefault((algo, pos.name), []).append(res.best_move.uci())

    print("\n" + "=" * 108)
    print("Summary Across All Positions:")
    for budget_ms in args.budgets:
        print(f"\nBudget = {budget_ms} ms:")
        for algo in ("minimax", "mcts"):
            rec = agg[(algo, budget_ms)]
            n_pos = len(POSITIONS)
            avg_nodes = sum(rec["nodes"]) / n_pos  # type: ignore[arg-type]
            avg_nps = sum(rec["nps"]) / n_pos  # type: ignore[arg-type]
            avg_depth = sum(rec["depth"]) / n_pos  # type: ignore[arg-type]
            avg_time = sum(rec["time_ms"]) / n_pos  # type: ignore[arg-type]
            avg_score = sum(rec["our_score"]) / n_pos  # type: ignore[arg-type]
            avg_draw = sum(rec["p_draw"]) / n_pos  # type: ignore[arg-type]
            print(
                f"  {algo:<7}: avg_depth={avg_depth:.2f}, avg_nodes={avg_nodes:.1f}, "
                f"avg_nps={avg_nps:.1f}, avg_time={avg_time:.1f}ms, "
                f"avg_our_score={avg_score:.4f}, avg_p_draw={avg_draw:.4f}"
            )

    if len(args.budgets) >= 2:
        print("\nMove Consistency Across Budgets:")
        for algo in ("minimax", "mcts"):
            same = sum(
                1
                for pos in POSITIONS
                if len(set(moves_by_algo[(algo, pos.name)])) == 1
            )
            print(f"  {algo:<7}: {same}/{len(POSITIONS)} positions selected identical best move")


if __name__ == "__main__":
    main()
