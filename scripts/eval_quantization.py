#!/usr/bin/env python3
"""Evaluate FP32 vs dynamic/static INT8 ONNX quantization on CPU throughput and WDL/Policy accuracy."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from draw_chess.encoding import InputFormat, encode_board
from draw_chess.evaluator import EvalResult, Lc0OnnxEvaluator, legal_move_priors

# Diverse >= 36 position suite: openings, tactical middlegames, endgames,
# pawnless endgames, castling rights, en passant, promotions, and under-attack positions.
DIVERSE_FENS: list[tuple[str, str]] = [
    # Openings & early middlegame
    ("startpos", chess.STARTING_FEN),
    ("sicilian_najdorf", "r2qkb1r/1p1b1ppp/p2ppn2/8/3NP3/2N1B3/PPP2PPP/R2QKB1R w KQkq - 2 8"),
    ("queens_gambit", "rnbqkb1r/pp3ppp/2p1pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 0 5"),
    ("ruy_lopez", "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"),
    ("french_winawer", "rnbqk1nr/pp3ppp/4p3/2pp4/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 5"),
    ("caro_kann", "rn1qkbnr/pp2pppp/2p5/5b2/3PN3/8/PPP2PPP/R1BQKBNR w KQkq - 1 5"),
    ("kings_indian", "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R w KQ - 4 6"),
    ("black_to_move_open", "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"),
    # En passant positions (both colors)
    ("ep_white", "rnbqkbnr/ppp2ppp/4p3/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"),
    ("ep_black", "rnbqkbnr/ppp1p1pp/8/8/3pPp2/5N2/PPPP1PPP/RNBQKB1R b KQkq e3 0 4"),
    ("ep_tactical", "r3k2r/pppq1ppp/2n1bn2/2b1pP2/4P3/2NP1N2/PPP1B1PP/R1BQ1RK1 w kq e6 0 9"),
    # Castling variations (one side, both sides, none)
    ("castling_wk_bk", "r3k2r/pppb1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPB1PPP/R3K2R w KQkq - 4 8"),
    ("castling_wq_only", "r3k2r/pppq1ppp/2n1bn2/3p4/3P4/2N1BN2/PPPQ1PPP/R3K2R w Qkq - 0 10"),
    ("castling_none", "r2q1rk1/1pp1bppp/p1np1n2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR1B1R b - - 3 11"),
    # Tactical & imbalanced middlegames
    ("iqp_middlegame", "r2q1rk1/pp1nbppp/2p2n2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 2 10"),
    ("opposite_castling", "2kr1b1r/pp1nqppp/2p1bn2/3pp3/4P3/2NPBN2/PPPQ1PPP/2KR1B1R w - - 2 10"),
    ("white_up_queen_w", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("white_up_queen_b", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"),
    ("black_up_queen_w", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1"),
    ("black_up_queen_b", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR b KQkq - 0 1"),
    ("sac_attack", "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/1BN2N2/PPB1QPPP/R1B2RK1 w - - 0 12"),
    ("in_check_position", "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4"),
    ("black_in_check", "rnbqkbnr/ppp2Bpp/3p4/4p3/4P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 0 3"),
    # Promotions
    ("promo_kp", "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"),
    ("promo_capture", "r2q1rk1/pp2Pppp/2n5/8/8/8/PPP2PPP/RNBQ1RK1 w - - 0 1"),
    ("promo_black", "4k3/8/8/8/8/8/p7/4K3 b - - 0 1"),
    # Endgames (with pawns)
    ("lucena_rook", "1K1k4/1P6/8/8/8/8/r7/4R3 w - - 0 1"),
    ("philidor_draw", "4k3/8/4K3/4P3/8/8/8/4r2R b - - 0 1"),
    ("opp_colored_bishops", "8/5pk1/6p1/3B4/8/4b2P/5PP1/6K1 w - - 0 40"),
    ("queen_vs_pawn", "8/8/8/8/8/4K3/4p3/2Q1k3 w - - 0 1"),
    ("fortress_rook_pawn", "8/6k1/5p2/5P1p/7P/6K1/8/4R3 b - - 2 50"),
    # Pawnless endgames
    ("kr_vs_k", "4k3/8/8/8/8/8/8/4K2R w - - 0 1"),
    ("kr_vs_kr", "3r4/4k3/8/1K6/8/8/8/7R w - - 0 1"),
    ("kq_vs_kr", "3rk3/8/8/8/8/8/8/3QK3 w - - 0 1"),
    ("kbn_vs_k", "7k/8/8/8/8/8/5N2/4KB2 w - - 0 1"),
    ("kbb_vs_kn", "8/3k4/8/3n4/8/2B5/3B4/4K3 b - - 0 1"),
    # High halfmove clock (50-move approach)
    ("high_halfmove_45", "6k1/8/5K2/8/8/8/8/6R1 w - - 90 80"),
]


class _BoardCalibReader(CalibrationDataReader):
    def __init__(
        self,
        boards: list[chess.Board],
        input_name: str,
        input_format: InputFormat,
    ) -> None:
        self._items = [
            {input_name: encode_board(b, input_format)[0][None]}
            for b in boards
        ]
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self._items):
            return None
        item = self._items[self._idx]
        self._idx += 1
        return item

    def rewind(self) -> None:
        self._idx = 0


def _build_boards() -> list[chess.Board]:
    boards = [chess.Board(fen) for _, fen in DIVERSE_FENS]
    # Add a multi-move board with real history + repetition potential
    hist_b = chess.Board()
    for mv in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"]:
        hist_b.push_uci(mv)
    boards.append(hist_b)
    return boards


def _benchmark_evaluator(
    ev: Lc0OnnxEvaluator,
    boards: list[chess.Board],
    single_rounds: int = 3,
    batch_iters: int = 20,
) -> tuple[list[EvalResult], float, float]:
    # Warmup
    ev.evaluate(boards[0])
    ev.evaluate_batch(boards[:16])

    # Single-position throughput across all boards
    t0 = time.perf_counter()
    evals: list[EvalResult] = []
    for r in range(single_rounds):
        for b in boards:
            res = ev.evaluate(b)
            if r == 0:
                evals.append(res)
    dt_single = time.perf_counter() - t0
    single_pos_s = (len(boards) * single_rounds) / dt_single

    # Batched throughput (batch_size = min(32, len(boards)))
    batch_boards = boards[:32]
    t1 = time.perf_counter()
    for _ in range(batch_iters):
        ev.evaluate_batch(batch_boards)
    dt_batch = time.perf_counter() - t1
    batch_pos_s = (len(batch_boards) * batch_iters) / dt_batch

    return evals, single_pos_s, batch_pos_s


def _compare_against_fp32(
    boards: list[chess.Board],
    fp32_evals: list[EvalResult],
    cand_evals: list[EvalResult],
    fp32_ev: Lc0OnnxEvaluator,
    cand_ev: Lc0OnnxEvaluator,
) -> dict[str, float]:
    wdl_errs: list[float] = []
    top1_matches = 0
    top1_total = 0

    for b, ref, cand in zip(boards, fp32_evals, cand_evals):
        for r_v, c_v in zip(ref.wdl_white, cand.wdl_white):
            wdl_errs.append(abs(r_v - c_v))

        ref_priors = fp32_ev.legal_move_priors(b, ref)
        cand_priors = cand_ev.legal_move_priors(b, cand)
        if ref_priors and cand_priors:
            top1_total += 1
            ref_top1 = max(ref_priors.items(), key=lambda kv: kv[1])[0]
            cand_top1 = max(cand_priors.items(), key=lambda kv: kv[1])[0]
            if ref_top1 == cand_top1:
                top1_matches += 1

    return {
        "mean_wdl_mae": float(np.mean(wdl_errs)),
        "max_wdl_mae": float(np.max(wdl_errs)),
        "policy_top1_agreement": top1_matches / max(1, top1_total),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate FP32 vs dynamic/static INT8 ONNX quantization on CPU."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/t1-256x10-distilled-swa-2432500.onnx"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/quant"),
    )
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--single-rounds", type=int, default=3)
    parser.add_argument("--batch-iters", type=int, default=20)
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(
            f"FP32 ONNX model not found at {args.model}. Run scripts/setup_model.py first."
        )

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    boards = _build_boards()
    print(f"[eval_quant] Evaluating {len(boards)} diverse positions (threads={args.num_threads})")

    fp32_ev = Lc0OnnxEvaluator(args.model, num_threads=args.num_threads)
    fp32_evals, fp32_s, fp32_b = _benchmark_evaluator(
        fp32_ev, boards, args.single_rounds, args.batch_iters
    )

    variants: list[dict[str, Any]] = [
        {
            "name": "fp32",
            "path": str(args.model),
            "single_pos_s": fp32_s,
            "single_speedup": 1.0,
            "batch_pos_s": fp32_b,
            "batch_speedup": 1.0,
            "mean_wdl_mae": 0.0,
            "max_wdl_mae": 0.0,
            "policy_top1_agreement": 1.0,
            "passes_rule": True,
        }
    ]

    stem = args.model.stem
    meta_path = args.model.with_suffix(".meta.json")
    preproc_path = args.cache_dir / f"{stem}.preproc.onnx"
    if not preproc_path.exists():
        print(f"[eval_quant] Running quant_pre_process -> {preproc_path}")
        quant_pre_process(
            str(args.model),
            str(preproc_path),
            skip_symbolic_shape=True,
        )

    candidates: list[tuple[str, Path, Any]] = [
        (
            "dynamic_qint8",
            args.cache_dir / f"{stem}.dynamic_qint8.onnx",
            lambda p: quantize_dynamic(
                model_input=str(preproc_path),
                model_output=str(p),
                weight_type=QuantType.QInt8,
            ),
        ),
        (
            "dynamic_quint8",
            args.cache_dir / f"{stem}.dynamic_quint8.onnx",
            lambda p: quantize_dynamic(
                model_input=str(preproc_path),
                model_output=str(p),
                weight_type=QuantType.QUInt8,
            ),
        ),
        (
            "static_qdq_qint8",
            args.cache_dir / f"{stem}.static_qdq_qint8.onnx",
            lambda p: quantize_static(
                model_input=str(preproc_path),
                model_output=str(p),
                calibration_data_reader=_BoardCalibReader(
                    boards, fp32_ev.input_name, fp32_ev.input_format
                ),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
            ),
        ),
    ]

    for name, out_path, quant_fn in candidates:
        print(f"[eval_quant] Testing {name}...")
        try:
            if not out_path.exists():
                quant_fn(out_path)
            cand_ev = Lc0OnnxEvaluator(
                out_path,
                num_threads=args.num_threads,
                input_format=fp32_ev.input_format,
                meta_path=meta_path if meta_path.is_file() else None,
            )
            cand_evals, cand_s, cand_b = _benchmark_evaluator(
                cand_ev, boards, args.single_rounds, args.batch_iters
            )
            acc = _compare_against_fp32(
                boards, fp32_evals, cand_evals, fp32_ev, cand_ev
            )
            single_sp = cand_s / fp32_s
            batch_sp = cand_b / fp32_b
            passes = (
                acc["mean_wdl_mae"] < 0.02
                and acc["max_wdl_mae"] < 0.05
                and acc["policy_top1_agreement"] >= 0.95
                and (single_sp > 1.05 or batch_sp > 1.05)
            )
            variants.append(
                {
                    "name": name,
                    "path": str(out_path),
                    "single_pos_s": cand_s,
                    "single_speedup": single_sp,
                    "batch_pos_s": cand_b,
                    "batch_speedup": batch_sp,
                    **acc,
                    "passes_rule": passes,
                }
            )
        except Exception as exc:
            print(f"[eval_quant] Variant {name} skipped/failed: {exc}")
            variants.append({"name": name, "error": str(exc), "passes_rule": False})

    # Print summary table
    print("\n" + "=" * 96)
    print(
        f"{'Variant':<18} {'1-pos/s':>9} {'1x':>6} {'B-pos/s':>9} {'Bx':>6} "
        f"{'MeanMAE':>9} {'MaxMAE':>9} {'Top1Agr':>8} {'Pass':>6}"
    )
    print("-" * 96)
    for v in variants:
        if "error" in v:
            print(f"{v['name']:<18} ERROR: {v['error']}")
            continue
        print(
            f"{v['name']:<18} "
            f"{v['single_pos_s']:9.1f} {v['single_speedup']:5.2f}x "
            f"{v['batch_pos_s']:9.1f} {v['batch_speedup']:5.2f}x "
            f"{v['mean_wdl_mae']:9.5f} {v['max_wdl_mae']:9.5f} "
            f"{v['policy_top1_agreement']*100:7.1f}% "
            f"{'YES' if v['passes_rule'] else 'NO':>6}"
        )
    print("=" * 96)

    passing_int8 = [v for v in variants if v["name"] != "fp32" and v.get("passes_rule")]
    if passing_int8:
        best = max(passing_int8, key=lambda v: v["batch_speedup"])
        decision = (
            f"RECOMMENDATION: Enable INT8 ({best['name']}) by default "
            f"(batch speedup={best['batch_speedup']:.2f}x, "
            f"single speedup={best['single_speedup']:.2f}x, "
            f"mean_wdl_mae={best['mean_wdl_mae']:.5f}, "
            f"max_wdl_mae={best['max_wdl_mae']:.5f}, "
            f"top1={best['policy_top1_agreement']*100:.1f}%)."
        )
    else:
        decision = (
            "RECOMMENDATION: Keep FP32 as default. No INT8 variant met all thresholds "
            "(mean_wdl_mae < 0.02, max_wdl_mae < 0.05, policy_top1_agreement >= 0.95, "
            "and > 1.05x CPU speedup)."
        )
    print(decision)

    report_path = args.cache_dir / "eval_quantization.json"
    report_path.write_text(
        json.dumps({"decision": decision, "variants": variants}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[eval_quant] Wrote report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
