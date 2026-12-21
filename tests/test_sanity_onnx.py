"""Integration sanity checks against the real converted Lc0 ONNX model on CPU."""

from __future__ import annotations

import math
import time

import chess
import pytest

from draw_chess.encoding import InputFormat
from draw_chess.evaluator import Lc0OnnxEvaluator
from conftest import invert_board_colors


class TestRealOnnxSanity:
    def test_starting_position_balanced_wdl_and_top_opening_moves(
        self, onnx_evaluator: Lc0OnnxEvaluator
    ) -> None:
        board = chess.Board()
        res = onnx_evaluator.evaluate(board)
        pw, pd, pb = res.wdl_white

        assert math.isclose(pw + pd + pb, 1.0, abs_tol=1e-4)
        assert 0.0 <= pw <= 1.0 and 0.0 <= pd <= 1.0 and 0.0 <= pb <= 1.0
        assert abs(pw - pb) < 0.25, f"Startpos WDL not balanced: {(pw, pd, pb)}"

        priors = onnx_evaluator.legal_move_priors(board, res)
        top5 = [
            mv.uci()
            for mv, _ in sorted(priors.items(), key=lambda kv: kv[1], reverse=True)[:5]
        ]
        expected_openings = {"e2e4", "d2d4", "g1f3", "c2c4"}
        overlap = expected_openings.intersection(top5)
        assert len(overlap) >= 3, f"Expected main openings in top-5, got {top5}"
        assert top5[0] in expected_openings, f"Unexpected top-1 move: {top5[0]}"

    @pytest.mark.parametrize(
        "fen",
        [
            # Starting position minus Black queen (White-to-move and Black-to-move)
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        ],
    )
    def test_white_up_a_queen_strongly_favors_white(
        self, onnx_evaluator: Lc0OnnxEvaluator, fen: str
    ) -> None:
        board = chess.Board(fen)
        pw, pd, pb = onnx_evaluator.evaluate(board).wdl_white
        assert pw > 0.85, f"Expected P(White win) > 0.85 for {fen}, got {(pw, pd, pb)}"
        assert pb < 0.05

    @pytest.mark.parametrize(
        "fen",
        [
            # Starting position minus White queen (White-to-move and Black-to-move)
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR b KQkq - 0 1",
        ],
    )
    def test_black_up_a_queen_strongly_favors_black(
        self, onnx_evaluator: Lc0OnnxEvaluator, fen: str
    ) -> None:
        board = chess.Board(fen)
        pw, pd, pb = onnx_evaluator.evaluate(board).wdl_white
        assert pb > 0.85, f"Expected P(Black win) > 0.85 for {fen}, got {(pw, pd, pb)}"
        assert pw < 0.05

    def test_input_format_is_classical_and_color_flip_symmetric(
        self, onnx_evaluator: Lc0OnnxEvaluator
    ) -> None:
        assert onnx_evaluator.input_format == InputFormat.INPUT_CLASSICAL_112_PLANE

        board_w = chess.Board(
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 5"
        )
        board_b = invert_board_colors(board_w)

        res_w = onnx_evaluator.evaluate(board_w)
        res_b = onnx_evaluator.evaluate(board_b)

        pw, pd, pb = res_w.wdl_white
        bw, bd, bb = res_b.wdl_white
        # Classical 112-plane includes side-to-move plane 108, so tiny (~1e-3) asymmetry is expected
        assert abs(pw - bb) < 0.02
        assert abs(pd - bd) < 0.02
        assert abs(pb - bw) < 0.02

        priors_w = onnx_evaluator.legal_move_priors(board_w, res_w)
        priors_b = onnx_evaluator.legal_move_priors(board_b, res_b)
        top_w = max(priors_w, key=priors_w.get)
        top_b = max(priors_b, key=priors_b.get)
        assert top_b == chess.Move(top_w.from_square ^ 56, top_w.to_square ^ 56, top_w.promotion)

    def test_input_format_sensitivity_castling_ep_and_halfmove(
        self, onnx_evaluator: Lc0OnnxEvaluator
    ) -> None:
        # 1. Castling rights: White king safety/activity differs with vs without KQ castling
        with_castle = chess.Board("r3k2r/8/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
        no_castle = chess.Board("r3k2r/8/8/8/8/8/PPPPPPPP/R3K2R w - - 0 1")
        res_wc = onnx_evaluator.evaluate(with_castle)
        res_nc = onnx_evaluator.evaluate(no_castle)
        assert res_wc.wdl_white != res_nc.wdl_white
        priors_wc = onnx_evaluator.legal_move_priors(with_castle, res_wc)
        priors_nc = onnx_evaluator.legal_move_priors(no_castle, res_nc)
        assert priors_wc[chess.Move.from_uci("e1g1")] > 0.01
        assert chess.Move.from_uci("e1g1") not in priors_nc

        # 2. En passant sensitivity: in INPUT_CLASSICAL_112_PLANE, EP is encoded via history (t=1)
        with_ep = chess.Board("4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1")
        with_ep.push_uci("d7d5")
        without_ep = chess.Board("4k3/8/3p4/4P3/8/8/8/4K3 b - - 0 1")
        without_ep.push_uci("d6d5")
        res_ep = onnx_evaluator.evaluate(with_ep)
        res_noep = onnx_evaluator.evaluate(without_ep)
        priors_ep = onnx_evaluator.legal_move_priors(with_ep, res_ep)
        assert chess.Move.from_uci("e5d6") in priors_ep
        assert priors_ep[chess.Move.from_uci("e5d6")] > 0.01
        assert res_ep.wdl_white != res_noep.wdl_white

        # 3. Halfmove clock sensitivity in an endgame (0 vs 96 halfmoves toward 50-move draw)
        hm_0 = chess.Board("8/8/8/8/4k3/8/4P3/4K3 w - - 0 60")
        hm_96 = chess.Board("8/8/8/8/4k3/8/4P3/4K3 w - - 96 60")
        res_hm0 = onnx_evaluator.evaluate(hm_0)
        res_hm96 = onnx_evaluator.evaluate(hm_96)
        assert res_hm0.wdl_white != res_hm96.wdl_white
        assert res_hm96.wdl_white[1] >= res_hm0.wdl_white[1] - 1e-3

    def test_horizontal_mirror_consistency_without_castling(
        self, onnx_evaluator: Lc0OnnxEvaluator
    ) -> None:
        # Without castling rights, reflecting across files (a<->h) preserves overall outcome
        # (classical format is not canonically mirrored, so small ~0.06 policy/value variance occurs)
        b_left = chess.Board("6k1/5ppp/8/8/8/8/1PP5/2K5 w - - 0 1")
        b_right = chess.Board("1k6/ppp5/8/8/8/8/5PP1/5K2 w - - 0 1")
        res_l = onnx_evaluator.evaluate(b_left)
        res_r = onnx_evaluator.evaluate(b_right)
        for a, b in zip(res_l.wdl_white, res_r.wdl_white):
            assert abs(a - b) < 0.15

    def test_cpu_single_and_batch_throughput_sanity(
        self, onnx_evaluator: Lc0OnnxEvaluator
    ) -> None:
        boards = [
            chess.Board(),
            chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
            chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
            chess.Board("8/8/4k3/8/4P3/4K3/8/8 w - - 0 50"),
        ]

        # Warmup
        _ = onnx_evaluator.evaluate(boards[0])
        _ = onnx_evaluator.evaluate_batch(boards)

        n_single = 16
        t0 = time.perf_counter()
        for i in range(n_single):
            res = onnx_evaluator.evaluate(boards[i % len(boards)])
            assert math.isclose(sum(res.wdl_white), 1.0, abs_tol=1e-4)
        single_sec = time.perf_counter() - t0
        single_pps = n_single / max(single_sec, 1e-9)

        batch_32 = [boards[i % len(boards)] for i in range(32)]
        t1 = time.perf_counter()
        batch_res = onnx_evaluator.evaluate_batch(batch_32)
        batch_sec = time.perf_counter() - t1
        batch_pps = len(batch_32) / max(batch_sec, 1e-9)

        assert len(batch_res) == 32
        assert single_pps > 1.0
        assert batch_pps > single_pps * 0.8
        print(
            f"\nONNX CPU throughput: single={single_pps:.1f} pos/s, "
            f"batch32={batch_pps:.1f} pos/s"
        )
