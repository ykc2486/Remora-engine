"""Black-box acceptance & regression tests for terminal detection, repetition, strict-draw, survival fallback, and quiescence."""

from __future__ import annotations

import math
import threading

import chess
import pytest

from draw_chess.encoding import POLICY_SIZE, move_to_policy_index
from draw_chess.evaluator import EvalResult, Lc0OnnxEvaluator
from draw_chess.search import (
    MCTSSearchEngine,
    MinimaxSearchEngine,
    SearchConfig,
    SearchResult,
    create_search_engine,
    get_terminal_eval,
    material_diff_our,
    quiescence_evaluate,
    score_opp_advantage,
    score_our_position,
)


def _board_with_two_repetitions() -> tuple[chess.Board, chess.Move]:
    """Return a board with a position repeated twice and the move completing the 3rd repetition."""
    board = chess.Board()
    # 1. Nf3 Nf6 2. Ng1 Ng8 -> starting position now occurred TWICE
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        board.push_uci(uci)
    # 3. Nf3 Nf6 4. Ng1 -> after Ng1, starting position wait:
    # Let's check exact repetitions:
    # Startpos (occ 1) -> Nf3 Nf6 -> Ng1 Ng8 (occ 2: startpos) -> Nf3 Nf6 -> Ng1 (next move Ng8 makes startpos occ 3!)
    # Even simpler: White can immediately play the 3rd repetition!
    # Startpos (1) -> Nf3 (A1) -> Nf6 -> Ng1 -> Ng8 (startpos 2) -> Nf3 (A2) -> Nf6 -> Ng1 (after Ng1, Black's Ng8 makes startpos 3;
    # OR if Black just played Nf6, White's Ng1 makes (after Nf3 Nf6) ... let's just check is_repetition(2)!)
    for uci in ("g1f3", "g8f6", "f3g1"):
        board.push_uci(uci)
    # Black to move; Black's `g8f6`? Wait: before Ng1, Nf3+Nf6 occurred once?
    # Let's trace:
    # 0: start (W)
    # 1: g1f3 (B) -> pos X
    # 2: g8f6 (W) -> pos Y
    # 3: f3g1 (B) -> pos Z
    # 4: f6g8 (W) -> start (occ 2)
    # 5: g1f3 (B) -> pos X (occ 2)
    # 6: g8f6 (W) -> pos Y (occ 2)
    # 7: f3g1 (B) -> pos Z (occ 2)
    # Now Black plays g8f6? Wait: pos after f3g1 is pos Z (same as after move 3).
    # What is the 3rd repetition of startpos? Move 8: f6g8? Wait after move 7 Knight is on f6, so f6g8 returns to startpos (occ 3)!
    rep_move = chess.Move.from_uci("f6g8")
    assert board.is_repetition(2)
    assert not board.is_repetition(3)
    assert board.can_claim_threefold_repetition()
    assert rep_move in board.legal_moves
    return board, rep_move


class TestTerminalAndRepetition:
    def test_get_terminal_eval_distinguishes_2rep_claim_from_actual_3rep(self) -> None:
        board, rep_move = _board_with_two_repetitions()

        # After 2 repetitions (even though 3rd repetition move is legal), NOT yet drawn!
        assert get_terminal_eval(board, root_is_white=True) is None
        assert get_terminal_eval(board, root_is_white=False) is None

        # Actually push the 3rd repetition move -> NOW terminal draw (0.0, 1.0, 0.0)
        board.push(rep_move)
        assert board.is_repetition(3)
        assert get_terminal_eval(board, root_is_white=True) == (0.0, 1.0, 0.0)
        assert get_terminal_eval(board, root_is_white=False) == (0.0, 1.0, 0.0)

        # Pop restores non-terminal state cleanly
        board.pop()
        assert get_terminal_eval(board, root_is_white=False) is None

    def test_get_terminal_eval_fifty_move_claim_vs_occurred(self) -> None:
        # 99 halfmoves: next non-pawn/non-capture reaches 100, so can_claim_fifty_moves is True
        # once halfmove_clock == 99? Actually python-chess can_claim_fifty_moves checks clock >= 100
        # or a legal move reaching 100. Either way, clock=99 is NOT yet is_fifty_moves()!
        board = chess.Board("4k3/8/8/8/8/8/4R3/4K3 w - - 99 70")
        assert not board.is_fifty_moves()
        assert get_terminal_eval(board, root_is_white=True) is None

        board.push_uci("e2e3")
        assert board.halfmove_clock == 100
        assert board.is_fifty_moves()
        assert get_terminal_eval(board, root_is_white=True) == (0.0, 1.0, 0.0)

    def test_get_terminal_eval_checkmate_stalemate_insufficient(self) -> None:
        # Fool's mate: White is checkmated -> Black won -> (0.0, 0.0, 1.0)
        white_mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        assert white_mated.is_checkmate()
        assert get_terminal_eval(white_mated, True) == (0.0, 0.0, 1.0)

        # Black is checkmated -> White won -> (1.0, 0.0, 0.0)
        black_mated = chess.Board("rnbqkbnr/ppppp2p/5p2/6pQ/4P3/2N5/PPPP1PPP/R1B1KBNR b KQkq - 1 3")
        # Wait: verify black_mated is actually checkmate
        scholar = chess.Board("r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4")
        assert scholar.is_checkmate()
        assert get_terminal_eval(scholar, False) == (1.0, 0.0, 0.0)

        # Stalemate
        stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        assert stalemate.is_stalemate()
        assert get_terminal_eval(stalemate, True) == (0.0, 1.0, 0.0)

        # Insufficient material (K+N vs K)
        insuff = chess.Board("4k3/8/8/8/8/8/4N3/4K3 w - - 0 1")
        assert insuff.is_insufficient_material()
        assert get_terminal_eval(insuff, True) == (0.0, 1.0, 0.0)

    @pytest.mark.parametrize("algorithm", ["minimax", "mcts"])
    def test_search_detects_1ply_repetition_draw_and_preserves_move_stack(
        self, algorithm: str, make_mock_evaluator
    ) -> None:
        board, rep_move = _board_with_two_repetitions()
        stack_before = list(board.move_stack)

        # Mock evaluator gives terrible WDL for Black unless repetition is found
        evaluator = make_mock_evaluator(default_wdl=(0.90, 0.05, 0.05))
        cfg = SearchConfig(strict_draw_mode=True, max_depth=3, max_nodes=32, algorithm=algorithm)
        engine = create_search_engine(evaluator, cfg)
        res = engine.search(board)

        assert res.best_move == rep_move
        assert res.immediate_draw is True
        assert res.wdl_white == (0.0, 1.0, 0.0)
        assert board.move_stack == stack_before

    def test_tt_does_not_leak_path_dependent_repetition_draw(self, make_mock_evaluator) -> None:
        # Build board with 2 occurrences of startpos where `f6g8` hits 3-fold repetition
        board_rep, _ = _board_with_two_repetitions()
        stack_fen_after_rep = chess.Board().fen().split()[:4]
        del stack_fen_after_rep

        # Plain position just before `f6g8` WITHOUT prior repetition history
        plain_board = chess.Board("rnbqkb1r/pppppppp/5n2/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 3 2")

        # Give startpos (after f6g8) a strong White-winning eval when reached WITHOUT 3-fold rep,
        # and make another move lead to a better drawish eval for Black.
        start_fen4 = " ".join(chess.Board().fen().split()[:4])
        ev = make_mock_evaluator(
            fen_map={
                start_fen4: ((0.95, 0.03, 0.02), None),
            },
            default_wdl=(0.20, 0.70, 0.10),
        )
        cfg = SearchConfig(strict_draw_mode=True, max_depth=2, algorithm="minimax")
        engine = create_search_engine(ev, cfg)

        # 1. Search on board_rep -> finds 1-ply repetition draw and must NOT poison TT for startpos
        res_rep = engine.search(board_rep)
        assert res_rep.best_move == chess.Move.from_uci("f6g8")
        assert res_rep.immediate_draw is True

        # Also test depth=2 where a 3-fold rep happens at ply 2 (not ply 1)
        board_2ply = chess.Board()
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"):
            board_2ply.push_uci(uci)
        # White plays f3g1, Black can play f6g8 for 3-fold repetition (path-dependent draw!)
        # If White plays something else, default is (0.20, 0.70, 0.10).
        _ = engine.search(board_2ply)

        # 2. Search plain_board (NO repetition history): f6g8 returns to startpos with NO rep!
        # Startpos eval is (0.95, 0.03, 0.02) (terrible for Black!), so Black must NOT pick f6g8.
        res_plain = engine.search(plain_board)
        assert res_plain.best_move != chess.Move.from_uci("f6g8")


class TestStrictDrawAheadAndFallback:
    def test_3a_strict_draw_ahead_picks_safe_draw_line_with_mock(
        self, make_mock_evaluator
    ) -> None:
        # Root: White is ahead (v_our = +0.60)
        # Move `d1h5` has huge policy logit (+8.0) and leads to winning (0.90, 0.08, 0.02)
        # Move `e3e4` has low policy logit (0.0) and leads to safe 0.00 draw (0.04, 0.92, 0.04)
        root = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/8/4P3/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
        win_child = root.copy(stack=False)
        win_child.push_uci("d1h5")
        draw_child = root.copy(stack=False)
        draw_child.push_uci("e3e4")

        fen4 = lambda b: " ".join(b.fen().split()[:4])
        ev = make_mock_evaluator(
            fen_map={
                fen4(root): ((0.75, 0.20, 0.05), {"d1h5": 8.0, "e3e4": 0.0}),
                fen4(win_child): ((0.90, 0.08, 0.02), None),
                fen4(draw_child): ((0.04, 0.92, 0.04), None),
            },
            default_wdl=(0.75, 0.20, 0.05),
        )

        # Strict draw mode ON: maximizes P(Draw) - lambda_val * |v_our| -> picks `e3e4`
        cfg_draw = SearchConfig(
            strict_draw_mode=True,
            lambda_val=0.50,
            max_depth=1,
            quiescence_plies=0,
            algorithm="minimax",
        )
        res_draw = create_search_engine(ev, cfg_draw).search(root)
        assert res_draw.best_move == chess.Move.from_uci("e3e4")
        assert abs(res_draw.wdl_white[0] - res_draw.wdl_white[2]) < 0.05

        # Strict draw mode OFF: maximizes v_our -> picks `d1h5`
        cfg_win = SearchConfig(
            strict_draw_mode=False,
            max_depth=1,
            quiescence_plies=0,
            algorithm="minimax",
        )
        res_win = create_search_engine(ev, cfg_win).search(root)
        assert res_win.best_move == chess.Move.from_uci("d1h5")

    def test_3a_strict_draw_ahead_with_real_onnx_evaluator(
        self, onnx_evaluator: Lc0OnnxEvaluator
    ) -> None:
        # Real position where White is up a full Queen, yet has played Qh3-c8+ Kg8-h7 twice;
        # next move `h3c8` forces immediate 3-fold repetition draw (0.00).
        board = chess.Board("6k1/5pp1/6p1/8/8/7Q/5PPP/6K1 w - - 0 1")
        for uci in ("h3c8", "g8h7", "c8h3", "h7g8", "h3c8", "g8h7", "c8h3", "h7g8"):
            board.push_uci(uci)

        # Confirm real ONNX evaluator rates White as overwhelmingly ahead
        root_eval = onnx_evaluator.evaluate(board)
        assert root_eval.wdl_white[0] > 0.85

        # StrictDrawMode=True MUST select `h3c8` (forcing draw back to 0.00)
        cfg_draw = SearchConfig(strict_draw_mode=True, max_depth=2, algorithm="minimax")
        res_draw = create_search_engine(onnx_evaluator, cfg_draw).search(board)
        assert res_draw.best_move == chess.Move.from_uci("h3c8")
        assert res_draw.wdl_white == (0.0, 1.0, 0.0)

        # StrictDrawMode=False does NOT force the repetition draw (plays to win)
        cfg_win = SearchConfig(strict_draw_mode=False, max_depth=2, algorithm="minimax")
        res_win = create_search_engine(onnx_evaluator, cfg_win).search(board)
        assert res_win.best_move != chess.Move.from_uci("h3c8")

    def test_root_ahead_no_pruning_protection_keeps_low_policy_draw_move(
        self, make_mock_evaluator
    ) -> None:
        # Root has >20 legal moves and v_our = 0.70 > ahead_no_prune_threshold (0.15).
        # Give lowest policy (-10.0) to `a2a3` (a quiet non-capture, non-check move),
        # which leads to a drawish evaluation (0.05, 0.90, 0.05), while top-K moves lead to (0.85, 0.10, 0.05).
        root = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
        draw_child = root.copy(stack=False)
        draw_child.push_uci("a2a3")

        fen4 = lambda b: " ".join(b.fen().split()[:4])
        boosts = {mv.uci(): 5.0 for mv in list(root.legal_moves)[:6]}
        boosts["a2a3"] = -10.0

        ev = make_mock_evaluator(
            fen_map={
                fen4(root): ((0.80, 0.10, 0.10), boosts),
                fen4(draw_child): ((0.05, 0.90, 0.05), None),
            },
            default_wdl=(0.85, 0.10, 0.05),
        )
        cfg = SearchConfig(
            strict_draw_mode=True,
            ahead_no_prune_threshold=0.15,
            policy_top_k_root=3,
            max_depth=1,
            quiescence_plies=0,
            algorithm="minimax",
        )
        res = create_search_engine(ev, cfg).search(root)
        assert res.best_move == chess.Move.from_uci("a2a3")

    def test_lost_position_survival_fallback_breaks_flat_zero_draw_tie(
        self, make_mock_evaluator
    ) -> None:
        # White is clearly lost (v_our = -0.98 < -0.30) with Black's promoted Queen on d1.
        # `e1d1` captures the Queen (improving material diff from -10 to -1),
        # while passive king moves (`e1f1`, `e1f2`, `e1e2`) leave the Queen alive.
        # Both outcomes have flat P(Draw) = 0.0 and identical WDL (0.01, 0.00, 0.99).
        board = chess.Board("4k3/8/8/8/8/8/7p/3qK3 w - - 0 1")
        cap_move = chess.Move.from_uci("e1d1")
        assert cap_move in board.legal_moves

        # Verify material_diff_our increases strictly when capturing the Queen
        mat_before = material_diff_our(board, root_is_white=True)
        board.push(cap_move)
        mat_after = material_diff_our(board, root_is_white=True)
        board.pop()
        assert mat_after > mat_before

        # Give passive move `e1f1` higher policy prior than `e1d1` to ensure tie-breaker decides
        fen4 = lambda b: " ".join(b.fen().split()[:4])
        ev = make_mock_evaluator(
            fen_map={
                fen4(board): ((0.01, 0.00, 0.99), {"e1f1": 6.0, "e1d1": -1.0}),
            },
            default_wdl=(0.01, 0.00, 0.99),
        )
        cfg = SearchConfig(
            strict_draw_mode=True,
            draw_threshold=0.30,
            alpha_behind=0.60,
            eps_mat=0.02,
            max_depth=1,
            quiescence_plies=0,
            algorithm="minimax",
        )
        res = create_search_engine(ev, cfg).search(board)
        assert res.best_move == cap_move

    def test_score_our_position_continuity_and_monotonicity_across_threshold(self) -> None:
        cfg = SearchConfig(strict_draw_mode=True, draw_threshold=0.30, lambda_val=0.50)
        # Just above (-0.298, Zone 1) vs just below (-0.3002, Zone 2)
        above = score_our_position((0.351, 0.00, 0.649), True, -5.0, cfg)
        below_eq = score_our_position((0.3499, 0.00, 0.6501), True, 20.0, cfg)  # even huge mat
        assert below_eq <= above + 1e-6

        # With flat P(Draw)=0 and fixed WDL in behind zone, better material strictly scores higher
        s_passive = score_our_position((0.01, 0.00, 0.99), True, -10.0, cfg)
        s_capture = score_our_position((0.01, 0.00, 0.99), True, -1.0, cfg)
        assert s_capture > s_passive

    def test_score_opp_advantage(self) -> None:
        assert math.isclose(score_opp_advantage((0.80, 0.15, 0.05), root_is_white=True), -0.75)
        assert math.isclose(score_opp_advantage((0.80, 0.15, 0.05), root_is_white=False), 0.75)


class TestInCheckQuiescence:
    def test_in_check_leaf_does_not_stand_pat_and_evaluates_capture_evasion(
        self, make_mock_evaluator
    ) -> None:
        # Black to move, in check from White Queen on d7 (defended by c6 pawn).
        # d8d7 is the ONLY legal evasion (Black Rook captures White Queen!).
        board = chess.Board("3rkb2/3Qpp2/2P5/8/8/8/8/4K3 b - - 0 1")
        legal = list(board.legal_moves)
        assert board.is_check()
        assert legal == [chess.Move.from_uci("d8d7")]

        after_cap = board.copy(stack=False)
        after_cap.push_uci("d8d7")

        fen4 = lambda b: " ".join(b.fen().split()[:4])
        # If quiescence wrongly stood pat at `board`, it would return (0.95, 0.04, 0.01).
        # Evaluating the legal evasion `d8d7` returns (0.05, 0.15, 0.80).
        ev = make_mock_evaluator(
            fen_map={
                fen4(board): ((0.95, 0.04, 0.01), None),
                fen4(after_cap): ((0.05, 0.15, 0.80), None),
            },
            default_wdl=(0.50, 0.30, 0.20),
        )
        stand_pat = EvalResult(
            wdl_white=(0.95, 0.04, 0.01),
            policy_logits=ev.evaluate(board).policy_logits,
            transform=0,
        )
        cfg = SearchConfig(strict_draw_mode=True, quiescence_plies=1)
        wdl, _, _, _ = quiescence_evaluate(
            board,
            ev,
            root_is_white=False,
            config=cfg,
            stand_pat_eval=stand_pat,
        )
        assert wdl == (0.05, 0.15, 0.80)

    def test_in_check_checkmate_leaf_does_not_call_evaluate_batch_on_empty(
        self, make_mock_evaluator
    ) -> None:
        mated = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        assert mated.is_checkmate()
        ev = make_mock_evaluator()
        cfg = SearchConfig(strict_draw_mode=True, quiescence_plies=1)
        wdl, _, _, _ = quiescence_evaluate(mated, ev, root_is_white=True, config=cfg)
        assert wdl == (1.0, 0.0, 0.0)
        assert ev.calls == 0
        assert ev.batch_calls == 0


class TestSearchStopAndGHISafety:
    @pytest.mark.parametrize("algorithm", ["minimax", "mcts"])
    def test_preset_stop_event_returns_legal_move_and_preserves_board(
        self, algorithm: str, make_mock_evaluator
    ) -> None:
        ev = make_mock_evaluator(default_wdl=(0.40, 0.40, 0.20))
        cfg = SearchConfig(max_depth=2, algorithm=algorithm)
        engine = (
            MinimaxSearchEngine(ev, cfg)
            if algorithm == "minimax"
            else MCTSSearchEngine(ev, cfg)
        )

        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("e7e5")
        fen_before = board.fen()
        stack_before = list(board.move_stack)

        stop_evt = threading.Event()
        stop_evt.set()

        res = engine.search(board, stop_event=stop_evt)
        assert isinstance(res, SearchResult)
        assert res.best_move in board.legal_moves
        assert board.fen() == fen_before
        assert board.move_stack == stack_before

    def test_cross_move_tt_ghi_safety_finds_repetition_draw(
        self, make_mock_evaluator
    ) -> None:
        start_fen4 = " ".join(chess.Board().fen().split()[:4])
        ev = make_mock_evaluator(
            fen_map={start_fen4: ((0.95, 0.03, 0.02), None)},
            default_wdl=(0.90, 0.05, 0.05),
        )
        cfg = SearchConfig(
            strict_draw_mode=True,
            max_depth=2,
            quiescence_plies=0,
            algorithm="minimax",
        )

        # Persistent engine first searches 1. Nf3 Nf6 (no repetition history yet),
        # populating TT entries for the subtree including Ng1 / Ng8 -> startpos.
        persistent_engine = MinimaxSearchEngine(ev, cfg)
        b_early = chess.Board()
        for uci in ("g1f3", "g8f6"):
            b_early.push_uci(uci)
        _ = persistent_engine.search(b_early)

        # Now search 1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 on the SAME persistent engine:
        # 3. Ng1 followed by 3... Ng8 achieves 3-fold repetition draw (0.0, 1.0, 0.0),
        # which must match a fresh engine's result identically (no stale TT GHI leak).
        b_rep = chess.Board()
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"):
            b_rep.push_uci(uci)

        res_persistent = persistent_engine.search(b_rep)
        res_fresh = MinimaxSearchEngine(ev, cfg).search(b_rep)

        assert res_fresh.best_move == chess.Move.from_uci("f3g1")
        assert res_fresh.wdl_white == (0.0, 1.0, 0.0)
        assert res_persistent.best_move == res_fresh.best_move
        assert res_persistent.wdl_white == res_fresh.wdl_white
