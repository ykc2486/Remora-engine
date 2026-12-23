"""Tests for the draw policy: which move it picks, and how much it spends to pick it."""

from __future__ import annotations

import threading
from typing import Sequence

import chess
import pytest

from draw_chess.analyzer import (
    MATE_CP,
    REMORA,
    STOCKFISH,
    EngineAnalyzer,
    Line,
    find_stockfish_binary,
)
from draw_chess.draw_policy import CONFIGS, DrawPolicy, PolicyConfig


class ScriptedAnalyzer:
    """Scores root moves from a table; `focused` overrides scores for single-move searches."""

    def __init__(
        self,
        scores: dict[str, int],
        *,
        default: int = -500,
        focused: dict[str, int] | None = None,
    ) -> None:
        self.scores = scores
        self.default = default
        self.focused = focused or {}
        self.nodes_searched = 0
        self.budgets: list[int] = []

    def analyse(
        self,
        board: chess.Board,
        nodes: int,
        *,
        multipv: int = 1,
        root_moves: Sequence[chess.Move] | None = None,
        time_s: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> list[Line]:
        self.nodes_searched += nodes
        self.budgets.append(nodes)
        table = {**self.scores, **self.focused} if root_moves else self.scores
        lines = [
            Line(mv, table.get(mv.uci(), self.default), 10)
            for mv in (root_moves or board.legal_moves)
        ]
        lines.sort(key=lambda ln: ln.cp, reverse=True)
        return lines[:multipv]


def choose(scores: dict[str, int], board: chess.Board | None = None, **kw):
    """Run the policy on `board` and return (decision, analyzer)."""
    cfg = kw.pop("config", None)
    limits = {
        k: kw.pop(k) for k in ("movetime_ms", "our_time_ms", "max_nodes", "stop_event") if k in kw
    }
    analyzer = ScriptedAnalyzer(scores, **kw)
    decision = DrawPolicy(analyzer, cfg).choose(board or chess.Board(), **limits)
    return decision, analyzer


def board_after(moves: str) -> chess.Board:
    board = chess.Board()
    for uci in moves.split():
        board.push_uci(uci)
    return board


class TestFreeDecisions:
    def test_completing_threefold_needs_no_search(self) -> None:
        board = board_after("g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1")
        decision, analyzer = choose({}, board)
        assert decision.move.uci() == "f6g8"
        assert decision.immediate_draw
        assert analyzer.budgets == []

    def test_stalemating_is_an_immediate_draw(self) -> None:
        board = chess.Board("7k/8/8/6Q1/8/8/8/K7 w - - 0 1")
        decision, _ = choose({}, board)
        board.push(decision.move)
        assert board.is_stalemate()

    def test_only_legal_move_needs_no_search(self) -> None:
        board = chess.Board("k7/8/8/8/8/6n1/6PP/6RK w - - 0 1")
        assert [m.uci() for m in board.legal_moves] == ["h2g3"]
        decision, analyzer = choose({}, board)
        assert decision.move.uci() == "h2g3"
        assert analyzer.budgets == []


class TestBalanced:
    def test_plays_the_best_move_after_one_search(self) -> None:
        decision, analyzer = choose({"e2e4": 30, "d2d4": 5})
        assert decision.move.uci() == "e2e4"
        assert decision.cp == 30
        assert len(analyzer.budgets) == 1


class TestWorse:
    def test_spends_more_the_worse_it_gets_and_plays_the_best_defence(self) -> None:
        _, balanced = choose({"e2e4": 10})
        slightly, worried = choose({"e2e4": -20})
        clearly, danger = choose({"e2e4": -150})
        assert slightly.move.uci() == clearly.move.uci() == "e2e4"
        assert balanced.nodes_searched < worried.nodes_searched < danger.nodes_searched


class TestAhead:
    def test_steers_to_the_safe_move_nearest_equality(self) -> None:
        decision, _ = choose({"e2e4": 400, "d2d4": 200, "g1f3": 30, "a2a3": -90})
        assert decision.move.uci() == "g1f3"

    def test_rejects_a_give_back_that_a_focused_search_refutes(self) -> None:
        decision, _ = choose(
            {"e2e4": 400, "d2d4": 200, "g1f3": 30}, focused={"g1f3": -300}
        )
        assert decision.move.uci() == "d2d4"

    # Ra8 is checkmate.
    BACK_RANK = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"

    def test_never_checkmates_while_a_safe_move_exists(self) -> None:
        scores = {"a1a8": MATE_CP - 1, "a1b1": 900, "a1c1": 700}
        decision, _ = choose(scores, chess.Board(self.BACK_RANK))
        assert decision.move.uci() == "a1c1"

    def test_plays_on_slightly_worse_rather_than_checkmating(self) -> None:
        # Only a weak opponent hangs mate in one, so a -190 position is still a likely draw.
        scores = {"a1a8": MATE_CP - 1, "a1b1": -190}
        decision, _ = choose(scores, chess.Board(self.BACK_RANK))
        assert decision.move.uci() == "a1b1"

    def test_mates_rather_than_loses(self) -> None:
        decision, _ = choose({"a1a8": MATE_CP - 1}, chess.Board(self.BACK_RANK))
        assert decision.move.uci() == "a1a8"

    def test_does_not_dodge_mate_into_a_refuted_move(self) -> None:
        # The survey overrates Rb1; the focused search has just shown that it loses.
        scores = {"a1a8": MATE_CP - 1, "a1b1": 900, "a1c1": -100}
        decision, _ = choose(scores, chess.Board(self.BACK_RANK), focused={"a1b1": -900})
        assert decision.move.uci() == "a1c1"

    def test_mates_when_the_only_dodge_is_refuted(self) -> None:
        scores = {"a1a8": MATE_CP - 1, "a1b1": -190}
        decision, _ = choose(scores, chess.Board(self.BACK_RANK), focused={"a1b1": -900})
        assert decision.move.uci() == "a1a8"

    def test_out_of_budget_never_settles_for_a_refuted_move(self) -> None:
        # 125k nodes pay for the scan, the survey and one verification, which refutes Nf3.
        # With no budget left to verify d4, fall back to focused `best` (e4), never unverified rough.
        scores = {"e2e4": 400, "d2d4": 120, "g1f3": 110}
        decision, _ = choose(scores, focused={"g1f3": -300}, max_nodes=125_000)
        assert decision.move.uci() == "e2e4"

    def test_out_of_budget_falls_back_to_best_instead_of_unverified_survey(self) -> None:
        # 100k nodes pay for the scan and the survey but not for any verification.
        decision, _ = choose({"e2e4": 400, "d2d4": 120, "g1f3": 30}, max_nodes=100_000)
        assert decision.move.uci() == "e2e4"

    def test_strict_draw_off_plays_to_win(self) -> None:
        decision, _ = choose(
            {"e2e4": 400, "g1f3": 30}, config=PolicyConfig(strict_draw=False)
        )
        assert decision.move.uci() == "e2e4"


class TestRepetition:
    def test_repeats_a_seen_position_instead_of_pressing(self) -> None:
        board = board_after("g1f3 g8f6 f3g1")  # Black: Nf6-g8 returns to the start position
        decision, _ = choose({"d7d5": 45, "f6g8": 0}, board)
        assert decision.move.uci() == "f6g8"

    def test_does_not_repeat_when_it_loses(self) -> None:
        board = board_after("g1f3 g8f6 f3g1")
        decision, _ = choose({"d7d5": 45, "f6g8": -120}, board)
        assert decision.move.uci() == "d7d5"


    def test_a_repetition_may_score_below_the_steering_floor(self) -> None:
        # A repetition is already half a draw, so it needs less margin than giving material back.
        board = board_after("g1f3 g8f6 f3g1")
        cautious = PolicyConfig(floor_cp=20, repeat_floor_cp=-10)
        decision, _ = choose({"d7d5": 15, "f6g8": 0}, board, config=cautious)
        assert decision.move.uci() == "f6g8"


class TestBudgets:
    def test_max_nodes_caps_the_total(self) -> None:
        _, analyzer = choose({"e2e4": -150}, max_nodes=50_000)
        assert analyzer.nodes_searched <= 50_000

    def test_node_scale_scales_every_budget(self) -> None:
        _, full = choose({"e2e4": 400, "g1f3": 30})
        _, half = choose({"e2e4": 400, "g1f3": 30}, config=PolicyConfig(node_scale=0.5))
        assert half.budgets == [n // 2 for n in full.budgets]

    def test_stop_returns_after_the_running_search(self) -> None:
        stop = threading.Event()
        stop.set()
        decision, analyzer = choose({"e2e4": -150}, stop_event=stop)
        assert decision.move.uci() == "e2e4"
        assert len(analyzer.budgets) == 1

    def test_clock_scales_scan_and_danger_but_skips_hopeless_escalation(self) -> None:
        _, calm = choose({"e2e4": 10}, our_time_ms=300_000, movetime_ms=5_000)
        _, danger = choose({"e2e4": -150}, our_time_ms=300_000, movetime_ms=5_000)
        _, hopeless = choose({"e2e4": -900}, default=-900, our_time_ms=300_000, movetime_ms=5_000)
        assert len(calm.budgets) == 1
        assert calm.budgets[0] > PolicyConfig().scan_nodes
        assert danger.budgets[-1] > calm.budgets[0]
        assert danger.budgets[-1] > PolicyConfig().danger_nodes
        assert len(hopeless.budgets) == 1
        assert hopeless.budgets[0] == calm.budgets[0]


class TestWithRealEngine:
    @pytest.fixture(
        params=[
            REMORA,
            pytest.param(
                STOCKFISH,
                marks=pytest.mark.skipif(
                    find_stockfish_binary() is None, reason="Stockfish binary not installed"
                ),
            ),
        ],
        ids=lambda k: k.name,
    )
    def policy(self, request: pytest.FixtureRequest):
        if request.param is REMORA:
            request.getfixturevalue("remora_binary")
        analyzer = EngineAnalyzer(request.param)
        yield DrawPolicy(analyzer, CONFIGS[request.param])
        analyzer.close()

    def test_declines_to_win_a_rook(
        self, policy: DrawPolicy, request: pytest.FixtureRequest
    ) -> None:
        if policy.analyzer.kind is REMORA:
            request.applymarker(
                pytest.mark.xfail(
                    strict=True, reason="Remora scores the level rook moves below floor_cp"
                )
            )
        # Rxa2 wins a rook; other rook moves keep the game level.
        board = chess.Board("8/5pk1/R5p1/7p/7P/6P1/r4PK1/8 w - - 0 40")
        decision = policy.choose(board)
        assert decision.move.uci() != "a6a2"
        assert -10 <= decision.cp <= 100

    def test_does_not_mate_a_bare_king(self, policy: DrawPolicy) -> None:
        board = chess.Board("6k1/8/6K1/8/8/8/8/R6Q w - - 0 1")
        board.push(policy.choose(board).move)
        assert not board.is_checkmate()

    def test_saves_a_lost_position_with_perpetual_check(self, policy: DrawPolicy) -> None:
        # A rook down and facing mate; Qe8+ Kh7 Qh5+ Kg8 repeats forever.
        board = chess.Board("6k1/6p1/8/7Q/8/2q5/1r4PP/7K w - - 0 1")
        decision = policy.choose(board)
        assert decision.move.uci() == "h5e8"
        assert abs(decision.cp) <= 10

    def test_one_millisecond_still_yields_a_legal_move(self, policy: DrawPolicy) -> None:
        board = chess.Board()
        assert policy.choose(board, movetime_ms=1).move in board.legal_moves
