"""Asymmetric strict-draw search engines (Selective Minimax & Batched MCTS)."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol, Sequence

import chess
import chess.polyglot

from draw_chess.evaluator import EvalResult, Evaluator, legal_move_priors

_PIECE_VALUES: dict[int, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


class _SearchStopped(Exception):
    """Internal signal raised when time, node budget, or stop_event triggers."""


@dataclass
class SearchConfig:
    """Configuration for asymmetric draw-seeking search."""

    strict_draw_mode: bool = True
    draw_threshold: float = 0.30
    lambda_val: float = 0.50
    alpha_behind: float = 0.60
    eps_mat: float = 0.02
    ahead_no_prune_threshold: float = 0.15
    max_depth: int = 4
    max_nodes: int = 0            # 0 = unlimited
    movetime_ms: int = 0          # 0 = unlimited
    quiescence_plies: int = 1
    quiescence_max_captures: int = 3
    quiescence_max_checks: int = 2
    policy_top_k_root: int = 8
    policy_top_k_our: int = 4
    policy_top_k_opp: int = 4
    mcts_batch_size: int = 8
    mcts_c_puct: float = 1.40
    tt_max_entries: int = 100_000
    algorithm: Literal["minimax", "mcts"] = "minimax"


@dataclass(frozen=True)
class SearchResult:
    """Result returned by a search engine."""

    best_move: chess.Move
    wdl_white: tuple[float, float, float]
    score: float
    depth: int
    nodes: int
    time_ms: float
    immediate_draw: bool = False


@dataclass
class TTEntry:
    """Transposition table entry storing dual-objective node evaluation."""

    depth: int
    wdl_white: tuple[float, float, float]
    our_score: float
    opp_adv: float
    best_move: chess.Move | None


class SearchEngine(Protocol):
    """Common protocol for search engines."""

    config: SearchConfig

    def search(
        self,
        board: chess.Board,
        stop_event: threading.Event | None = None,
        info_callback: Callable[[str], None] | None = None,
    ) -> SearchResult: ...

    def clear_cache(self) -> None: ...


def get_terminal_eval(
    board: chess.Board, root_is_white: bool = True
) -> tuple[float, float, float] | None:
    """Evaluate already-occurred terminal states on `board` WITH its full `move_stack`.

    Recognizes ONLY:
    - `is_checkmate()`
    - `is_stalemate()`
    - `is_insufficient_material()`
    - `is_repetition(3)`
    - `is_fifty_moves()`

    NEVER uses `can_claim_threefold_repetition()` or `can_claim_fifty_moves()`.
    NEVER copies the board with `stack=False`.
    """
    del root_is_white  # WDL is always returned in White's perspective.
    if board.is_checkmate():
        # Side to move is mated; the side that just moved won.
        return (1.0, 0.0, 0.0) if board.turn == chess.BLACK else (0.0, 0.0, 1.0)
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_repetition(3)
        or board.is_fifty_moves()
    ):
        return (0.0, 1.0, 0.0)
    return None


def is_path_dependent_draw(board: chess.Board) -> bool:
    """Return True if the current terminal draw depends on move history/clocks."""
    return board.is_repetition(3) or board.is_fifty_moves()


def material_diff_our(board: chess.Board, root_is_white: bool) -> float:
    """Compute material balance (P=1, N=3, B=3, R=5, Q=9) from root player's perspective."""
    our_color = chess.WHITE if root_is_white else chess.BLACK
    opp_color = not our_color
    our_mat = 0
    opp_mat = 0
    for pt, val in _PIECE_VALUES.items():
        if val == 0:
            continue
        our_mat += val * chess.popcount(board.pieces_mask(pt, our_color))
        opp_mat += val * chess.popcount(board.pieces_mask(pt, opp_color))
    return float(our_mat - opp_mat)


def _v_our(wdl_white: tuple[float, float, float], root_is_white: bool) -> float:
    pw, _, pb = wdl_white
    return (pw - pb) if root_is_white else (pb - pw)


def score_our_position(
    wdl_white: tuple[float, float, float],
    root_is_white: bool,
    mat_diff_our: float,
    config: SearchConfig,
) -> float:
    """Compute our asymmetric objective score for `wdl_white`."""
    pw, pd, pb = wdl_white
    p_our = pw if root_is_white else pb
    p_opp = pb if root_is_white else pw
    v_our = p_our - p_opp

    if not config.strict_draw_mode:
        return v_our

    if v_our >= -config.draw_threshold:
        return pd - config.lambda_val * abs(v_our)

    return (
        pd
        - config.lambda_val * config.draw_threshold
        + config.alpha_behind * (v_our + config.draw_threshold)
        + config.eps_mat * (math.tanh(mat_diff_our / 10.0) - 1.0)
    )


def score_opp_advantage(
    wdl_white: tuple[float, float, float], root_is_white: bool
) -> float:
    """Opponent's win-seeking objective: P(opp_win) - P(our_win)."""
    pw, _, pb = wdl_white
    p_our = pw if root_is_white else pb
    p_opp = pb if root_is_white else pw
    return p_opp - p_our


def _mvv_lva_score(board: chess.Board, move: chess.Move) -> int:
    """Most Valuable Victim - Least Valuable Attacker heuristic score."""
    if board.is_en_passant(move):
        victim_val = 1
    else:
        victim = board.piece_type_at(move.to_square)
        victim_val = _PIECE_VALUES.get(victim, 0) if victim else 0
    attacker = board.piece_type_at(move.from_square)
    attacker_val = _PIECE_VALUES.get(attacker, 0) if attacker else 0
    promo_val = _PIECE_VALUES.get(move.promotion, 0) if move.promotion else 0
    return 10 * victim_val + promo_val - attacker_val


def _eval_cache_key(board: chess.Board) -> tuple[int, bool, bool, int]:
    return (
        chess.polyglot.zobrist_hash(board),
        board.turn,
        board.is_repetition(2),
        board.halfmove_clock,
    )


def _select_better_result(
    results: Sequence[tuple[tuple[float, float, float], float, float, bool]],
    is_our_turn: bool,
    root_is_white: bool,
) -> tuple[tuple[float, float, float], float, float, bool]:
    if is_our_turn:
        return max(
            results,
            key=lambda r: (r[1], _v_our(r[0], root_is_white)),
        )
    return max(
        results,
        key=lambda r: (r[2], -r[0][1]),
    )


def _find_immediate_strict_draw(
    board: chess.Board, root_is_white: bool
) -> chess.Move | None:
    """Return a legal move that immediately produces a strict terminal draw, if any."""
    for mv in board.legal_moves:
        board.push(mv)
        try:
            term = get_terminal_eval(board, root_is_white)
            if term == (0.0, 1.0, 0.0):
                return mv
        finally:
            board.pop()
    return None


def quiescence_evaluate(
    board: chess.Board,
    evaluator: Evaluator,
    root_is_white: bool,
    config: SearchConfig,
    *,
    stand_pat_eval: EvalResult | None = None,
    q_plies: int | None = None,
    eval_cache: dict[tuple[int, bool, bool, int], EvalResult] | None = None,
    node_counter: list[int] | None = None,
    stop_check: Callable[[], None] | None = None,
) -> tuple[tuple[float, float, float], float, float, bool]:
    """Evaluate a leaf node with check-evasion protection and batched tactical quiescence.

    Invariants:
    1. Always calls `get_terminal_eval` BEFORE `board.is_check()` so checkmate
       returns immediately without calling `evaluate_batch([])`.
    2. When `board.is_check()`: NEVER stand-pat; evaluates ALL legal evasions in batch.
    3. When not in check and `q_plies >= 1`: evaluates stand-pat + batched tactical
       extensions (checks, promotions, high-value/top captures).
    """
    term = get_terminal_eval(board, root_is_white)
    if term is not None:
        mat_diff = material_diff_our(board, root_is_white)
        return (
            term,
            score_our_position(term, root_is_white, mat_diff, config),
            score_opp_advantage(term, root_is_white),
            is_path_dependent_draw(board),
        )

    is_our_turn = board.turn == (chess.WHITE if root_is_white else chess.BLACK)

    def _eval_single(b: chess.Board) -> EvalResult:
        ckey = _eval_cache_key(b)
        if eval_cache is not None and ckey in eval_cache:
            return eval_cache[ckey]
        if stop_check is not None:
            stop_check()
        res = evaluator.evaluate(b)
        if node_counter is not None:
            node_counter[0] += 1
        if eval_cache is not None and len(eval_cache) < config.tt_max_entries:
            eval_cache[ckey] = res
        return res

    def _eval_children_batch(
        moves: Sequence[chess.Move],
    ) -> list[tuple[tuple[float, float, float], float, float, bool]]:
        outcomes: list[tuple[tuple[float, float, float], float, float, bool]] = []
        pending_boards: list[chess.Board] = []
        pending_keys: list[tuple[int, bool, bool, int]] = []
        pending_mats: list[float] = []

        for mv in moves:
            board.push(mv)
            try:
                cterm = get_terminal_eval(board, root_is_white)
                cmat = material_diff_our(board, root_is_white)
                if cterm is not None:
                    outcomes.append(
                        (
                            cterm,
                            score_our_position(cterm, root_is_white, cmat, config),
                            score_opp_advantage(cterm, root_is_white),
                            is_path_dependent_draw(board),
                        )
                    )
                    continue
                ckey = _eval_cache_key(board)
                if eval_cache is not None and ckey in eval_cache:
                    cached = eval_cache[ckey]
                    outcomes.append(
                        (
                            cached.wdl_white,
                            score_our_position(
                                cached.wdl_white, root_is_white, cmat, config
                            ),
                            score_opp_advantage(cached.wdl_white, root_is_white),
                            False,
                        )
                    )
                else:
                    pending_boards.append(board.copy(stack=True))
                    pending_keys.append(ckey)
                    pending_mats.append(cmat)
            finally:
                board.pop()

        if pending_boards:
            if stop_check is not None:
                stop_check()
            batch_res = evaluator.evaluate_batch(pending_boards)
            if node_counter is not None:
                node_counter[0] += len(pending_boards)
            for ckey, cmat, res in zip(pending_keys, pending_mats, batch_res):
                if eval_cache is not None and len(eval_cache) < config.tt_max_entries:
                    eval_cache[ckey] = res
                outcomes.append(
                    (
                        res.wdl_white,
                        score_our_position(res.wdl_white, root_is_white, cmat, config),
                        score_opp_advantage(res.wdl_white, root_is_white),
                        False,
                    )
                )

        return outcomes

    # 1. Check evasion branch: NEVER stand-pat when in check.
    if board.is_check():
        evasions = list(board.legal_moves)
        if not evasions:
            # Defensive fallback (checkmate should already be caught above).
            mate_wdl = (1.0, 0.0, 0.0) if board.turn == chess.BLACK else (0.0, 0.0, 1.0)
            mat_diff = material_diff_our(board, root_is_white)
            return (
                mate_wdl,
                score_our_position(mate_wdl, root_is_white, mat_diff, config),
                score_opp_advantage(mate_wdl, root_is_white),
                False,
            )
        evasions.sort(key=lambda m: _mvv_lva_score(board, m), reverse=True)
        evasion_outcomes = _eval_children_batch(evasions)
        return _select_better_result(evasion_outcomes, is_our_turn, root_is_white)

    # 2. Not in check: compute stand-pat.
    sp_eval = stand_pat_eval if stand_pat_eval is not None else _eval_single(board)
    sp_wdl = sp_eval.wdl_white
    sp_mat = material_diff_our(board, root_is_white)
    sp_res = (
        sp_wdl,
        score_our_position(sp_wdl, root_is_white, sp_mat, config),
        score_opp_advantage(sp_wdl, root_is_white),
        False,
    )

    rem_q = config.quiescence_plies if q_plies is None else q_plies
    if rem_q <= 0:
        return sp_res

    # Gather tactical extensions: all promotions, top checks, and top MVV-LVA captures.
    tactical_seen: set[chess.Move] = set()
    tactical_moves: list[chess.Move] = []
    check_candidates: list[tuple[int, chess.Move]] = []
    capture_candidates: list[tuple[int, chess.Move]] = []

    for mv in board.legal_moves:
        if mv.promotion is not None:
            tactical_seen.add(mv)
            tactical_moves.append(mv)
        elif board.gives_check(mv):
            check_candidates.append((_mvv_lva_score(board, mv), mv))
        elif board.is_capture(mv):
            capture_candidates.append((_mvv_lva_score(board, mv), mv))

    check_candidates.sort(key=lambda x: x[0], reverse=True)
    for _, mv in check_candidates[: max(0, config.quiescence_max_checks)]:
        if mv not in tactical_seen:
            tactical_seen.add(mv)
            tactical_moves.append(mv)

    capture_candidates.sort(key=lambda x: x[0], reverse=True)
    for _, mv in capture_candidates[: max(0, config.quiescence_max_captures)]:
        if mv not in tactical_seen:
            tactical_seen.add(mv)
            tactical_moves.append(mv)

    if not tactical_moves:
        return sp_res

    if rem_q == 1:
        child_outcomes = _eval_children_batch(tactical_moves)
        return _select_better_result(
            [sp_res, *child_outcomes], is_our_turn, root_is_white
        )

    # Recursive quiescence when quiescence_plies > 1
    all_outcomes = [sp_res]
    for mv in tactical_moves:
        board.push(mv)
        try:
            all_outcomes.append(
                quiescence_evaluate(
                    board,
                    evaluator,
                    root_is_white,
                    config,
                    q_plies=rem_q - 1,
                    eval_cache=eval_cache,
                    node_counter=node_counter,
                    stop_check=stop_check,
                )
            )
        finally:
            board.pop()
    return _select_better_result(all_outcomes, is_our_turn, root_is_white)


class MinimaxSearchEngine:
    """Iterative-deepening, policy-guided selective dual-objective Minimax search."""

    def __init__(
        self, evaluator: Evaluator, config: SearchConfig | None = None
    ) -> None:
        self.evaluator = evaluator
        self.config = config or SearchConfig()
        self._tt: dict[tuple[int, bool], TTEntry] = {}
        self._eval_cache: dict[tuple[int, bool, bool, int], EvalResult] = {}

    def clear_cache(self) -> None:
        self._tt.clear()
        self._eval_cache.clear()

    def _policy_is_probs(self) -> bool:
        return bool(getattr(self.evaluator, "policy_is_probs", False))

    def _store_tt(
        self, key: tuple[int, bool, bool, bool], entry: TTEntry
    ) -> None:
        existing = self._tt.get(key)
        if existing is not None and existing.depth > entry.depth:
            return
        if (
            key not in self._tt
            and len(self._tt) >= self.config.tt_max_entries
            and self.config.tt_max_entries > 0
        ):
            # Evict oldest inserted entry (dict preserves insertion order in Python 3.7+).
            oldest_key = next(iter(self._tt))
            self._tt.pop(oldest_key, None)
        if self.config.tt_max_entries > 0:
            self._tt[key] = entry

    def _select_moves(
        self,
        board: chess.Board,
        eval_res: EvalResult,
        top_k: int,
        tt_move: chess.Move | None,
        *,
        expand_all: bool = False,
    ) -> list[chess.Move]:
        legal = list(board.legal_moves)
        if not legal:
            return []

        priors = legal_move_priors(
            board, eval_res, policy_is_probs=self._policy_is_probs()
        )

        if expand_all or len(legal) <= top_k:
            ordered = sorted(
                legal,
                key=lambda m: (
                    m == tt_move,
                    board.is_capture(m) or m.promotion is not None or board.gives_check(m),
                    _mvv_lva_score(board, m) if board.is_capture(m) else 0,
                    priors.get(m, 0.0),
                ),
                reverse=True,
            )
            return ordered

        selected: set[chess.Move] = set()
        if tt_move is not None and tt_move in priors:
            selected.add(tt_move)

        # Mandatory capture / check / promotion protection
        for mv in legal:
            if board.is_capture(mv) or board.gives_check(mv) or mv.promotion is not None:
                selected.add(mv)

        ranked_by_prior = sorted(legal, key=lambda m: priors.get(m, 0.0), reverse=True)
        for mv in ranked_by_prior[:top_k]:
            selected.add(mv)

        return sorted(
            selected,
            key=lambda m: (
                m == tt_move,
                board.is_capture(m) or m.promotion is not None or board.gives_check(m),
                _mvv_lva_score(board, m) if board.is_capture(m) else 0,
                priors.get(m, 0.0),
            ),
            reverse=True,
        )

    def search(
        self,
        board: chess.Board,
        stop_event: threading.Event | None = None,
        info_callback: Callable[[str], None] | None = None,
    ) -> SearchResult:
        t0 = time.perf_counter()
        root_is_white = board.turn == chess.WHITE
        nodes = [0]

        # Clear TT at the start of every search to prevent cross-move GHI across move_stack histories.
        self._tt.clear()

        def pos_identity(b: chess.Board) -> tuple[int, bool, int, int | None]:
            return (
                chess.polyglot.zobrist_hash(b),
                b.turn,
                b.castling_rights,
                b.ep_square,
            )

        def tt_key_for(b: chess.Board) -> tuple[int, bool, bool, bool]:
            return (
                chess.polyglot.zobrist_hash(b),
                b.turn,
                b.is_repetition(2),
                b.halfmove_clock >= 96,
            )

        # Build reversible-history occurrence counts so any path with a 2-fold repetition
        # skips TT lookup/store (preventing within-search transposition GHI).
        hist_counts: dict[tuple[int, bool, int, int | None], int] = {}
        rep2_in_path = [0]
        hist_work = board.copy(stack=True)
        while True:
            hk = pos_identity(hist_work)
            new_cnt = hist_counts.get(hk, 0) + 1
            hist_counts[hk] = new_cnt
            if new_cnt == 2:
                rep2_in_path[0] += 1
            if hist_work.halfmove_clock == 0 or not hist_work.move_stack:
                break
            hist_work.pop()

        def push_tracked(mv: chess.Move) -> tuple[int, bool, int, int | None]:
            board.push(mv)
            hk = pos_identity(board)
            new_cnt = hist_counts.get(hk, 0) + 1
            hist_counts[hk] = new_cnt
            if new_cnt == 2:
                rep2_in_path[0] += 1
            return hk

        def pop_tracked(hk: tuple[int, bool, int, int | None]) -> None:
            cur_cnt = hist_counts.get(hk, 0)
            if cur_cnt == 2:
                rep2_in_path[0] -= 1
            if cur_cnt <= 1:
                hist_counts.pop(hk, None)
            else:
                hist_counts[hk] = cur_cnt - 1
            board.pop()

        def tt_disabled_here() -> bool:
            return (
                rep2_in_path[0] > 0
                or board.is_repetition(2)
                or board.halfmove_clock >= 96
            )

        def check_limits() -> None:
            if stop_event is not None and stop_event.is_set():
                raise _SearchStopped()
            if self.config.max_nodes > 0 and nodes[0] >= self.config.max_nodes:
                raise _SearchStopped()
            if self.config.movetime_ms > 0:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if elapsed_ms >= self.config.movetime_ms:
                    raise _SearchStopped()

        def eval_single(b: chess.Board) -> EvalResult:
            ckey = _eval_cache_key(b)
            cached = self._eval_cache.get(ckey)
            if cached is not None:
                return cached
            check_limits()
            res = self.evaluator.evaluate(b)
            nodes[0] += 1
            if len(self._eval_cache) < self.config.tt_max_entries:
                self._eval_cache[ckey] = res
            return res

        def eval_batch_boards(
            boards_to_eval: Sequence[chess.Board],
        ) -> list[EvalResult]:
            if not boards_to_eval:
                return []
            check_limits()
            results = self.evaluator.evaluate_batch(boards_to_eval)
            nodes[0] += len(boards_to_eval)
            return results

        legal_root = list(board.legal_moves)
        if not legal_root:
            term = get_terminal_eval(board, root_is_white) or (0.0, 1.0, 0.0)
            return SearchResult(
                best_move=chess.Move.null(),
                wdl_white=term,
                score=score_our_position(
                    term,
                    root_is_white,
                    material_diff_our(board, root_is_white),
                    self.config,
                ),
                depth=0,
                nodes=0,
                time_ms=(time.perf_counter() - t0) * 1000.0,
                immediate_draw=term == (0.0, 1.0, 0.0),
            )

        # 1. Immediate 1-ply strict-draw check at root
        if self.config.strict_draw_mode:
            draw_mv = _find_immediate_strict_draw(board, root_is_white)
            if draw_mv is not None:
                board.push(draw_mv)
                try:
                    draw_mat = material_diff_our(board, root_is_white)
                finally:
                    board.pop()
                draw_wdl = (0.0, 1.0, 0.0)
                return SearchResult(
                    best_move=draw_mv,
                    wdl_white=draw_wdl,
                    score=score_our_position(
                        draw_wdl, root_is_white, draw_mat, self.config
                    ),
                    depth=1,
                    nodes=1,
                    time_ms=(time.perf_counter() - t0) * 1000.0,
                    immediate_draw=True,
                )

        # Fallback result if stop_event or budget triggers before depth 1 finishes.
        best_result = SearchResult(
            best_move=legal_root[0],
            wdl_white=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            score=0.0,
            depth=0,
            nodes=nodes[0],
            time_ms=(time.perf_counter() - t0) * 1000.0,
            immediate_draw=False,
        )

        def search_node(
            remaining_depth: int,
        ) -> tuple[tuple[float, float, float], float, float, bool, chess.Move | None]:
            check_limits()

            # ALWAYS check terminal BEFORE TT lookup so repetition/50m draws are never masked.
            term = get_terminal_eval(board, root_is_white)
            if term is not None:
                mat_diff = material_diff_our(board, root_is_white)
                return (
                    term,
                    score_our_position(term, root_is_white, mat_diff, self.config),
                    score_opp_advantage(term, root_is_white),
                    is_path_dependent_draw(board),
                    None,
                )

            skip_tt = tt_disabled_here()
            tt_key = None if skip_tt else tt_key_for(board)
            tt_entry = None if tt_key is None else self._tt.get(tt_key)
            if tt_entry is not None and tt_entry.depth >= remaining_depth:
                return (
                    tt_entry.wdl_white,
                    tt_entry.our_score,
                    tt_entry.opp_adv,
                    False,
                    tt_entry.best_move,
                )

            if remaining_depth <= 0:
                q_wdl, q_our, q_opp, q_pd = quiescence_evaluate(
                    board,
                    self.evaluator,
                    root_is_white,
                    self.config,
                    eval_cache=self._eval_cache,
                    node_counter=nodes,
                    stop_check=check_limits,
                )
                if tt_key is not None and not q_pd:
                    self._store_tt(tt_key, TTEntry(0, q_wdl, q_our, q_opp, None))
                return (q_wdl, q_our, q_opp, q_pd, None)

            is_our_turn = board.turn == (chess.WHITE if root_is_white else chess.BLACK)
            node_eval = eval_single(board)
            top_k = (
                self.config.policy_top_k_our
                if is_our_turn
                else self.config.policy_top_k_opp
            )
            cand_moves = self._select_moves(
                board,
                node_eval,
                top_k,
                tt_entry.best_move if tt_entry else None,
                expand_all=False,
            )

            return expand_candidates(cand_moves, remaining_depth, tt_key, is_our_turn)

        def expand_candidates(
            cand_moves: Sequence[chess.Move],
            remaining_depth: int,
            tt_key: tuple[int, bool, bool, bool] | None,
            is_our_turn: bool,
        ) -> tuple[tuple[float, float, float], float, float, bool, chess.Move | None]:
            if remaining_depth == 1:
                # Batch all uncached non-terminal depth-0 leaves in one ORT call.
                child_results: list[
                    tuple[
                        chess.Move,
                        tuple[float, float, float],
                        float,
                        float,
                        bool,
                    ]
                ] = []
                pending_moves: list[chess.Move] = []
                pending_keys: list[tuple[int, bool, bool, int]] = []
                miss_boards: list[chess.Board] = []
                miss_keys: list[tuple[int, bool, bool, int]] = []
                seen_miss_keys: set[tuple[int, bool, bool, int]] = set()

                for mv in cand_moves:
                    hk = push_tracked(mv)
                    try:
                        cterm = get_terminal_eval(board, root_is_white)
                        if cterm is not None:
                            cmat = material_diff_our(board, root_is_white)
                            child_results.append(
                                (
                                    mv,
                                    cterm,
                                    score_our_position(
                                        cterm, root_is_white, cmat, self.config
                                    ),
                                    score_opp_advantage(cterm, root_is_white),
                                    is_path_dependent_draw(board),
                                )
                            )
                            continue

                        if not tt_disabled_here():
                            ctt_key = tt_key_for(board)
                            ctt = self._tt.get(ctt_key)
                            if ctt is not None and ctt.depth >= 0:
                                child_results.append(
                                    (mv, ctt.wdl_white, ctt.our_score, ctt.opp_adv, False)
                                )
                                continue

                        if is_our_turn:
                            mate_in_1 = False
                            for qmv in board.legal_moves:
                                if board.gives_check(qmv):
                                    board.push(qmv)
                                    try:
                                        if board.is_checkmate():
                                            mate_in_1 = True
                                            break
                                    finally:
                                        board.pop()
                            if mate_in_1:
                                m_wdl = (
                                    (0.0, 0.0, 1.0)
                                    if root_is_white
                                    else (1.0, 0.0, 0.0)
                                )
                                m_mat = material_diff_our(board, root_is_white)
                                m_our = score_our_position(
                                    m_wdl, root_is_white, m_mat, self.config
                                )
                                m_opp = score_opp_advantage(m_wdl, root_is_white)
                                child_results.append((mv, m_wdl, m_our, m_opp, False))
                                continue

                        ckey = _eval_cache_key(board)
                        pending_moves.append(mv)
                        pending_keys.append(ckey)
                        if ckey not in self._eval_cache and ckey not in seen_miss_keys:
                            seen_miss_keys.add(ckey)
                            miss_boards.append(board.copy(stack=True))
                            miss_keys.append(ckey)

                        # Prefetch quiescence children into the same batch to maximize ORT throughput.
                        if self.config.quiescence_plies >= 1:
                            if board.is_check():
                                q_moves = list(board.legal_moves)
                            else:
                                q_moves = []
                                q_seen: set[chess.Move] = set()
                                q_checks: list[tuple[int, chess.Move]] = []
                                q_caps: list[tuple[int, chess.Move]] = []
                                for qmv in board.legal_moves:
                                    if qmv.promotion is not None:
                                        q_seen.add(qmv)
                                        q_moves.append(qmv)
                                    elif board.gives_check(qmv):
                                        q_checks.append((_mvv_lva_score(board, qmv), qmv))
                                    elif board.is_capture(qmv):
                                        q_caps.append((_mvv_lva_score(board, qmv), qmv))
                                q_checks.sort(key=lambda x: x[0], reverse=True)
                                for _, qmv in q_checks[: max(0, self.config.quiescence_max_checks)]:
                                    if qmv not in q_seen:
                                        q_seen.add(qmv)
                                        q_moves.append(qmv)
                                q_caps.sort(key=lambda x: x[0], reverse=True)
                                for _, qmv in q_caps[: max(0, self.config.quiescence_max_captures)]:
                                    if qmv not in q_seen:
                                        q_seen.add(qmv)
                                        q_moves.append(qmv)

                            for qmv in q_moves:
                                board.push(qmv)
                                try:
                                    if get_terminal_eval(board, root_is_white) is None:
                                        qkey = _eval_cache_key(board)
                                        if qkey not in self._eval_cache and qkey not in seen_miss_keys:
                                            seen_miss_keys.add(qkey)
                                            miss_boards.append(board.copy(stack=True))
                                            miss_keys.append(qkey)
                                finally:
                                    board.pop()
                    finally:
                        pop_tracked(hk)

                batch_local: dict[tuple, EvalResult] = {}
                if miss_boards:
                    # Process in chunks of 32 so movetime / stop_event remains responsive.
                    chunk_size = 32
                    for start in range(0, len(miss_boards), chunk_size):
                        batch_evals = eval_batch_boards(
                            miss_boards[start : start + chunk_size]
                        )
                        for k, res in zip(
                            miss_keys[start : start + chunk_size], batch_evals
                        ):
                            batch_local[k] = res
                            if len(self._eval_cache) < self.config.tt_max_entries:
                                self._eval_cache[k] = res

                for mv, ckey in zip(pending_moves, pending_keys):
                    sp_eval = batch_local.get(ckey)
                    if sp_eval is None:
                        sp_eval = self._eval_cache.get(ckey)
                    hk = push_tracked(mv)
                    try:
                        if sp_eval is None:
                            sp_eval = eval_single(board)
                        q_wdl, q_our, q_opp, q_pd = quiescence_evaluate(
                            board,
                            self.evaluator,
                            root_is_white,
                            self.config,
                            stand_pat_eval=sp_eval,
                            eval_cache=self._eval_cache,
                            node_counter=nodes,
                            stop_check=check_limits,
                        )
                        if not q_pd and not tt_disabled_here():
                            ctt_key = tt_key_for(board)
                            self._store_tt(
                                ctt_key, TTEntry(0, q_wdl, q_our, q_opp, None)
                            )
                        child_results.append((mv, q_wdl, q_our, q_opp, q_pd))
                    finally:
                        pop_tracked(hk)
            else:
                child_results = []
                for mv in cand_moves:
                    hk = push_tracked(mv)
                    try:
                        c_wdl, c_our, c_opp, c_pd, _ = search_node(remaining_depth - 1)
                        child_results.append((mv, c_wdl, c_our, c_opp, c_pd))
                    finally:
                        pop_tracked(hk)

            if is_our_turn:
                best_mv, b_wdl, b_our, b_opp, b_pd = max(
                    child_results,
                    key=lambda r: (r[2], _v_our(r[1], root_is_white)),
                )
            else:
                best_mv, b_wdl, b_our, b_opp, b_pd = max(
                    child_results,
                    key=lambda r: (r[3], -r[1][1]),
                )

            if tt_key is not None and not b_pd and not tt_disabled_here():
                self._store_tt(
                    tt_key, TTEntry(remaining_depth, b_wdl, b_our, b_opp, best_mv)
                )

            return (b_wdl, b_our, b_opp, b_pd, best_mv)

        # 2. Root evaluation & iterative deepening guarded against early _SearchStopped
        try:
            root_eval = eval_single(board)
            root_v = _v_our(root_eval.wdl_white, root_is_white)
            expand_all_root = (
                self.config.strict_draw_mode
                and root_v > self.config.ahead_no_prune_threshold
            )

            root_skip_tt = tt_disabled_here()
            root_tt_key = None if root_skip_tt else tt_key_for(board)
            root_tt = None if root_tt_key is None else self._tt.get(root_tt_key)
            root_moves = self._select_moves(
                board,
                root_eval,
                self.config.policy_top_k_root,
                root_tt.best_move if root_tt else None,
                expand_all=expand_all_root,
            )

            best_result = SearchResult(
                best_move=root_moves[0],
                wdl_white=root_eval.wdl_white,
                score=score_our_position(
                    root_eval.wdl_white,
                    root_is_white,
                    material_diff_our(board, root_is_white),
                    self.config,
                ),
                depth=0,
                nodes=nodes[0],
                time_ms=(time.perf_counter() - t0) * 1000.0,
                immediate_draw=False,
            )

            max_d = max(1, self.config.max_depth)
            for depth in range(1, max_d + 1):
                check_limits()
                # Order root moves with previous iteration's best move first
                prev_best = best_result.best_move
                if prev_best in root_moves:
                    ordered_root = [prev_best] + [
                        m for m in root_moves if m != prev_best
                    ]
                else:
                    ordered_root = root_moves

                b_wdl, b_our, b_opp, b_pd, b_mv = expand_candidates(
                    ordered_root,
                    depth,
                    None if (expand_all_root or root_skip_tt) else root_tt_key,
                    True,
                )
                if root_tt_key is not None and not b_pd and b_mv is not None:
                    self._store_tt(
                        root_tt_key, TTEntry(depth, b_wdl, b_our, b_opp, b_mv)
                    )

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if b_mv is not None:
                    best_result = SearchResult(
                        best_move=b_mv,
                        wdl_white=b_wdl,
                        score=b_our,
                        depth=depth,
                        nodes=nodes[0],
                        time_ms=elapsed_ms,
                        immediate_draw=False,
                    )
                    if info_callback is not None:
                        cp = int(round(_v_our(b_wdl, root_is_white) * 400.0))
                        nps = int(nodes[0] / max(elapsed_ms / 1000.0, 1e-4))
                        info_callback(
                            f"info depth {depth} nodes {nodes[0]} time {int(elapsed_ms)} "
                            f"nps {nps} score cp {cp} pv {b_mv.uci()} "
                            f"string wdl=({b_wdl[0]:.3f},{b_wdl[1]:.3f},{b_wdl[2]:.3f}) "
                            f"our_score={b_our:.4f}"
                        )
        except _SearchStopped:
            pass

        return SearchResult(
            best_move=best_result.best_move,
            wdl_white=best_result.wdl_white,
            score=best_result.score,
            depth=best_result.depth,
            nodes=nodes[0],
            time_ms=(time.perf_counter() - t0) * 1000.0,
            immediate_draw=best_result.immediate_draw,
        )


@dataclass
class _MCTSNode:
    """Tree node for batched dual-objective PUCT search."""

    turn: chess.Color
    mat_diff_our: float
    priors: dict[chess.Move, float] = field(default_factory=dict)
    children: dict[chess.Move, _MCTSNode] = field(default_factory=dict)
    expanded: bool = False
    visits: int = 0
    virtual_loss: int = 0
    wdl_sum: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    fixed_terminal_wdl: tuple[float, float, float] | None = None

    def avg_wdl(self) -> tuple[float, float, float]:
        if self.visits <= 0:
            return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        inv = 1.0 / float(self.visits)
        return (
            self.wdl_sum[0] * inv,
            self.wdl_sum[1] * inv,
            self.wdl_sum[2] * inv,
        )


class MCTSSearchEngine:
    """Batched PUCT MCTS with side-to-move dual-objective Q + wdl_white backup."""

    def __init__(
        self, evaluator: Evaluator, config: SearchConfig | None = None
    ) -> None:
        self.evaluator = evaluator
        self.config = config or SearchConfig()

    def clear_cache(self) -> None:
        # MCTS builds a fresh tree per search to keep path-dependent state clean.
        return None

    def _policy_is_probs(self) -> bool:
        return bool(getattr(self.evaluator, "policy_is_probs", False))

    def _node_q_for_parent(
        self,
        child: _MCTSNode,
        parent_is_our_turn: bool,
        root_is_white: bool,
        fpu_score: float,
    ) -> float:
        if child.visits == 0:
            base_q = fpu_score
        else:
            avg_wdl = child.avg_wdl()
            if parent_is_our_turn:
                base_q = score_our_position(
                    avg_wdl, root_is_white, child.mat_diff_our, self.config
                )
            else:
                base_q = score_opp_advantage(avg_wdl, root_is_white)

        if child.virtual_loss > 0:
            base_q -= 0.25 * (
                child.virtual_loss / float(child.visits + child.virtual_loss)
            )
        return base_q

    def _expand_node(
        self,
        node: _MCTSNode,
        board: chess.Board,
        eval_res: EvalResult,
        *,
        is_root: bool = False,
        root_ahead_no_prune: bool = False,
    ) -> None:
        priors = legal_move_priors(
            board, eval_res, policy_is_probs=self._policy_is_probs()
        )
        if is_root and root_ahead_no_prune and priors:
            # Blend with uniform floor so ahead root protection explores all legal moves.
            uni = 1.0 / float(len(priors))
            priors = {mv: 0.5 * p + 0.5 * uni for mv, p in priors.items()}
        node.priors = priors
        node.expanded = True

    def search(
        self,
        board: chess.Board,
        stop_event: threading.Event | None = None,
        info_callback: Callable[[str], None] | None = None,
    ) -> SearchResult:
        t0 = time.perf_counter()
        root_is_white = board.turn == chess.WHITE
        our_color = chess.WHITE if root_is_white else chess.BLACK

        legal_root = list(board.legal_moves)
        if not legal_root:
            term = get_terminal_eval(board, root_is_white) or (0.0, 1.0, 0.0)
            return SearchResult(
                best_move=chess.Move.null(),
                wdl_white=term,
                score=score_our_position(
                    term,
                    root_is_white,
                    material_diff_our(board, root_is_white),
                    self.config,
                ),
                depth=0,
                nodes=0,
                time_ms=(time.perf_counter() - t0) * 1000.0,
                immediate_draw=term == (0.0, 1.0, 0.0),
            )

        # 1. Immediate 1-ply strict-draw check at root
        if self.config.strict_draw_mode:
            draw_mv = _find_immediate_strict_draw(board, root_is_white)
            if draw_mv is not None:
                board.push(draw_mv)
                try:
                    draw_mat = material_diff_our(board, root_is_white)
                finally:
                    board.pop()
                draw_wdl = (0.0, 1.0, 0.0)
                return SearchResult(
                    best_move=draw_mv,
                    wdl_white=draw_wdl,
                    score=score_our_position(
                        draw_wdl, root_is_white, draw_mat, self.config
                    ),
                    depth=1,
                    nodes=1,
                    time_ms=(time.perf_counter() - t0) * 1000.0,
                    immediate_draw=True,
                )

        # 2. Check stop_event before root evaluation
        if stop_event is not None and stop_event.is_set():
            return SearchResult(
                best_move=legal_root[0],
                wdl_white=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                score=0.0,
                depth=0,
                nodes=0,
                time_ms=(time.perf_counter() - t0) * 1000.0,
                immediate_draw=False,
            )

        # 3. Evaluate and expand root
        root_eval = self.evaluator.evaluate(board)
        nodes = 1
        root_mat = material_diff_our(board, root_is_white)
        root_v = _v_our(root_eval.wdl_white, root_is_white)
        root_ahead_no_prune = (
            self.config.strict_draw_mode
            and root_v > self.config.ahead_no_prune_threshold
        )

        root = _MCTSNode(turn=board.turn, mat_diff_our=root_mat)
        self._expand_node(
            root,
            board,
            root_eval,
            is_root=True,
            root_ahead_no_prune=root_ahead_no_prune,
        )
        root.visits = 1
        root.wdl_sum[0] = root_eval.wdl_white[0]
        root.wdl_sum[1] = root_eval.wdl_white[1]
        root.wdl_sum[2] = root_eval.wdl_white[2]

        # When max_depth is small and no movetime/max_nodes given, map max_depth to a simulation cap
        # so standalone MCTS calls terminate cleanly.
        if self.config.max_nodes > 0:
            sim_limit = self.config.max_nodes
        elif self.config.movetime_ms > 0:
            sim_limit = 10_000_000
        else:
            sim_limit = max(32, 24 * (2 ** min(self.config.max_depth, 6)))

        batch_size = max(1, self.config.mcts_batch_size)
        c_puct = self.config.mcts_c_puct
        last_info_ms = 0.0

        def budget_exhausted() -> bool:
            if stop_event is not None and stop_event.is_set():
                return True
            if nodes >= sim_limit:
                return True
            if self.config.movetime_ms > 0:
                if (time.perf_counter() - t0) * 1000.0 >= self.config.movetime_ms:
                    return True
            return False

        def backup(
            path: Sequence[_MCTSNode], wdl: tuple[float, float, float], clear_vl: bool
        ) -> None:
            for n in path:
                n.visits += 1
                n.wdl_sum[0] += wdl[0]
                n.wdl_sum[1] += wdl[1]
                n.wdl_sum[2] += wdl[2]
                if clear_vl and n.virtual_loss > 0:
                    n.virtual_loss -= 1

        max_seen_depth = 1

        while not budget_exhausted():
            pending_leaves: list[
                tuple[_MCTSNode, list[_MCTSNode], chess.Board, bool, bool]
            ] = []
            seen_leaf_ids: set[int] = set()

            cur_batch = min(batch_size, max(1, sim_limit - nodes))
            for _ in range(cur_batch):
                if budget_exhausted():
                    break

                path: list[_MCTSNode] = [root]
                pushed_count = 0
                node = root

                try:
                    while node.expanded and node.priors:
                        parent_is_our = node.turn == our_color
                        parent_avg = node.avg_wdl()
                        if parent_is_our:
                            fpu = (
                                score_our_position(
                                    parent_avg,
                                    root_is_white,
                                    node.mat_diff_our,
                                    self.config,
                                )
                                - 0.15
                            )
                        else:
                            fpu = (
                                score_opp_advantage(parent_avg, root_is_white) - 0.15
                            )

                        total_n = max(1, node.visits + node.virtual_loss)
                        sqrt_n = math.sqrt(float(total_n))

                        best_mv: chess.Move | None = None
                        best_puct = -1e18

                        for mv, prior in node.priors.items():
                            child = node.children.get(mv)
                            if child is None:
                                q_val = fpu
                                child_n = 0
                            else:
                                q_val = self._node_q_for_parent(
                                    child, parent_is_our, root_is_white, fpu
                                )
                                child_n = child.visits + child.virtual_loss
                            u_val = c_puct * prior * sqrt_n / float(1 + child_n)
                            puct = q_val + u_val
                            if puct > best_puct:
                                best_puct = puct
                                best_mv = mv

                        if best_mv is None:
                            break

                        board.push(best_mv)
                        pushed_count += 1

                        child = node.children.get(best_mv)
                        if child is None:
                            child = _MCTSNode(
                                turn=board.turn,
                                mat_diff_our=material_diff_our(board, root_is_white),
                            )
                            node.children[best_mv] = child

                        path.append(child)
                        node = child

                        # Path-local terminal check on full move_stack
                        term = get_terminal_eval(board, root_is_white)
                        if term is not None:
                            if not is_path_dependent_draw(board):
                                node.fixed_terminal_wdl = term
                            backup(path, term, clear_vl=False)
                            nodes += 1
                            max_seen_depth = max(max_seen_depth, pushed_count)
                            node = None  # Signal already backed up
                            break

                    if node is None:
                        continue

                    if node.fixed_terminal_wdl is not None:
                        backup(path, node.fixed_terminal_wdl, clear_vl=False)
                        nodes += 1
                        max_seen_depth = max(max_seen_depth, pushed_count)
                        continue

                    node_id = id(node)
                    if node_id in seen_leaf_ids:
                        # Already queued in this batch; apply small wait or skip duplicate eval
                        continue
                    seen_leaf_ids.add(node_id)

                    for n in path:
                        n.virtual_loss += 1
                    pending_leaves.append(
                        (
                            node,
                            path,
                            board.copy(stack=True),
                            len(path) == 1,
                            root_ahead_no_prune,
                        )
                    )
                    max_seen_depth = max(max_seen_depth, pushed_count)
                finally:
                    for _ in range(pushed_count):
                        board.pop()

            if not pending_leaves:
                # All selections hit terminals or duplicates; still break if nothing queued
                if not seen_leaf_ids:
                    continue
                break

            evals = self.evaluator.evaluate_batch([item[2] for item in pending_leaves])
            nodes += len(pending_leaves)

            for (leaf_node, path, leaf_board, is_r, ahead_np), ev in zip(
                pending_leaves, evals
            ):
                if not leaf_node.expanded:
                    self._expand_node(
                        leaf_node,
                        leaf_board,
                        ev,
                        is_root=is_r,
                        root_ahead_no_prune=ahead_np,
                    )
                backup(path, ev.wdl_white, clear_vl=True)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if info_callback is not None and elapsed_ms - last_info_ms >= 150.0:
                last_info_ms = elapsed_ms
                cur_best_mv, cur_wdl, cur_score = self._pick_best_root_child(
                    root, root_is_white, root_eval.wdl_white
                )
                cp = int(round(_v_our(cur_wdl, root_is_white) * 400.0))
                nps = int(nodes / max(elapsed_ms / 1000.0, 1e-4))
                info_callback(
                    f"info depth {max_seen_depth} nodes {nodes} time {int(elapsed_ms)} "
                    f"nps {nps} score cp {cp} pv {cur_best_mv.uci()} "
                    f"string wdl=({cur_wdl[0]:.3f},{cur_wdl[1]:.3f},{cur_wdl[2]:.3f}) "
                    f"our_score={cur_score:.4f}"
                )

        best_mv, best_wdl, best_score = self._pick_best_root_child(
            root, root_is_white, root_eval.wdl_white
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResult(
            best_move=best_mv,
            wdl_white=best_wdl,
            score=best_score,
            depth=max_seen_depth,
            nodes=nodes,
            time_ms=elapsed_ms,
            immediate_draw=False,
        )

    def _pick_best_root_child(
        self,
        root: _MCTSNode,
        root_is_white: bool,
        fallback_wdl: tuple[float, float, float],
    ) -> tuple[chess.Move, tuple[float, float, float], float]:
        visited = [
            (mv, ch) for mv, ch in root.children.items() if ch.visits > 0
        ]
        if not visited:
            best_mv = max(root.priors.items(), key=lambda kv: kv[1])[0]
            return (
                best_mv,
                fallback_wdl,
                score_our_position(
                    fallback_wdl, root_is_white, root.mat_diff_our, self.config
                ),
            )

        def child_key(item: tuple[chess.Move, _MCTSNode]) -> tuple[int, float]:
            _, ch = item
            wdl = ch.avg_wdl()
            sc = score_our_position(wdl, root_is_white, ch.mat_diff_our, self.config)
            return (ch.visits, sc)

        best_mv, best_ch = max(visited, key=child_key)
        best_wdl = best_ch.avg_wdl()
        best_sc = score_our_position(
            best_wdl, root_is_white, best_ch.mat_diff_our, self.config
        )
        return best_mv, best_wdl, best_sc


def create_search_engine(
    evaluator: Evaluator, config: SearchConfig | None = None
) -> SearchEngine:
    """Factory returning the configured SearchEngine (`minimax` or `mcts`)."""
    cfg = config or SearchConfig()
    if cfg.algorithm == "mcts":
        return MCTSSearchEngine(evaluator=evaluator, config=cfg)
    if cfg.algorithm == "minimax":
        return MinimaxSearchEngine(evaluator=evaluator, config=cfg)
    raise ValueError(f"Unsupported search algorithm: {cfg.algorithm!r}")
