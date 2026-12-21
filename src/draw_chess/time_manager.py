"""Dynamic situation-aware time management for draw-chess.

Replaces the rigid 10-second cap with adaptive allocation based on:
- Remaining clock & increment (`wtime`/`btime`/`winc`/`binc`)
- Opening / calm / equal / repetition positions (0.5x-0.7x, banking time)
- Critical / volatile / close-candidate / pawn-break / book-exit positions (1.5x-2.5x, up to 15-25s)
- Endgame transition zone (8..14 pieces, before 7-piece EGTB) to spot deep pawn breaks
"""

from __future__ import annotations

from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class TimeDecision:
    """Computed time budget and diagnostic reason for a single move."""

    movetime_ms: int
    base_ms: float
    multiplier: float
    regime: str  # "calm", "normal", "endgame_transition", "critical", "time_trouble"
    reason: str
    piece_count: int
    eval_delta_cp: int | None
    cap_ms: int


def _detect_pawn_break(board: chess.Board) -> bool:
    """Return True if the last move was a pawn break/capture or pushed a pawn past the center."""
    if not board.move_stack:
        return False
    last_mv = board.peek()
    if last_mv.promotion is not None:
        return True
    piece = board.piece_at(last_mv.to_square)
    if piece is None or piece.piece_type != chess.PAWN:
        return False
    # Ignore standard opening central pawn pushes before ply 10 unless it's a deep push
    to_rank = chess.square_rank(last_mv.to_square)
    if (piece.color == chess.WHITE and to_rank >= 4) or (
        piece.color == chess.BLACK and to_rank <= 3
    ):
        return True
    if len(board.move_stack) >= 10:
        opp_pawns = board.pieces_mask(chess.PAWN, not piece.color)
        to_file = chess.square_file(last_mv.to_square)
        adj_mask = 0
        for df in (-1, 1):
            nf = to_file + df
            if 0 <= nf < 8:
                adj_mask |= chess.BB_FILES[nf]
        if opp_pawns & adj_mask:
            # Check enemy pawn sits on an adjacent attacking/blocking rank
            if (piece.color == chess.WHITE and to_rank >= 3) or (
                piece.color == chess.BLACK and to_rank <= 4
            ):
                return True
    return False


class DynamicTimeManager:
    """Per-game adaptive time allocator tracking eval volatility and game phase."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.prev_eval_cp: int | None = None
        self.prev_piece_count: int | None = None
        self.prev_pawn_count: int | None = None
        self.last_search_ply: int | None = None
        self.consecutive_stable_moves: int = 0
        self.last_root_gap: float | None = None

    def record_move_result(
        self,
        board: chess.Board,
        eval_cp: int | None,
        root_gap: float | None = None,
    ) -> None:
        """Update internal game state after finishing a search."""
        ply = len(board.move_stack)
        if eval_cp is not None:
            if self.prev_eval_cp is not None and abs(eval_cp - self.prev_eval_cp) <= 25:
                self.consecutive_stable_moves += 1
            else:
                self.consecutive_stable_moves = 0
            self.prev_eval_cp = eval_cp
        self.prev_piece_count = len(board.piece_map())
        self.prev_pawn_count = chess.popcount(board.pieces_mask(chess.PAWN, chess.WHITE)) + chess.popcount(
            board.pieces_mask(chess.PAWN, chess.BLACK)
        )
        self.last_search_ply = ply
        self.last_root_gap = root_gap

    def allocate(
        self,
        board: chess.Board,
        our_time_ms: int,
        our_inc_ms: int = 0,
        *,
        current_eval_cp: int | None = None,
    ) -> TimeDecision:
        """Compute an adaptive `movetime_ms` budget with strict timeout safety buffer."""
        our_time_ms = max(1, int(our_time_ms))
        our_inc_ms = max(0, int(our_inc_ms))
        ply = len(board.move_stack)
        piece_count = len(board.piece_map())
        pawn_count = chess.popcount(board.pieces_mask(chess.PAWN, chess.WHITE)) + chess.popcount(
            board.pieces_mask(chess.PAWN, chess.BLACK)
        )

        # Forced single legal move -> play immediately to save clock
        legal_count = board.legal_moves.count()
        if legal_count <= 1:
            return TimeDecision(
                movetime_ms=50,
                base_ms=50.0,
                multiplier=1.0,
                regime="calm",
                reason="forced_move",
                piece_count=piece_count,
                eval_delta_cp=None,
                cap_ms=50,
            )

        # Hard emergency / severe time trouble guard
        if our_time_ms <= 5_000:
            budget = max(50, min(800, our_time_ms // 5))
            return TimeDecision(
                movetime_ms=budget,
                base_ms=float(budget),
                multiplier=1.0,
                regime="time_trouble",
                reason="low_clock_emergency",
                piece_count=piece_count,
                eval_delta_cp=None,
                cap_ms=budget,
            )

        if our_time_ms <= 15_000:
            # Stay sustainably below increment + small fraction of clock (reserving ~600ms for veto/network)
            budget = max(
                150,
                min(2_500, int(our_time_ms * 0.10 + our_inc_ms * 0.55) - 400),
            )
            return TimeDecision(
                movetime_ms=budget,
                base_ms=float(budget),
                multiplier=1.0,
                regime="time_trouble",
                reason="low_clock_15s",
                piece_count=piece_count,
                eval_delta_cp=None,
                cap_ms=budget,
            )

        base_ms = our_time_ms / 36.0 + our_inc_ms * 0.65

        # Feature detection
        eval_ref = current_eval_cp if current_eval_cp is not None else self.prev_eval_cp
        eval_delta_cp: int | None = None
        if current_eval_cp is not None and self.prev_eval_cp is not None:
            eval_delta_cp = abs(current_eval_cp - self.prev_eval_cp)

        in_opening = board.fullmove_number <= 9 and piece_count >= 26
        just_exited_book = (
            not in_opening
            and (
                (self.last_search_ply is None and ply >= 10)
                or (self.last_search_ply is not None and (ply - self.last_search_ply) > 2)
            )
        )
        pawn_captured = self.prev_pawn_count is not None and pawn_count < self.prev_pawn_count
        pawn_break = (not in_opening) and (pawn_captured or _detect_pawn_break(board))
        # In equal/drawish positions many moves have tiny WDL gaps; only treat as close-candidate
        # tension outside the opening when the gap is very tight and eval isn't dead-flat stable.
        close_candidates = (
            (not in_opening)
            and self.last_root_gap is not None
            and self.last_root_gap <= 0.015
            and self.consecutive_stable_moves < 2
        )
        # Only treat check as critical if we actually have >2 legal evasions to choose among
        in_check = board.is_check() and legal_count > 2
        few_evasions_check = board.is_check() and legal_count <= 2
        is_rep2 = board.is_repetition(2)
        endgame_transition = 8 <= piece_count <= 14

        volatile = eval_delta_cp is not None and eval_delta_cp >= 80
        drifting = eval_delta_cp is not None and eval_delta_cp >= 45
        # Avoid firing critical on every move for mild -55cp NN noise; require <= -100cp or worsening <= -60cp
        danger_eval = eval_ref is not None and (
            eval_ref <= -100 or (eval_ref <= -60 and drifting)
        )
        opening_emergency = in_opening and (
            in_check
            or (eval_delta_cp is not None and eval_delta_cp >= 120)
            or (eval_ref is not None and eval_ref <= -150)
        )

        reasons: list[str] = []
        if few_evasions_check:
            reasons.append(f"few_evasions={legal_count}")
        if in_check:
            reasons.append("in_check")
        if volatile:
            reasons.append(f"eval_swing={eval_delta_cp}cp")
        elif drifting:
            reasons.append(f"eval_drift={eval_delta_cp}cp")
        if just_exited_book:
            reasons.append("book_exit")
        if pawn_break:
            reasons.append("pawn_break")
        if close_candidates:
            reasons.append(f"close_gap={self.last_root_gap:.3f}")
        if endgame_transition:
            reasons.append(f"endgame_trans={piece_count}p")
        if danger_eval:
            reasons.append(f"danger_eval={eval_ref}cp")
        if is_rep2:
            reasons.append("repetition_2")

        # Hard timeout safety cap + reserve ~600ms for Stockfish veto & network latency
        veto_overhead_ms = 600
        hard_safety = min(
            int(our_time_ms * 0.22 + our_inc_ms * 0.80),
            max(100, our_time_ms - 2_500),
        )
        # Progressive clock-pressure ceiling for <60s and <30s
        if our_time_ms <= 30_000:
            pressure_cap = max(
                400,
                min(4_500, int(our_time_ms * 0.12 + our_inc_ms * 0.65) - veto_overhead_ms),
            )
            hard_safety = min(hard_safety, pressure_cap)
        elif our_time_ms <= 60_000:
            pressure_cap = max(
                1_000,
                min(8_000, int(our_time_ms * 0.12 + our_inc_ms * 0.70) - veto_overhead_ms),
            )
            hard_safety = min(hard_safety, pressure_cap)

        # Select regime, multiplier, and dynamic cap (no rigid 10s cap!)
        if few_evasions_check:
            regime = "calm"
            mult = 0.45
            dyn_cap = 2_500
            raw_ms = base_ms * mult
        elif in_opening and not opening_emergency:
            # Bank time in the opening (ply < 16) instead of burning 20s/move on early routine moves
            regime = "calm"
            mult = 0.55
            dyn_cap = 6_000
            raw_ms = base_ms * mult
            if our_time_ms > 45_000:
                raw_ms = max(3_000.0, min(raw_ms, 6_000.0))
            if not reasons:
                reasons.append("opening_bank")
        elif in_check or volatile or just_exited_book or (pawn_break and (endgame_transition or danger_eval)):
            regime = "critical"
            if volatile or in_check:
                mult = 2.0
                dyn_cap = min(25_000, max(15_000, int(our_time_ms * 0.075 + our_inc_ms)))
            else:
                mult = 1.65
                dyn_cap = min(20_000, max(14_000, int(our_time_ms * 0.06 + our_inc_ms)))
            raw_ms = base_ms * mult
            # Ensure meaningful thinking time on critical positions if clock allows
            if our_time_ms > 90_000:
                raw_ms = max(raw_ms, 8_000.0)
        elif danger_eval or pawn_break:
            regime = "critical"
            mult = 1.45
            dyn_cap = min(18_000, max(12_000, int(our_time_ms * 0.055 + our_inc_ms)))
            raw_ms = base_ms * mult
        elif close_candidates:
            regime = "critical"
            mult = 1.30
            dyn_cap = min(15_000, max(10_000, int(our_time_ms * 0.045 + our_inc_ms)))
            raw_ms = base_ms * mult
        elif endgame_transition:
            regime = "endgame_transition"
            # Do NOT skimp in low-piece static endgames approaching 7-piece EGTB (watch for pawn breaks!)
            mult = 1.40 if (eval_delta_cp is None or eval_delta_cp >= 20) else 1.20
            dyn_cap = min(20_000, max(15_000, int(our_time_ms * 0.065 + our_inc_ms)))
            raw_ms = base_ms * mult
            if our_time_ms > 60_000:
                raw_ms = max(raw_ms, 7_000.0)
        elif is_rep2 or (
            self.consecutive_stable_moves >= 2 and (eval_delta_cp is None or eval_delta_cp <= 25)
        ):
            regime = "calm"
            mult = 0.55 if is_rep2 else 0.62
            dyn_cap = 6_000
            raw_ms = base_ms * mult
            if our_time_ms > 60_000:
                raw_ms = max(3_000.0, min(raw_ms, 6_000.0))
            if not reasons:
                reasons.append("stable_equal")
        else:
            regime = "normal"
            mult = 1.0
            dyn_cap = min(12_000, max(9_000, int(our_time_ms * 0.04 + our_inc_ms)))
            raw_ms = base_ms * mult
            if not reasons:
                reasons.append("standard")

        # Dampen multiplier when under clock pressure (<60s)
        if our_time_ms <= 30_000 and mult > 1.15:
            raw_ms = base_ms * 1.15
        elif our_time_ms <= 60_000 and mult > 1.35:
            raw_ms = base_ms * 1.35

        final_cap = min(dyn_cap, hard_safety)
        movetime_ms = max(50, min(int(round(raw_ms)), final_cap))

        return TimeDecision(
            movetime_ms=movetime_ms,
            base_ms=base_ms,
            multiplier=mult,
            regime=regime,
            reason=",".join(reasons),
            piece_count=piece_count,
            eval_delta_cp=eval_delta_cp,
            cap_ms=final_cap,
        )
