"""Lc0 112-plane board/history encoder, canonical transforms, and 1858-move policy mapping."""

from __future__ import annotations

from enum import IntEnum
from typing import Sequence

import chess
import numpy as np

POLICY_SIZE = 1858
NUM_INPUT_PLANES = 112
HISTORY_STEPS = 8
PLANES_PER_STEP = 13

NO_TRANSFORM = 0
FLIP_HORIZONTAL = 1
FLIP_VERTICAL = 2
TRANSPOSE = 4

_PIECE_TYPES = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)

# Precomputed byte -> 8-float lookup for fast bitboard -> (8, 8) plane conversion
_BB_TO_PLANE = np.zeros((256, 8), dtype=np.float32)
for _byte_val in range(256):
    for _bit in range(8):
        if (_byte_val >> _bit) & 1:
            _BB_TO_PLANE[_byte_val, _bit] = 1.0


class InputFormat(IntEnum):
    """Lc0 NetworkFormat.InputFormat values."""

    INPUT_UNKNOWN = 0
    INPUT_CLASSICAL_112_PLANE = 1
    INPUT_112_WITH_CASTLING_PLANE = 2
    INPUT_112_WITH_CANONICALIZATION = 3
    INPUT_112_WITH_CANONICALIZATION_HECTOPLIES = 4
    INPUT_112_WITH_CANONICALIZATION_V2 = 5
    INPUT_112_WITH_CANONICALIZATION_HECTOPLIES_ARMAGEDDON = 132
    INPUT_112_WITH_CANONICALIZATION_V2_ARMAGEDDON = 133


def is_960_castling_format(input_format: InputFormat) -> bool:
    return input_format >= InputFormat.INPUT_112_WITH_CASTLING_PLANE


def is_canonical_format(input_format: InputFormat) -> bool:
    return input_format >= InputFormat.INPUT_112_WITH_CANONICALIZATION


def is_canonical_armageddon_format(input_format: InputFormat) -> bool:
    return input_format in (
        InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES_ARMAGEDDON,
        InputFormat.INPUT_112_WITH_CANONICALIZATION_V2_ARMAGEDDON,
    )


def is_hectoplies_format(input_format: InputFormat) -> bool:
    return input_format >= InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES


def _build_move_table() -> tuple[tuple[str, ...], dict[str, int]]:
    """Build exact 1858-entry Lc0 policy move table matching kMoveStrs in encoder.cc."""
    moves: list[str] = []
    # 1792 queen-ray + knight moves (and knight-promotion default slots) sorted by (from_sq, to_sq)
    for from_sq in range(64):
        fr, ff = divmod(from_sq, 8)
        from_name = chess.SQUARE_NAMES[from_sq]
        for to_sq in range(64):
            if from_sq == to_sq:
                continue
            tr, tf = divmod(to_sq, 8)
            dr = abs(tr - fr)
            df = abs(tf - ff)
            if dr == 0 or df == 0 or dr == df or (dr == 1 and df == 2) or (dr == 2 and df == 1):
                moves.append(from_name + chess.SQUARE_NAMES[to_sq])

    # 66 explicit promotion suffixes (7th -> 8th rank, files a..h, q/r/b; knight uses base 4-char slot)
    for from_file in range(8):
        from_name = chess.SQUARE_NAMES[6 * 8 + from_file]
        for to_file in (from_file - 1, from_file, from_file + 1):
            if 0 <= to_file < 8:
                to_name = chess.SQUARE_NAMES[7 * 8 + to_file]
                for promo in ("q", "r", "b"):
                    moves.append(from_name + to_name + promo)

    if len(moves) != POLICY_SIZE:
        raise AssertionError(f"Expected {POLICY_SIZE} policy moves, got {len(moves)}")

    move_tuple = tuple(moves)
    move_to_idx = {m: i for i, m in enumerate(move_tuple)}
    return move_tuple, move_to_idx


MOVE_STRS, MOVE_TO_INDEX = _build_move_table()


def transform_square(sq: int, transform: int) -> int:
    """Apply Lc0 3-bit canonical transform mask to a 0..63 square index.

    Order matches Lc0 encoder.cc / bititer.h:
    1. FLIP_HORIZONTAL (1): file -> 7 - file
    2. FLIP_VERTICAL   (2): rank -> 7 - rank
    3. TRANSPOSE       (4): anti-diagonal h1-a8 reflection (rank, file) -> (7 - file, 7 - rank)
    """
    if transform & FLIP_HORIZONTAL:
        sq ^= 7
    if transform & FLIP_VERTICAL:
        sq ^= 56
    if transform & TRANSPOSE:
        sq = ((7 - (sq & 7)) << 3) | (7 - (sq >> 3))
    return sq


def move_to_policy_index(
    board: chess.Board,
    move: chess.Move,
    transform: int = NO_TRANSFORM,
) -> int:
    """Map a python-chess Move on `board` to Lc0's 1858 policy index."""
    from_sq = move.from_square
    to_sq = move.to_square

    # Normalize castling destination to standard king target (e1g1/e1c1 or e8g8/e8c8)
    if board.is_castling(move):
        rank_base = 0 if board.turn == chess.WHITE else 56
        if board.is_kingside_castling(move):
            cand = rank_base + 6
            if cand != from_sq:
                to_sq = cand
        elif board.is_queenside_castling(move):
            cand = rank_base + 2
            if cand != from_sq:
                to_sq = cand

    # Bring to side-to-move (White-bottom) perspective
    if board.turn == chess.BLACK:
        from_sq ^= 56
        to_sq ^= 56

    # Apply canonical transform
    if transform:
        from_sq = transform_square(from_sq, transform)
        to_sq = transform_square(to_sq, transform)

    # In Lc0 kMoveStrs: queen/rook/bishop promotions carry 'q'/'r'/'b' (1792..1857);
    # knight promotions share the 4-char base move slot (0..1791).
    suffix = ""
    if move.promotion in (chess.QUEEN, chess.ROOK, chess.BISHOP):
        suffix = {
            chess.QUEEN: "q",
            chess.ROOK: "r",
            chess.BISHOP: "b",
        }[move.promotion]

    uci_key = chess.SQUARE_NAMES[from_sq] + chess.SQUARE_NAMES[to_sq] + suffix
    return MOVE_TO_INDEX[uci_key]


def _bb_to_array(bb: int) -> np.ndarray:
    """Convert a 64-bit python-chess bitboard into an (8, 8) float32 array [rank, file]."""
    out = np.empty((8, 8), dtype=np.float32)
    for r in range(8):
        out[r] = _BB_TO_PLANE[(bb >> (r * 8)) & 0xFF]
    return out


def _transform_bb(bb: int, transform: int) -> int:
    """Apply 3-bit canonical transform mask to a 64-bit bitboard."""
    if bb == 0 or transform == 0:
        return bb
    res = 0
    tmp = bb
    while tmp:
        lsb = tmp & -tmp
        sq = lsb.bit_length() - 1
        res |= 1 << transform_square(sq, transform)
        tmp ^= lsb
    return res


def _mirror_bb_vertical(bb: int) -> int:
    """Flip a 64-bit bitboard vertically (rank -> 7 - rank)."""
    if bb == 0:
        return 0
    res = 0
    for r in range(8):
        byte = (bb >> (r * 8)) & 0xFF
        if byte:
            res |= byte << ((7 - r) * 8)
    return res


def choose_transform(board: chess.Board) -> int:
    """Choose Lc0 canonicalization transform mask (0..7), matching encoder.cc ChooseTransform."""
    if board.castling_rights != 0:
        return NO_TRANSFORM

    root_turn = board.turn
    our_king = board.king(root_turn)
    if our_king is None:
        return NO_TRANSFORM

    if root_turn == chess.BLACK:
        our_king ^= 56

    transform = NO_TRANSFORM
    # 1. Horizontal flip if our king is on files a-d (0x0F0F0F0F0F0F0F0F)
    if (our_king & 7) < 4:
        transform |= FLIP_HORIZONTAL
        our_king ^= 7

    # 2. If any pawns exist, only horizontal flip is valid
    if board.pawns != 0:
        return transform

    # 3. Pawnless: vertical mirror if our king is on ranks 5-8 (0xFFFFFFFF00000000)
    if (our_king >> 3) >= 4:
        transform |= FLIP_VERTICAL
        our_king ^= 56

    # 4. Our king is now in bottom-right e1-h4 quadrant:
    # upper-right triangle = 0xE0C08000 (h2, g3, h3, f4, g4, h4)
    # anti-diagonal       = 0x10204080 (h1, g2, f3, e4)
    king_bit = 1 << our_king
    if king_bit & 0xE0C08000:
        transform |= TRANSPOSE
    elif king_bit & 0x10204080:
        # CompareTransposing tie-breaking in exact Lc0 order:
        # ours|theirs, ours, kings, queens, rooks, knights, bishops
        ours_bb = board.occupied_co[root_turn]
        theirs_bb = board.occupied_co[not root_turn]
        if root_turn == chess.BLACK:
            ours_bb = _mirror_bb_vertical(ours_bb)
            theirs_bb = _mirror_bb_vertical(theirs_bb)
        candidates = [ours_bb | theirs_bb, ours_bb]
        for pt in (chess.KING, chess.QUEEN, chess.ROOK, chess.KNIGHT, chess.BISHOP):
            pt_bb = board.pieces_mask(pt, chess.WHITE) | board.pieces_mask(pt, chess.BLACK)
            if root_turn == chess.BLACK:
                pt_bb = _mirror_bb_vertical(pt_bb)
            candidates.append(pt_bb)

        for bb in candidates:
            val = _transform_bb(bb, transform)
            alt = _transform_bb(val, TRANSPOSE)
            if alt != val:
                if alt < val:
                    transform |= TRANSPOSE
                break

    return transform


def _castling_rook_masks(board: chess.Board, color: chess.Color) -> tuple[int, int]:
    """Return (queenside_rook_bb, kingside_rook_bb) for `color` from board.castling_rights."""
    rank_mask = chess.BB_RANK_1 if color == chess.WHITE else chess.BB_RANK_8
    rights = board.castling_rights & rank_mask
    if not rights:
        return 0, 0
    king_sq = board.king(color)
    if king_sq is None:
        return 0, 0
    king_file = chess.square_file(king_sq)
    qs = 0
    ks = 0
    tmp = rights
    while tmp:
        lsb = tmp & -tmp
        sq = lsb.bit_length() - 1
        if chess.square_file(sq) < king_file:
            qs |= lsb
        else:
            ks |= lsb
        tmp ^= lsb
    return qs, ks


def encode_board(
    board: chess.Board,
    input_format: InputFormat = InputFormat.INPUT_CLASSICAL_112_PLANE,
) -> tuple[np.ndarray, int]:
    """Encode a chess.Board (with up to 8-ply history) into Lc0's (112, 8, 8) float32 tensor.

    Does not mutate `board`. Returns `(planes, transform)`.
    """
    fmt = InputFormat(input_format)
    planes = np.zeros((NUM_INPUT_PLANES, 8, 8), dtype=np.float32)

    root_turn = board.turn
    root_castling = board.castling_rights
    canonical = is_canonical_format(fmt)
    transform = choose_transform(board) if canonical else NO_TRANSFORM

    # Use a shallow-copied stack to inspect up to 8 history frames without touching caller's board
    work = board.copy(stack=True)
    for t in range(HISTORY_STEPS):
        if t > 0:
            if not work.move_stack:
                break
            work.pop()
            if canonical:
                if work.castling_rights != root_castling or work.has_legal_en_passant():
                    break

        base = t * PLANES_PER_STEP
        for i, pt in enumerate(_PIECE_TYPES):
            our_bb = work.pieces_mask(pt, root_turn)
            if our_bb:
                planes[base + i] = _bb_to_array(our_bb)
            opp_bb = work.pieces_mask(pt, not root_turn)
            if opp_bb:
                planes[base + 6 + i] = _bb_to_array(opp_bb)

        if work.is_repetition(2):
            planes[base + 12].fill(1.0)

        if canonical and work.halfmove_clock == 0:
            break

    # Perspective flip for Black across all 8 history frames
    if root_turn == chess.BLACK:
        planes[: HISTORY_STEPS * PLANES_PER_STEP] = planes[
            : HISTORY_STEPS * PLANES_PER_STEP, ::-1, :
        ]

    # Auxiliary planes 104..111
    aux = HISTORY_STEPS * PLANES_PER_STEP  # 104
    if is_960_castling_format(fmt):
        our_qs, our_ks = _castling_rook_masks(board, root_turn)
        opp_qs, opp_ks = _castling_rook_masks(board, not root_turn)
        if root_turn == chess.BLACK:
            our_qs = _mirror_bb_vertical(our_qs)
            our_ks = _mirror_bb_vertical(our_ks)
            opp_qs = _mirror_bb_vertical(opp_qs)
            opp_ks = _mirror_bb_vertical(opp_ks)
        qs_bb = our_qs | opp_qs
        ks_bb = our_ks | opp_ks
        if qs_bb:
            planes[aux + 0] = _bb_to_array(qs_bb)
        if ks_bb:
            planes[aux + 1] = _bb_to_array(ks_bb)
        # planes[aux + 2] and planes[aux + 3] remain 0.0
    else:
        if board.has_queenside_castling_rights(root_turn):
            planes[aux + 0].fill(1.0)
        if board.has_kingside_castling_rights(root_turn):
            planes[aux + 1].fill(1.0)
        if board.has_queenside_castling_rights(not root_turn):
            planes[aux + 2].fill(1.0)
        if board.has_kingside_castling_rights(not root_turn):
            planes[aux + 3].fill(1.0)

    # Plane 108: side-to-move (classical/960) OR en-passant target on rank 8 (canonical)
    if canonical:
        if board.has_legal_en_passant() and board.ep_square is not None:
            ep_file = chess.square_file(board.ep_square)
            planes[aux + 4, 7, ep_file] = 1.0
    else:
        if root_turn == chess.BLACK:
            planes[aux + 4].fill(1.0)

    # Plane 109: halfmove clock (raw or hectoplies)
    hm = float(board.halfmove_clock)
    if is_hectoplies_format(fmt):
        hm /= 100.0
    planes[aux + 5].fill(hm)

    # Plane 110: all zeros (or Black side-to-move in canonical Armageddon); Plane 111: all ones
    if is_canonical_armageddon_format(fmt) and root_turn == chess.BLACK:
        planes[aux + 6].fill(1.0)
    planes[aux + 7].fill(1.0)

    # Apply canonical spatial transform to planes 0..108
    if transform:
        if transform & FLIP_HORIZONTAL:
            planes[: aux + 5] = planes[: aux + 5, :, ::-1]
        if transform & FLIP_VERTICAL:
            planes[: aux + 5] = planes[: aux + 5, ::-1, :]
        if transform & TRANSPOSE:
            planes[: aux + 5] = np.swapaxes(planes[: aux + 5, ::-1, ::-1], 1, 2)

    return np.ascontiguousarray(planes, dtype=np.float32), transform


def encode_batch(
    boards: Sequence[chess.Board],
    input_format: InputFormat = InputFormat.INPUT_CLASSICAL_112_PLANE,
) -> tuple[np.ndarray, list[int]]:
    """Encode a sequence of boards into `(batch_planes, transforms)`."""
    n = len(boards)
    batch = np.empty((n, NUM_INPUT_PLANES, 8, 8), dtype=np.float32)
    transforms: list[int] = []
    for i, b in enumerate(boards):
        planes, tr = encode_board(b, input_format=input_format)
        batch[i] = planes
        transforms.append(tr)
    return batch, transforms
