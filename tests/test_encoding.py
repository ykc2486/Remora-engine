"""Black-box unit tests for 112-plane board encoding, canonicalization, and 1858 policy mapping."""

from __future__ import annotations

import chess
import numpy as np
import pytest

from draw_chess.encoding import (
    FLIP_HORIZONTAL,
    FLIP_VERTICAL,
    MOVE_STRS,
    MOVE_TO_INDEX,
    NO_TRANSFORM,
    NUM_INPUT_PLANES,
    POLICY_SIZE,
    InputFormat,
    choose_transform,
    encode_batch,
    encode_board,
    move_to_policy_index,
)
from conftest import invert_board_colors


class TestPolicyMapping:
    def test_move_table_size_and_uniqueness(self) -> None:
        assert len(MOVE_STRS) == POLICY_SIZE == 1858
        assert len(MOVE_TO_INDEX) == POLICY_SIZE

    @pytest.mark.parametrize(
        ("fen", "uci", "expected_key"),
        [
            # White castling
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", "e1g1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", "e1c1"),
            # Black castling (mirrored to White perspective -> e1g1 / e1c1)
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8", "e1g1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8", "e1c1"),
        ],
    )
    def test_standard_castling_mapping(self, fen: str, uci: str, expected_key: str) -> None:
        board = chess.Board(fen)
        move = chess.Move.from_uci(uci)
        assert move in board.legal_moves
        assert board.is_castling(move)
        idx = move_to_policy_index(board, move, transform=NO_TRANSFORM)
        assert idx == MOVE_TO_INDEX[expected_key]

    @pytest.mark.parametrize(
        ("fen", "uci", "expected_key"),
        [
            # Chess960 / FRC castling (king captures rook square -> normalized to e1g1 / e1c1)
            ("r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1", "e1h1", "e1g1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1", "e1a1", "e1c1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b HAha - 0 1", "e8h8", "e1g1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b HAha - 0 1", "e8a8", "e1c1"),
        ],
    )
    def test_chess960_castling_mapping(self, fen: str, uci: str, expected_key: str) -> None:
        board = chess.Board(fen, chess960=True)
        move = chess.Move.from_uci(uci)
        assert move in board.legal_moves
        assert board.is_castling(move)
        idx = move_to_policy_index(board, move, transform=NO_TRANSFORM)
        assert idx == MOVE_TO_INDEX[expected_key]

    @pytest.mark.parametrize(
        ("fen", "uci", "expected_key", "expected_range"),
        [
            # White promotions: q/r/b in 1792..1857, knight in 0..1791
            ("7k/4P3/8/8/8/8/8/7K w - - 0 1", "e7e8q", "e7e8q", range(1792, 1858)),
            ("7k/4P3/8/8/8/8/8/7K w - - 0 1", "e7e8r", "e7e8r", range(1792, 1858)),
            ("7k/4P3/8/8/8/8/8/7K w - - 0 1", "e7e8b", "e7e8b", range(1792, 1858)),
            ("7k/4P3/8/8/8/8/8/7K w - - 0 1", "e7e8n", "e7e8", range(0, 1792)),
            # Capture promotion on a-file
            ("1n5k/P7/8/8/8/8/8/7K w - - 0 1", "a7b8q", "a7b8q", range(1792, 1858)),
            ("1n5k/P7/8/8/8/8/8/7K w - - 0 1", "a7b8n", "a7b8", range(0, 1792)),
            # Black promotions (mirrored to rank 7 -> rank 8)
            ("7k/8/8/8/8/8/p7/1N5K b - - 0 1", "a2b1q", "a7b8q", range(1792, 1858)),
            ("7k/8/8/8/8/8/p7/1N5K b - - 0 1", "a2b1r", "a7b8r", range(1792, 1858)),
            ("7k/8/8/8/8/8/p7/1N5K b - - 0 1", "a2b1b", "a7b8b", range(1792, 1858)),
            ("7k/8/8/8/8/8/p7/1N5K b - - 0 1", "a2b1n", "a7b8", range(0, 1792)),
        ],
    )
    def test_promotion_mapping(
        self, fen: str, uci: str, expected_key: str, expected_range: range
    ) -> None:
        board = chess.Board(fen)
        move = chess.Move.from_uci(uci)
        assert move in board.legal_moves
        idx = move_to_policy_index(board, move, transform=NO_TRANSFORM)
        assert idx == MOVE_TO_INDEX[expected_key]
        assert idx in expected_range

    @pytest.mark.parametrize(
        ("fen", "uci", "expected_key"),
        [
            # White en passant: e5xd6
            ("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3", "e5d6", "e5d6"),
            # Black en passant: d4xe3 -> mirrored to d5xe6
            ("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3", "d4e3", "d5e6"),
        ],
    )
    def test_en_passant_mapping(self, fen: str, uci: str, expected_key: str) -> None:
        board = chess.Board(fen)
        move = chess.Move.from_uci(uci)
        assert move in board.legal_moves
        assert board.is_en_passant(move)
        idx = move_to_policy_index(board, move, transform=NO_TRANSFORM)
        assert idx == MOVE_TO_INDEX[expected_key]

    def test_all_legal_moves_map_cleanly_in_varied_positions(self) -> None:
        fens = [
            chess.STARTING_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/P1P5/8/8/8/8/1p1p4/4K2k w - - 0 1",
            "8/P1P5/8/8/8/8/1p1p4/4K2k b - - 0 1",
        ]
        for fen in fens:
            board = chess.Board(fen)
            tr = choose_transform(board)
            indices = [move_to_policy_index(board, mv, transform=tr) for mv in board.legal_moves]
            assert len(indices) == len(set(indices))
            assert all(0 <= idx < POLICY_SIZE for idx in indices)


class TestEncodingSymmetryAndPlanes:
    @pytest.mark.parametrize(
        "input_format",
        [
            InputFormat.INPUT_CLASSICAL_112_PLANE,
            InputFormat.INPUT_112_WITH_CASTLING_PLANE,
            InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES,
        ],
    )
    def test_black_perspective_color_flip_symmetry(self, input_format: InputFormat) -> None:
        # Asymmetric tactical position with castling rights, EP, and non-zero halfmove clock
        white_board = chess.Board(
            "r3k2r/pp1pqppp/2n1bn2/2p1p3/4P3/2N1BN2/PPP1QPPP/R3K2R w KQkq - 5 10"
        )
        black_board = invert_board_colors(white_board)

        p_w, tr_w = encode_board(white_board, input_format=input_format)
        p_b, tr_b = encode_board(black_board, input_format=input_format)

        assert p_w.shape == (NUM_INPUT_PLANES, 8, 8)
        assert p_w.dtype == np.float32
        assert tr_w == tr_b == NO_TRANSFORM

        # Feature planes 0..107 and 109..111 must match identically after perspective flip
        np.testing.assert_array_equal(p_w[:108], p_b[:108])
        np.testing.assert_array_equal(p_w[109:], p_b[109:])

        # Plane 108: side-to-move flag in non-canonical formats; 0 (no EP) in canonical
        if input_format < InputFormat.INPUT_112_WITH_CANONICALIZATION:
            assert np.all(p_w[108] == 0.0)
            assert np.all(p_b[108] == 1.0)
        else:
            np.testing.assert_array_equal(p_w[108], p_b[108])

        # Every legal move on white_board matches its rank-mirrored move on black_board
        for mv_w in white_board.legal_moves:
            mv_b = chess.Move(mv_w.from_square ^ 56, mv_w.to_square ^ 56, mv_w.promotion)
            assert mv_b in black_board.legal_moves
            idx_w = move_to_policy_index(white_board, mv_w, transform=tr_w)
            idx_b = move_to_policy_index(black_board, mv_b, transform=tr_b)
            assert idx_w == idx_b

    def test_black_perspective_history_symmetry(self) -> None:
        w_board = chess.Board()
        b_board = chess.Board()
        for uci_w in ("e2e4", "e7e5", "g1f3", "b8c6"):
            mv_w = chess.Move.from_uci(uci_w)
            mv_b = chess.Move(mv_w.from_square ^ 56, mv_w.to_square ^ 56, mv_w.promotion)
            w_board.push(mv_w)
            # Build mirrored sequence only up to the same turn structure:
            # Instead, push mirrored moves starting from inverted startpos (Black to move)
        b_board = invert_board_colors(chess.Board())
        for uci_w in ("e2e4", "e7e5", "g1f3", "b8c6"):
            mv_w = chess.Move.from_uci(uci_w)
            mv_b = chess.Move(mv_w.from_square ^ 56, mv_w.to_square ^ 56, mv_w.promotion)
            b_board.push(mv_b)

        p_w, _ = encode_board(w_board, InputFormat.INPUT_CLASSICAL_112_PLANE)
        p_b, _ = encode_board(b_board, InputFormat.INPUT_CLASSICAL_112_PLANE)
        np.testing.assert_array_equal(p_w[:108], p_b[:108])
        np.testing.assert_array_equal(p_w[109:], p_b[109:])

    def test_halfmove_clock_plane_classical_vs_hectoplies(self) -> None:
        board = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 42 50")
        p_cls, _ = encode_board(board, InputFormat.INPUT_CLASSICAL_112_PLANE)
        p_hec, _ = encode_board(board, InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES)

        assert np.allclose(p_cls[109], 42.0)
        assert np.allclose(p_hec[109], 0.42, atol=1e-6)
        assert np.all(p_cls[111] == 1.0)
        assert np.all(p_hec[111] == 1.0)

    def test_canonical_horizontal_flip_when_no_castling_and_king_on_ad_vs_eh(self) -> None:
        # King on c1 (file c in a-d) vs mirrored king on f1 (file f in e-h), no castling rights
        board_ad = chess.Board("6k1/5ppp/8/8/8/8/1PP5/2K5 w - - 0 1")
        board_eh = chess.Board("1k6/ppp5/8/8/8/8/5PP1/5K2 w - - 0 1")

        p_ad, tr_ad = encode_board(board_ad, InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES)
        p_eh, tr_eh = encode_board(board_eh, InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES)

        assert tr_ad == FLIP_HORIZONTAL
        assert tr_eh == NO_TRANSFORM
        np.testing.assert_array_equal(p_ad, p_eh)

        # Verify move_to_policy_index also maps horizontally mirrored moves identically
        mv_ad = chess.Move.from_uci("c1d1")
        mv_eh = chess.Move.from_uci("f1e1")
        assert move_to_policy_index(board_ad, mv_ad, tr_ad) == move_to_policy_index(
            board_eh, mv_eh, tr_eh
        )

    def test_canonical_does_not_flip_when_castling_rights_exist(self) -> None:
        # White king on e1 with castling rights vs Black king on d8? Wait: put king on d1 with
        # Black still having castling rights -> board.castling_rights != 0 so no transform.
        board = chess.Board("r3k2r/8/8/8/8/8/8/3K4 w kq - 0 1")
        assert choose_transform(board) == NO_TRANSFORM
        _, tr = encode_board(board, InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES)
        assert tr == NO_TRANSFORM

    def test_canonical_pawnless_vertical_flip(self) -> None:
        # White king on f7 (rank 6 -> FLIP_VERTICAL), no pawns, no castling
        board_top = chess.Board("8/5K2/8/8/8/8/3k4/8 w - - 0 1")
        board_bot = chess.Board("8/3k4/8/8/8/8/5K2/8 w - - 0 1")

        p_top, tr_top = encode_board(board_top, InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES)
        p_bot, tr_bot = encode_board(board_bot, InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES)

        assert tr_top & FLIP_VERTICAL
        assert not (tr_bot & FLIP_VERTICAL)
        np.testing.assert_array_equal(p_top, p_bot)

    def test_canonical_ep_plane_108_and_horizontal_flip(self) -> None:
        # White king on c1 (triggers FLIP_HORIZONTAL), legal EP on d6 (file 3 -> flipped to file 4 = e)
        board = chess.Board("6k1/8/8/3pP3/8/8/8/2K5 w - d6 0 1")
        planes, tr = encode_board(board, InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES)
        assert tr == FLIP_HORIZONTAL
        # EP bitmask is placed on rank 7 (row 7) and horizontally flipped: file 3 -> file 4
        expected_ep = np.zeros((8, 8), dtype=np.float32)
        expected_ep[7, 4] = 1.0
        np.testing.assert_array_equal(planes[108], expected_ep)

        # In classical format, plane 108 is 0 for White regardless of EP
        planes_cls, _ = encode_board(board, InputFormat.INPUT_CLASSICAL_112_PLANE)
        assert np.all(planes_cls[108] == 0.0)

    def test_canonical_stop_early_on_castling_change_and_ep(self) -> None:
        # Play e2e4 (legal EP? Not unless enemy pawn adjacent), better:
        # Set up board where White had castling rights before Ke1-e2, then moved Ke2-e1 (lost castling)
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        board.push_uci("e1e2")  # loses White castling rights
        board.push_uci("a8a7")  # loses Black a8 castling right

        # At t=0: board.castling_rights == KINGSIDE_BLACK (h8).
        # At t=1 (before a8a7): castling_rights was Black kq -> differs -> canonical stops early!
        p_canon, _ = encode_board(board, InputFormat.INPUT_112_WITH_CANONICALIZATION_HECTOPLIES)
        assert np.all(p_canon[13:26] == 0.0)  # t=1 frame zeroed due to stop_early

        # Classical format keeps full history
        p_cls, _ = encode_board(board, InputFormat.INPUT_CLASSICAL_112_PLANE)
        assert np.any(p_cls[13:26] != 0.0)

    def test_encode_batch_and_non_mutation(self) -> None:
        b1 = chess.Board()
        b1.push_uci("e2e4")
        b1.push_uci("c7c5")
        stack_before = list(b1.move_stack)
        fen_before = b1.fen()

        b2 = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 4 12")
        batch, transforms = encode_batch([b1, b2], InputFormat.INPUT_CLASSICAL_112_PLANE)

        assert batch.shape == (2, NUM_INPUT_PLANES, 8, 8)
        assert batch.dtype == np.float32
        assert transforms == [NO_TRANSFORM, NO_TRANSFORM]
        assert b1.move_stack == stack_before
        assert b1.fen() == fen_before
        p1, _ = encode_board(b1, InputFormat.INPUT_CLASSICAL_112_PLANE)
        p2, _ = encode_board(b2, InputFormat.INPUT_CLASSICAL_112_PLANE)
        np.testing.assert_array_equal(batch[0], p1)
        np.testing.assert_array_equal(batch[1], p2)
