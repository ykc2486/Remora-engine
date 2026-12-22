// A chess position. Copy it to undo: search keeps one Position per ply.
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "bitboard.h"
#include "types.h"

namespace remora {

class Position {
   public:
    static Position startpos();
    // Rejects malformed or illegal positions instead of crashing later.
    static std::optional<Position> from_fen(std::string_view fen);
    std::string fen() const;

    Color side_to_move() const { return side_; }
    Bitboard occupied() const { return by_color_[WHITE] | by_color_[BLACK]; }
    Bitboard pieces(Color c) const { return by_color_[c]; }
    Bitboard pieces(PieceType pt) const { return by_type_[pt]; }
    Bitboard pieces(PieceType a, PieceType b) const { return by_type_[a] | by_type_[b]; }
    Bitboard pieces(Color c, PieceType pt) const { return by_color_[c] & by_type_[pt]; }
    Piece piece_on(Square s) const { return board_[s]; }
    Square king_square(Color c) const { return lsb(pieces(c, KING)); }
    uint8_t castling_rights() const { return castling_; }
    // Set only when an en passant capture is legal, so equal keys mean a true repetition.
    Square ep_square() const { return ep_; }
    int rule50() const { return rule50_; }
    int fullmove() const { return fullmove_; }

    Key key() const { return key_; }
    Key pawn_key() const { return pawn_key_; }
    Key nonpawn_key(Color c) const { return nonpawn_key_[c]; }

    // Enemy pieces checking the side to move, and its own pieces pinned to its king.
    Bitboard checkers() const { return checkers_; }
    Bitboard pinned() const { return pinned_; }
    bool in_check() const { return checkers_ != 0; }

    Bitboard attackers_to(Square s, Bitboard occ) const;
    bool attacked_by(Color c, Square s, Bitboard occ) const;

    // True if `m` is legal here, for any 16-bit value (such as a hash move).
    bool is_legal(Move m) const;
    // True for captures, including en passant.
    bool is_capture(Move m) const {
        return m.kind() == Move::EN_PASSANT ||
               (m.kind() != Move::CASTLING && board_[m.to()] != NO_PIECE);
    }
    // Type of the piece captured by `m`, or NO_PIECE_TYPE.
    PieceType captured_type(Move m) const {
        if (m.kind() == Move::EN_PASSANT) return PAWN;
        return m.kind() == Move::CASTLING ? NO_PIECE_TYPE : type_of(board_[m.to()]);
    }
    bool gives_check(Move m) const;
    // Static exchange evaluation: does `m` gain at least `threshold` centipawns?
    bool see_ge(Move m, int threshold) const;
    bool ep_capture_is_legal(Color us, Square from, Square ep) const;
    bool castling_is_legal(Square from, Square to) const;

    // Neither side can ever checkmate.
    bool insufficient_material() const;
    bool has_non_pawn_material(Color c) const {
        return (by_color_[c] & ~by_type_[PAWN] & ~by_type_[KING]) != 0;
    }

    // How key() changes when `p` moves between two squares and nothing else happens.
    static Key move_key(Piece p, Square a, Square b);

    void make_move(Move m);  // `m` must be legal
    void make_null_move();   // not while in check

   private:
    void put(Piece p, Square s);
    void remove(Square s);
    void update_check_info();

    Bitboard by_type_[6] = {};
    Bitboard by_color_[2] = {};
    Bitboard checkers_ = 0;
    Bitboard pinned_ = 0;
    Key key_ = 0;
    Key pawn_key_ = 0;
    Key nonpawn_key_[2] = {};
    Piece board_[64];
    Color side_ = WHITE;
    uint8_t castling_ = 0;
    int8_t ep_ = NO_SQUARE;
    int16_t rule50_ = 0;
    int16_t fullmove_ = 1;
};

}  // namespace remora
