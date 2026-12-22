// Basic chess types shared by every module.
#pragma once

#include <bit>
#include <cstdint>
#include <string>

namespace remora {

using Bitboard = uint64_t;
using Key = uint64_t;
using Square = int;  // a1 = 0, h1 = 7, h8 = 63; -1 = none

constexpr Square NO_SQUARE = -1;

enum Color : uint8_t { WHITE, BLACK };
constexpr Color operator~(Color c) { return Color(c ^ 1); }

enum PieceType : uint8_t { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE_TYPE };

// Piece = color * 6 + type, so 0..11 also indexes tables directly.
using Piece = uint8_t;
constexpr Piece NO_PIECE = 12;
constexpr Piece make_piece(Color c, PieceType pt) { return Piece(c * 6 + pt); }
constexpr PieceType type_of(Piece p) { return p == NO_PIECE ? NO_PIECE_TYPE : PieceType(p % 6); }
constexpr Color color_of(Piece p) { return Color(p / 6); }

enum CastlingRight : uint8_t { WHITE_OO = 1, WHITE_OOO = 2, BLACK_OO = 4, BLACK_OOO = 8 };

constexpr int file_of(Square s) { return s & 7; }
constexpr int rank_of(Square s) { return s >> 3; }
constexpr Square make_square(int file, int rank) { return rank * 8 + file; }
constexpr int relative_rank(Color c, Square s) { return c == WHITE ? rank_of(s) : 7 - rank_of(s); }

constexpr Bitboard bb(Square s) { return 1ULL << s; }
constexpr int popcount(Bitboard b) { return std::popcount(b); }
constexpr Square lsb(Bitboard b) { return std::countr_zero(b); }
constexpr bool more_than_one(Bitboard b) { return (b & (b - 1)) != 0; }
inline Square pop_lsb(Bitboard& b) {
    const Square s = lsb(b);
    b &= b - 1;
    return s;
}

constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_H = FILE_A << 7;
constexpr Bitboard RANK_1 = 0xFFULL;
constexpr Bitboard DARK_SQUARES = 0xAA55AA55AA55AA55ULL;
constexpr Bitboard rank_bb(int rank) { return RANK_1 << (8 * rank); }

// 16 bits: from (0-5), to (6-11), promotion piece - KNIGHT (12-13), kind (14-15).
// Castling is the king's own move (e1g1).
class Move {
   public:
    enum Kind : uint8_t { NORMAL, PROMOTION, EN_PASSANT, CASTLING };

    constexpr Move() = default;
    constexpr Move(Square from, Square to, Kind kind = NORMAL, PieceType promo = KNIGHT)
        : data_(uint16_t(from | (to << 6) | ((promo - KNIGHT) << 12) | (kind << 14))) {}
    static constexpr Move from_raw(uint16_t raw) {
        Move m;
        m.data_ = raw;
        return m;
    }

    constexpr Square from() const { return data_ & 63; }
    constexpr Square to() const { return (data_ >> 6) & 63; }
    constexpr Kind kind() const { return Kind(data_ >> 14); }
    constexpr PieceType promotion() const {
        return kind() == PROMOTION ? PieceType(KNIGHT + ((data_ >> 12) & 3)) : NO_PIECE_TYPE;
    }
    constexpr int from_to() const { return data_ & 4095; }
    constexpr uint16_t raw() const { return data_; }
    constexpr explicit operator bool() const { return data_ != 0; }
    constexpr bool operator==(const Move&) const = default;

    std::string uci() const;

   private:
    uint16_t data_ = 0;
};

// Scores are centipawns for the side to move. Mate in n plies is MATE - n.
constexpr int MAX_PLY = 128;
constexpr int DRAW = 0;
constexpr int MATE = 32000;
constexpr int INFINITE_SCORE = 32001;
constexpr int NO_SCORE = 32002;
constexpr int MATE_IN_MAX = MATE - MAX_PLY;
constexpr int MAX_EVAL = 20000;  // |static evaluation| never exceeds this

constexpr bool is_mate_score(int s) { return s >= MATE_IN_MAX || s <= -MATE_IN_MAX; }

}  // namespace remora
