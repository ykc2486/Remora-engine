#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <string>
#include <vector>

namespace draw_chess {

using Bitboard = uint64_t;

enum Color : int {
    WHITE = 0,
    BLACK = 1,
    NO_COLOR = 2,
};

enum PieceType : int {
    PAWN = 0,
    KNIGHT = 1,
    BISHOP = 2,
    ROOK = 3,
    QUEEN = 4,
    KING = 5,
    NO_PIECE = 6,
};

constexpr int CR_WK = 1 << 0;
constexpr int CR_WQ = 1 << 1;
constexpr int CR_BK = 1 << 2;
constexpr int CR_BQ = 1 << 3;

constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_B = 0x0202020202020202ULL;
constexpr Bitboard FILE_G = 0x4040404040404040ULL;
constexpr Bitboard FILE_H = 0x8080808080808080ULL;
constexpr Bitboard RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard RANK_2 = 0x000000000000FF00ULL;
constexpr Bitboard RANK_3 = 0x0000000000FF0000ULL;
constexpr Bitboard RANK_4 = 0x00000000FF000000ULL;
constexpr Bitboard RANK_5 = 0x000000FF00000000ULL;
constexpr Bitboard RANK_6 = 0x0000FF0000000000ULL;
constexpr Bitboard RANK_7 = 0x00FF000000000000ULL;
constexpr Bitboard RANK_8 = 0xFF00000000000000ULL;
constexpr Bitboard DARK_SQUARES  = 0xAA55AA55AA55AA55ULL;
constexpr Bitboard LIGHT_SQUARES = 0x55AA55AA55AA55AAULL;

// Compact move encoding:
//   bits 0..5:   from square (0..63)
//   bits 6..11:  to square (0..63)
//   bits 12..14: promotion PieceType (0..5 if promo, 6 = NO_PIECE)
//   bits 15..16: flags (0=normal, 1=ep, 2=castle)
struct Move {
    uint32_t data = 0;

    constexpr Move() = default;
    constexpr explicit Move(uint32_t d) : data(d) {}
    constexpr Move(int from, int to, int promo = NO_PIECE, int flags = 0)
        : data(static_cast<uint32_t>(from) |
               (static_cast<uint32_t>(to) << 6) |
               (static_cast<uint32_t>(promo) << 12) |
               (static_cast<uint32_t>(flags) << 15)) {}

    constexpr int from() const { return static_cast<int>(data & 0x3F); }
    constexpr int to() const { return static_cast<int>((data >> 6) & 0x3F); }
    constexpr int promo() const { return static_cast<int>((data >> 12) & 0x7); }
    constexpr int flags() const { return static_cast<int>((data >> 15) & 0x3); }
    constexpr bool is_ep() const { return flags() == 1; }
    constexpr bool is_castle() const { return flags() == 2; }
    constexpr bool is_promo() const { return promo() != NO_PIECE; }
    constexpr bool is_null() const { return data == 0; }

    constexpr bool operator==(const Move& o) const { return data == o.data; }
    constexpr bool operator!=(const Move& o) const { return data != o.data; }

    std::string to_uci() const;
};

constexpr Move NULL_MOVE{0};

constexpr int pop_lsb(Bitboard& b) {
    int sq = std::countr_zero(b);
    b &= b - 1;
    return sq;
}

constexpr int popcount(Bitboard b) {
    return std::popcount(b);
}

constexpr int lsb(Bitboard b) {
    return std::countr_zero(b);
}

struct StateSnapshot {
    std::array<std::array<Bitboard, 6>, 2> bb{};
    int side_to_move = WHITE;
    int castling_rights = 0;
    int ep_square = -1;
    int halfmove_clock = 0;
    int fullmove_number = 1;
    int captured_piece = NO_PIECE;
    uint64_t hash = 0;        // Full hash (board + side + castling + raw_ep/legal_ep)
    uint64_t rep_hash = 0;    // Repetition key (board + side + castling + legal_ep)
    Move last_move = NULL_MOVE;
};

class Board {
public:
    Board();

    void set_startpos();
    bool set_fen(const std::string& fen);
    std::string to_fen() const;

    void push(Move m);
    void pop();
    bool push_uci(const std::string& uci);
    Move parse_uci(const std::string& uci) const;

    void generate_legal_moves(std::vector<Move>& out) const;
    void generate_pseudo_legal_moves(std::vector<Move>& out) const;

    bool is_square_attacked(int sq, int by_color) const;
    bool is_check() const;
    bool gives_check(Move m) const;
    bool is_capture(Move m) const;
    bool is_en_passant_legal() const;

    bool is_checkmate() const;
    bool is_stalemate() const;
    bool is_insufficient_material() const;
    bool is_fifty_moves() const;
    bool is_repetition(int count) const;
    bool is_repetition_at(size_t hist_idx, int count) const;

    int turn() const { return side_to_move_; }
    int castling_rights() const { return castling_rights_; }
    bool has_qs_castling(int color) const {
        return (castling_rights_ & (color == WHITE ? CR_WQ : CR_BQ)) != 0;
    }
    bool has_ks_castling(int color) const {
        return (castling_rights_ & (color == WHITE ? CR_WK : CR_BK)) != 0;
    }
    int ep_square() const { return ep_square_; }
    int halfmove_clock() const { return halfmove_clock_; }
    int fullmove_number() const { return fullmove_number_; }
    int king_square(int color) const {
        Bitboard k = bb_[color][KING];
        return k ? lsb(k) : -1;
    }
    Bitboard pieces(int color, int pt) const { return bb_[color][pt]; }
    Bitboard occupancy(int color) const { return occ_[color]; }
    Bitboard occupancy_all() const { return occ_all_; }
    int piece_type_at(int sq) const { return piece_on_[sq]; }
    int color_at(int sq) const { return color_on_[sq]; }
    int piece_count() const { return popcount(occ_all_); }
    double material_diff_our(bool root_is_white) const;
    int mvv_lva_score(Move m) const;

    uint64_t hash() const { return hash_; }
    uint64_t rep_hash() const { return rep_hash_; }
    uint64_t tt_key() const;

    size_t history_size() const { return history_.size(); }
    const StateSnapshot& history_at(size_t idx) const { return history_[idx]; }

    uint64_t perft(int depth);

private:
    std::array<std::array<Bitboard, 6>, 2> bb_{};
    std::array<Bitboard, 2> occ_{};
    Bitboard occ_all_ = 0;
    std::array<int, 64> piece_on_{};
    std::array<int, 64> color_on_{};

    int side_to_move_ = WHITE;
    int castling_rights_ = 0;
    int ep_square_ = -1;
    int halfmove_clock_ = 0;
    int fullmove_number_ = 1;

    uint64_t hash_ = 0;
    uint64_t rep_hash_ = 0;

    std::vector<StateSnapshot> history_;

    void clear_board();
    void put_piece(int color, int pt, int sq);
    void remove_piece(int color, int pt, int sq);
    void rebuild_occ();
    void recompute_hashes();
    bool has_legal_ep_capture(int color, int ep_sq) const;
    StateSnapshot make_snapshot(int captured, Move last_move) const;
    void make_move_unchecked(Move m, int& captured);
    void unmake_move_unchecked(const StateSnapshot& prev);
};

// Precomputed attack tables initialized automatically.
void init_attack_tables();
Bitboard bishop_attacks(int sq, Bitboard occ);
Bitboard rook_attacks(int sq, Bitboard occ);
Bitboard knight_attacks(int sq);
Bitboard king_attacks(int sq);
Bitboard pawn_attacks(int color, int sq);

}  // namespace draw_chess
