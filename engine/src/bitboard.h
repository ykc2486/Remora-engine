// Attack tables. They are filled before main() starts.
#pragma once

#include "types.h"

#if !defined(REMORA_NO_PEXT) && (defined(__BMI2__) || (defined(_MSC_VER) && defined(__AVX2__)))
#define REMORA_PEXT
#include <immintrin.h>
#endif

namespace remora {

struct Slider {
    Bitboard mask;
    Bitboard* attacks;
#ifndef REMORA_PEXT
    Bitboard magic;
    int shift;
#endif
    size_t index(Bitboard occupied) const {
#ifdef REMORA_PEXT
        return _pext_u64(occupied, mask);
#else
        return size_t(((occupied & mask) * magic) >> shift);
#endif
    }
};

namespace tables {
extern Slider bishop[64];
extern Slider rook[64];
extern Bitboard knight[64];
extern Bitboard king[64];
extern Bitboard pawn[2][64];
extern Bitboard between[64][64];
extern Bitboard line[64][64];
}  // namespace tables

inline Bitboard bishop_attacks(Square s, Bitboard occ) {
    return tables::bishop[s].attacks[tables::bishop[s].index(occ)];
}
inline Bitboard rook_attacks(Square s, Bitboard occ) {
    return tables::rook[s].attacks[tables::rook[s].index(occ)];
}
inline Bitboard knight_attacks(Square s) { return tables::knight[s]; }
inline Bitboard king_attacks(Square s) { return tables::king[s]; }
// Squares attacked by a pawn of colour `c` standing on `s`.
inline Bitboard pawn_attacks(Color c, Square s) { return tables::pawn[c][s]; }
// Squares strictly between two aligned squares, else 0.
inline Bitboard between(Square a, Square b) { return tables::between[a][b]; }
// The whole rank, file or diagonal through two aligned squares, else 0.
inline Bitboard line(Square a, Square b) { return tables::line[a][b]; }

// Attacks of a non-pawn piece.
inline Bitboard attacks(PieceType pt, Square s, Bitboard occ) {
    switch (pt) {
        case KNIGHT: return knight_attacks(s);
        case BISHOP: return bishop_attacks(s, occ);
        case ROOK: return rook_attacks(s, occ);
        case QUEEN: return bishop_attacks(s, occ) | rook_attacks(s, occ);
        case KING: return king_attacks(s);
        default: return 0;
    }
}

}  // namespace remora
