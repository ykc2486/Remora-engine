// Statistics gathered while searching: which moves tend to work, and how wrong the evaluation tends to be.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "position.h"

namespace remora {

constexpr int HISTORY_LIMIT = 16384;

// Moves `entry` towards +-LIMIT; the closer it already is, the smaller the step.
template <int LIMIT = HISTORY_LIMIT>
void reinforce(int16_t& entry, int bonus) {
    entry = int16_t(entry + bonus - entry * std::abs(bonus) / LIMIT);
}

using PieceTo = int16_t[12][64];

struct Histories {
    static constexpr int NO_MOVE = 12 * 64;  // row used when there is no previous move
    static constexpr int CORRECTION_LIMIT = 1024;
    static constexpr size_t CORRECTION_SIZE = 16384;

    int16_t quiet[2][4][4096];           // side, does the move leave or enter an attacked square, from-to
    int16_t capture[12][64][7];          // piece, target, victim
    PieceTo continuation[NO_MOVE + 1];   // an earlier move's piece and target, then this move's
    int16_t pawn_correction[2][CORRECTION_SIZE];
    int16_t nonpawn_correction[2][2][CORRECTION_SIZE];  // side to move, whose pieces
    PieceTo line_correction[NO_MOVE];                   // the last two moves, like continuation

    Histories() { clear(); }
    void clear() { std::memset(static_cast<void*>(this), 0, sizeof(*this)); }

    static int row(Piece piece, Square to) { return piece * 64 + to; }

    static int danger(Bitboard attacked, Move m) {
        return int((attacked >> m.from()) & 1) * 2 + int((attacked >> m.to()) & 1);
    }

    // Average error of the static evaluation in similar positions, in centipawns.
    // `line` is the entry for the last two moves, or null.
    int correction(const Position& pos, const int16_t* line) const {
        const Color us = pos.side_to_move();
        const int sum = pawn_correction[us][pos.pawn_key() % CORRECTION_SIZE] +
                        nonpawn_correction[us][WHITE][pos.nonpawn_key(WHITE) % CORRECTION_SIZE] +
                        nonpawn_correction[us][BLACK][pos.nonpawn_key(BLACK) % CORRECTION_SIZE] +
                        (line ? *line : 0);
        return sum / 16;
    }

    void learn_correction(const Position& pos, int16_t* line, int error, int depth) {
        const Color us = pos.side_to_move();
        const int bonus = std::clamp(error * depth / 8, -CORRECTION_LIMIT / 4, CORRECTION_LIMIT / 4);
        reinforce<CORRECTION_LIMIT>(pawn_correction[us][pos.pawn_key() % CORRECTION_SIZE], bonus);
        for (Color c : {WHITE, BLACK}) {
            const size_t slot = pos.nonpawn_key(c) % CORRECTION_SIZE;
            reinforce<CORRECTION_LIMIT>(nonpawn_correction[us][c][slot], bonus);
        }
        if (line) reinforce<CORRECTION_LIMIT>(*line, bonus);
    }
};

}  // namespace remora
