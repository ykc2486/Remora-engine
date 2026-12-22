// Fully legal move generation.
#pragma once

#include "position.h"

namespace remora {

struct MoveList {
    Move moves[256];
    int size = 0;

    void add(Move m) { moves[size++] = m; }
    const Move* begin() const { return moves; }
    const Move* end() const { return moves + size; }
    Move operator[](int i) const { return moves[i]; }
};

// NOISY: captures, en passant and queen promotions, except capturing underpromotions.
// QUIET: everything else, so NOISY and QUIET together are ALL without duplicates.
enum GenType { NOISY = 1, QUIET = 2, ALL = 3 };

// Appends legal moves to `list`.
void generate(const Position& pos, GenType type, MoveList& list);

uint64_t perft(const Position& pos, int depth);

}  // namespace remora
