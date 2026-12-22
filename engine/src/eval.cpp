// Bootstrap evaluation: tapered material and simple piece placement, computed from scratch.
#include "eval.h"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace remora {

namespace {

constexpr int PHASE[6] = {0, 1, 1, 2, 4, 0};
constexpr int MIDDLEGAME[6] = {85, 330, 345, 480, 1000, 0};
constexpr int ENDGAME[6] = {110, 290, 310, 530, 950, 0};

struct Placement {
    int mg[6][64];
    int eg[6][64];
};

// Squares are seen from White; `center` runs from 0 (corner) to 6 (d4, e4, d5, e5).
constexpr Placement make_placement() {
    Placement t{};
    for (Square s = 0; s < 64; ++s) {
        const int file = file_of(s), rank = rank_of(s);
        const int center = std::min(file, 7 - file) + std::min(rank, 7 - rank);
        const bool central_file = file == 3 || file == 4;
        const int mg[6] = {rank * 4 + (central_file ? 10 + rank * 4 : 0) - 10,
                           center * 10 - 35,
                           center * 5 - 12 - (rank == 0 ? 10 : 0),
                           (rank == 6 ? 25 : 0) + (central_file ? 8 : 0),
                           center * 2 - 5,
                           (rank == 0 ? 20 : -20 * rank) + (file <= 2 || file >= 6 ? 20 : -10)};
        const int eg[6] = {rank * rank * 4 - 15, center * 7 - 22,         center * 4 - 10,
                           rank == 6 ? 15 : 0,   center * 6 - 15,         center * 10 - 30};
        for (int pt = 0; pt < 6; ++pt) {
            t.mg[pt][s] = MIDDLEGAME[pt] + mg[pt];
            t.eg[pt][s] = ENDGAME[pt] + eg[pt];
        }
    }
    return t;
}
constexpr Placement PLACEMENT = make_placement();

}  // namespace

void Evaluator::reset(const Position&) {}
void Evaluator::push(const Position&, Move) {}
void Evaluator::push_null() {}
void Evaluator::pop() {}

int Evaluator::evaluate(const Position& pos) {
    int mg = 0, eg = 0, phase = 0;
    for (Color c : {WHITE, BLACK}) {
        const int sign = c == pos.side_to_move() ? 1 : -1;
        Bitboard pieces = pos.pieces(c);
        while (pieces) {
            const Square s = pop_lsb(pieces);
            const PieceType pt = type_of(pos.piece_on(s));
            const Square relative = c == WHITE ? s : s ^ 56;
            mg += sign * PLACEMENT.mg[pt][relative];
            eg += sign * PLACEMENT.eg[pt][relative];
            phase += PHASE[pt];
        }
        if (more_than_one(pos.pieces(c, BISHOP))) {
            mg += sign * 25;
            eg += sign * 45;
        }
    }
    phase = std::min(phase, 24);
    return std::clamp((mg * phase + eg * (24 - phase)) / 24 + 12, -MAX_EVAL, MAX_EVAL);
}

}  // namespace remora
