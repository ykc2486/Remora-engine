// Hands out the moves of a position one by one, most promising first.
#pragma once

#include "history.h"
#include "movegen.h"

namespace remora {

// Captures and queen promotions are "noisy": searched by quiescence and never pruned as quiet.
inline bool is_noisy(const Position& pos, Move m) { return m.kind() == Move::PROMOTION || pos.is_capture(m); }

// Every square attacked by `c`.
Bitboard attacked_squares(const Position& pos, Color c);

class MovePicker {
   public:
    // Everything known here that helps to rank quiet moves.
    struct Hints {
        Move killer;                // quiet move that refuted a sibling; may be illegal here
        const PieceTo* replies[3];  // continuation history of the moves 1, 2 and 4 plies ago
        Bitboard attacked;          // squares the opponent attacks
    };

    // All legal moves, or without `hints` only the noisy ones that do not lose material.
    MovePicker(const Position& pos, const Histories& histories, Move hash_move, const Hints* hints)
        : pos_(pos), histories_(histories), hash_move_(hash_move), hints_(hints),
          stage_(hash_move ? HASH : GENERATE_NOISY) {}

    // No move once exhausted. With `skip_quiets`, the quiet moves still to come are left out, except
    // for safe checks.
    Move next(bool skip_quiets);

   private:
    enum Stage { HASH, GENERATE_NOISY, GOOD_NOISY, KILLER, GENERATE_QUIETS, QUIETS, BAD_NOISY, DONE };

    void score_noisy();
    void score_quiet();
    Move pick_best();

    const Position& pos_;
    const Histories& histories_;
    const Move hash_move_;
    const Hints* const hints_;
    int stage_;
    int index_ = 0;
    int bad_count_ = 0;  // noisy moves that lose material, kept at the front of list_
    MoveList list_;
    int score_[256];
};

}  // namespace remora
