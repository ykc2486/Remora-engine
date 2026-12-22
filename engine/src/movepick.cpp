#include "movepick.h"

#include <utility>

namespace remora {

namespace {
constexpr int VICTIM_VALUE[7] = {100, 320, 330, 500, 950, 0, 0};
constexpr int SKIPPABLE = 2 * HISTORY_LIMIT;  // safe checks and a few outstanding moves score higher
}

Bitboard attacked_squares(const Position& pos, Color c) {
    const Bitboard occ = pos.occupied(), pawns = pos.pieces(c, PAWN);
    const Bitboard sides = ((pawns & ~FILE_A) >> 1) | ((pawns & ~FILE_H) << 1);
    Bitboard attacked = c == WHITE ? sides << 8 : sides >> 8;
    Bitboard pieces = pos.pieces(c) & ~pawns;
    while (pieces) {
        const Square s = pop_lsb(pieces);
        attacked |= attacks(type_of(pos.piece_on(s)), s, occ);
    }
    return attacked;
}

void MovePicker::score_noisy() {
    for (int i = index_; i < list_.size; ++i) {
        const Move m = list_[i];
        const PieceType victim = pos_.captured_type(m);
        score_[i] = 16 * VICTIM_VALUE[victim] + (m.promotion() == QUEEN ? 16 * VICTIM_VALUE[QUEEN] : 0) +
                    histories_.capture[pos_.piece_on(m.from())][m.to()][victim];
    }
}

void MovePicker::score_quiet() {
    const Color us = pos_.side_to_move();
    const auto& quiet = histories_.quiet[us];
    // Squares from which each piece type would give check.
    const Square king = pos_.king_square(~us);
    const Bitboard occ = pos_.occupied();
    Bitboard checks[6] = {pawn_attacks(~us, king), knight_attacks(king), bishop_attacks(king, occ),
                          rook_attacks(king, occ), 0, 0};
    checks[QUEEN] = checks[BISHOP] | checks[ROOK];
    for (int i = index_; i < list_.size; ++i) {
        const Move m = list_[i];
        if (m.kind() == Move::PROMOTION) {  // underpromotions
            score_[i] = -8 * HISTORY_LIMIT;
            continue;
        }
        const Piece piece = pos_.piece_on(m.from());
        score_[i] = 2 * quiet[Histories::danger(hints_->attacked, m)][m.from_to()];
        for (const PieceTo* reply : hints_->replies) score_[i] += (*reply)[piece][m.to()];
        // Checks that lose nothing come first, so that pruning does not hide a mate.
        if (checks[type_of(piece)] & bb(m.to())) score_[i] += (pos_.see_ge(m, 0) ? 8 : 1) * HISTORY_LIMIT;
    }
}

// Selection sort step: pruning usually ends the loop long before the list is exhausted.
Move MovePicker::pick_best() {
    int best = index_;
    for (int i = index_ + 1; i < list_.size; ++i)
        if (score_[i] > score_[best]) best = i;
    std::swap(list_.moves[index_], list_.moves[best]);
    std::swap(score_[index_], score_[best]);
    return list_[index_++];
}

Move MovePicker::next(bool skip_quiets) {
    switch (stage_) {
        case HASH:
            stage_ = GENERATE_NOISY;
            return hash_move_;

        case GENERATE_NOISY:
            generate(pos_, NOISY, list_);
            score_noisy();
            stage_ = GOOD_NOISY;
            [[fallthrough]];

        case GOOD_NOISY:
            while (index_ < list_.size) {
                const Move m = pick_best();
                if (m == hash_move_) continue;
                if (pos_.see_ge(m, 0)) return m;
                list_.moves[bad_count_++] = m;
            }
            if (!hints_) {
                stage_ = DONE;
                return Move();
            }
            stage_ = KILLER;
            [[fallthrough]];

        case KILLER: {
            stage_ = GENERATE_QUIETS;
            const Move killer = hints_->killer;
            if (!skip_quiets && killer && killer != hash_move_ && !is_noisy(pos_, killer) &&
                pos_.is_legal(killer))
                return killer;
            [[fallthrough]];
        }

        case GENERATE_QUIETS:
            if (!skip_quiets) {
                generate(pos_, QUIET, list_);
                score_quiet();
            }
            stage_ = QUIETS;
            [[fallthrough]];

        case QUIETS:
            while (index_ < list_.size) {
                const Move m = pick_best();
                if (skip_quiets && score_[index_ - 1] < SKIPPABLE) break;
                if (m != hash_move_ && m != hints_->killer) return m;
            }
            index_ = 0;
            stage_ = BAD_NOISY;
            [[fallthrough]];

        case BAD_NOISY:
            if (index_ < bad_count_) return list_[index_++];
            stage_ = DONE;
            [[fallthrough]];

        default:
            return Move();
    }
}

}  // namespace remora
