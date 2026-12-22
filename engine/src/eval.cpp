// The incremental network evaluation, and the handcrafted one used while there is no network.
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

// Tapered material and simple piece placement, computed from scratch.
int handcrafted(const Position& pos) {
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

}  // namespace

Evaluator::Evaluator(const Network* network) : network_(network) {
    if (!network_) return;
    const size_t blocks = size_t(network_->blocks()), views = size_t(network_->view_count());
    entries_.resize(STACK_SIZE);
    accumulators_.resize(STACK_SIZE * 2 * blocks);
    cached_pieces_.resize(views * 2);  // no pieces yet
    for (size_t i = 0; i < views * 2; ++i)
        cached_accumulators_.insert(cached_accumulators_.end(), network_->feature_bias().begin(),
                                    network_->feature_bias().end());
    reset(Position::startpos());
}

void Evaluator::reset(const Position& root) {
    if (!network_) return;
    ply_ = 0;
    for (Color c : {WHITE, BLACK}) {
        entries_[0].view[c] = uint8_t(network_->view(c, root.king_square(c)));
        refresh(0, c, root);
    }
}

void Evaluator::push(const Position& before, Move m) {
    if (!network_) return;
    const int parent = entry_at_[size_t(ply_)];
    entry_at_[size_t(++ply_)] = uint8_t(parent + 1);
    Entry& entry = entries_[size_t(parent + 1)];
    entry.view[WHITE] = entries_[size_t(parent)].view[WHITE];
    entry.view[BLACK] = entries_[size_t(parent)].view[BLACK];
    entry.computed[WHITE] = entry.computed[BLACK] = false;

    const Color us = before.side_to_move();
    const Square from = m.from(), to = m.to();
    const Piece piece = before.piece_on(from);
    entry.removed[0] = {piece, uint8_t(from)};
    entry.added[0] = {m.kind() == Move::PROMOTION ? make_piece(us, m.promotion()) : piece, uint8_t(to)};
    entry.added_count = entry.removed_count = 1;
    if (m.kind() == Move::CASTLING) {
        const Piece rook = make_piece(us, ROOK);
        entry.removed[1] = {rook, uint8_t(to > from ? to + 1 : to - 2)};
        entry.added[1] = {rook, uint8_t((from + to) / 2)};
        entry.added_count = entry.removed_count = 2;
    } else {
        const Square victim = m.kind() == Move::EN_PASSANT ? to ^ 8 : to;
        if (before.piece_on(victim) != NO_PIECE) {
            entry.removed[1] = {before.piece_on(victim), uint8_t(victim)};
            entry.removed_count = 2;
        }
    }
    if (type_of(piece) == KING) entry.view[us] = uint8_t(network_->view(us, to));
}

void Evaluator::push_null() {
    if (!network_) return;
    ++ply_;
    entry_at_[size_t(ply_)] = entry_at_[size_t(ply_ - 1)];
}

void Evaluator::pop() {
    if (network_) --ply_;
}

int Evaluator::evaluate(const Position& pos) {
    if (!network_) return handcrafted(pos);
    const int entry = entry_at_[size_t(ply_)];
    for (Color c : {WHITE, BLACK})
        if (!entries_[size_t(entry)].computed[c]) compute(entry, c, pos);
    const Color us = pos.side_to_move();
    const int64_t score =
        network_->output(accumulator(entry, us), accumulator(entry, ~us), popcount(pos.occupied()));
    return int(std::clamp<int64_t>(score, -MAX_EVAL, MAX_EVAL));
}

// Follows the moves since the last computed entry, unless the perspective's king changed its view on the way.
void Evaluator::compute(int entry, Color perspective, const Position& pos) {
    int first = entry;
    while (!entries_[size_t(first)].computed[perspective]) {
        if (entries_[size_t(first)].view[perspective] != entries_[size_t(first - 1)].view[perspective])
            return refresh(entry, perspective, pos);
        --first;
    }
    while (first < entry) apply_change(++first, perspective);
}

void Evaluator::apply_change(int index, Color perspective) {
    Entry& entry = entries_[size_t(index)];
    const auto row = [&](Change change) {
        return network_->feature_row(entry.view[perspective], perspective, change.piece, change.square);
    };
    const Block* added[2] = {row(entry.added[0])};
    const Block* removed[2] = {row(entry.removed[0])};
    if (entry.added_count == 2) added[1] = row(entry.added[1]);
    if (entry.removed_count == 2) removed[1] = row(entry.removed[1]);

    Block* to = accumulator(index, perspective);
    const Block* from = accumulator(index - 1, perspective);
    if (entry.removed_count == 1) simd::update<1, 1>(to, from, added, removed, network_->blocks());
    else if (entry.added_count == 1) simd::update<1, 2>(to, from, added, removed, network_->blocks());
    else simd::update<2, 2>(to, from, added, removed, network_->blocks());
    entry.computed[perspective] = true;
}

// Starts from the last position seen in the same view, which usually differs by only a few pieces.
void Evaluator::refresh(int index, Color perspective, const Position& pos) {
    Entry& entry = entries_[size_t(index)];
    const int view = entry.view[perspective], blocks = network_->blocks();
    const size_t slot = size_t(view * 2 + perspective);
    const Block* added[32];
    const Block* removed[32];
    int added_count = 0, removed_count = 0;
    for (Piece piece = 0; piece < 12; ++piece) {
        Bitboard& cached = cached_pieces_[slot][piece];
        const Bitboard now = pos.pieces(color_of(piece), type_of(piece));
        for (Bitboard b = now & ~cached; b;)
            added[added_count++] = network_->feature_row(view, perspective, piece, pop_lsb(b));
        for (Bitboard b = cached & ~now; b;)
            removed[removed_count++] = network_->feature_row(view, perspective, piece, pop_lsb(b));
        cached = now;
    }
    Block* sum = &cached_accumulators_[slot * size_t(blocks)];
    int a = 0, r = 0;
    for (; a < added_count && r < removed_count; ++a, ++r)
        simd::update<1, 1>(sum, sum, added + a, removed + r, blocks);
    for (; a < added_count; ++a) simd::update<1, 0>(sum, sum, added + a, removed, blocks);
    for (; r < removed_count; ++r) simd::update<0, 1>(sum, sum, added, removed + r, blocks);
    std::copy_n(sum, blocks, accumulator(index, perspective));
    entry.computed[perspective] = true;
}

}  // namespace remora
