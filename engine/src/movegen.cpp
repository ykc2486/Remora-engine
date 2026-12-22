#include "movegen.h"

namespace remora {

namespace {

template <Color Us>
void generate_pawns(const Position& pos, GenType type, Bitboard evasions, MoveList& list) {
    constexpr int UP = Us == WHITE ? 8 : -8;
    const Bitboard empty = ~pos.occupied(), enemies = pos.pieces(~Us);
    const Bitboard pawns = pos.pieces(Us, PAWN), pinned = pos.pinned();
    const Square king = pos.king_square(Us);
    const Bitboard last_rank = rank_bb(Us == WHITE ? 7 : 0);

    const auto up = [](Bitboard b) { return Us == WHITE ? b << 8 : b >> 8; };
    const auto pin_allows = [&](Square from, Square to) {
        return !(pinned & bb(from)) || (line(king, from) & bb(to));
    };
    const auto add_all = [&](Bitboard targets, int delta, bool capture) {
        while (targets) {
            const Square to = pop_lsb(targets), from = to - delta;
            if (!pin_allows(from, to)) continue;
            if (bb(to) & last_rank) {
                if (type & NOISY) list.add(Move(from, to, Move::PROMOTION, QUEEN));
                if (type & QUIET)
                    for (PieceType pt : {ROOK, BISHOP, KNIGHT})
                        list.add(Move(from, to, Move::PROMOTION, pt));
            } else if (type & (capture ? NOISY : QUIET)) {
                list.add(Move(from, to));
            }
        }
    };

    const Bitboard single = up(pawns) & empty;
    add_all(single & evasions, UP, false);
    if (type & QUIET)
        add_all(up(single & rank_bb(Us == WHITE ? 2 : 5)) & empty & evasions, 2 * UP, false);
    add_all(up((pawns & ~FILE_A) >> 1) & enemies & evasions, UP - 1, true);
    add_all(up((pawns & ~FILE_H) << 1) & enemies & evasions, UP + 1, true);

    if ((type & NOISY) && pos.ep_square() != NO_SQUARE) {
        Bitboard capturers = pawn_attacks(~Us, pos.ep_square()) & pawns;
        while (capturers) {
            const Square from = pop_lsb(capturers);
            if (pos.ep_capture_is_legal(Us, from, pos.ep_square()))
                list.add(Move(from, pos.ep_square(), Move::EN_PASSANT));
        }
    }
}

}  // namespace

void generate(const Position& pos, GenType type, MoveList& list) {
    const Color us = pos.side_to_move();
    const Square king = pos.king_square(us);
    const Bitboard occ = pos.occupied(), checkers = pos.checkers(), pinned = pos.pinned();
    const Bitboard targets = ((type & NOISY) ? pos.pieces(~us) : 0) | ((type & QUIET) ? ~occ : 0);

    Bitboard king_moves = king_attacks(king) & targets;
    while (king_moves) {
        const Square to = pop_lsb(king_moves);
        if (!pos.attacked_by(~us, to, occ ^ bb(king))) list.add(Move(king, to));
    }
    if (more_than_one(checkers)) return;

    const Bitboard evasions = checkers ? between(king, lsb(checkers)) | checkers : ~0ULL;
    if (us == WHITE) generate_pawns<WHITE>(pos, type, evasions, list);
    else generate_pawns<BLACK>(pos, type, evasions, list);

    for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN}) {
        Bitboard movers = pos.pieces(us, pt);
        while (movers) {
            const Square from = pop_lsb(movers);
            Bitboard to = attacks(pt, from, occ) & targets & evasions;
            if (pinned & bb(from)) to &= line(king, from);
            while (to) list.add(Move(from, pop_lsb(to)));
        }
    }

    if ((type & QUIET) && !checkers && pos.castling_rights()) {
        for (Square to : {king + 2, king - 2})
            if (pos.castling_is_legal(king, to)) list.add(Move(king, to, Move::CASTLING));
    }
}

uint64_t perft(const Position& pos, int depth) {
    if (depth <= 0) return 1;
    MoveList list;
    generate(pos, ALL, list);
    if (depth == 1) return uint64_t(list.size);
    uint64_t nodes = 0;
    for (Move m : list) {
        Position next = pos;
        next.make_move(m);
        nodes += perft(next, depth - 1);
    }
    return nodes;
}

}  // namespace remora
