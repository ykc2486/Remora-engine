#include "lc0.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <utility>

#include "network.h"

namespace remora::train {

namespace {

constexpr float SCORE_LIMIT = 3000;

using Squares = std::pair<Square, Square>;

// Lc0 numbers moves by origin, then target, over all queen and knight moves; promotions other than to
// a knight follow, three for each origin and target.
std::array<Squares, 1858> move_table() {
    std::array<Squares, 1858> table{};
    size_t n = 0;
    for (Square from = 0; from < 64; ++from) {
        for (Square to = 0; to < 64; ++to) {
            const int files = std::abs(file_of(from) - file_of(to)), ranks = std::abs(rank_of(from) - rank_of(to));
            if (from != to && (!files || !ranks || files == ranks || files * ranks == 2)) table[n++] = {from, to};
        }
    }
    for (int file = 0; file < 8; ++file)
        for (int to = std::max(file - 1, 0); to <= std::min(file + 1, 7); ++to)
            for (int piece = 0; piece < 3; ++piece) table[n++] = {make_square(file, 6), make_square(to, 7)};
    return table;
}

}  // namespace

std::optional<Record> from_lc0(const Lc0Position& position, uint32_t game, float scale) {
    static const std::array<Squares, 1858> MOVES = move_table();
    if (position.version != 6 || position.input_format != 1 || position.best_move >= MOVES.size())
        return std::nullopt;

    Piece board[64];
    std::fill(board, board + 64, NO_PIECE);
    Record record{};
    for (int piece = 0; piece < 12; ++piece) {
        for (Bitboard rest = position.planes[piece]; rest;) {
            const Square s = pop_lsb(rest) ^ 7;
            if (board[s] != NO_PIECE) return std::nullopt;
            board[s] = Piece(piece);
            record.occupied |= bb(s);
        }
    }
    if (popcount(record.occupied) > 32) return std::nullopt;
    int i = 0;
    for (Bitboard rest = record.occupied; rest; ++i)
        record.pieces[i / 2] |= uint8_t(board[pop_lsb(rest)] << (4 * (i & 1)));

    const auto [from, to] = MOVES[position.best_move];
    const bool pawn = board[from] == make_piece(WHITE, PAWN);
    const bool capture = board[to] != NO_PIECE || (pawn && file_of(from) != file_of(to));
    if (capture || (pawn && rank_of(to) == 7)) return std::nullopt;

    const float q = std::clamp(position.best_q, -0.9999f, 0.9999f);
    if (std::isnan(q)) return std::nullopt;
    const float score = scale * EVAL_SCALE * std::log((1 + q) / (1 - q));
    record.score = int16_t(std::lround(std::clamp(score, -SCORE_LIMIT, SCORE_LIMIT)));
    record.set_result(1 + int(std::lround(position.result_q)));
    record.rule50 = position.rule50;
    record.game = game;
    const std::optional<Position> pos = unpack(record);
    if (!pos || pos->in_check()) return std::nullopt;
    return record;
}

}  // namespace remora::train
