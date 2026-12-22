#include <cstring>
#include <random>

#include "../tests/check.h"
#include "selfplay.h"

using namespace remora;

namespace {

std::string without_move_number(const Position& pos) {
    const std::string fen = pos.fen();
    return fen.substr(0, fen.rfind(' '));
}

// Calls `visit` on every position of `games` random games.
template <typename Visit>
void random_games(int games, const Visit& visit) {
    std::mt19937_64 rng(1);
    for (int g = 0; g < games; ++g) {
        Position pos = Position::startpos();
        for (int ply = 0; ply < 300; ++ply) {
            visit(pos);
            MoveList moves;
            generate(pos, ALL, moves);
            if (!moves.size || pos.rule50() >= 100) break;
            pos.make_move(moves[int(rng() % uint64_t(moves.size))]);
        }
    }
}

void test_records() {
    int positions = 0, castling = 0, en_passant = 0;
    random_games(400, [&](const Position& pos) {
        ++positions;
        castling += pos.castling_rights() != 0;
        en_passant += pos.ep_square() != NO_SQUARE;
        const int score = positions * 37 % 4001 - 2000, result = positions % 3;
        Record record = pack(pos, score, uint32_t(positions));
        record.set_result(result);
        const auto back = unpack(record);
        CHECK(back && without_move_number(*back) == without_move_number(pos) && back->key() == pos.key());
        CHECK(record.score == score && record.result() == result && record.game == uint32_t(positions));
        CHECK(record.side_to_move() == pos.side_to_move());
    });
    CHECK(positions > 10000 && castling > 1000 && en_passant > 50);

    Record damaged = pack(Position::startpos(), 0, 0);
    damaged.pieces[2] = 0xFF;
    CHECK(!is_sound(damaged) && !unpack(damaged));
    std::memset(&damaged, 0, sizeof(damaged));
    CHECK(!is_sound(damaged));
}

void test_selfplay() {
    Searcher searcher(1);
    std::mt19937_64 rng(1);
    size_t records = 0;
    for (int g = 0; g < 10; ++g) {
        const Game game = play_game(searcher, rng, 200);
        records += game.records.size();
        for (const Record& r : game.records) {
            const auto pos = unpack(r);
            CHECK(pos && !pos->in_check() && !is_mate_score(r.score));
            CHECK(r.game == game.records[0].game);
            CHECK((r.side_to_move() == WHITE ? r.result() : 2 - r.result()) == game.white_result);
        }
    }
    CHECK(records > 100);
}

}  // namespace

int main() {
    test_records();
    test_selfplay();
    std::printf("%s\n", failures ? "FAILED" : "train tests passed");
    return failures != 0;
}
