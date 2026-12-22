#include <cstdlib>
#include <thread>

#include "../src/search.h"
#include "check.h"

using namespace remora;

namespace {

std::vector<RootLine> run(const char* fen, const Limits& limits) {
    const auto position = Position::from_fen(fen);
    if (!position) {
        std::printf("bad test FEN: %s\n", fen);
        std::exit(1);
    }
    Searcher searcher(1);
    searcher.set_position(*position);
    return searcher.search(limits);
}

Limits nodes(uint64_t n, int multipv = 1) {
    Limits limits;
    limits.nodes = n;
    limits.multipv = multipv;
    return limits;
}

void test_mates() {
    auto lines = run("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", nodes(20000));
    CHECK(lines[0].pv[0].uci() == "a1a8");
    CHECK(lines[0].score == MATE - 1);
    lines = run("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", nodes(200000));  // rook ladder: mate in 2
    CHECK(lines[0].score == MATE - 3);
    lines = run("k7/2Q5/8/8/8/8/8/1R4K1 b - - 0 1", nodes(1000));  // stalemate: no legal move
    CHECK(lines.empty());
}

void test_draws() {
    // The fifty-move counter expires on any move, so even a queen up is worth 0.
    CHECK(run("7k/8/8/8/8/8/8/KQ6 w - - 99 80", nodes(5000))[0].score == DRAW);
    // A rook down, White saves the game with a perpetual check.
    CHECK(run("6k1/5p1p/8/8/3Q4/8/qr6/7K w - - 0 1", nodes(400000))[0].score == DRAW);
}

void test_limits() {
    Searcher searcher(1);
    for (uint64_t budget : {1ULL, 10ULL, 1000ULL, 50000ULL}) {
        const auto lines = searcher.search(nodes(budget));
        CHECK(searcher.nodes() <= budget + 1);
        CHECK(lines.size() == 1 && !lines[0].pv.empty());
    }
    Limits timed;
    timed.movetime_ms = 50;
    searcher.search(timed);
    CHECK(searcher.elapsed_ms() >= 45 && searcher.elapsed_ms() < 150);

    searcher.allow_search();
    std::thread stopper([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        searcher.stop();
    });
    searcher.search(Limits{});
    stopper.join();
    CHECK(searcher.elapsed_ms() < 500);
}

void test_multipv_and_root_moves() {
    const char* fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";
    const auto lines = run(fen, nodes(60000, 256));
    CHECK(lines.size() == 27);
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i) CHECK(lines[i - 1].score >= lines[i].score);
        for (size_t j = 0; j < i; ++j) CHECK(lines[i].pv[0] != lines[j].pv[0]);
    }
    Limits limits = nodes(5000, 3);
    limits.root_moves = {Move(8, 16), Move(15, 23)};  // a2a3, h2h3
    const auto restricted = run(fen, limits);
    CHECK(restricted.size() == 2);
    for (const RootLine& line : restricted)
        CHECK(line.pv[0] == limits.root_moves[0] || line.pv[0] == limits.root_moves[1]);
}

void test_determinism() {
    Searcher a(4), b(4);
    const auto first = a.search(nodes(30000));
    const auto second = b.search(nodes(30000));
    CHECK(first[0].score == second[0].score && first[0].pv == second[0].pv);
    b.new_game();
    CHECK(b.search(nodes(30000))[0].pv == first[0].pv);
}

}  // namespace

int main() {
    test_mates();
    test_draws();
    test_limits();
    test_multipv_and_root_moves();
    test_determinism();
    std::printf(failures ? "%d checks failed\n" : "search: all checks passed\n", failures);
    return failures != 0;
}
