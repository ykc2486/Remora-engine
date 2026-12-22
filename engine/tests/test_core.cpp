#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/movegen.h"
#include "check.h"

using namespace remora;

namespace {

Position pos_of(const char* fen) {
    const auto pos = Position::from_fen(fen);
    if (!pos) {
        std::printf("bad test FEN: %s\n", fen);
        std::exit(1);
    }
    return *pos;
}

Move find(const Position& pos, const char* uci) {
    MoveList list;
    generate(pos, ALL, list);
    for (Move m : list)
        if (m.uci() == uci) return m;
    std::printf("move %s not found in %s\n", uci, pos.fen().c_str());
    ++failures;
    return Move();
}

// Published node counts (chessprogramming.org/Perft_Results).
void test_perft() {
    struct Case { const char* fen; int depth; uint64_t nodes; };
    const Case cases[] = {
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11030083},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594},
    };
    uint64_t total = 0;
    const auto start = std::chrono::steady_clock::now();
    for (const Case& c : cases) {
        const uint64_t nodes = perft(pos_of(c.fen), c.depth);
        if (nodes != c.nodes)
            std::printf("perft %s: %llu\n", c.fen, static_cast<unsigned long long>(nodes));
        CHECK(nodes == c.nodes);
        total += nodes;
    }
    const std::chrono::duration<double> s = std::chrono::steady_clock::now() - start;
    std::printf("perft: %.0f Mnps\n", double(total) / s.count() / 1e6);
}

// In random games: is_legal agrees with the generator on all 65536 encodings, gives_check and the
// incremental keys agree with a position rebuilt from FEN, and NOISY + QUIET = ALL.
void test_random_walks() {
    uint64_t seed = 12345;
    const auto random = [&seed] { return seed = seed * 6364136223846793005ULL + 1442695040888963407ULL, seed >> 33; };
    for (int game = 0; game < 60; ++game) {
        Position pos = game % 2 ? pos_of("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                                : Position::startpos();
        for (int ply = 0; ply < 150; ++ply) {
            MoveList all, split;
            generate(pos, ALL, all);
            generate(pos, NOISY, split);
            generate(pos, QUIET, split);
            const auto sorted = [](const MoveList& l) {
                std::vector<uint16_t> raw;
                for (Move m : l) raw.push_back(m.raw());
                std::sort(raw.begin(), raw.end());
                return raw;
            };
            const std::vector<uint16_t> legal = sorted(all);
            CHECK(legal == sorted(split));
            std::vector<uint16_t> accepted;
            for (int raw = 0; raw < 65536; ++raw)
                if (pos.is_legal(Move::from_raw(uint16_t(raw)))) accepted.push_back(uint16_t(raw));
            CHECK(accepted == legal);
            if (all.size == 0) break;
            for (Move m : all) {
                Position next = pos;
                next.make_move(m);
                CHECK(pos.gives_check(m) == next.in_check());
            }
            pos.make_move(all[int(random() % uint64_t(all.size))]);
            const auto rebuilt = Position::from_fen(pos.fen());
            CHECK(rebuilt.has_value());
            if (!rebuilt) return;
            CHECK(rebuilt->fen() == pos.fen());
            CHECK(rebuilt->key() == pos.key());
            CHECK(rebuilt->pawn_key() == pos.pawn_key());
            CHECK(rebuilt->nonpawn_key(WHITE) == pos.nonpawn_key(WHITE));
            CHECK(rebuilt->nonpawn_key(BLACK) == pos.nonpawn_key(BLACK));
        }
    }
}

void test_see() {
    struct Case { const char* fen; const char* move; int value; };
    const Case cases[] = {
        {"1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1", "e1e5", 100},
        {"1k1r3q/1ppn3p/p4b2/4p3/8/P2N2P1/1PP1R1BP/2K1Q3 w - - 0 1", "d3e5", 100 - 320},
        {"4k3/8/3p4/4p3/8/8/8/4KQ2 w - - 0 1", "f1f8", -950},      // king takes the queen
        {"4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6", 100},          // en passant
        {"3r4/2P5/8/8/8/8/k7/4K3 w - - 0 1", "c7d8q", 500 + 950 - 100},
        {"4k3/8/8/8/8/3r4/4r3/4K3 w - - 0 1", "e1e2", 500},          // undefended rook
    };
    for (const Case& c : cases) {
        const Position pos = pos_of(c.fen);
        const Move m = find(pos, c.move);
        if (!(pos.see_ge(m, c.value) && !pos.see_ge(m, c.value + 1))) std::printf("see %s %s\n", c.fen, c.move);
        CHECK(pos.see_ge(m, c.value));
        CHECK(!pos.see_ge(m, c.value + 1));
    }
}

void test_en_passant_key() {
    // The capture would expose the king along the fifth rank, so the position has no ep square.
    Position pos = pos_of("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1");
    pos.make_move(find(pos, "e2e4"));
    CHECK(pos.ep_square() == NO_SQUARE);
    pos = pos_of("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1");
    pos.make_move(find(pos, "e2e4"));
    CHECK(pos.fen() == "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1");
}

void test_insufficient_material() {
    for (const char* fen : {"4k3/8/8/8/8/8/8/4K3 w - - 0 1", "4k3/8/8/8/8/8/8/4KN2 w - - 0 1",
                            "4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1"})
        CHECK(pos_of(fen).insufficient_material());
    for (const char* fen : {"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "4kn2/8/8/8/8/8/8/4KN2 w - - 0 1",
                            "4kb2/8/8/8/8/8/8/4KB2 w - - 0 1", "4k3/8/8/8/8/8/8/3NKN2 w - - 0 1"})
        CHECK(!pos_of(fen).insufficient_material());
}

void test_bad_fens() {
    for (const char* fen : {"", "junk", "8/8/8/8/8/8/8/8 w - - 0 1", "4k3/8/8/8/8/8/8/4K3 x - - 0 1",
                            "4k3/8/8/8/8/8/8/4K2 w - - 0 1", "4k3/8/8/8/8/8/8/4K4 w - - 0 1",
                            "4k3/8/8/8/8/8/4K3 w - - 0 1", "4k2P/8/8/8/8/8/8/4K3 w - - 0 1",
                            "4k3/4R3/8/8/8/8/8/4K3 w - - 0 1", "4k3/8/8/8/8/8/8/4K3 w - - x 1",
                            "4k3/8/8/8/8/8/8/4K3 w - e9 0 1", "4k3/8/8/8/8/8/8/4K3 w Z - 0 1"})
        CHECK(!Position::from_fen(fen));
    // Castling rights without the rook are dropped, not trusted.
    CHECK(pos_of("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1").castling_rights() == 0);
}

}  // namespace

int main() {
    test_perft();
    test_random_walks();
    test_see();
    test_en_passant_key();
    test_insufficient_material();
    test_bad_fens();
    std::printf(failures ? "%d checks failed\n" : "core: all checks passed\n", failures);
    return failures != 0;
}
