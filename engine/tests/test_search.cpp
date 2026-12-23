#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <new>
#include <random>
#include <thread>

#include "../src/movepick.h"
#include "../src/search.h"
#include "check.h"

using namespace remora;

// Counts allocations, to prove that searching more nodes does not cost any.
static std::atomic<uint64_t> allocations{0};
void* operator new(size_t size, const std::nothrow_t&) noexcept {
    ++allocations;
    return std::malloc(size ? size : 1);
}
void* operator new(size_t size) {
    if (void* p = operator new(size, std::nothrow)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace {

const char* const POSITIONS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "6k1/5ppp/8/8/8/2q5/5PPP/R5K1 w - - 0 1",
};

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

// Sets up `fen` and plays `moves` (UCI, separated by spaces) on it, as a real game would.
void play(Searcher& searcher, const char* fen, const std::string& moves) {
    Position pos = *Position::from_fen(fen);
    std::vector<Key> history;
    for (size_t at = 0; at < moves.size(); at += 5) {
        MoveList legal;
        generate(pos, ALL, legal);
        const Move* const m = std::find_if(legal.begin(), legal.end(),
                                           [&](Move x) { return x.uci() == moves.substr(at, 4); });
        CHECK(m != legal.end());
        history.push_back(pos.key());
        pos.make_move(*m);
    }
    searcher.set_position(pos, history);
}

void test_hash_table() {
    HashTable table;
    table.resize(1);
    const Key key = 0x123456789ABCDEF0ULL;
    CHECK(table.probe(key).bound() == NO_BOUND && table.probe(key).eval == NO_SCORE);
    table.store(key, Move(12, 28), -321, 45, 7, LOWER, true);
    HashEntry e = table.probe(key);
    CHECK(e.move == Move(12, 28).raw() && e.score == -321 && e.eval == 45 && e.depth == 7);
    CHECK(e.bound() == LOWER && e.was_pv());
    table.store(key, Move(), 10, 45, 8, UPPER, false);  // keeps the move if there is no new one
    e = table.probe(key);
    CHECK(e.move == Move(12, 28).raw() && e.score == 10 && e.bound() == UPPER && !e.was_pv());
    table.store(key, Move(1, 18), 99, 45, 1, LOWER, false);  // a shallow result only updates the move
    CHECK(table.probe(key).depth == 8 && table.probe(key).move == Move(1, 18).raw());

    // Keys that differ only in the low half share a bucket of four. The shallowest entry goes first...
    table.clear();
    for (Key i = 1; i <= 5; ++i) table.store(i, Move(0, 1), int(i), 0, i == 3 ? 1 : 10, EXACT, false);
    for (Key i = 1; i <= 5; ++i) CHECK((table.probe(i).bound() == EXACT) == (i != 3));
    // ...and results of old searches go before new ones, even if they are deeper.
    table.next_generation();
    table.next_generation();
    for (Key i = 11; i <= 14; ++i) table.store(i, Move(0, 1), 0, 0, 2, EXACT, false);
    for (Key i = 11; i <= 14; ++i) CHECK(table.probe(i).bound() == EXACT);
}

void test_move_picker() {
    std::mt19937 random(7);
    static const Histories histories;  // too large for some stacks
    const PieceTo* const none = &histories.continuation[Histories::NO_MOVE];
    for (const char* fen : POSITIONS) {
        Position pos = *Position::from_fen(fen);
        Move killer;
        for (int ply = 0; ply < 60; ++ply) {
            MoveList legal;
            generate(pos, ALL, legal);
            if (!legal.size) break;
            const Move hash_move = random() % 2 ? legal[int(random() % unsigned(legal.size))] : Move();
            const Bitboard attacked = attacked_squares(pos, ~pos.side_to_move());
            const MovePicker::Hints hints{killer, {none, none, none}, attacked};

            std::vector<uint16_t> picked, expected;
            MovePicker picker(pos, histories, hash_move, &hints);
            while (const Move m = picker.next(false)) picked.push_back(m.raw());
            if (hash_move) CHECK(picked[0] == hash_move.raw());
            for (Move m : legal) expected.push_back(m.raw());
            std::sort(picked.begin(), picked.end());
            std::sort(expected.begin(), expected.end());
            CHECK(picked == expected);

            size_t good = 0;
            for (Move m : legal) {
                const bool noisy = m.kind() == Move::PROMOTION ? m.promotion() == QUEEN : pos.is_capture(m);
                good += noisy && pos.see_ge(m, 0);
            }
            MovePicker captures(pos, histories, Move(), nullptr);
            for (; const Move m = captures.next(false); --good) CHECK(is_noisy(pos, m) && pos.see_ge(m, 0));
            CHECK(good == 0);

            killer = legal[int(random() % unsigned(legal.size))];  // often illegal on the next turn
            pos.make_move(legal[int(random() % unsigned(legal.size))]);
        }
    }
}

// Once late quiet moves are skipped, safe checks must still come out: any of them may be mate.
void test_safe_checks_are_not_skipped() {
    const Position pos = *Position::from_fen("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1");
    static const Histories histories;  // too large for some stacks
    const PieceTo* const none = &histories.continuation[Histories::NO_MOVE];
    const MovePicker::Hints hints{Move(), {none, none, none}, attacked_squares(pos, BLACK)};
    MovePicker picker(pos, histories, Move(), &hints);
    int checks = 0;
    for (Move m = picker.next(false); m; m = picker.next(true)) checks += pos.gives_check(m) ? 1 : 100;
    CHECK(checks == 3);  // a2a8, a2h2 and b1b8
}

void test_mates() {
    auto lines = run("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", nodes(20000));
    CHECK(lines[0].pv[0].uci() == "a1a8");
    CHECK(lines[0].score == MATE - 1);
    lines = run("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", nodes(200000));  // rook ladder: mate in 2
    CHECK(lines[0].score == MATE - 3);
    lines = run("k7/2Q5/8/8/8/8/8/1R4K1 b - - 0 1", nodes(1000));  // stalemate: no legal move
    CHECK(lines.empty());
    lines = run("kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1", nodes(40000));  // a quiet rook sacrifice
    CHECK(lines[0].pv[0].uci() == "a1a6" && lines[0].score == MATE - 3);
    lines = run("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", nodes(40000));
    CHECK(lines[0].pv[0].uci() == "f6a6" && lines[0].score == MATE - 5);
    lines = run("6k1/1R6/8/8/8/8/R7/6K1 b - - 0 1", nodes(40000));  // the losing side sees it too
    CHECK(lines[0].score == -MATE + 2);
    // Zugzwang: passing would be fine for Black, so null moves must not hide the win.
    Searcher searcher(16);
    searcher.set_position(*Position::from_fen("8/8/p1p5/1p5p/1P5p/8/PPP2K1p/4R1rk w - - 0 1"));
    CHECK(searcher.search(nodes(1500000))[0].pv[0].uci() == "e1f1");
}

void test_draws() {
    // The fifty-move counter expires on any move, so even a queen up is worth 0.
    CHECK(run("7k/8/8/8/8/8/8/KQ6 w - - 99 80", nodes(5000))[0].score == DRAW);
    // A rook down, White saves the game with a perpetual check.
    CHECK(run("6k1/5p1p/8/8/3Q4/8/qr6/7K w - - 0 1", nodes(40000))[0].score == DRAW);
}

void test_repetition() {
    const char* fen = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1";
    const std::string cycle = "a1a2 e8d8 a2a1 d8e8 ";
    Limits limits = nodes(3000);
    limits.root_moves = {Move(0, 8)};  // a1a2
    Searcher searcher(1);
    // The position after a1a2 has occurred once: not a draw yet, and Black may defend better this time.
    play(searcher, fen, cycle);
    CHECK(searcher.search(limits)[0].score > 300);
    // Now it would be the third time.
    play(searcher, fen, cycle + cycle);
    CHECK(searcher.search(limits)[0].score == DRAW);

    // After a2a1 Black completes a threefold with d8e8, which even a one-ply search must notice.
    limits.depth = 1;
    play(searcher, fen, cycle + "a1a2 e8d8 ");
    limits.root_moves = {Move(8, 0)};  // a2a1
    CHECK(searcher.search(limits)[0].score == DRAW);
    limits.root_moves = {Move(8, 9)};  // a2b2
    CHECK(searcher.search(limits)[0].score > 300);
}

void test_fifty_move_rule() {
    Searcher searcher(1);
    const auto score = [&](const char* fen) {
        searcher.set_position(*Position::from_fen(fen));
        return searcher.search(nodes(30000))[0].score;
    };
    // Mate in 2 is in time if it lands on the hundredth ply, whatever the hash table remembers.
    CHECK(score("7k/8/8/8/8/8/R7/1R4K1 w - - 0 60") == MATE - 3);
    CHECK(score("7k/8/8/8/8/8/R7/1R4K1 w - - 98 60") == DRAW);
    CHECK(score("7k/8/8/8/8/8/R7/1R4K1 w - - 97 60") == MATE - 3);
}

void test_limits() {
    Searcher searcher(1);
    for (uint64_t budget : {1ULL, 10ULL, 1000ULL, 50000ULL}) {
        const auto lines = searcher.search(nodes(budget));
        CHECK(searcher.nodes() == budget);
        CHECK(lines.size() == 1 && !lines[0].pv.empty());
    }
    for (int depth : {0, -3}) {
        Limits none;
        none.depth = depth;
        const auto lines = searcher.search(none);
        CHECK(lines.size() == 1 && lines[0].pv.size() == 1);
    }
    Limits timed;
    timed.movetime_ms = 50;
    searcher.search(timed);
    CHECK(searcher.elapsed_ms() >= 45 && searcher.elapsed_ms() < 150);

    searcher.allow_search();
    std::atomic<int64_t> stopped_at{0};
    std::thread stopper([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        stopped_at = searcher.elapsed_ms();
        searcher.stop();
    });
    searcher.search(Limits{});
    const int64_t ended_at = searcher.elapsed_ms();
    stopper.join();
    CHECK(ended_at - stopped_at < 30);
}

void test_interrupted_iterations() {
    int improved = 0;
    for (const char* fen : POSITIONS) {
        const Position root = *Position::from_fen(fen);
        for (int multipv : {1, 3, 256}) {
            for (uint64_t budget = 100; budget < 40000; budget = budget * 5 / 3) {
                Searcher searcher(1);
                searcher.set_position(root);
                std::vector<RootLine> completed;
                const auto keep = [&](const std::vector<RootLine>& found) { completed = found; };
                const auto lines = searcher.search(nodes(budget, multipv), keep);
                for (size_t i = 0; i < lines.size(); ++i) {
                    if (i) CHECK(lines[i - 1].score >= lines[i].score);
                    Position pos = root;
                    for (Move m : lines[i].pv) {
                        CHECK(pos.is_legal(m));
                        pos.make_move(m);
                    }
                    // Each line is the completed one for its move, or a deeper one.
                    const auto old = std::find_if(completed.begin(), completed.end(), [&](const RootLine& l) {
                        return l.pv[0] == lines[i].pv[0];
                    });
                    if (completed.empty()) continue;
                    const bool deeper = lines[i].depth == completed[0].depth + 1;
                    improved += deeper;
                    CHECK(deeper || (old != completed.end() && old->score == lines[i].score &&
                                     old->pv == lines[i].pv));
                }
            }
        }
    }
    CHECK(improved > 50);
}

// Every line must be playable and must end in the mate it promises, whatever the search goes through.
void test_lines_are_sound() {
    std::mt19937 random(1);
    Searcher searcher(1);
    for (int game = 0; game < 1500; ++game) {
        Position pos = *Position::from_fen(POSITIONS[random() % std::size(POSITIONS)]);
        std::vector<Key> history;
        for (int left = int(random() % 100); left > 0; --left) {
            MoveList legal;
            generate(pos, ALL, legal);
            if (!legal.size) break;
            history.push_back(pos.key());
            pos.make_move(legal[int(random() % unsigned(legal.size))]);
        }
        searcher.set_position(pos, history);
        const uint64_t budget = 1 + random() % 2000;
        for (const RootLine& line : searcher.search(nodes(budget, random() % 2 ? 256 : 1))) {
            Position end = pos;
            bool legal = true;
            for (Move m : line.pv) {
                legal = legal && end.is_legal(m);
                if (legal) end.make_move(m);
            }
            CHECK(legal);
            if (!is_mate_score(line.score)) continue;
            const int plies = MATE - std::abs(line.score);
            CHECK(int(line.pv.size()) <= plies);
            MoveList replies;
            generate(end, ALL, replies);
            if (int(line.pv.size()) == plies) CHECK(end.in_check() && !replies.size);
        }
        CHECK(searcher.nodes() <= budget);
    }
}

void test_no_allocation_per_node() {
    Searcher searcher(1);
    const auto cost = [&](uint64_t budget) {
        searcher.new_game();
        const uint64_t before = allocations;
        searcher.search(nodes(budget));
        return allocations - before;
    };
    const uint64_t small = cost(1000), large = cost(200000);
    CHECK(large < small + 100);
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

// The survey of all root moves must see every mate in one, for either side.
void test_survey_sees_mates() {
    const auto is_mate = [](const Position& pos) {
        MoveList replies;
        generate(pos, ALL, replies);
        return pos.in_check() && !replies.size;
    };
    int blunders = 0;
    for (const char* fen : POSITIONS) {
        const Position root = *Position::from_fen(fen);
        for (const RootLine& line : run(fen, nodes(60000, 256))) {
            Position after = root;
            after.make_move(line.pv[0]);
            if (is_mate(after)) CHECK(line.score == MATE - 1);
            MoveList replies;
            generate(after, ALL, replies);
            const bool loses = std::any_of(replies.begin(), replies.end(), [&](Move m) {
                Position next = after;
                next.make_move(m);
                return is_mate(next);
            });
            blunders += loses;
            CHECK(loses == (line.score == -MATE + 2));
        }
    }
    CHECK(blunders > 5);
}

void test_determinism() {
    Searcher a(4), b(4);
    const auto first = a.search(nodes(30000));
    const auto second = b.search(nodes(30000));
    CHECK(first[0].score == second[0].score && first[0].pv == second[0].pv);
    b.new_game();
    CHECK(b.search(nodes(30000))[0].pv == first[0].pv);
}

void test_lazy_smp() {
    Searcher searcher(16);
    searcher.set_threads(4);
    CHECK(searcher.threads() == 4);

    // Mate in 2 with 4 threads.
    searcher.set_position(*Position::from_fen("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1"));
    const auto mate_lines = searcher.search(nodes(200000));
    CHECK(!mate_lines.empty() && mate_lines[0].score == MATE - 3);

    // MultiPV + timed search with 4 threads returns legal PVs and respects time limit.
    const Position mid = *Position::from_fen(POSITIONS[4]);
    searcher.set_position(mid);
    Limits timed;
    timed.movetime_ms = 80;
    timed.multipv = 3;
    const auto lines = searcher.search(timed);
    CHECK(lines.size() == 3);
    CHECK(searcher.elapsed_ms() >= 70 && searcher.elapsed_ms() < 250);
    CHECK(searcher.nodes() > 10000);
    for (const RootLine& line : lines) {
        Position end = mid;
        CHECK(!line.pv.empty());
        for (Move m : line.pv) {
            CHECK(end.is_legal(m));
            end.make_move(m);
        }
    }

    // External stop() cleanly terminates all 4 threads.
    searcher.allow_search();
    std::atomic<int64_t> stopped_at{0};
    std::thread stopper([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        stopped_at = searcher.elapsed_ms();
        searcher.stop();
    });
    searcher.search(Limits{});
    const int64_t ended_at = searcher.elapsed_ms();
    stopper.join();
    CHECK(ended_at - stopped_at < 50);
}

}  // namespace

int main() {
    test_hash_table();
    test_move_picker();
    test_safe_checks_are_not_skipped();
    test_mates();
    test_draws();
    test_repetition();
    test_fifty_move_rule();
    test_limits();
    test_interrupted_iterations();
    test_lines_are_sound();
    test_no_allocation_per_node();
    test_multipv_and_root_moves();
    test_survey_sees_mates();
    test_determinism();
    test_lazy_smp();
    std::printf(failures ? "%d checks failed\n" : "search: all checks passed\n", failures);
    return failures != 0;
}
