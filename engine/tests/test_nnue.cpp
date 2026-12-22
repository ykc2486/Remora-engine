// Checks the incremental network evaluation against a literal, from-scratch reading of the file format.
// `test_nnue bench` measures evaluation speed instead.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../src/eval.h"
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

struct Random {
    uint64_t state;
    uint64_t next() {  // splitmix64
        uint64_t x = (state += 0x9E3779B97F4A7C15ULL);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }
    int between(int low, int high) { return low + int(next() % uint64_t(high - low + 1)); }
    bool one_in(int n) { return between(1, n) == 1; }
};

// The contents of a network file.
struct Weights {
    int h, k, o;
    std::vector<uint8_t> king_bucket = std::vector<uint8_t>(64);
    std::vector<int16_t> feature_weights, feature_bias, output_weights;
    std::vector<int32_t> output_bias;

    Weights(int h_, int k_, int o_)
        : h(h_), k(k_), o(o_), feature_weights(size_t(k) * 768 * size_t(h)), feature_bias(size_t(h)),
          output_weights(size_t(o) * 2 * size_t(h)), output_bias(size_t(o)) {}

    std::string file() const {
        std::string out = "RMRA";
        const auto append = [&out](const auto& values) {
            out.append(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(values[0]));
        };
        append(std::vector<uint32_t>{1, uint32_t(h), uint32_t(k), uint32_t(o)});
        append(king_bucket);
        append(feature_weights);
        append(feature_bias);
        append(output_weights);
        append(output_bias);
        return out;
    }
};

// Up to 32 rows of `feature_range` plus the bias must stay inside int16.
Weights random_weights(Random& rng, int h, int k, int o, int feature_range) {
    Weights w(h, k, o);
    for (auto& v : w.king_bucket) v = uint8_t(rng.between(0, k - 1));
    for (auto& v : w.feature_weights) v = int16_t(rng.between(-feature_range, feature_range));
    for (auto& v : w.feature_bias) v = int16_t(rng.between(-100, 300));
    for (auto& v : w.output_weights) v = int16_t(rng.between(-128, 128));
    for (auto& v : w.output_bias) v = rng.between(-20000, 20000);
    return w;
}

Square relative_king(const Position& pos, Color c) { return pos.king_square(c) ^ (c == WHITE ? 0 : 56); }

// The specification, one number at a time.
int reference(const Weights& w, const Position& pos) {
    int64_t sum = 0;
    const int64_t bucket = (popcount(pos.occupied()) - 2) * w.o / 32;
    for (Color c : {WHITE, BLACK}) {
        Square king = relative_king(pos, c);
        const bool mirrored = king % 8 >= 4;
        if (mirrored) king ^= 7;
        std::vector<int64_t> accumulator(w.feature_bias.begin(), w.feature_bias.end());
        for (Square s = 0; s < 64; ++s) {
            const Piece piece = pos.piece_on(s);
            if (piece == NO_PIECE) continue;
            const int square = s ^ (c == WHITE ? 0 : 56) ^ (mirrored ? 7 : 0);
            const int feature = 64 * (type_of(piece) + (color_of(piece) == c ? 0 : 6)) + square;
            const size_t row = (size_t(w.king_bucket[size_t(king)]) * 768 + size_t(feature)) * size_t(w.h);
            for (size_t i = 0; i < size_t(w.h); ++i) accumulator[i] += w.feature_weights[row + i];
        }
        const size_t half = size_t(bucket * 2 + (c == pos.side_to_move() ? 0 : 1)) * size_t(w.h);
        for (size_t i = 0; i < size_t(w.h); ++i) {
            const int64_t clamped = std::clamp<int64_t>(accumulator[i], 0, 255);
            sum += clamped * clamped * w.output_weights[half + i];
        }
    }
    const int64_t cp = (sum / 255 + w.output_bias[size_t(bucket)]) * 400 / (255 * 64);
    return int(std::clamp<int64_t>(cp, -MAX_EVAL, MAX_EVAL));
}

std::unique_ptr<const Network> load(const Weights& w) {
    std::string error;
    auto network = Network::parse(w.file(), error);
    if (!network) {
        std::printf("valid network rejected: %s\n", error.c_str());
        std::exit(1);
    }
    return std::make_unique<const Network>(std::move(*network));
}

constexpr const char* START_FENS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 b - - 0 1",
    "8/2p3P1/3p4/KP5r/1R3p1k/8/1p2P1P1/8 w - - 0 1",
};

struct Walker {
    Evaluator& evaluator;
    const Weights& weights;
    Random& rng;
    int compared = 0, mismatches = 0;
    int castling = 0, en_passant = 0, promotions = 0, null_moves = 0, mirror_changes = 0, bucket_changes = 0;

    void compare(const Position& pos) {
        const int expected = reference(weights, pos), actual = evaluator.evaluate(pos);
        ++compared;
        if (actual != expected && !mismatches++)
            std::printf("H %d K %d O %d: got %d, expected %d in %s\n", weights.h, weights.k, weights.o,
                        actual, expected, pos.fen().c_str());
    }

    Move choose(const MoveList& list) {
        std::vector<Move> special;
        for (Move m : list)
            if (m.kind() != Move::NORMAL) special.push_back(m);
        if (special.empty() || rng.one_in(2)) return list[rng.between(0, list.size - 1)];
        return special[size_t(rng.between(0, int(special.size()) - 1))];
    }

    void count(const Position& before, Move m, const Position& after) {
        castling += m.kind() == Move::CASTLING;
        en_passant += m.kind() == Move::EN_PASSANT;
        promotions += m.kind() == Move::PROMOTION;
        const Color us = before.side_to_move();
        const Square from = relative_king(before, us), to = relative_king(after, us);
        const bool from_mirrored = from % 8 >= 4, to_mirrored = to % 8 >= 4;
        mirror_changes += from_mirrored != to_mirrored;
        bucket_changes += weights.king_bucket[size_t(from ^ (from_mirrored ? 7 : 0))] !=
                          weights.king_bucket[size_t(to ^ (to_mirrored ? 7 : 0))];
    }

    // Visits a random tree the way a search does and returns the end of its main line.
    Position walk(const Position& pos, int depth) {
        if (rng.one_in(2)) compare(pos);
        MoveList list;
        generate(pos, ALL, list);
        if (!depth || !list.size) return pos;
        Position end = pos;
        for (int side_lines = rng.between(0, 2); side_lines >= 0; --side_lines) {
            Position next = pos;
            if (!pos.in_check() && rng.one_in(8)) {
                evaluator.push_null();
                next.make_null_move();
                ++null_moves;
            } else {
                const Move m = choose(list);
                evaluator.push(pos, m);
                next.make_move(m);
                count(pos, m, next);
            }
            end = walk(next, side_lines ? std::min(depth - 1, rng.between(0, 2)) : depth - 1);
            evaluator.pop();
        }
        if (rng.one_in(4)) compare(pos);
        return end;
    }
};

void test_incremental_matches_reference() {
    struct Shape { int h, k, o, feature_range; };
    Random rng{2026};
    for (const Shape& shape : {Shape{32, 1, 1, 1000}, Shape{96, 32, 32, 40}, Shape{256, 1, 8, 40},
                               Shape{384, 4, 8, 100}, Shape{512, 3, 5, 40}, Shape{1024, 2, 8, 400}}) {
        const Weights weights = random_weights(rng, shape.h, shape.k, shape.o, shape.feature_range);
        const auto network = load(weights);
        const auto evaluator = std::make_unique<Evaluator>(network.get());
        Walker walker{*evaluator, weights, rng};
        for (const char* fen : START_FENS) {
            Position root = pos_of(fen);
            for (int part = 0; part < 8; ++part) {
                evaluator->reset(root);
                root = walker.walk(root, MAX_PLY);
            }
        }
        std::printf("H %d K %d O %d: %d evaluations, %d mirror and %d bucket changes, %d castlings\n",
                    shape.h, shape.k, shape.o, walker.compared, walker.mirror_changes,
                    walker.bucket_changes, walker.castling);
        CHECK(walker.mismatches == 0);
        CHECK(walker.compared > 1000);
        CHECK(walker.castling && walker.en_passant && walker.promotions && walker.null_moves);
        CHECK(walker.mirror_changes && (shape.k == 1 || walker.bucket_changes));
    }
}

// The largest sums the format allows do not fit 32 bits, even when the result does.
void test_extreme_weights() {
    const Position pos = Position::startpos();
    for (int h : {32, 512, 1024}) {
        for (int own : {-128, 128}) {
            for (int opponent : {-128, 128}) {
                Weights w(h, 1, 1);
                std::fill(w.feature_bias.begin(), w.feature_bias.end(), int16_t(32767));
                std::fill_n(w.output_weights.begin(), h, int16_t(own));
                std::fill_n(w.output_weights.begin() + h, h, int16_t(opponent));
                w.output_bias[0] = own == opponent ? 0 : 5000;
                const auto network = load(w);
                Evaluator evaluator(network.get());
                CHECK(evaluator.evaluate(pos) == reference(w, pos));
                CHECK(evaluator.evaluate(pos) == (own != opponent ? 122 : own > 0 ? MAX_EVAL : -MAX_EVAL));
            }
        }
    }
    // Division truncates toward zero on both sides.
    Weights w(32, 1, 1);
    for (int bias : {-41, -40, 40, 41}) {
        w.output_bias[0] = bias;
        const auto network = load(w);
        CHECK(Evaluator(network.get()).evaluate(pos) == (bias == 41 ? 1 : bias == -41 ? -1 : 0));
    }
}

void test_bad_files_are_rejected() {
    Random rng{7};
    const std::string good = random_weights(rng, 64, 2, 4, 40).file();
    const auto accepted = [](const std::string& bytes) {
        std::string error;
        const bool ok = Network::parse(bytes, error).has_value();
        CHECK(ok == error.empty());
        return ok;
    };
    const auto with_byte = [&good](size_t offset, int value) {
        std::string bytes = good;
        bytes[offset] = char(value);
        return bytes;
    };
    CHECK(accepted(good));
    for (size_t size = 0; size < 100; ++size) CHECK(!accepted(good.substr(0, size)));
    CHECK(!accepted(good.substr(0, good.size() - 1)));
    CHECK(!accepted(good + '\0'));
    CHECK(!accepted(good + good));

    CHECK(!accepted(with_byte(0, 'X')));  // magic
    CHECK(!accepted(with_byte(4, 2)));    // version
    for (int h : {0, 32, 65, 80, 96}) CHECK(!accepted(with_byte(8, h)));
    for (int k : {0, 1, 3, 33}) CHECK(!accepted(with_byte(12, k)));
    for (int o : {0, 3, 5, 33}) CHECK(!accepted(with_byte(16, o)));
    for (size_t field : {8, 12, 16}) CHECK(!accepted(with_byte(field + 3, 0x80)));  // absurdly large
    CHECK(!accepted(with_byte(20 + 63, 2)));                                        // king bucket K
    for (int weight : {-129, 129}) {  // clamped activation times weight would overflow int16
        Weights w(32, 1, 1);
        w.output_weights.back() = int16_t(weight);
        CHECK(!accepted(w.file()));
    }
    for (int i = 0; i < 2000; ++i) {
        std::string bytes = good;
        for (int n = rng.between(1, 4); n > 0; --n)
            bytes[size_t(rng.between(0, 19))] = char(rng.between(0, 255));
        if (bytes != good) CHECK(!accepted(bytes));
    }
}

void test_without_a_network() {
    Evaluator evaluator(nullptr);
    const Position pos = Position::startpos();
    evaluator.reset(pos);
    evaluator.push(pos, Move(12, 28));
    evaluator.push_null();
    evaluator.pop();
    evaluator.pop();
    CHECK(evaluator.evaluate(pos) == 12);  // only the side to move counts in a symmetric position
    // Whatever the engine itself uses, embedded network included, must load and stay in range.
    CHECK(std::abs(Evaluator().evaluate(pos)) <= MAX_EVAL);
}

// Full-width trees from middlegames and endgames: every position is evaluated, as in a real search.
struct Tree {
    Evaluator* evaluator;  // null: only generate and make the moves
    uint64_t positions = 0;
    int64_t checksum = 0;

    void visit(const Position& pos, int depth) {
        ++positions;
        if (evaluator) checksum += evaluator->evaluate(pos);
        if (!depth) return;
        MoveList list;
        generate(pos, ALL, list);
        for (Move m : list) {
            Position next = pos;
            if (evaluator) evaluator->push(pos, m);
            next.make_move(m);
            visit(next, depth - 1);
            if (evaluator) evaluator->pop();
        }
    }
};

double seconds_per_position(Evaluator* evaluator) {
    Tree tree{evaluator};
    const auto start = std::chrono::steady_clock::now();
    for (const char* fen : {"r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2PP1N2/PP3PPP/RNBQ1RK1 w - - 0 7",
                            "2rq1rk1/pb2bppp/1p2pn2/2p5/3P4/1PN1PN2/PB2BPPP/2RQ1RK1 w - - 0 13",
                            "6k1/5pp1/7p/8/1r6/4P1P1/5P1P/3R2K1 b - - 0 30",
                            "8/5pk1/4p1p1/3pP2p/3P1P1P/5KP1/8/8 w - - 0 40"}) {
        const Position root = pos_of(fen);
        if (evaluator) evaluator->reset(root);
        tree.visit(root, 3);
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    const volatile int64_t sink = tree.checksum;  // keeps the evaluations alive
    static_cast<void>(sink);
    return elapsed.count() / double(tree.positions);
}

// Takes turns and keeps the best of many rounds, because the machine is rarely idle.
void bench() {
    struct Candidate {
        std::string name;
        std::unique_ptr<const Network> network;
        std::unique_ptr<Evaluator> evaluator;
        double best = 1;
    };
    std::vector<Candidate> candidates(2);
    candidates[0].name = "moves only";
    candidates[1].name = "handcrafted";
    candidates[1].evaluator = std::make_unique<Evaluator>(nullptr);
    Random rng{1};
    for (int k : {1, 4}) {
        for (int h : {256, 384, 512}) {
            Candidate c;
            c.name = "H " + std::to_string(h) + " K " + std::to_string(k);
            c.network = load(random_weights(rng, h, k, 8, 40));
            c.evaluator = std::make_unique<Evaluator>(c.network.get());
            candidates.push_back(std::move(c));
        }
    }
    for (int round = 0; round < 60; ++round)
        for (Candidate& c : candidates) c.best = std::min(c.best, seconds_per_position(c.evaluator.get()));
    for (const Candidate& c : candidates) {
        const double evaluation = c.best - candidates[0].best;
        std::printf("%-12s %5.1f M positions/s", c.name.c_str(), 1e-6 / c.best);
        if (c.evaluator)
            std::printf(", evaluation alone %4.1f ns = %5.1f M/s", evaluation * 1e9, 1e-6 / evaluation);
        std::printf("\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "bench") {
        bench();
        return 0;
    }
    test_incremental_matches_reference();
    test_extreme_weights();
    test_bad_files_are_rejected();
    test_without_a_network();
    std::printf(failures ? "%d checks failed\n" : "nnue: all checks passed\n", failures);
    return failures != 0;
}
