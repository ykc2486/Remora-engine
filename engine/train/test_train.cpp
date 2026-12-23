#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>

#include "../tests/check.h"
#include "dataset.h"
#include "lc0.h"
#include "model.h"
#include "selfplay.h"

using namespace remora;
using namespace remora::train;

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

// A position with White to move as Lc0 stores it, with a search result of `q`.
Lc0Position lc0_position(const char* fen, float q, uint16_t best_move) {
    const Position pos = Position::from_fen(fen).value();
    Lc0Position result{};
    result.version = 6;
    result.input_format = 1;
    for (Square s = 0; s < 64; ++s)
        if (pos.piece_on(s) != NO_PIECE) result.planes[pos.piece_on(s)] |= bb(s ^ 7);
    result.rule50 = uint8_t(pos.rule50());
    result.best_q = q;
    result.result_q = 1;
    result.best_move = best_move;
    return result;
}

void test_lc0() {
    constexpr uint16_t A1B1 = 0, A7A8_QUEEN = 1792;
    const char* const quiet = "4k3/8/8/3p4/8/8/P7/R3K3 w - - 7 1";
    const auto record = from_lc0(lc0_position(quiet, 0.5f, A1B1), 9, 1);
    CHECK(record && without_move_number(*unpack(*record)) == without_move_number(*Position::from_fen(quiet)));
    // An expected score of 75 % is 400 * ln(3) centipawns.
    CHECK(record && record->score == 439 && record->result() == 2 && record->game == 9);
    CHECK(from_lc0(lc0_position(quiet, -0.5f, A1B1), 9, 0.5f)->score == -220);
    CHECK(from_lc0(lc0_position(quiet, 1, A1B1), 9, 1)->score == 3000);

    CHECK(!from_lc0(lc0_position("4k3/8/8/8/8/8/8/Rn2K3 w - - 0 1", 0, A1B1), 9, 1));     // capture
    CHECK(!from_lc0(lc0_position("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", 0, A7A8_QUEEN), 9, 1));  // promotion
    CHECK(!from_lc0(lc0_position("4k3/8/8/8/8/8/4r3/R3K3 w - - 0 1", 0, A1B1), 9, 1));    // in check
    Lc0Position other = lc0_position(quiet, 0, A1B1);
    other.input_format = 3;
    CHECK(!from_lc0(other, 9, 1));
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

// Positions from random games, scored by material so that there is something to learn.
std::vector<Record> sample_records(int games) {
    std::vector<Record> records;
    std::mt19937_64 rng(7);
    uint32_t game = 0;
    random_games(games, [&](const Position& pos) {
        if (pos.fullmove() == 1 && pos.side_to_move() == WHITE) game = uint32_t(rng());
        int score = 0;
        constexpr int VALUE[5] = {100, 300, 300, 500, 900};
        for (PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN})
            score += VALUE[pt] * (popcount(pos.pieces(pos.side_to_move(), pt)) -
                                  popcount(pos.pieces(~pos.side_to_move(), pt)));
        records.push_back(pack(pos, score, game));
        records.back().set_result(score > 200 ? 2 : score < -200 ? 0 : 1);
    });
    return records;
}

void test_gradients() {
    const auto records = sample_records(20);
    const std::span<const Record> batch(records.data(), 500);
    ThreadPool pool(2);
    Model model(32, 4, 2);
    model.gradient(batch, 0.3f, pool);
    std::vector<float> gradient(model.parameters());
    for (size_t i = 0; i < gradient.size(); ++i) gradient[i] = model.gradient_of(i);

    // The largest gradients are checked one by one, which covers every kind of weight.
    std::vector<size_t> order(gradient.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return std::abs(gradient[a]) > std::abs(gradient[b]); });
    const size_t features = 4 * FEATURES * Model::TILE;
    int feature_weights = 0, feature_bias = 0, output_weights = 0, output_bias = 0;
    const double here = model.loss(batch, 0.3f, pool);
    const auto check = [&](size_t i, int& kind) {
        constexpr float STEP = 5e-4f;
        const float before = model.parameter(i);
        model.parameter(i) = before + STEP;
        const double right = (model.loss(batch, 0.3f, pool) - here) / STEP;
        model.parameter(i) = before - STEP;
        const double left = (here - model.loss(batch, 0.3f, pool)) / STEP;
        model.parameter(i) = before;
        // Rounded weights can put a neuron exactly on the kink at 1, where the two slopes differ.
        const double slack = 0.02 * std::abs(gradient[i]) + 2e-6;
        CHECK(gradient[i] > std::min(left, right) - slack && gradient[i] < std::max(left, right) + slack);
        ++kind;
    };
    for (size_t i : order) {
        if (i < features && feature_weights < 50) check(i, feature_weights);
        else if (i >= features && i < features + 32 && feature_bias < 10) check(i, feature_bias);
        else if (i >= gradient.size() - 32 && output_bias < 2) check(i, output_bias);
        else if (i >= features + 32 && i < gradient.size() - 32 && output_weights < 50)
            check(i, output_weights);
    }
    CHECK(feature_weights == 50 && feature_bias == 10 && output_weights == 50 && output_bias == 2);

    // A weight whose feature never occurs (a pawn on a1) gets no gradient.
    CHECK(gradient[0] == 0);
}

// Trains briefly, so that weights are not just their random start.
Model trained_model(const std::vector<Record>& records, ThreadPool& pool) {
    Model model(64, 4, 8);
    const std::span<const Record> all(records);
    const double before = model.loss(all.first(4096), 0.3f, pool);
    for (size_t i = 0; i < 600; ++i) {
        model.gradient(all.subspan(i * 512 % (all.size() - 512), 512), 0.3f, pool);
        model.step(0.004f, pool);
    }
    CHECK(model.loss(all.first(4096), 0.3f, pool) < before / 3);
    return model;
}

void test_quantised(const std::string& directory) {
    const auto records = sample_records(100);
    ThreadPool pool(3);
    Model model = trained_model(records, pool);
    for (size_t i = 0; i < model.parameters(); ++i) CHECK(std::abs(model.parameter(i)) <= WEIGHT_LIMIT);
    const NetworkFile net = model.quantise();

    double worst = 0, total = 0;
    const size_t count = 3000;
    model.loss({records.data(), count}, 0.3f, pool);
    for (size_t i = 0; i < count; ++i) {
        const double exact = double(EVAL_SCALE) * model.results()[i];
        const double miss = std::abs(evaluate(net, *unpack(records[i])) - exact);
        worst = std::max(worst, miss);
        total += miss;
    }
    std::printf("quantised against float: mean %.2f cp, worst %.2f cp\n", total / count, worst);
    CHECK(worst < 1.5);  // the integer division truncates

    // The same position with colours swapped and the board turned must get the same evaluation.
    const auto value = [&](const char* fen) { return evaluate(net, *Position::from_fen(fen)); };
    CHECK(value("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3") ==
          value("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3"));
    CHECK(value("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") > 25);
    CHECK(value("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1") < -25);

    // File layout, read back by offsets from the specification.
    const std::string path = directory + "/net.rnn";
    CHECK(save_network(net, path));
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    const size_t H = 64, K = 4, O = 8;
    CHECK(bytes.size() == 4 + 16 + 64 + 2 * K * 768 * H + 2 * H + 2 * O * 2 * H + 4 * O);
    const auto at = [&](size_t offset, auto value_type) {
        std::memcpy(&value_type, &bytes[offset], sizeof(value_type));
        return value_type;
    };
    CHECK(!std::memcmp(bytes.data(), "RMRA", 4));
    CHECK(at(4, uint32_t()) == 1 && at(8, uint32_t()) == H);
    CHECK(at(12, uint32_t()) == K && at(16, uint32_t()) == O);
    CHECK(bytes[20] == 0 && bytes[20 + 3] == 1 && bytes[20 + 6] == 0 && bytes[20 + 63] == 3);
    const size_t weights = 84, bias = weights + 2 * K * 768 * H;
    const size_t output = bias + 2 * H, last = output + 4 * O * H;
    // White king on b1 (bucket 0) seen by White, neuron 5; then the third bucket's enemy queen on d8.
    const size_t king = 64 * 5 + 1, queen = 2 * 768 + 64 * (4 + 6) + 59;
    CHECK(at(weights + 2 * (king * H + 5), int16_t()) == net.feature_weights[king * H + 5]);
    CHECK(at(weights + 2 * (queen * H + 40), int16_t()) == net.feature_weights[queen * H + 40]);
    CHECK(at(bias + 2 * 63, int16_t()) == net.feature_bias[63]);
    CHECK(at(output + 2 * (7 * 2 * H + H + 9), int16_t()) == net.output_weights[7 * 2 * H + H + 9]);
    CHECK(at(last + 4 * 7, int32_t()) == net.output_bias[7]);

    const auto back = load_network(path);
    CHECK(back && back->king_bucket == net.king_bucket && back->feature_weights == net.feature_weights &&
          back->feature_bias == net.feature_bias && back->output_weights == net.output_weights &&
          back->output_bias == net.output_bias);
    std::filesystem::resize_file(path, bytes.size() - 1);
    CHECK(!load_network(path));
    NetworkFile overflowing = net;
    overflowing.feature_bias[3] = -16001;
    CHECK(!save_network(overflowing, path));
}

void test_checkpoint(const std::string& directory) {
    const auto records = sample_records(40);
    ThreadPool pool(2);
    Model model = trained_model(records, pool);
    CHECK(model.save(directory + "/net.ckpt", 3));
    int epoch = 0;
    auto restored = Model::load(directory + "/net.ckpt", epoch);
    CHECK(restored && epoch == 3);
    if (!restored) return;
    // One more identical step must end in identical weights.
    for (Model* m : {&model, &*restored}) {
        m->gradient({records.data(), 1000}, 0.3f, pool);
        m->step(0.001f, pool);
    }
    bool same = true;
    for (size_t i = 0; i < model.parameters(); ++i) same &= model.parameter(i) == restored->parameter(i);
    CHECK(same);
    CHECK(!Model::load(directory + "/missing.ckpt", epoch));
}

void test_dataset(const std::string& directory) {
    auto records = sample_records(300);
    for (size_t i = 0; i < records.size(); ++i) records[i].score = int16_t(i % 30000);  // tells records apart
    const std::vector<std::string> paths = {directory + "/a.bin", directory + "/b.bin"};
    const size_t half = records.size() / 2;
    const auto write = [](const std::string& path, const Record* data, size_t count, size_t extra_bytes) {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data), std::streamsize(count * sizeof(Record) + extra_bytes));
    };
    write(paths[0], records.data(), half, 13);  // ends in a torn record
    write(paths[1], &records[half], records.size() - half, 0);

    Dataset dataset(paths, 10000);  // much smaller than the data
    CHECK(dataset.error().empty());
    CHECK(dataset.training_size() + dataset.validation().size() == records.size());
    std::set<uint32_t> held_out;
    for (const Record& r : dataset.validation()) held_out.insert(r.game);

    const auto pass = [&](int epoch) {
        std::vector<std::pair<uint32_t, int>> seen;
        dataset.start_epoch(epoch);
        for (auto batch = dataset.next(1000); !batch.empty(); batch = dataset.next(1000))
            for (const Record& r : batch) {
                CHECK(!held_out.count(r.game));
                seen.emplace_back(r.game, r.score);
            }
        return seen;
    };
    auto first = pass(0), again = pass(0), second = pass(1);
    CHECK(first == again && first != second);
    CHECK(first.size() == dataset.training_size() / 1000 * 1000);
    std::sort(first.begin(), first.end());
    CHECK(std::adjacent_find(first.begin(), first.end()) == first.end());  // nothing twice
    CHECK(!Dataset({directory + "/missing.bin"}, 1000).error().empty());
}

}  // namespace

int main() {
    const auto directory = std::filesystem::temp_directory_path() /
                           ("remora_train_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directory(directory);
    test_records();
    test_lc0();
    test_selfplay();
    test_gradients();
    test_quantised(directory.string());
    test_checkpoint(directory.string());
    test_dataset(directory.string());
    std::filesystem::remove_all(directory);
    std::printf("%s\n", failures ? "FAILED" : "train tests passed");
    return failures != 0;
}
