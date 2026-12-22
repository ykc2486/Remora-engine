// Network trainer.
//   trainer train OUT.rnn DATA... [options]   writes OUT.rnn and OUT.rnn.ckpt after every epoch
//   trainer resume OUT.rnn DATA... [options]  continues from OUT.rnn.ckpt
//   trainer eval NET.rnn FEN...               prints the exact integer evaluation, side to move
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numbers>

#include "dataset.h"
#include "model.h"

using namespace remora;
using namespace remora::train;

namespace {

constexpr size_t POOL_POSITIONS = size_t(1) << 23;

int usage() {
    std::fprintf(stderr,
                 "usage: trainer train|resume OUT.rnn DATA... [options]\n"
                 "       trainer eval NET.rnn FEN...\n"
                 "options: --hidden N (384; a multiple of 32)  --buckets N (1; or 4, 8)\n"
                 "         --outputs N (8; at most 32)  --epochs N (8)  --batch N (2048)\n"
                 "         --rate X (0.001)  --result-weight X (0.1)  --threads N (1)\n");
    return 2;
}

struct Options {
    int hidden = 384, buckets = 1, outputs = 8, epochs = 8, batch = 2048, threads = 1;
    double rate = 0.001;
    // Judge this by games, not by validation loss: 0.6 fits unseen results better, yet played
    // about 280 Elo weaker than 0.3, because the network memorises who won each training game.
    double result_weight = 0.1;

    bool set(const std::string& name, const std::string& text) {
        const auto parse = [&](auto& value) {
            const char* end = text.data() + text.size();
            const auto [stop, error] = std::from_chars(text.data(), end, value);
            return error == std::errc() && stop == end;
        };
        if (name == "--hidden") return parse(hidden);
        if (name == "--buckets") return parse(buckets);
        if (name == "--outputs") return parse(outputs);
        if (name == "--epochs") return parse(epochs);
        if (name == "--batch") return parse(batch);
        if (name == "--threads") return parse(threads);
        if (name == "--rate") return parse(rate);
        if (name == "--result-weight") return parse(result_weight);
        return false;
    }
    bool valid() const {
        return hidden > 0 && hidden <= MAX_HIDDEN && hidden % Model::TILE == 0 && king_bucket_map(buckets) &&
               outputs > 0 && outputs <= MAX_OUTPUTS && epochs > 0 && batch > 0 && batch <= 1 << 22 &&
               threads > 0 && threads <= 1024 && rate > 0 && result_weight >= 0 && result_weight <= 1;
    }
};

double validation_loss(Model& model, const std::vector<Record>& records, float result_weight,
                       ThreadPool& pool) {
    double total = 0;
    for (size_t at = 0; at < records.size(); at += 16384) {
        const size_t size = std::min<size_t>(16384, records.size() - at);
        total += double(size) * model.loss({&records[at], size}, result_weight, pool);
    }
    return total / double(records.size());
}

int run_training(const std::string& out, const std::vector<std::string>& data, const Options& options,
                 bool resume) {
    int epoch = 0;
    std::optional<Model> model;
    if (resume) model = Model::load(out + ".ckpt", epoch);
    else model.emplace(options.hidden, options.buckets, options.outputs);
    if (!model) {
        std::fprintf(stderr, "cannot read %s.ckpt\n", out.c_str());
        return 1;
    }
    Dataset dataset(data, POOL_POSITIONS);
    if (!dataset.error().empty()) {
        std::fprintf(stderr, "%s\n", dataset.error().c_str());
        return 1;
    }
    const size_t batch = size_t(options.batch), batches = dataset.training_size() / batch;
    if (!batches) {
        std::fprintf(stderr, "fewer positions than one batch\n");
        return 1;
    }
    const std::vector<Record>& validation = dataset.validation();
    std::printf("%zu training and %zu validation positions\n", dataset.training_size(), validation.size());

    ThreadPool pool(options.threads);
    const float weight = float(options.result_weight);
    std::printf("epoch %d: validation loss %.6f\n", epoch, validation_loss(*model, validation, weight, pool));
    for (; epoch < options.epochs; ++epoch) {
        const auto start = std::chrono::steady_clock::now();
        double loss = 0;
        dataset.start_epoch(epoch);
        for (size_t i = 0; i < batches; ++i) {
            loss += model->gradient(dataset.next(batch), weight, pool);
            // Cosine from the full rate down to a hundredth of it.
            const double done = (epoch + double(i) / double(batches)) / options.epochs;
            const double fraction = 0.01 + 0.99 * (1 + std::cos(std::numbers::pi * done)) / 2;
            model->step(float(options.rate * fraction), pool);
        }
        const std::chrono::duration<double> time = std::chrono::steady_clock::now() - start;
        std::printf("epoch %d: training loss %.6f, validation loss %.6f, %.0f positions/s\n", epoch + 1,
                    loss / double(batches), validation_loss(*model, validation, weight, pool),
                    double(batches * batch) / time.count());
        std::fflush(stdout);
        // Replace the checkpoint only once the new one is complete.
        std::error_code error;
        if (!save_network(model->quantise(), out) || !model->save(out + ".ckpt.tmp", epoch + 1) ||
            (std::filesystem::rename(out + ".ckpt.tmp", out + ".ckpt", error), error)) {
            std::fprintf(stderr, "cannot write %s\n", out.c_str());
            return 1;
        }
    }
    return 0;
}

int evaluate_positions(const std::string& path, const std::vector<std::string>& fens) {
    const auto net = load_network(path);
    if (!net) {
        std::fprintf(stderr, "%s is not a version 1 network\n", path.c_str());
        return 1;
    }
    for (const std::string& fen : fens) {
        const auto pos = Position::from_fen(fen);
        if (!pos) {
            std::fprintf(stderr, "bad FEN: %s\n", fen.c_str());
            return 1;
        }
        std::printf("%d\n", evaluate(*net, *pos));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args(argv + 1, argv + argc);
    if (args.size() < 3) return usage();
    if (args[0] == "eval") return evaluate_positions(args[1], {args.begin() + 2, args.end()});
    if (args[0] != "train" && args[0] != "resume") return usage();
    std::vector<std::string> data;
    Options options;
    for (size_t i = 2; i < args.size(); ++i) {
        if (args[i].rfind("--", 0) != 0) data.push_back(args[i]);
        else if (i + 1 == args.size() || !options.set(args[i], args[i + 1])) return usage();
        else ++i;
    }
    if (data.empty() || !options.valid()) return usage();
    return run_training(args[1], data, options, args[0] == "resume");
}
