// Self-play data generator: datagen OUT.bin [--threads N] [--nodes N] [--positions N]
// Appends to OUT.bin until it has added N positions or is interrupted (Ctrl-C keeps every finished game).
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>

#include "selfplay.h"

using namespace remora;
using namespace remora::train;

namespace {

constexpr size_t BUFFER_RECORDS = 2048;  // per thread; the most a killed run can lose
constexpr size_t HASH_MB = 4;            // plenty for a few thousand nodes per move, and quick to clear

std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
extern "C" void on_signal(int) { stopping = true; }

struct Shared {
    std::mutex mutex;
    std::FILE* file = nullptr;
    uint64_t target = 0;
    uint64_t positions = 0, games = 0, endgames = 0;
    uint64_t results[3] = {};
};

void worker(Shared& shared, uint64_t seed, uint64_t nodes) {
    std::mt19937_64 rng(seed);
    Searcher searcher(HASH_MB);
    std::vector<Record> buffer;
    uint64_t results[3] = {};
    while (true) {
        const bool last = stopping;
        if (last || buffer.size() >= BUFFER_RECORDS) {
            const std::lock_guard lock(shared.mutex);
            // The stream is unbuffered, so whole records reach the kernel here.
            if (std::fwrite(buffer.data(), sizeof(Record), buffer.size(), shared.file) != buffer.size()) {
                std::perror("datagen: write failed");
                stopping = true;
                return;
            }
            shared.positions += buffer.size();
            for (const Record& r : buffer) shared.endgames += popcount(r.occupied) <= 12;
            for (int i = 0; i < 3; ++i) {
                shared.results[i] += results[i];
                shared.games += results[i];
                results[i] = 0;
            }
            buffer.clear();
            if (shared.positions >= shared.target) stopping = true;
        }
        if (last) return;
        const Game game = play_game(searcher, rng, nodes);
        buffer.insert(buffer.end(), game.records.begin(), game.records.end());
        ++results[game.white_result];
    }
}

}  // namespace

int main(int argc, char** argv) {
    int threads = 1;
    uint64_t nodes = 5000, positions = UINT64_MAX;
    bool usage = argc < 2 || argv[1][0] == '-';
    for (int i = 2; i < argc && !usage; i += 2) {
        const uint64_t value = i + 1 < argc ? std::strtoull(argv[i + 1], nullptr, 10) : 0;
        if (!value) usage = true;
        else if (!std::strcmp(argv[i], "--threads")) threads = int(value);
        else if (!std::strcmp(argv[i], "--nodes")) nodes = value;
        else if (!std::strcmp(argv[i], "--positions")) positions = value;
        else usage = true;
    }
    if (usage) {
        std::fprintf(stderr, "usage: datagen OUT.bin [--threads N] [--nodes N] [--positions N]\n");
        return 2;
    }

    // A killed run can leave a torn record at the end; cut it off before appending.
    std::error_code error;
    const auto size = std::filesystem::file_size(argv[1], error);
    if (!error && size % sizeof(Record)) std::filesystem::resize_file(argv[1], size - size % sizeof(Record));
    Shared shared;
    shared.target = positions;
    shared.file = std::fopen(argv[1], "ab");
    if (!shared.file) {
        std::perror(argv[1]);
        return 1;
    }
    std::setvbuf(shared.file, nullptr, _IONBF, 0);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    std::random_device device;
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; ++i)
        pool.emplace_back(worker, std::ref(shared), (uint64_t(device()) << 32) ^ device(), nodes);

    const auto start = std::chrono::steady_clock::now();
    const auto report = [&] {
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const std::lock_guard lock(shared.mutex);
        const double p = double(std::max<uint64_t>(shared.positions, 1));
        const double g = double(std::max<uint64_t>(shared.games, 1));
        std::printf("%.0fs  %llu positions  %.0f/s (%.0f per thread)  %llu games  "
                    "White +%.0f%% =%.0f%% -%.0f%%  %.0f%% with at most 12 pieces\n",
                    seconds, static_cast<unsigned long long>(shared.positions), p / seconds,
                    p / seconds / threads, static_cast<unsigned long long>(shared.games),
                    100 * double(shared.results[2]) / g, 100 * double(shared.results[1]) / g,
                    100 * double(shared.results[0]) / g, 100 * double(shared.endgames) / p);
        std::fflush(stdout);
    };
    for (int tick = 1; !stopping; ++tick) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (tick % 10 == 0) report();
    }
    for (std::thread& t : pool) t.join();
    report();
    return std::fclose(shared.file) == 0 ? 0 : 1;
}
