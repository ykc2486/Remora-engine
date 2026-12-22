#include "runner.h"

#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <thread>

#include "game.h"
#include "movegen.h"

namespace match {

using namespace remora;

void EngineStats::add(const EngineStats& other) {
    moves += other.moves;
    depth += other.depth;
    nodes += other.nodes;
    ms += other.ms;
    crashes += other.crashes;
    timeouts += other.timeouts;
    illegal += other.illegal;
}

namespace {

std::string elo_text(const Penta& penta) {
    const Estimate e = estimate(penta);
    char text[64];
    std::snprintf(text, sizeof text, "Elo %+.1f +/- %.1f", e.elo + 0.0, e.margin);  // + 0.0: no "-0.0"
    return text;
}

struct Shared {
    Shared(const Config& c, int read_end, int write_end) : config(c), stop_read(read_end), stop_write(write_end) {}

    const Config& config;
    const int stop_read, stop_write;
    std::atomic<int> next_pair{0};
    std::mutex mutex;  // guards everything below, and stdout
    Summary summary;
    std::ofstream pgn;

    void stop() {
        const char byte = 0;
        [[maybe_unused]] const ssize_t n = write(stop_write, &byte, 1);
    }
    bool stopped() const {
        pollfd fd{stop_read, POLLIN, 0};
        return poll(&fd, 1, 0) > 0;
    }
};

class Worker {
   public:
    explicit Worker(Shared& shared) : shared_(shared), config_(shared.config) {
        for (int i = 0; i < 2; ++i)
            engines_[i] = std::make_unique<Engine>(config_.engines[i], shared.stop_read);
    }

    void run() {
        const int pairs = config_.games / 2;
        int pair;
        while (!shared_.stopped() && (pair = shared_.next_pair++) < pairs) {
            const auto start = opening(pair);
            if (!start) return;
            int points = 0;  // of A, in half points
            for (int second = 0; second < 2; ++second) {
                const auto result = play(*start, second, pair * 2 + second + 1);
                if (!result) return;
                points += *result;
                if (!record(*result, second ? points : -1)) return;
            }
        }
    }

    // Failures outside a recorded game (on openings, or before a stop) still belong in the summary.
    void flush_failures() {
        const std::lock_guard<std::mutex> lock(shared_.mutex);
        for (int i = 0; i < 2; ++i) {
            EngineStats& total = shared_.summary.engines[i];
            total.crashes += stats_[i].crashes;
            total.timeouts += stats_[i].timeouts;
            total.illegal += stats_[i].illegal;
        }
    }

   private:
    const std::string& name(int i) const { return config_.engines[i].name; }

    void fatal(const std::string& why) {
        const std::lock_guard<std::mutex> lock(shared_.mutex);
        if (shared_.summary.error.empty()) shared_.summary.error = why;
        shared_.stop();
    }

    // Makes engine `i` ready for a new game. CRASHED and TIMEOUT mean it failed on ucinewgame; a
    // process that cannot even be started ends the match.
    Status prepare(int i) {
        Engine& engine = *engines_[i];
        if (!engine.running()) {
            const Status status = engine.start(config_.timeout_ms);
            if (status != Status::OK) {
                if (status != Status::STOPPED) fatal("cannot start engine " + name(i));
                return Status::STOPPED;
            }
        }
        return engine.new_game(config_.timeout_ms);
    }

    // Counts and reports a failure of engine `i`, which is restarted before its next game.
    void fail(int i, Status status, const std::string& what) {
        engines_[i]->kill();
        EngineStats& stats = stats_[i];
        const char* text = "made an illegal move";
        if (status == Status::CRASHED) ++stats.crashes, text = "crashed";
        else if (status == Status::TIMEOUT) ++stats.timeouts, text = "timed out";
        else ++stats.illegal;
        const std::lock_guard<std::mutex> lock(shared_.mutex);
        std::printf("engine %s %s %s\n", name(i).c_str(), text, what.c_str());
        std::fflush(stdout);
    }

    // The same pair index always gives the same opening, however the pairs are spread over workers.
    std::optional<Position> opening(int pair) {
        if (!config_.openings.empty())
            return Position::from_fen(config_.openings[size_t(pair) % config_.openings.size()]);
        std::seed_seq seed{uint32_t(config_.seed), uint32_t(config_.seed >> 32), uint32_t(pair)};
        std::mt19937_64 random(seed);
        int failed = 0;
        for (int attempt = 0;; ++attempt) {
            if (shared_.stopped()) return std::nullopt;
            Game game(Position::startpos());
            for (int ply = 0; ply < config_.random_plies && !game.outcome(); ++ply) {
                MoveList list;
                generate(game.position(), ALL, list);
                game.play(list[int(random() % uint64_t(list.size))].uci());
            }
            if (game.outcome()) continue;
            if (!config_.balance_nodes || attempt >= 100) return game.position();
            Status status = prepare(0);
            Reply reply;
            if (status == Status::OK) {
                reply = engines_[0]->go(game.uci_position(), "nodes " + std::to_string(config_.balance_nodes),
                                        config_.timeout_ms);
                status = reply.status;
            }
            if (status == Status::STOPPED) return std::nullopt;
            if (status != Status::OK) {
                fail(0, status, "while judging an opening: " + game.position().fen());
                if (++failed == 3) {
                    fatal("engine " + name(0) + " keeps failing on openings");
                    return std::nullopt;
                }
            } else if (reply.score && std::abs(*reply.score) <= config_.balance_cp) {
                return game.position();
            }
        }
    }

    // Returns A's half points, or nothing if the match is stopping. A is black in the second game.
    std::optional<int> play(const Position& start, int second, int number) {
        const int white = second;  // index of the engine playing White
        Game game(start);
        Adjudicator adjudicator(config_.adjudicate_wins, config_.adjudicate_draws);
        std::optional<Outcome> end;

        const auto forfeit = [&](int i, Status status, const std::string& detail) {
            fail(i, status,
                 detail + "in game " + std::to_string(number) + " and loses it; " + game.position().fen());
            end = Outcome{i == white ? BLACK_WINS : WHITE_WINS, "forfeit"};
        };

        for (int i = 0; i < 2 && !end; ++i) {
            const Status status = prepare(i);
            if (status == Status::STOPPED) return std::nullopt;
            if (status != Status::OK) forfeit(i, status, "");
        }
        while (!end && !(end = game.outcome())) {
            const Color us = game.position().side_to_move();
            const int i = us == WHITE ? white : white ^ 1;
            const EngineSpec& spec = config_.engines[i];
            const std::string limit = spec.nodes ? "nodes " + std::to_string(spec.nodes)
                                                 : "movetime " + std::to_string(spec.movetime_ms);
            const int timeout = spec.nodes ? config_.timeout_ms : spec.movetime_ms + config_.margin_ms;
            const Reply reply = engines_[i]->go(game.uci_position(), limit, timeout);
            if (reply.status == Status::STOPPED) return std::nullopt;
            if (reply.status != Status::OK) {
                forfeit(i, reply.status, "");
                break;
            }
            EngineStats& stats = stats_[i];
            ++stats.moves;
            stats.depth += uint64_t(reply.depth);
            stats.nodes += reply.nodes;
            stats.ms += reply.ms;
            const int fullmove = game.position().fullmove();
            if (!game.play(reply.bestmove)) {
                forfeit(i, Status::OK, "('" + reply.bestmove.substr(0, 10) + "') ");
                break;
            }
            std::optional<int> score = reply.score;
            if (score && us == BLACK) score = -*score;
            // The rules come first: a mate or a draw on the board overrides the scores.
            if (!(end = game.outcome())) end = adjudicator.add(score, fullmove);
        }

        if (shared_.pgn.is_open()) {
            const std::lock_guard<std::mutex> lock(shared_.mutex);
            shared_.pgn << game.pgn(name(white), name(white ^ 1), number, *end) << std::flush;
        }
        if (end->result == DRAWN) return 1;
        return (end->result == WHITE_WINS) == (white == 0) ? 2 : 0;
    }

    // Adds one game, and its pair if `pair_points` >= 0. False once the match is decided.
    bool record(int points, int pair_points) {
        const std::lock_guard<std::mutex> lock(shared_.mutex);
        Summary& s = shared_.summary;
        if (s.verdict) return false;  // games finishing after the decision do not count
        ++(points == 2 ? s.wins : points == 1 ? s.draws : s.losses);
        for (int i = 0; i < 2; ++i) s.engines[i].add(stats_[i]);
        stats_[0] = stats_[1] = {};
        if (pair_points >= 0) ++s.penta[size_t(pair_points)];
        if (config_.sprt) s.verdict = sprt_verdict(s.penta, config_.elo0, config_.elo1);
        const int played = s.wins + s.draws + s.losses;
        if (s.verdict || (config_.report_every > 0 && played % config_.report_every == 0)) {
            std::printf("games %d: +%d =%d -%d, %s", played, s.wins, s.draws, s.losses,
                        elo_text(s.penta).c_str());
            if (config_.sprt && pairs(s.penta) >= SPRT_MIN_PAIRS)
                std::printf(", LLR %.2f (%.2f, %.2f)", llr(s.penta, config_.elo0, config_.elo1), -SPRT_BOUND,
                            SPRT_BOUND);
            std::printf("\n");
            std::fflush(stdout);
        }
        if (s.verdict) shared_.stop();
        return !s.verdict;
    }

    Shared& shared_;
    const Config& config_;
    std::unique_ptr<Engine> engines_[2];
    EngineStats stats_[2];  // not yet added to the summary
};

}  // namespace

Summary run_match(const Config& config, int stop_read, int stop_write) {
    Shared shared(config, stop_read, stop_write);
    if (!config.pgn.empty()) {
        shared.pgn.open(config.pgn, std::ios::app);
        if (!shared.pgn) {
            shared.summary.error = "cannot write " + config.pgn;
            return shared.summary;
        }
    }
    std::vector<std::thread> threads;
    for (int i = 0; i < std::min(config.concurrency, config.games / 2); ++i)
        threads.emplace_back([&shared] {
            Worker worker(shared);
            worker.run();
            worker.flush_failures();
        });
    for (std::thread& thread : threads) thread.join();
    return shared.summary;
}

void print_summary(const Config& config, const Summary& s) {
    const int played = s.wins + s.draws + s.losses;
    std::printf("\n%s vs %s: %d games, +%d =%d -%d\n", config.engines[0].name.c_str(),
                config.engines[1].name.c_str(), played, s.wins, s.draws, s.losses);
    std::printf("pairs [0, 0.5, 1, 1.5, 2]: %d %d %d %d %d\n", s.penta[0], s.penta[1], s.penta[2], s.penta[3],
                s.penta[4]);
    std::printf("%s (95%%)\n", elo_text(s.penta).c_str());
    if (config.sprt)
        std::printf("SPRT elo0=%g elo1=%g: LLR %.2f, %s\n", config.elo0, config.elo1,
                    llr(s.penta, config.elo0, config.elo1),
                    s.verdict > 0 ? "H1 accepted" : s.verdict < 0 ? "H0 accepted" : "not decided");
    for (int i = 0; i < 2; ++i) {
        const EngineStats& e = s.engines[i];
        const double moves = double(std::max<uint64_t>(e.moves, 1));
        std::printf("%s: depth %.1f, %.0f nodes/s, %.2f ms/move; crashes %d, timeouts %d, illegal moves %d\n",
                    config.engines[i].name.c_str(), double(e.depth) / moves,
                    e.ms > 0 ? double(e.nodes) * 1000 / e.ms : 0, e.ms / moves, e.crashes, e.timeouts, e.illegal);
    }
    if (!s.error.empty()) std::printf("error: %s\n", s.error.c_str());
}

}  // namespace match
