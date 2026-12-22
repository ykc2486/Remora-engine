// Plays the match: openings, workers, scores and the SPRT.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine.h"
#include "stats.h"

namespace match {

struct Config {
    EngineSpec engines[2];  // A (the one under test) and B
    int games = 400;
    int concurrency = 1;
    uint64_t seed = 1;
    int random_plies = 8;
    uint64_t balance_nodes = 5000;  // 0 accepts every random opening
    int balance_cp = 100;
    std::vector<std::string> openings;  // FENs; empty: random openings
    bool sprt = false;
    double elo0 = 0, elo1 = 10;
    bool adjudicate_wins = true, adjudicate_draws = true;
    int timeout_ms = 10000;  // handshake, and a move limited by nodes
    int margin_ms = 200;     // allowed beyond movetime
    std::string pgn;
    int report_every = 20;  // games
};

struct EngineStats {
    uint64_t moves = 0, depth = 0, nodes = 0;  // sums over all moves
    double ms = 0;
    int crashes = 0, timeouts = 0, illegal = 0;

    void add(const EngineStats& other);
};

// All counts are from engine A's point of view.
struct Summary {
    int wins = 0, draws = 0, losses = 0;
    Penta penta = {};
    EngineStats engines[2];
    int verdict = 0;     // of the SPRT
    std::string error;   // why the match could not go on
};

// Ends early once stop_read becomes readable; the runner itself writes to stop_write when the SPRT is
// decided or on an error. SIGPIPE must be ignored.
Summary run_match(const Config& config, int stop_read, int stop_write);

void print_summary(const Config& config, const Summary& summary);

}  // namespace match
