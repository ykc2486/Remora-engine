/*
 * match: plays two UCI engines against each other and tests the result with an SPRT.
 *
 * SPRT of a new build against the old one:
 *   engine/build/match --engine cmd=runs/match/remora-new name=new nodes=10000 \
 *       --engine cmd=runs/match/remora-old name=old nodes=10000 --games 20000 --concurrency 4 --sprt 0 10
 *
 * Against Stockfish limited by UCI_Elo:
 *   engine/build/match --engine cmd=engine/build/remora nodes=20000 \
 *       --engine cmd=.cache/tools/stockfish/extracted/stockfish/stockfish-linux-x86-64-universal \
 *       name=sf2800 nodes=20000 option.UCI_LimitStrength=true option.UCI_Elo=2800 --games 200 --concurrency 4
 *
 * Run `match --help` for all options. Linux only.
 */
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "position.h"
#include "runner.h"

using namespace match;

namespace {

constexpr const char* HELP = R"(usage: match --engine SETTINGS... --engine SETTINGS... [options]

The first engine is A, the one under test; results are from its point of view.
SETTINGS:
  cmd=COMMAND         program and arguments, split at spaces (required)
  nodes=N             search limit per move: give nodes or movetime
  movetime=MS
  name=NAME           default: A or B
  env=KEY=VALUE       environment variable for this engine, may repeat
  option.NAME=VALUE   UCI option, may repeat

options:
  --games N           at most N games, rounded up to pairs (400)
  --concurrency N     games in parallel (1)
  --sprt ELO0 ELO1    stop as soon as H0 or H1 is accepted (alpha = beta = 0.05, at least 16 pairs)
  --seed N            seed of the random openings (1)
  --random-plies N    random moves from the start position (8)
  --balance-nodes N   engine A judges each random opening with N nodes, 0: take all (5000)
  --balance-cp N      largest |score| accepted for an opening (100)
  --openings FILE     one FEN per line, used in order instead of random openings
  --pgn FILE          append the games to FILE
  --no-resign         do not adjudicate wins (|score| >= 1000 for 4 moves of each engine)
  --no-draw           do not adjudicate draws (|score| <= 8 for 10 moves of each, after move 40)
  --timeout MS        limit for the handshake and for a move limited by nodes (10000)
  --margin MS         time allowed beyond movetime (200)
  --report-every N    progress line every N games (20)

Every opening is played twice with colours swapped. An engine that crashes, hangs or plays an illegal
move loses that game and is restarted.

examples:
  match --engine cmd=runs/match/remora-new name=new nodes=10000 \
        --engine cmd=runs/match/remora-old name=old nodes=10000 --games 20000 --concurrency 4 --sprt 0 10
  match --engine cmd=engine/build/remora nodes=20000 \
        --engine cmd=.cache/tools/stockfish/extracted/stockfish/stockfish-linux-x86-64-universal name=sf2800 \
        nodes=20000 option.UCI_LimitStrength=true option.UCI_Elo=2800 --games 200 --concurrency 4
)";

long long number(const std::string& text, long long low) {
    size_t used = 0;
    long long value = 0;
    try {
        value = std::stoll(text, &used);
    } catch (const std::exception&) {
    }
    if (used == 0 || used != text.size() || value < low)
        throw std::runtime_error("not a number >= " + std::to_string(low) + ": " + text);
    return value;
}

double real(const std::string& text) {
    try {
        return std::stod(text);
    } catch (const std::exception&) {
        throw std::runtime_error("not a number: " + text);
    }
}

void engine_setting(EngineSpec& spec, const std::string& setting) {
    const size_t equals = setting.find('=');
    if (equals == std::string::npos) throw std::runtime_error("expected key=value: " + setting);
    const std::string key = setting.substr(0, equals), value = setting.substr(equals + 1);
    if (key == "cmd") {
        std::istringstream in(value);
        for (std::string word; in >> word;) spec.command.push_back(word);
    } else if (key == "name") spec.name = value;
    else if (key == "nodes") spec.nodes = uint64_t(number(value, 1));
    else if (key == "movetime") spec.movetime_ms = int(number(value, 1));
    else if (key == "env" && value.find('=') != std::string::npos) spec.env.push_back(value);
    else if (key.starts_with("option.")) spec.options.emplace_back(key.substr(7), value);
    else throw std::runtime_error("unknown engine setting: " + setting);
}

std::vector<std::string> read_openings(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::vector<std::string> fens;
    for (std::string line; std::getline(in, line);) {
        if (line.find_first_not_of(" \t\r") == std::string::npos || line[0] == '#') continue;
        if (!remora::Position::from_fen(line)) throw std::runtime_error("invalid FEN: " + line);
        fens.push_back(line);
    }
    if (fens.empty()) throw std::runtime_error("no openings in " + path);
    return fens;
}

Config parse(int argc, char** argv) {
    Config config;
    int engines = 0, i = 1;
    const auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("missing value after ") + argv[i]);
        return argv[++i];
    };
    for (; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--engine") {
            if (engines == 2) throw std::runtime_error("more than two engines");
            EngineSpec& spec = config.engines[engines];
            spec.name = engines++ ? "B" : "A";
            while (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) engine_setting(spec, argv[++i]);
            if (spec.command.empty() || !spec.nodes == !spec.movetime_ms)
                throw std::runtime_error("an engine needs cmd= and either nodes= or movetime=");
        } else if (arg == "--games") config.games = int((number(next(), 1) + 1) / 2 * 2);
        else if (arg == "--concurrency") config.concurrency = int(number(next(), 1));
        else if (arg == "--sprt") {
            config.sprt = true;
            config.elo0 = real(next());
            config.elo1 = real(next());
            if (config.elo0 >= config.elo1) throw std::runtime_error("--sprt needs ELO0 < ELO1");
        } else if (arg == "--seed") config.seed = uint64_t(number(next(), 0));
        else if (arg == "--random-plies") config.random_plies = int(number(next(), 0));
        else if (arg == "--balance-nodes") config.balance_nodes = uint64_t(number(next(), 0));
        else if (arg == "--balance-cp") config.balance_cp = int(number(next(), 0));
        else if (arg == "--openings") config.openings = read_openings(next());
        else if (arg == "--pgn") config.pgn = next();
        else if (arg == "--no-resign") config.adjudicate_wins = false;
        else if (arg == "--no-draw") config.adjudicate_draws = false;
        else if (arg == "--timeout") config.timeout_ms = int(number(next(), 1));
        else if (arg == "--margin") config.margin_ms = int(number(next(), 0));
        else if (arg == "--report-every") config.report_every = int(number(next(), 0));
        else throw std::runtime_error("unknown argument: " + arg);
    }
    if (engines != 2) throw std::runtime_error("need two --engine arguments");
    return config;
}

int stop_pipe_write = -1;  // for the signal handler

void on_signal(int) {
    const char byte = 0;
    [[maybe_unused]] const ssize_t n = write(stop_pipe_write, &byte, 1);
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--help") {
            std::fputs(HELP, stdout);
            return 0;
        }
    }
    Config config;
    try {
        config = parse(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "match: %s (see --help)\n", error.what());
        return 2;
    }
    int stop[2];
    if (pipe2(stop, O_CLOEXEC | O_NONBLOCK)) return 2;
    stop_pipe_write = stop[1];
    struct sigaction action = {};
    action.sa_handler = on_signal;
    action.sa_flags = SA_RESTART;
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);
    if (signal(SIGHUP, SIG_IGN) != SIG_IGN) sigaction(SIGHUP, &action, nullptr);  // leave nohup alone
    signal(SIGPIPE, SIG_IGN);

    const Summary summary = run_match(config, stop[0], stop[1]);
    print_summary(config, summary);
    return summary.error.empty() ? 0 : 1;
}
