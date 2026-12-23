// UCI front end: `remora` talks UCI on stdin; `remora bench [depth]` prints a node-count signature.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>

#include "search.h"

using namespace remora;

namespace {

constexpr const char* BENCH_FENS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bqkb1r/pp1n1ppp/2n1p3/2ppP3/3P4/2PB1N2/PP3PPP/RNBQK2R b KQkq - 2 7",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2PP1N2/PP3PPP/RNBQ1RK1 w - - 0 7",
    "2rq1rk1/pb2bppp/1p2pn2/2p5/3P4/1PN1PN2/PB2BPPP/2RQ1RK1 w - - 0 13",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/5pk1/4p1p1/3pP2p/3P1P1P/5KP1/8/8 w - - 0 40",
    "6k1/5pp1/7p/8/1r6/4P1P1/5P1P/3R2K1 b - - 0 30",
    "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 0 47",
    "3r1rk1/1bq1bppp/p3pn2/1p6/3NP3/1BN1Q3/PPP2PPP/3R1RK1 w - - 0 15",
};

std::mutex output_mutex;
void send(const std::string& line) {
    const std::lock_guard<std::mutex> lock(output_mutex);
    std::cout << line << std::endl;
}

std::string score_text(int score) {
    if (!is_mate_score(score)) return "cp " + std::to_string(score);
    const int moves = (MATE - std::abs(score) + 1) / 2;
    return "mate " + std::to_string(score > 0 ? moves : -moves);
}

Move parse_move(const Position& pos, const std::string& text) {
    MoveList list;
    generate(pos, ALL, list);
    for (Move m : list)
        if (m.uci() == text) return m;
    return Move();
}

void bench(int depth, int threads) {
    Searcher searcher(threads > 1 ? 64 : 16);
    searcher.set_threads(threads);
    uint64_t nodes = 0;
    const auto start = std::chrono::steady_clock::now();
    for (const char* fen : BENCH_FENS) {
        searcher.new_game();
        searcher.set_position(*Position::from_fen(fen));
        Limits limits;
        limits.depth = depth;
        searcher.search(limits);
        nodes += searcher.nodes();
    }
    const std::chrono::duration<double> s = std::chrono::steady_clock::now() - start;
    std::printf("%llu nodes %.0f nps (%d threads)\n", static_cast<unsigned long long>(nodes),
                double(nodes) / s.count(), threads);
}

class Session {
   public:
    ~Session() { halt(); }

    // Returns false on `quit`.
    bool handle(const std::string& line) {
        std::istringstream in(line);
        std::string command;
        in >> command;
        if (command == "quit") return false;
        if (command == "uci") {
            send("id name Remora\nid author the draw-chess authors\n"
                 "option name Hash type spin default 16 min 1 max 4096\n"
                 "option name Threads type spin default 1 min 1 max 16\n"
                 "option name MultiPV type spin default 1 min 1 max 256\n"
                 "option name Clear Hash type button\nuciok");
        } else if (command == "isready") {
            send("readyok");
        } else if (command == "stop") {
            halt();
        } else if (command == "ucinewgame") {
            halt();
            searcher_.new_game();
        } else if (command == "setoption") {
            halt();
            set_option(in);
        } else if (command == "position") {
            halt();
            set_position(in);
        } else if (command == "go") {
            halt();
            go(in);
        } else if (command == "d") {
            send(position_.fen());
        } else if (command == "eval") {
            Evaluator evaluator;
            evaluator.reset(position_);
            send(std::to_string(evaluator.evaluate(position_)));
        }
        return true;
    }

   private:
    void halt() {
        searcher_.stop();
        if (worker_.joinable()) worker_.join();
    }

    void set_option(std::istringstream& in) {
        std::string word, name, value;
        in >> word;  // "name"
        while (in >> word && word != "value") name += (name.empty() ? "" : " ") + word;
        in >> value;
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (name == "clear hash") return searcher_.new_game();
        int number = 0;
        try {
            number = std::stoi(value);
        } catch (const std::exception&) {
            return send("info string invalid value for option " + name);
        }
        if (name == "hash") searcher_.set_hash(size_t(std::clamp(number, 1, 4096)));
        else if (name == "threads") searcher_.set_threads(std::clamp(number, 1, 16));
        else if (name == "multipv") multipv_ = std::clamp(number, 1, 256);
    }

    void set_position(std::istringstream& in) {
        position_known_ = false;
        std::string word, fen;
        in >> word;
        std::optional<Position> pos;
        if (word == "startpos") {
            pos = Position::startpos();
            in >> word;
        } else if (word == "fen") {
            while (in >> word && word != "moves") fen += word + ' ';
            pos = Position::from_fen(fen);
        }
        if (!pos) return send("info string invalid position: " + fen);
        std::vector<Key> history;
        while (in >> word) {
            const Move m = parse_move(*pos, word);
            if (!m) {
                return send("info string illegal move: " + word);
            }
            history.push_back(pos->key());
            pos->make_move(m);
        }
        position_ = *pos;
        searcher_.set_position(position_, std::move(history));
        position_known_ = true;
    }

    void go(std::istringstream& in) {
        Limits limits;
        limits.multipv = multipv_;
        bool infinite = false;
        std::optional<int64_t> clock[2];
        int64_t increment[2] = {0, 0}, moves_to_go = 30;
        std::string word;
        while (in >> word) {
            if (word == "nodes") in >> limits.nodes;
            else if (word == "depth") in >> limits.depth;
            else if (word == "movetime") in >> limits.movetime_ms;
            else if (word == "wtime") in >> clock[WHITE].emplace();
            else if (word == "btime") in >> clock[BLACK].emplace();
            else if (word == "winc") in >> increment[WHITE];
            else if (word == "binc") in >> increment[BLACK];
            else if (word == "movestogo") in >> moves_to_go;
            else if (word == "infinite") infinite = true;
            else if (word == "perft") {
                int depth = 0;
                in >> depth;
                return divide(depth);
            } else if (const Move m = parse_move(position_, word)) {
                limits.root_moves.push_back(m);  // searchmoves
            }
        }
        if (!position_known_) return send("bestmove (none)");  // rather than a move for another position
        const Color us = position_.side_to_move();
        if (clock[us] && !limits.movetime_ms) {
            constexpr int64_t YEAR = 365LL * 24 * 3600 * 1000;  // keeps nonsense from overflowing
            const int64_t left = std::clamp<int64_t>(*clock[us], 0, YEAR);
            const int64_t share = left / std::clamp<int64_t>(moves_to_go, 1, 30) +
                                  std::clamp<int64_t>(increment[us], 0, YEAR) * 3 / 4;
            limits.movetime_ms = std::max<int64_t>(1, std::min(share, left * 4 / 5 - 20));
        }
        searcher_.allow_search();
        worker_ = std::thread([this, limits, infinite] {
            const auto lines = searcher_.search(limits, [this](const std::vector<RootLine>& found) { report(found); });
            // A limit usually cuts an iteration short: report what the move is based on and the real totals.
            if (!lines.empty()) report(lines);
            if (infinite) searcher_.wait_for_stop();
            send("bestmove " + (lines.empty() ? "(none)" : lines[0].pv[0].uci()));
        });
    }

    void report(const std::vector<RootLine>& lines) {
        const int64_t ms = searcher_.elapsed_ms();
        std::string out;
        for (size_t i = 0; i < lines.size(); ++i) {
            const RootLine& line = lines[i];
            if (i) out += '\n';
            out += "info depth " + std::to_string(line.depth) + " seldepth " + std::to_string(line.seldepth) +
                   " multipv " + std::to_string(i + 1) + " score " + score_text(line.score) + " nodes " +
                   std::to_string(searcher_.nodes()) + " nps " +
                   std::to_string(searcher_.nodes() * 1000 / uint64_t(std::max<int64_t>(ms, 1))) + " time " +
                   std::to_string(ms) + " pv";
            for (Move m : line.pv) out += ' ' + m.uci();
        }
        send(out);
    }

    void divide(int depth) {
        MoveList list;
        generate(position_, ALL, list);
        uint64_t total = 0;
        for (Move m : list) {
            Position next = position_;
            next.make_move(m);
            const uint64_t nodes = perft(next, depth - 1);
            total += nodes;
            send(m.uci() + ": " + std::to_string(nodes));
        }
        send("nodes " + std::to_string(total));
    }

    Position position_ = Position::startpos();
    bool position_known_ = true;
    Searcher searcher_;
    int multipv_ = 1;
    std::thread worker_;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "bench") {
        const int depth = argc > 2 ? std::max(1, std::atoi(argv[2])) : 12;
        const int threads = argc > 3 ? std::clamp(std::atoi(argv[3]), 1, 16) : 1;
        bench(depth, threads);
        return 0;
    }
    Session session;
    std::string line;
    while (std::getline(std::cin, line) && session.handle(line)) {
    }
    return 0;
}
