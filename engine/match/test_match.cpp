// Usage: test_match path/to/fake_engine.sh
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <sstream>

#include "../tests/check.h"
#include "game.h"
#include "runner.h"

using namespace match;
using remora::Position;

namespace {

bool close_to(double a, double b) { return std::abs(a - b) < 1e-3; }

void test_statistics() {
    // 10 pairs, mean 0.6, variance 0.09.
    const Penta penta = {1, 1, 3, 3, 2};
    CHECK(close_to(moments(penta).mean, 0.6));
    CHECK(close_to(moments(penta).variance, 0.09));
    CHECK(close_to(estimate(penta).elo, 70.437));
    // s1 = 1 / (1 + 10^(-10/400)) = 0.514387; 10 * (s1 - 0.5) * (1.2 - 0.5 - s1) / 0.18
    CHECK(close_to(llr(penta, 0, 10), 0.14836));
    CHECK(close_to(llr({2, 3, 3, 1, 1}, -10, 0), -0.14836));
    // Symmetric: mean 0.5, variance 0.075, standard error 0.086603, 0.5 + 1.96 se = 0.669741.
    CHECK(close_to(estimate({1, 2, 4, 2, 1}).elo, 0));
    CHECK(std::abs(estimate({1, 2, 4, 2, 1}).margin - 122.8) < 0.1);
    CHECK(std::isfinite(estimate({0, 0, 0, 10, 10}).margin));
    CHECK(std::isinf(estimate({0, 0, 0, 0, 20}).margin));
    CHECK(close_to(SPRT_BOUND, 2.944439));
    CHECK(sprt_verdict({0, 0, 0, 0, 100}, 0, 10) == 1);
    CHECK(sprt_verdict({100, 0, 0, 0, 0}, 0, 10) == -1);
    CHECK(sprt_verdict({0, 0, 0, 0, 3}, 0, 10) == 0);
}

// Plays the moves and returns the reason the game ended, "" while it goes on.
std::string ending(const std::string& fen, const std::string& moves) {
    Game game(*Position::from_fen(fen));
    std::istringstream in(moves);
    for (std::string move; in >> move;) {
        CHECK(!game.outcome());
        CHECK(game.play(move));
    }
    return game.outcome() ? game.outcome()->reason : "";
}

void test_rules() {
    const std::string start = Position::startpos().fen();
    CHECK(ending(start, "f2f3 e7e5 g2g4 d8h4") == "checkmate");
    const std::string shuffle = "g1f3 g8f6 f3g1 f6g8 ";
    CHECK(ending(start, shuffle + "g1f3 g8f6 f3g1") == "");
    CHECK(ending(start, shuffle + shuffle) == "threefold repetition");
    CHECK(ending("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1", "g1g6") == "stalemate");
    CHECK(ending("7k/8/8/8/8/8/r7/R3K3 w - - 99 80", "e1d1") == "fifty-move rule");
    CHECK(ending("7k/8/8/8/8/8/1p6/1B2K3 w - - 0 1", "b1a2 b2b1q a2b1") == "insufficient material");
    CHECK(!Game(Position::startpos()).play("e2e5"));

    Game game(Position::startpos());
    for (const char* move : {"f2f3", "e7e5", "g2g4", "d8h4"}) game.play(move);
    CHECK(game.uci_position() == "position fen " + start + " moves f2f3 e7e5 g2g4 d8h4\n");
    CHECK(game.outcome()->result == BLACK_WINS);
    CHECK(game.pgn("a", "b", 1, *game.outcome()).find("1. f3 e5 2. g4 Qh4# 0-1") != std::string::npos);
}

void test_adjudication() {
    Adjudicator win(true, true), off(false, false);
    for (int ply = 1; ply <= 7; ++ply) CHECK(!win.add(-1500, 10));
    CHECK(win.add(-1500, 10)->result == BLACK_WINS);
    for (int ply = 1; ply <= 30; ++ply) CHECK(!off.add(1500, 50));

    Adjudicator draw(true, true);
    for (int ply = 1; ply <= 30; ++ply) CHECK(!draw.add(0, 40));  // not after move 40 yet
    for (int ply = 1; ply <= 19; ++ply) CHECK(!draw.add(8, 41));
    CHECK(draw.add(-8, 41)->result == DRAWN);
}

Summary play(const std::string& script, const std::string& a, const std::string& b, int score = 0) {
    Config config;
    const std::string modes[2] = {a, b};
    for (int i = 0; i < 2; ++i) {
        config.engines[i].name = modes[i];
        config.engines[i].command = {"sh", script, modes[i]};
        config.engines[i].env = {"FAKE_SCORE=" + std::to_string(score)};
        config.engines[i].nodes = 1;
    }
    config.games = 4;
    config.concurrency = 2;
    config.openings = {Position::startpos().fen()};
    config.timeout_ms = 500;
    int stop[2];
    CHECK(pipe2(stop, O_CLOEXEC) == 0);
    const Summary summary = run_match(config, stop[0], stop[1]);
    close(stop[0]);
    close(stop[1]);
    // Every child has been killed and reaped.
    CHECK(waitpid(-1, nullptr, WNOHANG) == -1 && errno == ECHILD);
    return summary;
}

void test_failures(const std::string& script) {
    for (const std::string mode : {"crash", "hang", "illegal"}) {
        // The bad engine loses all four games, with either colour, and is restarted each time.
        const Summary s = play(script, mode, "good");
        CHECK(s.wins == 0 && s.draws == 0 && s.losses == 4);
        CHECK(s.penta == (Penta{2, 0, 0, 0, 0}));
        const EngineStats& bad = s.engines[0];
        CHECK(bad.crashes == (mode == "crash" ? 4 : 0));
        CHECK(bad.timeouts == (mode == "hang" ? 4 : 0));
        CHECK(bad.illegal == (mode == "illegal" ? 4 : 0));
        CHECK(s.engines[1].crashes + s.engines[1].timeouts + s.engines[1].illegal == 0);
        CHECK(s.error.empty());
    }
    Config config;
    for (EngineSpec& spec : config.engines) spec.command = {"/nonexistent"}, spec.nodes = 1;
    config.balance_nodes = 0;
    int stop[2];
    CHECK(pipe2(stop, O_CLOEXEC) == 0);
    CHECK(!run_match(config, stop[0], stop[1]).error.empty());
    close(stop[0]);
    close(stop[1]);
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    if (argc != 2) return 1;
    signal(SIGPIPE, SIG_IGN);
    test_statistics();
    test_rules();
    test_adjudication();
    test_failures(argv[1]);
    std::printf("%d failures\n", failures);
    return failures ? 1 : 0;
}
