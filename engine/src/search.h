// Single-threaded search. A Searcher holds all of its state, so threads can each own one.
#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <vector>

#include "eval.h"
#include "movegen.h"

namespace remora {

struct Limits {
    int depth = MAX_PLY - 1;
    uint64_t nodes = 0;       // 0 = no limit
    int64_t movetime_ms = 0;  // 0 = no limit
    int multipv = 1;
    std::vector<Move> root_moves;  // empty = all legal moves
};

struct RootLine {
    int score = -INFINITE_SCORE;  // centipawns or mate, side to move
    int depth = 0;                // last completed depth
    int seldepth = 0;
    std::vector<Move> pv;  // never empty once returned
};

class Searcher {
   public:
    using Callback = std::function<void(const std::vector<RootLine>&)>;

    explicit Searcher(size_t hash_mb = 16);
    void set_hash(size_t mb);
    void new_game();  // forget everything learned

    // `history` holds the keys of the positions before `root`, oldest first.
    void set_position(const Position& root, std::vector<Key> history = {});

    // Blocks until a limit or stop(). Returns min(multipv, moves) lines, best first; empty only if
    // there is no legal move. `on_iteration` runs after every completed depth.
    std::vector<RootLine> search(const Limits& limits, const Callback& on_iteration = {});

    // Safe from any thread. Ends the running search; stays set until allow_search().
    void stop() {
        stop_ = true;
        stop_.notify_all();
    }
    // Call before starting a search, on the thread that may later call stop().
    void allow_search() { stop_ = false; }
    void wait_for_stop() const { stop_.wait(false); }

    uint64_t nodes() const { return nodes_; }  // of the last search
    int64_t elapsed_ms() const;

   private:
    struct Entry {
        uint32_t check = 0;
        uint16_t move = 0;
        int16_t score = 0;
        int8_t depth = -1;
        uint8_t bound = 0;
    };

    int negamax(const Position& pos, int alpha, int beta, int depth, int ply, std::vector<Move>* pv);
    int quiescence(const Position& pos, int alpha, int beta, int ply);
    bool out_of_budget();
    bool is_draw(const Position& pos) const;
    Position enter(const Position& pos, Move m);
    void leave();

    Evaluator evaluator_;
    std::vector<Entry> table_;
    Position root_;
    std::vector<Key> keys_;  // game history plus the current search path
    std::vector<Move> excluded_;
    Limits limits_;
    std::atomic<bool> stop_{false};
    bool aborted_ = false;
    uint64_t nodes_ = 0;
    int seldepth_ = 0;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace remora
