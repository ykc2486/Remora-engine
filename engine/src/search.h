// Single-threaded search. A Searcher holds all of its state, so threads can each own one.
#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <vector>

#include "eval.h"
#include "history.h"
#include "movegen.h"
#include "tt.h"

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
    void set_threads(int threads);
    int threads() const { return threads_; }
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
    // One ply of the current search path.
    struct Frame {
        Position pos;
        Move move;      // being searched from `pos`; none for a null move
        Move excluded;  // left out while testing whether the hash move is the only good one
        Move killer;    // quiet move that refuted a sibling
        Bitboard attacked = 0;  // squares the opponent attacks, once moves are being searched
        int static_eval = NO_SCORE;
        int reversible = 0;          // how many plies back a repetition can lie
        PieceTo* replies = nullptr;  // continuation history of `move`
        int16_t* line_correction = nullptr;  // evaluation error after the last two moves; may be null
    };
    struct Line {
        int size = 0;
        Move moves[MAX_PLY];
    };
    bool aspire(int depth, size_t first, size_t last);
    int search_root(int alpha, int beta, int depth, size_t first, size_t last);
    int search_node(int alpha, int beta, int depth, int ply, bool cut_node);
    int quiescence(int alpha, int beta, int ply);

    void enter(int ply, Move m);  // makes `m`, or a null move, giving frame(ply + 1)
    void leave() { evaluator_.pop(); }
    bool out_of_budget();
    void flush_nodes();
    std::vector<RootLine> search_single(const Limits& limits, const Callback& on_iteration, int thread_id);
    bool is_draw(int ply) const;
    bool can_repeat(int ply) const;
    int corrected(int ply, int eval) const;
    void reward_quiet(int ply, Bitboard attacked, Move m, int bonus);
    void extend_line(int ply, Move m);

    static constexpr int PAST = 4;  // blank frames before the root, so ply - 4 always exists
    Frame& frame(int ply) { return frames_[size_t(ply + PAST)]; }
    const Frame& frame(int ply) const { return frames_[size_t(ply + PAST)]; }

    Evaluator evaluator_;
    std::shared_ptr<HashTable> table_ = std::make_shared<HashTable>();
    std::unique_ptr<Histories> histories_ = std::make_unique<Histories>();
    std::vector<Frame> frames_ = std::vector<Frame>(PAST + MAX_PLY + 1);
    std::vector<Line> lines_ = std::vector<Line>(MAX_PLY + 1);  // best line from each ply
    std::vector<RootLine> root_lines_;  // latest reliable result for each root move, best first
    Position root_;
    std::vector<Key> keys_;  // game history, then the current search path
    size_t game_length_ = 0;
    Limits limits_;
    std::atomic<bool> stop_{false};
    std::atomic<bool>* shared_stop_ = nullptr;
    std::atomic<uint64_t>* shared_nodes_ = nullptr;
    int threads_ = 1;
    std::vector<std::unique_ptr<Searcher>> helpers_;
    bool aborted_ = false;
    uint64_t nodes_ = 0;
    uint64_t flushed_nodes_ = 0;
    int seldepth_ = 0;
    int null_move_ban_ = 0;  // no null moves before this ply, while verifying one
    std::chrono::steady_clock::time_point start_;
};

}  // namespace remora
