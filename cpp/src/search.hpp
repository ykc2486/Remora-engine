#pragma once

#include "bitboard.hpp"
#include "ort_eval.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <unordered_map>

namespace draw_chess {

struct SearchConfig {
    bool strict_draw_mode = true;
    double draw_threshold = 0.30;
    double lambda_val = 0.50;
    double alpha_behind = 0.60;
    double eps_mat = 0.02;
    double ahead_no_prune_threshold = 0.15;

    int max_depth = 16;
    uint64_t max_nodes = 0;     // 0 = unlimited
    int movetime_ms = 0;        // 0 = unlimited

    int policy_top_k_root = 10;
    int policy_top_k_our = 5;
    int policy_top_k_opp = 5;
    int batch_size = 32;        // GPU batching size (16..64 recommended)
    size_t tt_max_entries = 200000;
};

struct SearchResult {
    Move best_move = NULL_MOVE;
    Move ponder_move = NULL_MOVE;
    std::array<float, 3> wdl_white{0.333f, 0.333f, 0.333f};
    double score = 0.0;
    double root_score_gap = 1.0;  // gap between #1 and #2 root candidates
    int depth = 0;
    uint64_t nodes = 0;
    double time_ms = 0.0;
    bool immediate_draw = false;
};

struct TTEntry {
    int depth = -1;
    std::array<float, 3> wdl_white{};
    double our_score = 0.0;
    double opp_adv = 0.0;
    Move best_move = NULL_MOVE;
};

double score_our_position(
    const std::array<float, 3>& wdl_white,
    bool root_is_white,
    double mat_diff_our,
    const SearchConfig& cfg
);

double score_opp_advantage(
    const std::array<float, 3>& wdl_white,
    bool root_is_white
);

class BatchedStrictDrawSearcher {
public:
    BatchedStrictDrawSearcher(OrtGpuEvaluator& evaluator, SearchConfig config = {});

    void set_config(const SearchConfig& cfg) { config_ = cfg; }
    const SearchConfig& config() const { return config_; }
    void clear_cache();

    SearchResult search(
        Board& board,
        std::atomic<bool>& stop_flag,
        const std::function<void(const std::string&)>& info_cb = nullptr,
        std::atomic<bool>* ponder_flag = nullptr
    );

private:
    OrtGpuEvaluator& evaluator_;
    SearchConfig config_;
    std::unordered_map<uint64_t, TTEntry> tt_;
    std::unordered_map<uint64_t, EvalResult> eval_cache_;

    void store_tt(uint64_t key, const TTEntry& entry);
    void store_eval(uint64_t key, const EvalResult& ev);
    void select_moves(
        const Board& board,
        const EvalResult& ev,
        int top_k,
        Move tt_move,
        bool expand_all,
        std::vector<Move>& out
    ) const;
};

}  // namespace draw_chess
