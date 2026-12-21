#include "search.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace draw_chess {

namespace {

struct SearchStopped : std::exception {};

inline double v_our(const std::array<float, 3>& wdl, bool root_is_white) {
    return root_is_white ? (static_cast<double>(wdl[0]) - static_cast<double>(wdl[2]))
                         : (static_cast<double>(wdl[2]) - static_cast<double>(wdl[0]));
}

inline bool is_path_dependent_draw(const Board& b) {
    return b.is_repetition(3) || b.is_fifty_moves();
}

bool terminal_eval(const Board& b, std::array<float, 3>& out_wdl) {
    if (b.is_checkmate()) {
        out_wdl = (b.turn() == BLACK) ? std::array<float, 3>{1.0f, 0.0f, 0.0f}
                                      : std::array<float, 3>{0.0f, 0.0f, 1.0f};
        return true;
    }
    if (b.is_stalemate() || b.is_insufficient_material() || b.is_repetition(3) || b.is_fifty_moves()) {
        out_wdl = {0.0f, 1.0f, 0.0f};
        return true;
    }
    return false;
}

bool has_opponent_mate_in_1(Board& b) {
    std::vector<Move> legal;
    b.generate_legal_moves(legal);
    for (Move m : legal) {
        if (b.gives_check(m)) {
            b.push(m);
            bool mated = b.is_checkmate();
            b.pop();
            if (mated) return true;
        }
    }
    return false;
}

uint64_t eval_cache_key(const Board& b) {
    // Include halfmove clock parity/bucket and repetition-2 flag to avoid stale draw evals.
    uint64_t k = b.rep_hash();
    k ^= static_cast<uint64_t>(b.halfmove_clock()) * 0x9e3779b97f4a7c15ULL;
    if (b.is_repetition(2)) k ^= 0xD6E8FEB86659FD93ULL;
    return k;
}

struct NodeEval {
    std::array<float, 3> wdl{};
    double our_score = 0.0;
    double opp_adv = 0.0;
    bool path_dep = false;
};

}  // namespace

double score_our_position(
    const std::array<float, 3>& wdl_white,
    bool root_is_white,
    double mat_diff_our,
    const SearchConfig& cfg
) {
    double pw = wdl_white[0];
    double pd = wdl_white[1];
    double pb = wdl_white[2];
    double p_our = root_is_white ? pw : pb;
    double p_opp = root_is_white ? pb : pw;
    double v = p_our - p_opp;

    if (!cfg.strict_draw_mode) return v;

    if (v >= -cfg.draw_threshold) {
        return pd - cfg.lambda_val * std::abs(v);
    }
    return pd - cfg.lambda_val * cfg.draw_threshold
           + cfg.alpha_behind * (v + cfg.draw_threshold)
           + cfg.eps_mat * (std::tanh(mat_diff_our / 10.0) - 1.0);
}

double score_opp_advantage(
    const std::array<float, 3>& wdl_white,
    bool root_is_white
) {
    double p_our = root_is_white ? wdl_white[0] : wdl_white[2];
    double p_opp = root_is_white ? wdl_white[2] : wdl_white[0];
    return p_opp - p_our;
}

BatchedStrictDrawSearcher::BatchedStrictDrawSearcher(OrtGpuEvaluator& evaluator, SearchConfig config)
    : evaluator_(evaluator), config_(config) {
    tt_.reserve(std::min<size_t>(config_.tt_max_entries, 100000));
    eval_cache_.reserve(std::min<size_t>(config_.tt_max_entries, 100000));
}

void BatchedStrictDrawSearcher::clear_cache() {
    tt_.clear();
    eval_cache_.clear();
}

void BatchedStrictDrawSearcher::store_tt(uint64_t key, const TTEntry& entry) {
    auto it = tt_.find(key);
    if (it != tt_.end()) {
        if (entry.depth >= it->second.depth) it->second = entry;
        return;
    }
    if (tt_.size() >= config_.tt_max_entries) {
        // Light eviction: clear half if full? Clearing keeps latency bounded and deterministic.
        tt_.clear();
    }
    tt_.emplace(key, entry);
}

void BatchedStrictDrawSearcher::store_eval(uint64_t key, const EvalResult& ev) {
    if (eval_cache_.size() >= config_.tt_max_entries) {
        eval_cache_.clear();
    }
    eval_cache_[key] = ev;
}

void BatchedStrictDrawSearcher::select_moves(
    const Board& board,
    const EvalResult& ev,
    int top_k,
    Move tt_move,
    bool expand_all,
    std::vector<Move>& out
) const {
    std::vector<Move> legal;
    board.generate_legal_moves(legal);
    out.clear();
    if (legal.empty()) return;

    struct ScoredMove {
        Move mv;
        float logit;
        int mvv;
        bool is_tt;
        bool tactical;
    };
    std::vector<ScoredMove> scored;
    scored.reserve(legal.size());
    for (Move m : legal) {
        int pidx = move_to_policy_index(board, m);
        float logit = (pidx >= 0 && pidx < POLICY_SIZE) ? ev.policy_logits[pidx] : -100.0f;
        bool is_cap = board.is_capture(m);
        bool is_chk = board.gives_check(m);
        scored.push_back({m, logit, board.mvv_lva_score(m), m == tt_move, is_cap || m.is_promo() || is_chk});
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredMove& a, const ScoredMove& b) {
        if (a.is_tt != b.is_tt) return a.is_tt > b.is_tt;
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.mvv > b.mvv;
    });

    if (expand_all || board.is_check() || static_cast<int>(scored.size()) <= top_k) {
        out.reserve(scored.size());
        for (const auto& sm : scored) out.push_back(sm.mv);
        return;
    }

    // Always include TT move, top_k policy moves, plus top 2 tactical captures/checks
    out.reserve(top_k + 3);
    int tac_added = 0;
    for (size_t i = 0; i < scored.size(); ++i) {
        if (static_cast<int>(i) < top_k || scored[i].is_tt) {
            out.push_back(scored[i].mv);
        } else if (scored[i].tactical && tac_added < 2) {
            out.push_back(scored[i].mv);
            ++tac_added;
        }
    }
}

SearchResult BatchedStrictDrawSearcher::search(
    Board& board,
    std::atomic<bool>& stop_flag,
    const std::function<void(const std::string&)>& info_cb,
    std::atomic<bool>* ponder_flag
) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const bool root_is_white = (board.turn() == WHITE);
    const int bs = std::max(1, config_.batch_size);
    uint64_t nodes = 0;

    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    auto is_pondering = [&]() -> bool {
        return ponder_flag != nullptr && ponder_flag->load(std::memory_order_relaxed);
    };

    auto wait_while_pondering = [&]() {
        while (is_pondering() && !stop_flag.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    };

    auto extract_ponder_move = [&](Move best_mv) -> Move {
        if (best_mv.is_null()) return NULL_MOVE;
        board.push(best_mv);
        Move pmv = NULL_MOVE;
        std::vector<Move> opp_legal;
        board.generate_legal_moves(opp_legal);
        if (!opp_legal.empty()) {
            // 1. Prefer TT best move for opponent's reply
            auto tit = tt_.find(board.tt_key());
            if (tit != tt_.end() && !tit->second.best_move.is_null()) {
                for (Move m : opp_legal) {
                    if (m == tit->second.best_move) {
                        pmv = m;
                        break;
                    }
                }
            }
            // 2. Fallback to highest policy move from eval_cache_
            if (pmv.is_null()) {
                auto eit = eval_cache_.find(eval_cache_key(board));
                if (eit != eval_cache_.end()) {
                    float best_logit = -1e9f;
                    for (Move m : opp_legal) {
                        int pidx = move_to_policy_index(board, m);
                        float logit = (pidx >= 0 && pidx < POLICY_SIZE)
                                          ? eit->second.policy_logits[pidx]
                                          : -100.0f;
                        if (logit > best_logit) {
                            best_logit = logit;
                            pmv = m;
                        }
                    }
                }
            }
        }
        board.pop();
        return pmv;
    };

    auto check_limits = [&]() {
        if (stop_flag.load(std::memory_order_relaxed)) throw SearchStopped{};
        if (!is_pondering()) {
            if (config_.max_nodes > 0 && nodes >= config_.max_nodes) throw SearchStopped{};
            if (config_.movetime_ms > 0 && elapsed_ms() >= static_cast<double>(config_.movetime_ms)) {
                throw SearchStopped{};
            }
        }
    };

    auto eval_single = [&](const Board& b) -> EvalResult {
        uint64_t k = eval_cache_key(b);
        auto it = eval_cache_.find(k);
        if (it != eval_cache_.end()) return it->second;
        check_limits();
        EvalResult res = evaluator_.evaluate(b);
        ++nodes;
        store_eval(k, res);
        return res;
    };

    // Helper: evaluate a vector of Board snapshots in GPU batches of size `bs`.
    auto eval_batch_boards = [&](const std::vector<Board>& snapshots,
                                 const std::vector<uint64_t>& keys,
                                 std::unordered_map<uint64_t, EvalResult>& local_map) {
        if (snapshots.empty()) return;
        std::vector<const Board*> ptrs;
        std::vector<EvalResult> out;
        ptrs.reserve(static_cast<size_t>(bs));

        for (size_t start = 0; start < snapshots.size(); start += static_cast<size_t>(bs)) {
            check_limits();
            size_t end = std::min(snapshots.size(), start + static_cast<size_t>(bs));
            ptrs.clear();
            for (size_t i = start; i < end; ++i) ptrs.push_back(&snapshots[i]);
            evaluator_.evaluate_batch(ptrs, out);
            nodes += static_cast<uint64_t>(end - start);
            for (size_t i = 0; i < out.size(); ++i) {
                uint64_t k = keys[start + i];
                local_map[k] = out[i];
                store_eval(k, out[i]);
            }
        }
    };

    std::vector<Move> legal_root;
    board.generate_legal_moves(legal_root);
    if (legal_root.empty()) {
        std::array<float, 3> term{0.0f, 1.0f, 0.0f};
        terminal_eval(board, term);
        wait_while_pondering();
        return {
            NULL_MOVE,
            NULL_MOVE,
            term,
            score_our_position(term, root_is_white, board.material_diff_our(root_is_white), config_),
            1.0,
            0,
            0,
            elapsed_ms(),
            term[1] > 0.99f,
        };
    }

    // 1. Immediate 1-ply strict draw at root
    if (config_.strict_draw_mode) {
        for (Move mv : legal_root) {
            board.push(mv);
            std::array<float, 3> term{};
            bool is_term = terminal_eval(board, term);
            board.pop();
            if (is_term && term[1] > 0.99f) {
                wait_while_pondering();
                return {mv, NULL_MOVE, term, 1.0, 1.0, 1, 1, elapsed_ms(), true};
            }
        }
    }

    SearchResult best_res;
    best_res.best_move = legal_root[0];

    // Batched recursive asymmetric minimax
    std::function<NodeEval(int, bool, Move&)> minimax;
    minimax = [&](int depth, bool is_root, Move& out_best_mv) -> NodeEval {
        const bool is_our_turn = ((board.turn() == WHITE) == root_is_white);
        std::vector<Move> cand_moves;

        // Fetch or compute node eval
        EvalResult node_ev = eval_single(board);
        Move tt_mv = NULL_MOVE;
        bool skip_tt = board.is_repetition(2) || board.halfmove_clock() >= 90;
        uint64_t tkey = board.tt_key();
        if (!skip_tt) {
            auto it = tt_.find(tkey);
            if (it != tt_.end()) tt_mv = it->second.best_move;
        }

        double cur_v = v_our(node_ev.wdl_white, root_is_white);
        bool expand_all = is_root && config_.strict_draw_mode && (cur_v > config_.ahead_no_prune_threshold);
        int top_k = is_root ? config_.policy_top_k_root
                            : (is_our_turn ? config_.policy_top_k_our : config_.policy_top_k_opp);
        select_moves(board, node_ev, top_k, tt_mv, expand_all, cand_moves);

        if (cand_moves.empty()) {
            std::array<float, 3> term{0.0f, 1.0f, 0.0f};
            terminal_eval(board, term);
            out_best_mv = NULL_MOVE;
            return {
                term,
                score_our_position(term, root_is_white, board.material_diff_our(root_is_white), config_),
                score_opp_advantage(term, root_is_white),
                is_path_dependent_draw(board),
            };
        }

        std::vector<std::pair<Move, NodeEval>> results;
        results.reserve(cand_moves.size());

        if (depth <= 1) {
            // TRUE GPU BATCHING: collect all uncached leaf boards (plus 1-ply mate-in-1 checks)
            std::vector<Move> pending_moves;
            std::vector<uint64_t> pending_keys;
            std::vector<Board> miss_boards;
            std::vector<uint64_t> miss_keys;
            std::unordered_map<uint64_t, EvalResult> local_evals;

            pending_moves.reserve(cand_moves.size());
            pending_keys.reserve(cand_moves.size());
            miss_boards.reserve(cand_moves.size());
            miss_keys.reserve(cand_moves.size());

            for (Move mv : cand_moves) {
                board.push(mv);
                std::array<float, 3> term{};
                if (terminal_eval(board, term)) {
                    double mat = board.material_diff_our(root_is_white);
                    bool pd = is_path_dependent_draw(board);
                    board.pop();
                    results.push_back({
                        mv,
                        {term, score_our_position(term, root_is_white, mat, config_),
                         score_opp_advantage(term, root_is_white), pd},
                    });
                    continue;
                }

                // 0-NN-cost mate-in-1 safety check on our candidate moves
                if (is_our_turn && has_opponent_mate_in_1(board)) {
                    std::array<float, 3> m_wdl = root_is_white
                        ? std::array<float, 3>{0.0f, 0.0f, 1.0f}
                        : std::array<float, 3>{1.0f, 0.0f, 0.0f};
                    double mat = board.material_diff_our(root_is_white);
                    board.pop();
                    results.push_back({
                        mv,
                        {m_wdl, score_our_position(m_wdl, root_is_white, mat, config_),
                         score_opp_advantage(m_wdl, root_is_white), false},
                    });
                    continue;
                }

                bool c_skip_tt = board.is_repetition(2) || board.halfmove_clock() >= 90;
                if (!c_skip_tt) {
                    auto it = tt_.find(board.tt_key());
                    if (it != tt_.end() && it->second.depth >= 0) {
                        NodeEval ne{it->second.wdl_white, it->second.our_score, it->second.opp_adv, false};
                        board.pop();
                        results.push_back({mv, ne});
                        continue;
                    }
                }

                uint64_t ck = eval_cache_key(board);
                pending_moves.push_back(mv);
                pending_keys.push_back(ck);
                if (eval_cache_.find(ck) == eval_cache_.end() && local_evals.find(ck) == local_evals.end()) {
                    // Avoid duplicate encodes in same batch
                    bool already_queued = false;
                    for (uint64_t qk : miss_keys) {
                        if (qk == ck) { already_queued = true; break; }
                    }
                    if (!already_queued) {
                        miss_boards.push_back(board);
                        miss_keys.push_back(ck);
                    }
                }
                board.pop();
            }

            // Fire single/chunked GPU batch!
            eval_batch_boards(miss_boards, miss_keys, local_evals);

            for (size_t i = 0; i < pending_moves.size(); ++i) {
                Move mv = pending_moves[i];
                uint64_t ck = pending_keys[i];
                EvalResult ev;
                auto lit = local_evals.find(ck);
                if (lit != local_evals.end()) {
                    ev = lit->second;
                } else {
                    auto cit = eval_cache_.find(ck);
                    if (cit != eval_cache_.end()) {
                        ev = cit->second;
                    } else {
                        board.push(mv);
                        ev = eval_single(board);
                        board.pop();
                    }
                }
                board.push(mv);
                double mat = board.material_diff_our(root_is_white);
                bool c_skip_tt = board.is_repetition(2) || board.halfmove_clock() >= 90;
                uint64_t ctkey = board.tt_key();
                board.pop();

                NodeEval ne{
                    ev.wdl_white,
                    score_our_position(ev.wdl_white, root_is_white, mat, config_),
                    score_opp_advantage(ev.wdl_white, root_is_white),
                    false,
                };
                if (!c_skip_tt) {
                    store_tt(ctkey, {0, ne.wdl, ne.our_score, ne.opp_adv, NULL_MOVE});
                }
                results.push_back({mv, ne});
            }
        } else {
            // Pre-batch direct children's NN evaluations so recursive calls hit eval_cache_ instantly!
            std::vector<Board> miss_boards;
            std::vector<uint64_t> miss_keys;
            std::unordered_map<uint64_t, EvalResult> local_evals;
            miss_boards.reserve(cand_moves.size());
            miss_keys.reserve(cand_moves.size());

            for (Move mv : cand_moves) {
                board.push(mv);
                std::array<float, 3> term{};
                if (!terminal_eval(board, term)) {
                    uint64_t ck = eval_cache_key(board);
                    if (eval_cache_.find(ck) == eval_cache_.end()) {
                        bool dup = false;
                        for (uint64_t qk : miss_keys) {
                            if (qk == ck) { dup = true; break; }
                        }
                        if (!dup) {
                            miss_boards.push_back(board);
                            miss_keys.push_back(ck);
                        }
                    }
                }
                board.pop();
            }
            eval_batch_boards(miss_boards, miss_keys, local_evals);

            // Grandchild pre-batching (depth == 2 or 3): gather all uncached grandchildren
            // across all direct candidates so the GPU receives full batches (16-32) instead of 1-4.
            if (depth == 2 || depth == 3) {
                std::vector<Board> gc_boards;
                std::vector<uint64_t> gc_keys;
                gc_boards.reserve(static_cast<size_t>(bs) * 2);
                gc_keys.reserve(static_cast<size_t>(bs) * 2);
                const bool child_is_our = !is_our_turn;
                const int g_top_k = child_is_our ? config_.policy_top_k_our : config_.policy_top_k_opp;
                std::vector<Move> g_moves;

                for (Move mv : cand_moves) {
                    board.push(mv);
                    std::array<float, 3> term{};
                    if (!terminal_eval(board, term)) {
                        bool c_skip_tt = board.is_repetition(2) || board.halfmove_clock() >= 90;
                        bool c_tt_hit = false;
                        Move g_tt_mv = NULL_MOVE;
                        if (!c_skip_tt) {
                            auto it = tt_.find(board.tt_key());
                            if (it != tt_.end()) {
                                g_tt_mv = it->second.best_move;
                                if (it->second.depth >= depth - 1) c_tt_hit = true;
                            }
                        }
                        if (!c_tt_hit) {
                            auto cit = eval_cache_.find(eval_cache_key(board));
                            if (cit != eval_cache_.end()) {
                                select_moves(board, cit->second, g_top_k, g_tt_mv, false, g_moves);
                                for (Move gmv : g_moves) {
                                    board.push(gmv);
                                    std::array<float, 3> gterm{};
                                    bool skip_g = terminal_eval(board, gterm);
                                    if (!skip_g && depth == 2 && child_is_our && has_opponent_mate_in_1(board)) {
                                        skip_g = true;
                                    }
                                    if (!skip_g) {
                                        bool g_skip_tt = board.is_repetition(2) || board.halfmove_clock() >= 90;
                                        if (!g_skip_tt) {
                                            auto git = tt_.find(board.tt_key());
                                            if (git != tt_.end() && git->second.depth >= depth - 2) {
                                                skip_g = true;
                                            }
                                        }
                                    }
                                    if (!skip_g) {
                                        uint64_t gck = eval_cache_key(board);
                                        if (eval_cache_.find(gck) == eval_cache_.end()) {
                                            bool dup = false;
                                            for (uint64_t qk : gc_keys) {
                                                if (qk == gck) { dup = true; break; }
                                            }
                                            if (!dup) {
                                                gc_boards.push_back(board);
                                                gc_keys.push_back(gck);
                                            }
                                        }
                                    }
                                    board.pop();
                                }
                            }
                        }
                    }
                    board.pop();
                }
                eval_batch_boards(gc_boards, gc_keys, local_evals);
            }

            for (Move mv : cand_moves) {
                board.push(mv);
                std::array<float, 3> term{};
                NodeEval ne{};
                if (terminal_eval(board, term)) {
                    double mat = board.material_diff_our(root_is_white);
                    ne = {term, score_our_position(term, root_is_white, mat, config_),
                          score_opp_advantage(term, root_is_white), is_path_dependent_draw(board)};
                } else {
                    bool c_skip_tt = board.is_repetition(2) || board.halfmove_clock() >= 90;
                    uint64_t ctkey = board.tt_key();
                    bool hit = false;
                    if (!c_skip_tt) {
                        auto it = tt_.find(ctkey);
                        if (it != tt_.end() && it->second.depth >= depth - 1) {
                            ne = {it->second.wdl_white, it->second.our_score, it->second.opp_adv, false};
                            hit = true;
                        }
                    }
                    if (!hit) {
                        Move child_best = NULL_MOVE;
                        ne = minimax(depth - 1, false, child_best);
                    }
                }
                board.pop();
                results.push_back({mv, ne});
            }
        }

        // Select best candidate according to asymmetric objective
        if (is_our_turn) {
            std::sort(results.begin(), results.end(), [&](const auto& a, const auto& b) {
                if (a.second.our_score != b.second.our_score) return a.second.our_score > b.second.our_score;
                return v_our(a.second.wdl, root_is_white) > v_our(b.second.wdl, root_is_white);
            });
        } else {
            std::sort(results.begin(), results.end(), [&](const auto& a, const auto& b) {
                if (a.second.opp_adv != b.second.opp_adv) return a.second.opp_adv > b.second.opp_adv;
                return a.second.wdl[1] < b.second.wdl[1];
            });
        }

        out_best_mv = results[0].first;
        NodeEval best_ne = results[0].second;
        if (!skip_tt && !best_ne.path_dep) {
            store_tt(tkey, {depth, best_ne.wdl, best_ne.our_score, best_ne.opp_adv, out_best_mv});
        }

        if (is_root) {
            if (results.size() >= 2) {
                best_res.root_score_gap = std::abs(results[0].second.our_score - results[1].second.our_score);
            } else {
                best_res.root_score_gap = 1.0;
            }
        }
        return best_ne;
    };

    try {
        EvalResult root_ev = eval_single(board);
        best_res.wdl_white = root_ev.wdl_white;
        best_res.score = score_our_position(
            root_ev.wdl_white, root_is_white, board.material_diff_our(root_is_white), config_
        );
        best_res.depth = 0;
        best_res.nodes = nodes;

        const int max_d = std::max(1, config_.max_depth);
        for (int depth = 1; depth <= max_d; ++depth) {
            check_limits();
            Move bmv = NULL_MOVE;
            NodeEval bne = minimax(depth, true, bmv);
            double ms = elapsed_ms();
            if (!bmv.is_null()) {
                best_res.best_move = bmv;
                best_res.ponder_move = extract_ponder_move(bmv);
                best_res.wdl_white = bne.wdl;
                best_res.score = bne.our_score;
                best_res.depth = depth;
                best_res.nodes = nodes;
                best_res.time_ms = ms;

                if (info_cb) {
                    int cp = static_cast<int>(std::llround(v_our(bne.wdl, root_is_white) * 400.0));
                    uint64_t nps = static_cast<uint64_t>(nodes / std::max(ms / 1000.0, 1e-4));
                    std::ostringstream oss;
                    oss << "info depth " << depth
                        << " nodes " << nodes
                        << " time " << static_cast<int>(ms)
                        << " nps " << nps
                        << " score cp " << cp
                        << " pv " << bmv.to_uci();
                    if (!best_res.ponder_move.is_null()) {
                        oss << " " << best_res.ponder_move.to_uci();
                    }
                    oss << std::fixed << std::setprecision(4)
                        << " string wdl=(" << bne.wdl[0] << "," << bne.wdl[1] << "," << bne.wdl[2] << ")"
                        << " our_score=" << bne.our_score
                        << " gap=" << best_res.root_score_gap;
                    info_cb(oss.str());
                }
            }
        }
        // UCI rule: during `go ponder`, never emit bestmove until `ponderhit` or `stop`
        wait_while_pondering();
    } catch (const SearchStopped&) {
        // Return best completed iteration
    }

    if (best_res.ponder_move.is_null() && !best_res.best_move.is_null()) {
        best_res.ponder_move = extract_ponder_move(best_res.best_move);
    }
    best_res.time_ms = elapsed_ms();
    best_res.nodes = nodes;
    return best_res;
}

}  // namespace draw_chess
