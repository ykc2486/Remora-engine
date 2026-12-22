// Bootstrap search: iterative deepening alpha-beta with a hash table and quiescence.
#include "search.h"

#include <algorithm>

namespace remora {

namespace {

enum Bound : uint8_t { NO_BOUND, UPPER, LOWER, EXACT };

int to_table(int score, int ply) {
    return score >= MATE_IN_MAX ? score + ply : score <= -MATE_IN_MAX ? score - ply : score;
}
int from_table(int score, int ply) {
    return score >= MATE_IN_MAX ? score - ply : score <= -MATE_IN_MAX ? score + ply : score;
}

void order(const Position& pos, MoveList& list, uint16_t first) {
    const auto rank = [&](Move m) {
        if (m.raw() == first) return 1 << 20;
        if (!pos.is_capture(m)) return m.promotion() == QUEEN ? 1000 : 0;
        return 100 + 10 * pos.captured_type(m) - type_of(pos.piece_on(m.from()));
    };
    std::stable_sort(list.moves, list.moves + list.size,
                     [&](Move a, Move b) { return rank(a) > rank(b); });
}

}  // namespace

Searcher::Searcher(size_t hash_mb) : root_(Position::startpos()) { set_hash(hash_mb); }

void Searcher::set_hash(size_t mb) {
    table_.assign(std::max<size_t>(1, mb * 1024 * 1024 / sizeof(Entry)), Entry{});
    table_.shrink_to_fit();
}

void Searcher::new_game() { std::fill(table_.begin(), table_.end(), Entry{}); }

void Searcher::set_position(const Position& root, std::vector<Key> history) {
    root_ = root;
    keys_ = std::move(history);
}

int64_t Searcher::elapsed_ms() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_)
        .count();
}

bool Searcher::out_of_budget() {
    if (aborted_) return true;
    if (limits_.nodes && nodes_ >= limits_.nodes) aborted_ = true;
    if ((nodes_ & 1023) == 0 && (stop_.load(std::memory_order_relaxed) ||
                                 (limits_.movetime_ms && elapsed_ms() >= limits_.movetime_ms)))
        aborted_ = true;
    return aborted_;
}

bool Searcher::is_draw(const Position& pos) const {
    if (pos.rule50() >= 100 || pos.insufficient_material()) return true;
    const size_t reach = std::min<size_t>(size_t(pos.rule50()), keys_.size());
    for (size_t back = 4; back <= reach; back += 2)
        if (keys_[keys_.size() - back] == pos.key()) return true;
    return false;
}

Position Searcher::enter(const Position& pos, Move m) {
    evaluator_.push(pos, m);
    keys_.push_back(pos.key());
    ++nodes_;
    Position next = pos;
    next.make_move(m);
    return next;
}

void Searcher::leave() {
    keys_.pop_back();
    evaluator_.pop();
}

int Searcher::quiescence(const Position& pos, int alpha, int beta, int ply) {
    if (out_of_budget()) return 0;
    seldepth_ = std::max(seldepth_, ply);
    if (is_draw(pos)) return DRAW;
    int best = -MATE + ply;
    if (!pos.in_check() || ply >= MAX_PLY - 1) {
        best = evaluator_.evaluate(pos);
        if (best >= beta || ply >= MAX_PLY - 1) return best;
        alpha = std::max(alpha, best);
    }
    MoveList list;
    generate(pos, pos.in_check() ? ALL : NOISY, list);
    order(pos, list, 0);
    for (Move m : list) {
        if (!pos.in_check() && !pos.see_ge(m, 0)) continue;
        const Position next = enter(pos, m);
        const int score = -quiescence(next, -beta, -alpha, ply + 1);
        leave();
        if (aborted_) return 0;
        best = std::max(best, score);
        alpha = std::max(alpha, score);
        if (alpha >= beta) break;
    }
    return best;
}

int Searcher::negamax(const Position& pos, int alpha, int beta, int depth, int ply, std::vector<Move>* pv) {
    const bool root = ply == 0;
    if (pos.in_check()) ++depth;
    if (depth <= 0 || ply >= MAX_PLY - 1) return quiescence(pos, alpha, beta, ply);
    if (!root && (out_of_budget() || is_draw(pos))) {
        MoveList replies;
        if (!aborted_ && pos.in_check()) generate(pos, ALL, replies);
        return !aborted_ && pos.in_check() && !replies.size ? -MATE + ply : DRAW;
    }

    Entry& entry = table_[pos.key() % table_.size()];
    const uint32_t check = uint32_t(pos.key() >> 32);
    const uint16_t hash_move = entry.check == check ? entry.move : 0;
    if (!root && !pv && entry.check == check && entry.depth >= depth) {
        const int score = from_table(entry.score, ply);
        if (entry.bound == EXACT || (entry.bound == LOWER && score >= beta) ||
            (entry.bound == UPPER && score <= alpha))
            return score;
    }

    MoveList list;
    generate(pos, ALL, list);
    if (!list.size) return pos.in_check() ? -MATE + ply : DRAW;
    order(pos, list, hash_move);

    const int original_alpha = alpha;
    int best = -INFINITE_SCORE;
    Move best_move;
    for (Move m : list) {
        if (root && std::find(excluded_.begin(), excluded_.end(), m) != excluded_.end()) continue;
        if (root && !limits_.root_moves.empty() &&
            std::find(limits_.root_moves.begin(), limits_.root_moves.end(), m) == limits_.root_moves.end())
            continue;
        std::vector<Move> child_pv;
        const Position next = enter(pos, m);
        int score;
        if (best == -INFINITE_SCORE) {
            score = -negamax(next, -beta, -alpha, depth - 1, ply + 1, pv ? &child_pv : nullptr);
        } else {
            score = -negamax(next, -alpha - 1, -alpha, depth - 1, ply + 1, nullptr);
            if (!aborted_ && score > alpha && score < beta)
                score = -negamax(next, -beta, -alpha, depth - 1, ply + 1, pv ? &child_pv : nullptr);
        }
        leave();
        if (aborted_) return 0;
        if (score > best) {
            best = score;
            best_move = m;
            if (pv) {
                pv->assign(1, m);
                pv->insert(pv->end(), child_pv.begin(), child_pv.end());
            }
        }
        alpha = std::max(alpha, score);
        if (alpha >= beta) break;
    }
    if (!root || excluded_.empty())
        entry = {check, best_move.raw(), int16_t(to_table(best, ply)), int8_t(std::min(depth, 127)),
                 uint8_t(best >= beta ? LOWER : best > original_alpha ? EXACT : UPPER)};
    return best;
}

std::vector<RootLine> Searcher::search(const Limits& limits, const Callback& on_iteration) {
    limits_ = limits;
    start_ = std::chrono::steady_clock::now();
    nodes_ = 0;
    aborted_ = false;
    excluded_.clear();
    evaluator_.reset(root_);

    MoveList legal;
    generate(root_, ALL, legal);
    std::vector<Move> candidates;
    for (Move m : legal)
        if (limits.root_moves.empty() ||
            std::find(limits.root_moves.begin(), limits.root_moves.end(), m) != limits.root_moves.end())
            candidates.push_back(m);
    if (candidates.empty()) return {};

    // Until depth 1 completes, any legal moves will do.
    const size_t count = std::min(candidates.size(), size_t(std::max(1, limits.multipv)));
    std::vector<RootLine> lines(count);
    for (size_t i = 0; i < count; ++i) {
        lines[i].score = evaluator_.evaluate(root_);
        lines[i].pv = {candidates[i]};
    }

    const size_t history = keys_.size();
    for (int depth = 1; depth <= std::min(limits.depth, MAX_PLY - 1); ++depth) {
        std::vector<RootLine> found;
        excluded_.clear();
        while (found.size() < count) {
            RootLine line;
            seldepth_ = 0;
            line.score = negamax(root_, -INFINITE_SCORE, INFINITE_SCORE, depth, 0, &line.pv);
            if (aborted_) break;
            line.depth = depth;
            line.seldepth = seldepth_;
            excluded_.push_back(line.pv.front());
            found.push_back(std::move(line));
        }
        keys_.resize(history);
        if (aborted_) break;
        std::stable_sort(found.begin(), found.end(),
                         [](const RootLine& a, const RootLine& b) { return a.score > b.score; });
        lines = std::move(found);
        if (on_iteration) on_iteration(lines);
        if (count == 1 && lines[0].score != DRAW && MATE - std::abs(lines[0].score) <= depth) break;
    }
    return lines;
}

}  // namespace remora
