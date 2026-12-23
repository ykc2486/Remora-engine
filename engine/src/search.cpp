// Iterative deepening principal variation search.
#include "search.h"

#include <algorithm>
#include <cmath>
#include <thread>

#include "movepick.h"

namespace remora {

namespace {

constexpr int VICTIM_VALUE[7] = {100, 320, 330, 500, 950, 0, 0};

int to_table(int score, int ply) {
    return score >= MATE_IN_MAX ? score + ply : score <= -MATE_IN_MAX ? score - ply : score;
}

// The stored score as seen from `ply`, or NO_SCORE if there is none to rely on.
int from_table(const HashEntry& entry, int ply, int rule50) {
    if (entry.bound() == NO_BOUND) return NO_SCORE;
    if (!is_mate_score(entry.score)) return entry.score;
    if (MATE - std::abs(entry.score) > 100 - rule50) return NO_SCORE;  // the fifty-move rule may come first
    return entry.score > 0 ? entry.score - ply : entry.score + ply;
}

// Does a score with this bound settle the question "below beta, or not"?
bool settles(Bound bound, int score, int beta) { return bound & (score >= beta ? LOWER : UPPER); }

// Late move reductions in 1/1024 plies.
struct Reductions {
    int table[2][64][64] = {};  // quiet, depth, move number
    Reductions() {
        for (int depth = 1; depth < 64; ++depth)
            for (int count = 1; count < 64; ++count) {
                const double product = std::log(depth) * std::log(count);
                table[0][depth][count] = int(1024 * (0.2 + product / 3.4));
                table[1][depth][count] = int(1024 * (0.8 + product / 2.3));
            }
    }
};
const Reductions REDUCTIONS;

int reduction(bool quiet, int depth, int count) {
    return REDUCTIONS.table[quiet][std::min(depth, 63)][std::min(count, 63)];
}

// History bonus for a move that proved best in a search of this depth.
int bonus_for(int depth) { return std::min(280 * depth - 50, 1600); }

// Moves of kings and pieces, found by the way they change the key: spots repetitions one ply early.
struct ReversibleMoves {
    struct Slot {
        Key key = 0;
        uint8_t a = 0, b = 0;
    };
    static constexpr size_t SIZE = 16384;  // for 3668 moves
    Slot slots[SIZE];

    ReversibleMoves() {
        for (Color c : {WHITE, BLACK})
            for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN, KING})
                for (Square a = 0; a < 64; ++a) {
                    Bitboard higher = attacks(pt, a, 0) & ~(bb(a) | (bb(a) - 1));
                    while (higher) {
                        const Square b = pop_lsb(higher);
                        const Key key = Position::move_key(make_piece(c, pt), a, b);
                        size_t i = key % SIZE;
                        while (slots[i].key) i = (i + 1) % SIZE;
                        slots[i] = {key, uint8_t(a), uint8_t(b)};
                    }
                }
    }

    const Slot* find(Key key) const {
        for (size_t i = key % SIZE; slots[i].key; i = (i + 1) % SIZE)
            if (slots[i].key == key) return &slots[i];
        return nullptr;
    }
};

const ReversibleMoves& reversible_moves() {
    static const ReversibleMoves moves;  // built on first use, when the attack tables exist
    return moves;
}

}  // namespace

Searcher::Searcher(size_t hash_mb) : root_(Position::startpos()) { set_hash(hash_mb); }

void Searcher::set_hash(size_t mb) { table_->resize(mb); }

void Searcher::set_threads(int threads) {
    threads_ = std::clamp(threads, 1, 16);
    helpers_.clear();
}

void Searcher::new_game() {
    table_->clear();
    histories_->clear();
    for (Frame& f : frames_) f.killer = Move();
    for (auto& h : helpers_) {
        h->histories_->clear();
        for (Frame& f : h->frames_) f.killer = Move();
    }
}

void Searcher::set_position(const Position& root, std::vector<Key> history) {
    root_ = root;
    keys_ = std::move(history);
    game_length_ = keys_.size();
}

int64_t Searcher::elapsed_ms() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_)
        .count();
}

void Searcher::flush_nodes() {
    if (shared_nodes_ && nodes_ > flushed_nodes_) {
        shared_nodes_->fetch_add(nodes_ - flushed_nodes_, std::memory_order_relaxed);
        flushed_nodes_ = nodes_;
    }
}

bool Searcher::out_of_budget() {
    if (aborted_) return true;
    if (shared_nodes_) {
        if ((nodes_ & 1023) == 0) {
            flush_nodes();
            const uint64_t total = shared_nodes_->load(std::memory_order_relaxed);
            if ((limits_.nodes && total >= limits_.nodes) ||
                stop_.load(std::memory_order_relaxed) ||
                (shared_stop_ && shared_stop_->load(std::memory_order_relaxed)) ||
                (limits_.movetime_ms && elapsed_ms() >= limits_.movetime_ms)) {
                aborted_ = true;
                if (shared_stop_) shared_stop_->store(true, std::memory_order_relaxed);
            }
        }
        return aborted_;
    }
    if (limits_.nodes && nodes_ >= limits_.nodes) aborted_ = true;
    if ((nodes_ & 1023) == 0 && (stop_.load(std::memory_order_relaxed) ||
                                 (limits_.movetime_ms && elapsed_ms() >= limits_.movetime_ms)))
        aborted_ = true;
    return aborted_;
}

bool Searcher::is_draw(int ply) const {
    const Frame& here = frame(ply);
    if (here.pos.insufficient_material()) return true;
    if (here.pos.rule50() >= 100) {
        if (!here.pos.in_check()) return true;
        MoveList replies;
        generate(here.pos, ALL, replies);
        if (replies.size) return true;  // else mate came first
    }
    // One repetition within the search is enough: what was repeated once can be repeated again.
    // Positions from before the root must have occurred twice, as the opponent may now choose better.
    const Key* const key = &keys_[game_length_ + size_t(ply)];
    int seen = 0;
    for (int back = 4; back <= here.reversible; back += 2)
        if (key[-back] == *key && (back <= ply || ++seen == 2)) return true;
    return false;
}

// Can the side to move repeat an earlier position and so claim a draw?
bool Searcher::can_repeat(int ply) const {
    const Frame& here = frame(ply);
    const Key* const key = &keys_[game_length_ + size_t(ply)];
    for (int back = 3; back <= here.reversible; back += 2) {
        const auto* const slot = reversible_moves().find(*key ^ key[-back]);
        if (!slot) continue;
        const bool from_a = here.pos.piece_on(slot->a) != NO_PIECE;
        if (!here.pos.is_legal(from_a ? Move(slot->a, slot->b) : Move(slot->b, slot->a))) continue;
        if (back <= ply) return true;
        for (int older = back + 4; older <= here.reversible; older += 2)
            if (key[-older] == key[-back]) return true;  // before the root: must have occurred twice
    }
    return false;
}

int Searcher::corrected(int ply, int eval) const {
    const Frame& here = frame(ply);
    // Fade towards a draw as the fifty-move rule approaches.
    eval = eval * (200 - std::min(here.pos.rule50(), 100)) / 200;
    eval += histories_->correction(here.pos, here.line_correction);
    return std::clamp(eval, -MAX_EVAL, MAX_EVAL);
}

void Searcher::enter(int ply, Move m) {
    Frame& here = frame(ply);
    Frame& next = frame(ply + 1);
    ++nodes_;
    here.move = m;
    next.pos = here.pos;
    next.line_correction = nullptr;
    if (m) {
        evaluator_.push(here.pos, m);
        const Piece piece = here.pos.piece_on(m.from());
        here.replies = &histories_->continuation[Histories::row(piece, m.to())];
        if (const Move last = frame(ply - 1).move) {
            const int row = Histories::row(here.pos.piece_on(last.to()), last.to());
            next.line_correction = &histories_->line_correction[row][piece][m.to()];
        }
        next.pos.make_move(m);
        next.reversible = next.pos.rule50() ? here.reversible + 1 : 0;
    } else {
        evaluator_.push_null();
        here.replies = &histories_->continuation[Histories::NO_MOVE];
        next.pos.make_null_move();
        next.reversible = 0;
    }
    keys_[game_length_ + size_t(ply + 1)] = next.pos.key();
    table_->prefetch(next.pos.key());
}

void Searcher::reward_quiet(int ply, Bitboard attacked, Move m, int bonus) {
    const Position& pos = frame(ply).pos;
    const Piece piece = pos.piece_on(m.from());
    reinforce(histories_->quiet[pos.side_to_move()][Histories::danger(attacked, m)][m.from_to()], bonus);
    for (int back : {1, 2, 4})
        if (frame(ply - back).move) reinforce((*frame(ply - back).replies)[piece][m.to()], bonus);
}

void Searcher::extend_line(int ply, Move m) {
    Line& line = lines_[size_t(ply)];
    const Line& rest = lines_[size_t(ply + 1)];
    line.moves[0] = m;
    std::copy_n(rest.moves, rest.size, line.moves + 1);
    line.size = rest.size + 1;
}

int Searcher::quiescence(int alpha, int beta, int ply) {
    if (out_of_budget()) return 0;
    const Position& pos = frame(ply).pos;
    const bool pv_node = beta - alpha > 1, in_check = pos.in_check();
    lines_[size_t(ply)].size = 0;
    seldepth_ = std::max(seldepth_, ply);

    if (is_draw(ply)) return DRAW;
    if (ply >= MAX_PLY - 1) return in_check ? DRAW : corrected(ply, evaluator_.evaluate(pos));
    const bool can_draw = alpha < DRAW && can_repeat(ply);
    if (can_draw) {
        alpha = DRAW;
        if (alpha >= beta) return alpha;
    }

    const HashEntry known = table_->probe(pos.key());
    const int known_score = from_table(known, ply, pos.rule50());
    if (!pv_node && known_score != NO_SCORE && pos.rule50() < 90 && settles(known.bound(), known_score, beta))
        return known_score;

    int raw_eval = NO_SCORE, best = -MATE + ply, futility = 0;
    if (!in_check) {
        raw_eval = known.eval != NO_SCORE ? known.eval : evaluator_.evaluate(pos);
        best = corrected(ply, raw_eval);
        if (known_score != NO_SCORE && !is_mate_score(known_score) &&
            settles(known.bound(), known_score, best + 1))
            best = known_score;
        if (best >= beta) {
            if (known.bound() == NO_BOUND) table_->store(pos.key(), Move(), best, raw_eval, 0, LOWER, false);
            return best;
        }
        alpha = std::max(alpha, best);
        futility = best + 200;
    }

    Move hash_move = Move::from_raw(known.move);
    if (hash_move && ((!in_check && !is_noisy(pos, hash_move)) || !pos.is_legal(hash_move)))
        hash_move = Move();
    const MovePicker::Hints hints{Move(),
                                  {frame(ply - 1).replies, frame(ply - 2).replies, frame(ply - 4).replies},
                                  in_check ? attacked_squares(pos, ~pos.side_to_move()) : 0};
    MovePicker picker(pos, *histories_, hash_move, in_check ? &hints : nullptr);
    Move best_move;
    // Once an evasion avoids mate, the quiet ones left are not worth the nodes.
    while (const Move m = picker.next(best > -MATE_IN_MAX)) {
        if (!in_check && m.kind() != Move::PROMOTION) {
            const int hope = futility + VICTIM_VALUE[pos.captured_type(m)] * 3 / 2;
            if (hope <= alpha && !pos.gives_check(m)) {
                best = std::max(best, hope);
                continue;
            }
        }
        enter(ply, m);
        const int score = -quiescence(-beta, -alpha, ply + 1);
        leave();
        if (aborted_) return 0;
        if (score <= best) continue;
        best = score;
        if (score <= alpha) continue;
        best_move = m;
        if (pv_node) extend_line(ply, m);
        if (score >= beta) break;
        alpha = score;
    }
    table_->store(pos.key(), best_move, to_table(best, ply), raw_eval, 0, best >= beta ? LOWER : UPPER,
                  known.was_pv());
    return can_draw ? std::max(best, DRAW) : best;
}

int Searcher::search_node(int alpha, int beta, int depth, int ply, bool cut_node) {
    if (depth <= 0) return quiescence(alpha, beta, ply);
    if (out_of_budget()) return 0;

    Frame& here = frame(ply);
    const Position& pos = here.pos;
    const Color us = pos.side_to_move();
    const Move excluded = here.excluded;
    const bool pv_node = beta - alpha > 1, in_check = pos.in_check();
    lines_[size_t(ply)].size = 0;
    seldepth_ = std::max(seldepth_, ply);

    bool can_draw = false;
    if (!excluded) {
        if (is_draw(ply)) return DRAW;
        if (ply >= MAX_PLY - 1) return in_check ? DRAW : corrected(ply, evaluator_.evaluate(pos));
        can_draw = alpha < DRAW && can_repeat(ply);
        if (can_draw) {
            alpha = DRAW;
            if (alpha >= beta) return alpha;
        }
        // No line from here can beat a faster mate that is already known.
        alpha = std::max(alpha, -MATE + ply);
        beta = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    const HashEntry known = table_->probe(pos.key());
    const int known_score = from_table(known, ply, pos.rule50());
    const bool was_pv = pv_node || known.was_pv();
    Move hash_move = Move::from_raw(known.move);
    if (hash_move && !pos.is_legal(hash_move)) hash_move = Move();
    if (!pv_node && !excluded && known.depth >= depth && known_score != NO_SCORE && pos.rule50() < 90 &&
        settles(known.bound(), known_score, beta)) {
        if (known_score >= beta && hash_move && !is_noisy(pos, hash_move))
            reward_quiet(ply, attacked_squares(pos, ~us), hash_move, bonus_for(depth) / 2);
        return known_score;
    }

    // `eval` is the best guess at the score: the static evaluation, or a stored score that improves on it.
    int raw_eval = NO_SCORE, eval = NO_SCORE;
    if (in_check) {
        here.static_eval = NO_SCORE;
    } else if (excluded) {
        eval = here.static_eval;
    } else {
        raw_eval = known.eval != NO_SCORE ? known.eval : evaluator_.evaluate(pos);
        eval = here.static_eval = corrected(ply, raw_eval);
        if (known_score != NO_SCORE && settles(known.bound(), known_score, eval + 1)) eval = known_score;
    }
    const int previous_eval =
        frame(ply - 2).static_eval != NO_SCORE ? frame(ply - 2).static_eval : frame(ply - 4).static_eval;
    const bool improving = !in_check && (previous_eval == NO_SCORE || here.static_eval > previous_eval);

    frame(ply + 1).killer = Move();

    // How the evaluation changed already tells whether the opponent's last quiet move was any good.
    const Frame& before = frame(ply - 1);
    if (!excluded && !in_check && before.move && before.static_eval != NO_SCORE &&
        !is_noisy(before.pos, before.move)) {
        const int gain = std::clamp(-3 * (before.static_eval + here.static_eval), -1500, 1500) + 30;
        const int danger = Histories::danger(before.attacked, before.move);
        reinforce(histories_->quiet[~us][danger][before.move.from_to()], gain);
    }

    if (!pv_node && !in_check && !excluded) {
        // Razoring: far behind, so only a capture can help.
        if (depth <= 3 && eval + 250 + 200 * depth * depth <= alpha) {
            const int score = quiescence(alpha, alpha + 1, ply);
            if (aborted_ || score <= alpha) return score;
        }

        // Reverse futility: far enough ahead that some move will hold beta.
        if (depth <= 7 && !was_pv && !is_mate_score(eval) && !is_mate_score(beta) &&
            eval - 80 * (depth - improving) >= beta)
            return (eval + beta) / 2;

        // Null move: if even passing holds beta, a real move will too. Not in zugzwang, which is common
        // with a single piece left; when the stakes are high, a normal search checks the result.
        if (eval >= beta && here.static_eval >= beta + 120 - 20 * depth && !is_mate_score(beta) &&
            before.move && ply >= null_move_ban_ &&
            more_than_one(pos.pieces(us) & ~pos.pieces(PAWN, KING))) {
            const int reduced = depth - (4 + depth / 3 + std::min((eval - beta) / 200, 3));
            enter(ply, Move());
            const int score = -search_node(-beta, -beta + 1, reduced, ply + 1, false);
            leave();
            if (aborted_) return 0;
            if (score >= beta) {
                const int proven = is_mate_score(score) ? beta : score;  // passing proves no mate
                if (null_move_ban_ || depth < 12) return proven;
                null_move_ban_ = ply + 1 + 3 * std::max(reduced, 1) / 4;
                const int verified = search_node(beta - 1, beta, reduced, ply, false);
                null_move_ban_ = 0;
                if (aborted_) return 0;
                if (verified >= beta) return proven;
            }
        }
    }

    // ProbCut: a good capture that holds a raised beta in a shallow search will hold beta in a deep one.
    const int raised_beta = beta + 120;
    if (!pv_node && !in_check && !excluded && depth >= 5 && !is_mate_score(beta) &&
        !(known.depth >= depth - 3 && known_score != NO_SCORE && known_score < raised_beta)) {
        MovePicker captures(pos, *histories_, hash_move && is_noisy(pos, hash_move) ? hash_move : Move(),
                            nullptr);
        while (const Move m = captures.next(true)) {
            if (!pos.see_ge(m, raised_beta - here.static_eval)) continue;
            enter(ply, m);
            int score = -quiescence(-raised_beta, -raised_beta + 1, ply + 1);
            if (!aborted_ && score >= raised_beta)
                score = -search_node(-raised_beta, -raised_beta + 1, depth - 4, ply + 1, !cut_node);
            leave();
            if (aborted_) return 0;
            if (score >= raised_beta) {
                table_->store(pos.key(), m, to_table(score, ply), raw_eval, depth - 3, LOWER, was_pv);
                return is_mate_score(score) ? score : score - 120;
            }
        }
    }

    // Without a hash move the ordering is poor; a shallower search finds one for next time.
    if (depth >= 4 && !hash_move && !excluded && (pv_node || cut_node)) --depth;

    const Bitboard attacked = here.attacked = attacked_squares(pos, ~us);
    const MovePicker::Hints hints{
        here.killer, {frame(ply - 1).replies, frame(ply - 2).replies, frame(ply - 4).replies}, attacked};
    MovePicker picker(pos, *histories_, hash_move, &hints);
    const bool hash_move_noisy = hash_move && is_noisy(pos, hash_move);

    const int original_alpha = alpha;
    int best = -INFINITE_SCORE, count = 0;
    Move best_move;
    bool skip_quiets = false;
    Move quiets[64], noisies[32];  // searched without success
    int quiet_count = 0, noisy_count = 0;

    while (const Move m = picker.next(skip_quiets)) {
        if (m == excluded) continue;
        ++count;
        const bool quiet = !is_noisy(pos, m);
        const Piece piece = pos.piece_on(m.from());
        const int history =
            quiet ? 2 * histories_->quiet[us][Histories::danger(attacked, m)][m.from_to()] +
                        (*hints.replies[0])[piece][m.to()] + (*hints.replies[1])[piece][m.to()]
                  : histories_->capture[piece][m.to()][pos.captured_type(m)];
        int reduced_by = reduction(quiet, depth, count);

        if (best > -MATE_IN_MAX && pos.has_non_pawn_material(us)) {
            const int late_depth = std::max(depth - 1 - reduced_by / 1024, 0);
            if (quiet) {
                if (count >= (5 + depth * depth) / (improving ? 1 : 2)) skip_quiets = true;
                if (!in_check && late_depth <= 7 && here.static_eval + 60 + 100 * late_depth <= alpha &&
                    !pos.gives_check(m)) {
                    skip_quiets = true;
                    continue;
                }
                if (late_depth <= 4 && history < -6000 * depth) continue;
                if (!pos.see_ge(m, -18 * late_depth * late_depth)) continue;
            } else if (!pos.see_ge(m, -90 * depth - history / 48)) {
                continue;
            }
        }

        // Singular extension: look deeper if every other move is clearly worse than the hash move.
        int extension = 0;
        if (m == hash_move && !excluded && depth >= 5 && known.depth >= depth - 3 &&
            (known.bound() & LOWER) && known_score != NO_SCORE && !is_mate_score(known_score)) {
            const int target = known_score - 2 * depth;
            here.excluded = m;
            const int score = search_node(target - 1, target, (depth - 1) * 2 / 5, ply, cut_node);
            here.excluded = Move();
            if (aborted_) return 0;
            if (score < target) extension = !pv_node && score < target - 20 ? 2 : 1;
            else if (target >= beta) return target;  // several moves refute the opponent's last one
            else if (known_score >= beta) extension = -2;
            else if (cut_node) extension = -1;
        }

        enter(ply, m);
        const int new_depth = depth - 1 + extension;
        int verify_depth = new_depth, score = -INFINITE_SCORE;
        bool full_search = !pv_node || count > 1;
        if (depth >= 2 && count > 1 + pv_node) {
            if (was_pv) reduced_by -= 1500;
            if (cut_node) reduced_by += 1536;
            if (!improving) reduced_by += 512;
            if (frame(ply + 1).pos.in_check()) reduced_by -= 1024;
            if (hash_move_noisy && quiet) reduced_by += 768;
            if (m == here.killer) reduced_by -= 1024;
            reduced_by -= history / 12;
            const int reduced = std::clamp(new_depth - reduced_by / 1024, 1, std::max(new_depth, 1));
            score = -search_node(-alpha - 1, -alpha, reduced, ply + 1, true);
            full_search = score > alpha && reduced < new_depth;
            if (full_search) {
                // The better the move turned out, the deeper it is worth verifying.
                verify_depth += (score > best + 60) - (score < best + 8);
                full_search = reduced < verify_depth;
            }
        }
        if (full_search && !aborted_)
            score = -search_node(-alpha - 1, -alpha, verify_depth, ply + 1, !cut_node);
        if (pv_node && !aborted_ && (count == 1 || score > alpha))
            score = -search_node(-beta, -alpha, new_depth, ply + 1, false);
        leave();
        if (aborted_) return 0;

        if (score > best) {
            best = score;
            if (score > alpha) {
                best_move = m;
                if (pv_node) extend_line(ply, m);  // even on a cutoff: beta may be tighter here than above
                if (score >= beta) break;
                alpha = score;
            }
        }
        if (m == best_move) continue;
        if (quiet && quiet_count < 64) quiets[quiet_count++] = m;
        if (!quiet && noisy_count < 32) noisies[noisy_count++] = m;
    }

    if (!count) return excluded ? alpha : in_check ? -MATE + ply : DRAW;

    if (best_move) {
        const int bonus = bonus_for(depth);
        const auto reward_noisy = [&](Move m, int amount) {
            reinforce(histories_->capture[pos.piece_on(m.from())][m.to()][pos.captured_type(m)], amount);
        };
        if (is_noisy(pos, best_move)) {
            reward_noisy(best_move, bonus);
        } else {
            if (best >= beta) here.killer = best_move;
            reward_quiet(ply, attacked, best_move, bonus);
            for (int i = 0; i < quiet_count; ++i) reward_quiet(ply, attacked, quiets[i], -bonus * 85 / 100);
        }
        for (int i = 0; i < noisy_count; ++i) reward_noisy(noisies[i], -bonus);
    }

    if (!excluded) {
        const Bound bound = best >= beta ? LOWER : best > original_alpha ? EXACT : UPPER;
        if (!in_check && !(best_move && is_noisy(pos, best_move)) && !is_mate_score(best) &&
            settles(bound, best, here.static_eval + 1))
            histories_->learn_correction(pos, here.line_correction, best - here.static_eval, depth);
        table_->store(pos.key(), best_move, to_table(best, ply), raw_eval, depth, bound, was_pv);
    }
    return can_draw ? std::max(best, DRAW) : best;
}

// Searches the root moves [first, last). Each one that raises alpha gets a new line and goes to the front.
int Searcher::search_root(int alpha, int beta, int depth, size_t first, size_t last) {
    const auto begin = root_lines_.begin() + std::ptrdiff_t(first);
    int best = -INFINITE_SCORE;
    for (int i = 0; i < int(last - first); ++i) {
        const Move m = begin[i].pv[0];
        seldepth_ = 0;
        enter(0, m);
        int score = -INFINITE_SCORE;
        if (i > 0) {
            int reduced = depth - 1;
            if (depth >= 3 && i >= 3)
                reduced -= std::max(reduction(!is_noisy(root_, m), depth, i + 1) / 1024 - 1, 0);
            score = -search_node(-alpha - 1, -alpha, reduced, 1, true);
            if (!aborted_ && score > alpha && reduced < depth - 1)
                score = -search_node(-alpha - 1, -alpha, depth - 1, 1, true);
        }
        if (!aborted_ && (i == 0 || score > alpha)) score = -search_node(-beta, -alpha, depth - 1, 1, false);
        leave();
        if (aborted_) break;
        best = std::max(best, score);
        if (score <= alpha) continue;
        RootLine& line = begin[i];
        line.score = score;
        line.depth = depth;
        line.seldepth = seldepth_;
        line.pv.resize(1);
        line.pv.insert(line.pv.end(), lines_[1].moves, lines_[1].moves + lines_[1].size);
        std::rotate(begin, begin + i, begin + i + 1);
        if (score >= beta) break;
        alpha = score;
    }
    return best;
}

// Finds the best of the root moves [first, last) and puts it first. False if interrupted.
bool Searcher::aspire(int depth, size_t first, size_t last) {
    const int guess = root_lines_[first].score;
    int width = 10, alpha = -INFINITE_SCORE, beta = INFINITE_SCORE;
    if (depth >= 4 && !is_mate_score(guess)) {
        alpha = guess - width;
        beta = guess + width;
    }
    while (true) {
        const int score = search_root(alpha, beta, depth, first, last);
        if (aborted_) return false;
        width *= 2;
        if (score <= alpha) {
            beta = (alpha + beta) / 2;
            alpha = width > 1000 ? -INFINITE_SCORE : score - width;
        } else if (score >= beta) {
            beta = width > 1000 ? INFINITE_SCORE : score + width;
        } else {
            return true;
        }
    }
}

std::vector<RootLine> Searcher::search_single(const Limits& limits, const Callback& on_iteration, int thread_id) {
    limits_ = limits;
    start_ = std::chrono::steady_clock::now();
    nodes_ = 0;
    flushed_nodes_ = 0;
    aborted_ = false;
    null_move_ban_ = 0;
    if (thread_id == 0) table_->next_generation();
    evaluator_.reset(root_);
    const int root_eval = evaluator_.evaluate(root_);

    for (int ply = -PAST; ply < 0; ++ply) frame(ply).replies = &histories_->continuation[Histories::NO_MOVE];
    Frame& root = frame(0);
    root.pos = root_;
    root.attacked = attacked_squares(root_, ~root_.side_to_move());
    root.static_eval = root_.in_check() ? NO_SCORE : corrected(0, root_eval);
    root.reversible = std::min(root_.rule50(), int(game_length_));
    keys_.resize(game_length_ + MAX_PLY + 1);
    keys_[game_length_] = root_.key();

    MoveList legal;
    generate(root_, ALL, legal);
    root_lines_.clear();
    for (Move m : legal) {
        if (!limits.root_moves.empty() &&
            std::find(limits.root_moves.begin(), limits.root_moves.end(), m) == limits.root_moves.end())
            continue;
        root_lines_.push_back({root_eval, 0, 0, {m}});
        root_lines_.back().pv.reserve(MAX_PLY);
    }
    if (root_lines_.empty()) return {};

    // Helper threads diversify root move ordering slightly so they explore different subtrees.
    if (thread_id > 0 && root_lines_.size() > 1) {
        const size_t shift = size_t(thread_id) % root_lines_.size();
        std::rotate(root_lines_.begin(), root_lines_.begin() + std::ptrdiff_t(shift), root_lines_.end());
    }

    const size_t total = root_lines_.size();
    const size_t count = std::min(total, size_t(std::max(1, limits.multipv)));
    std::vector<RootLine> best(count);
    const auto collect = [&] {
        const auto end = root_lines_.begin() + std::ptrdiff_t(count);
        std::stable_sort(root_lines_.begin(), end,
                         [](const RootLine& a, const RootLine& b) { return a.score > b.score; });
        std::copy(root_lines_.begin(), end, best.begin());
    };

    const int max_d = std::min(limits.depth, MAX_PLY - 1);
    for (int depth = 1; depth <= max_d; ++depth) {
        // Helper threads stagger depths for Lazy SMP diversity.
        if (thread_id > 0 && depth > 1 && ((depth + thread_id) & 1) == 0) continue;
        // If every move is wanted, each gets a search of its own instead of competing with the others.
        for (size_t i = 0; i < count && aspire(depth, i, count == total ? i + 1 : total); ++i) {
        }
        if (aborted_) break;
        collect();
        if (thread_id == 0 && on_iteration) on_iteration(best);
        // Pruning can hide the shortest mate for a while, so look twice as deep before settling for one.
        const int score = best[0].score;
        if (count == 1 && is_mate_score(score) && 2 * (MATE - std::abs(score)) <= depth) break;
    }
    collect();
    flush_nodes();
    return best;
}

std::vector<RootLine> Searcher::search(const Limits& limits, const Callback& on_iteration) {
    if (threads_ <= 1) {
        shared_stop_ = nullptr;
        shared_nodes_ = nullptr;
        return search_single(limits, on_iteration, 0);
    }

    // Ensure helper Searchers exist and share our lockless HashTable.
    const size_t need = size_t(threads_ - 1);
    while (helpers_.size() < need) {
        auto h = std::make_unique<Searcher>(1);
        h->table_ = table_;
        helpers_.push_back(std::move(h));
    }

    std::atomic<bool> smp_stop{stop_.load(std::memory_order_relaxed)};
    std::atomic<uint64_t> smp_nodes{0};
    shared_stop_ = &smp_stop;
    shared_nodes_ = &smp_nodes;

    std::vector<std::thread> workers;
    workers.reserve(need);
    const std::vector<Key> base_keys(keys_.begin(), keys_.begin() + std::ptrdiff_t(game_length_));
    for (size_t i = 0; i < need; ++i) {
        Searcher* h = helpers_[i].get();
        h->table_ = table_;
        h->shared_stop_ = &smp_stop;
        h->shared_nodes_ = &smp_nodes;
        h->stop_.store(false, std::memory_order_relaxed);
        h->set_position(root_, base_keys);
        workers.emplace_back([h, limits, tid = int(i + 1)] {
            h->search_single(limits, {}, tid);
        });
    }

    auto result = search_single(limits, on_iteration, 0);
    smp_stop.store(true, std::memory_order_relaxed);
    for (auto& t : workers) {
        if (t.joinable()) t.join();
    }

    nodes_ = smp_nodes.load(std::memory_order_relaxed);
    shared_stop_ = nullptr;
    shared_nodes_ = nullptr;
    return result;
}

}  // namespace remora
