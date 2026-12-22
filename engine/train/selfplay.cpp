#include "selfplay.h"

#include <algorithm>
#include <cstdlib>

namespace remora::train {

namespace {

// Scores and lengths (in plies) that end a game early. Draws are adjudicated late and rarely, because
// long simplified endgames are what the bot plays most and must be in the data.
constexpr int WIN_SCORE = 1500, WIN_PLIES = 6;
constexpr int DRAW_SCORE = 5, DRAW_PLIES = 40, DRAW_FROM_PLY = 120;
constexpr int MAX_GAME_PLIES = 500;

struct Line {
    Position pos = Position::startpos();
    std::vector<Key> history;  // keys of the positions before `pos`

    void play(Move m) {
        history.push_back(pos.key());
        pos.make_move(m);
    }
    bool threefold() const {
        const size_t reach = std::min(size_t(pos.rule50()), history.size());
        int seen = 1;
        for (size_t back = 4; back <= reach; back += 2) seen += history[history.size() - back] == pos.key();
        return seen >= 3;
    }
};

RootLine think(Searcher& searcher, const Line& line, uint64_t nodes) {
    Limits limits;
    limits.nodes = nodes;
    searcher.set_position(line.pos, line.history);
    const auto lines = searcher.search(limits);
    return lines.empty() ? RootLine{} : lines[0];
}

Line random_opening(Searcher& searcher, std::mt19937_64& rng, uint64_t nodes) {
    // One game in four may start clearly worse for one side: the bot has to hold such positions.
    const int limit = rng() % 4 ? 100 : 300;
    while (true) {
        Line line;
        const int plies = 6 + int(rng() % 4);
        int played = 0;
        for (; played < plies; ++played) {
            MoveList moves;
            generate(line.pos, ALL, moves);
            if (!moves.size) break;
            line.play(moves[int(rng() % uint64_t(moves.size))]);
        }
        if (played < plies) continue;
        const RootLine best = think(searcher, line, nodes);
        if (!best.pv.empty() && std::abs(best.score) <= limit) return line;
    }
}

}  // namespace

Game play_game(Searcher& searcher, std::mt19937_64& rng, uint64_t nodes) {
    searcher.new_game();
    Line line = random_opening(searcher, rng, nodes);
    const uint32_t id = uint32_t(rng());
    Game game;
    int winning = 0, level = 0;  // consecutive plies; `winning` is negative if Black wins

    for (int ply = 0; ply < MAX_GAME_PLIES; ++ply) {
        const Position& pos = line.pos;
        MoveList moves;
        generate(pos, ALL, moves);
        if (!moves.size) {
            if (pos.in_check()) game.white_result = pos.side_to_move() == WHITE ? 0 : 2;
            break;
        }
        if (pos.rule50() >= 100 || pos.insufficient_material() || line.threefold()) break;

        const RootLine best = think(searcher, line, nodes);
        const Move move = best.pv.front();
        const int white_score = pos.side_to_move() == WHITE ? best.score : -best.score;
        winning = white_score >= WIN_SCORE    ? std::max(winning, 0) + 1
                  : white_score <= -WIN_SCORE ? std::min(winning, 0) - 1
                                              : 0;
        level = std::abs(white_score) <= DRAW_SCORE ? level + 1 : 0;
        if (is_mate_score(best.score) || std::abs(winning) >= WIN_PLIES) {
            game.white_result = white_score > 0 ? 2 : 0;
            break;
        }
        if (ply >= DRAW_FROM_PLY && level >= DRAW_PLIES) break;

        if (!pos.in_check() && !pos.is_capture(move) && move.kind() != Move::PROMOTION)
            game.records.push_back(pack(pos, best.score, id));
        line.play(move);
    }
    for (Record& r : game.records)
        r.set_result(r.side_to_move() == WHITE ? game.white_result : 2 - game.white_result);
    return game;
}

}  // namespace remora::train
