// Plays one training game of the engine against itself.
#pragma once

#include <random>
#include <vector>

#include "../src/search.h"
#include "record.h"

namespace remora::train {

struct Game {
    std::vector<Record> records;  // the quiet positions, results filled in
    int white_result = 1;         // 0 loss, 1 draw, 2 win
};

// `nodes` is the budget of every search. Starts from a random but not lopsided opening.
Game play_game(Searcher& searcher, std::mt19937_64& rng, uint64_t nodes);

}  // namespace remora::train
