// Static evaluation behind a stack, so an incremental network can follow the search.
#pragma once

#include "position.h"

namespace remora {

// One per search thread. The stack mirrors the search path: reset() at the root, then one push per
// move made and one pop per move taken back.
class Evaluator {
   public:
    void reset(const Position& root);
    void push(const Position& before, Move m);  // call before making `m` on `before`
    void push_null();
    void pop();

    // Centipawns for the side to move, within +-MAX_EVAL. `pos` is the position on top of the stack.
    int evaluate(const Position& pos);
};

}  // namespace remora
