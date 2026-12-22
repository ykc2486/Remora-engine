// Static evaluation behind a stack, so an incremental network can follow the search.
#pragma once

#include <array>
#include <vector>

#include "nnue.h"
#include "position.h"

namespace remora {

// One per search thread. The stack mirrors the search path: reset() at the root, then one push per
// move made and one pop per move taken back.
class Evaluator {
   public:
    // Null means the handcrafted evaluation. The network must outlive the Evaluator.
    explicit Evaluator(const Network* network = active_network());

    void reset(const Position& root);
    void push(const Position& before, Move m);  // call before making `m` on `before`
    void push_null();
    void pop();

    // Centipawns for the side to move, within +-MAX_EVAL. `pos` is the position on top of the stack.
    int evaluate(const Position& pos);

   private:
    static constexpr int STACK_SIZE = MAX_PLY + 16;

    struct Change {
        Piece piece;
        uint8_t square;
    };
    // The accumulators after a move, one per perspective. push() only notes the change; evaluate() does
    // the sums when they are needed. Entry 0 is the root and always computed.
    struct Entry {
        Change added[2], removed[2];
        uint8_t added_count, removed_count;
        uint8_t view[2];
        bool computed[2];
    };

    Block* accumulator(int entry, Color perspective) {
        return &accumulators_[size_t((entry * 2 + perspective) * network_->blocks())];
    }
    void compute(int entry, Color perspective, const Position& pos);
    void apply_change(int entry, Color perspective);
    void refresh(int entry, Color perspective, const Position& pos);

    const Network* network_;
    int ply_ = 0;
    std::array<uint8_t, STACK_SIZE> entry_at_{};  // by ply; a null move shares the entry of its parent
    std::vector<Entry> entries_;
    Blocks accumulators_;
    // The last accumulator refreshed for each [view][perspective], and the pieces it contains.
    Blocks cached_accumulators_;
    std::vector<std::array<Bitboard, 12>> cached_pieces_;
};

}  // namespace remora
