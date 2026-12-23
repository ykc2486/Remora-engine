// Turns positions from Lc0's public self-play games (training data version 6) into our records.
//
// The data is at https://storage.lczero.org/files/training_data/ under the Open Database License.
#pragma once

#include <cstdint>
#include <optional>

#include "record.h"

namespace remora::train {

#pragma pack(push, 1)
struct Lc0Position {
    uint32_t version, input_format;
    float probabilities[1858];
    uint64_t planes[104];  // the first twelve: our PNBRQK, then theirs; a1 is bit 7, h1 is bit 0
    uint8_t castling[4], black_to_move, rule50, invariance, unused;
    float root_q, best_q, root_d, best_d, root_m, best_m, plies_left, result_q, result_d;
    float played_q, played_d, played_m, original_q, original_d, original_m;
    uint32_t visits;
    uint16_t played_move, best_move;
    float policy_loss;
    uint32_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(Lc0Position) == 8356);

// Our record of a position, always with White to move: that is how Lc0 stores it, and the network
// cannot tell the difference. Castling rights and en passant are dropped, nothing trains on them.
//
// Nothing if the position is not quiet by the rules of selfplay.cpp, or is in another format. The score
// is `scale` times the centipawns that the network's own sigmoid turns into Lc0's expected score.
std::optional<Record> from_lc0(const Lc0Position& position, uint32_t game, float scale);

}  // namespace remora::train
