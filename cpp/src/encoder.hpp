#pragma once

#include "bitboard.hpp"

#include <array>

namespace draw_chess {

constexpr int POLICY_SIZE = 1858;
constexpr int NUM_INPUT_PLANES = 112;
constexpr int PLANE_AREA = 64;
constexpr int INPUT_TENSOR_SIZE = NUM_INPUT_PLANES * PLANE_AREA;  // 7168
constexpr int HISTORY_STEPS = 8;
constexpr int PLANES_PER_STEP = 13;

void init_encoder_tables();

// Encode board (with up to 8-ply history) into Lc0 INPUT_CLASSICAL_112_PLANE format.
// Writes exactly 112 * 8 * 8 = 7168 float32 values into `out`.
void encode_classical_112(const Board& board, float* out);

// Map a legal Move on `board` to Lc0's 1858 policy index (INPUT_CLASSICAL_112_PLANE).
int move_to_policy_index(const Board& board, Move move);

// Return the UCI string corresponding to policy index 0..1857 (for debugging).
const std::array<std::string, POLICY_SIZE>& policy_move_strs();

}  // namespace draw_chess
