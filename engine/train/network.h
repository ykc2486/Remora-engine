// The quantised network as stored in .rnn files, with a plain scalar evaluation that defines the exact
// arithmetic. The engine has its own fast inference; this one exists to check it against.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "../src/position.h"

namespace remora::train {

constexpr int QA = 255;
constexpr int QB = 64;
constexpr int EVAL_SCALE = 400;
constexpr int FEATURES = 768;
constexpr float WEIGHT_LIMIT = 1.98f;
constexpr int MAX_HIDDEN = 1024, MAX_BUCKETS = 32, MAX_OUTPUTS = 32;  // what the engine accepts

struct NetworkFile {
    int hidden = 0, buckets = 0, outputs = 0;
    std::array<uint8_t, 64> king_bucket{};
    std::vector<int16_t> feature_weights;  // [buckets][FEATURES][hidden]
    std::vector<int16_t> feature_bias;     // [hidden]
    std::vector<int16_t> output_weights;   // [outputs][2 * hidden]
    std::vector<int32_t> output_bias;      // [outputs]
};

// Refuses networks the engine could not evaluate exactly in 16-bit accumulators.
bool save_network(const NetworkFile& net, const std::string& path);
std::optional<NetworkFile> load_network(const std::string& path);

// Centipawns for the side to move, not clamped.
int evaluate(const NetworkFile& net, const Position& pos);

// The bucket of a king by its perspective-relative square, for 1, 4 or 8 buckets; empty otherwise.
std::optional<std::array<uint8_t, 64>> king_bucket_map(int buckets);

// What turns a square into a perspective-relative square by exclusive or.
constexpr int perspective_flip(Color perspective, Square king) {
    return (perspective == BLACK ? 56 : 0) ^ (file_of(king) >= 4 ? 7 : 0);
}
constexpr int feature_index(Color perspective, int flip, Piece piece, Square s) {
    return 64 * (type_of(piece) + (color_of(piece) == perspective ? 0 : 6)) + (s ^ flip);
}
constexpr int output_bucket(int pieces, int outputs) { return (pieces - 2) * outputs / 32; }

}  // namespace remora::train
