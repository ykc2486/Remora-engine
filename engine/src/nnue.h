// The evaluation network: (768 x K king buckets -> H) x 2 perspectives -> SCReLU -> O output buckets.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>

#include "position.h"
#include "simd.h"

namespace remora {

// Read-only once loaded, so any number of threads can share one.
class Network {
   public:
    // Reads the contents of a .rnn file. On failure returns nothing and says why in `error`.
    static std::optional<Network> parse(std::string_view bytes, std::string& error);

    int blocks() const { return blocks_; }  // per accumulator
    // A view is what a perspective's own king decides: its bucket and whether the board is mirrored.
    int view_count() const { return 2 * king_buckets_; }
    int view(Color perspective, Square own_king) const {
        const Square s = perspective == WHITE ? own_king : own_king ^ 56;
        const bool mirrored = file_of(s) >= 4;
        return 2 * king_bucket_[size_t(mirrored ? s ^ 7 : s)] + mirrored;
    }
    const Block* feature_row(int view, Color perspective, Piece piece, Square s) const {
        const int flip = (perspective == WHITE ? 0 : 56) ^ (view & 1 ? 7 : 0);
        const int kind = type_of(piece) + (color_of(piece) == perspective ? 0 : 6);
        return &feature_weights_[size_t(((view >> 1) * 768 + kind * 64 + (s ^ flip)) * blocks_)];
    }
    const Blocks& feature_bias() const { return feature_bias_; }

    // Centipawns for the side to move, not yet limited to MAX_EVAL.
    int64_t output(const Block* side_to_move, const Block* opponent, int piece_count) const;

   private:
    int blocks_ = 0, king_buckets_ = 0, output_buckets_ = 0;
    std::array<uint8_t, 64> king_bucket_{};
    Blocks feature_weights_, feature_bias_, output_weights_;
    std::vector<int32_t> output_bias_;
};

// The network this process evaluates with: the file named by the environment variable REMORA_NET, else the
// one embedded in the binary, else null. Chosen on the first call; an unusable network ends the process.
const Network* active_network();

}  // namespace remora
