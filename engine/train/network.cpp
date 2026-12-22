#include "network.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace remora::train {

namespace {

static_assert(std::endian::native == std::endian::little, "network files are little-endian");

constexpr char MAGIC[4] = {'R', 'M', 'R', 'A'};
constexpr uint32_t VERSION = 1;

void allocate(NetworkFile& net) {
    net.feature_weights.resize(size_t(net.buckets) * FEATURES * size_t(net.hidden));
    net.feature_bias.resize(size_t(net.hidden));
    net.output_weights.resize(size_t(net.outputs) * 2 * size_t(net.hidden));
    net.output_bias.resize(size_t(net.outputs));
}

// Applies `io` (a read or a write) to every array in file order.
template <typename Net, typename Io>
void for_each_array(Net& net, const Io& io) {
    io(net.king_bucket);
    io(net.feature_weights);
    io(net.feature_bias);
    io(net.output_weights);
    io(net.output_bias);
}

}  // namespace

bool save_network(const NetworkFile& net, const std::string& path) {
    // With these limits 32 active features plus the bias stay within an int16.
    constexpr int FEATURE_LIMIT = 505, BIAS_LIMIT = 16000, OUTPUT_LIMIT = 127;
    const auto within = [](const std::vector<int16_t>& values, int limit) {
        return std::all_of(values.begin(), values.end(), [&](int v) { return std::abs(v) <= limit; });
    };
    if (!within(net.feature_weights, FEATURE_LIMIT) || !within(net.feature_bias, BIAS_LIMIT) ||
        !within(net.output_weights, OUTPUT_LIMIT)) {
        std::fprintf(stderr, "weights out of range, network not saved\n");
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    const uint32_t header[4] = {VERSION, uint32_t(net.hidden), uint32_t(net.buckets), uint32_t(net.outputs)};
    out.write(MAGIC, sizeof(MAGIC));
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    for_each_array(net, [&](const auto& a) {
        out.write(reinterpret_cast<const char*>(a.data()), std::streamsize(a.size() * sizeof(a[0])));
    });
    out.close();
    return bool(out);
}

std::optional<NetworkFile> load_network(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    char magic[4];
    uint32_t header[4];
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in || std::memcmp(magic, MAGIC, sizeof(MAGIC)) || header[0] != VERSION) return std::nullopt;
    if (header[1] == 0 || header[1] % 32 || header[1] > MAX_HIDDEN) return std::nullopt;
    if (header[2] == 0 || header[2] > MAX_BUCKETS || header[3] == 0 || header[3] > MAX_OUTPUTS)
        return std::nullopt;
    NetworkFile net;
    net.hidden = int(header[1]);
    net.buckets = int(header[2]);
    net.outputs = int(header[3]);
    allocate(net);
    for_each_array(net, [&](auto& a) {
        in.read(reinterpret_cast<char*>(a.data()), std::streamsize(a.size() * sizeof(a[0])));
    });
    if (!in || in.peek() != std::ifstream::traits_type::eof()) return std::nullopt;
    for (uint8_t bucket : net.king_bucket)
        if (bucket >= net.buckets) return std::nullopt;
    return net;
}

int evaluate(const NetworkFile& net, const Position& pos) {
    const Color us = pos.side_to_move();
    const size_t hidden = size_t(net.hidden);
    const int16_t* weights =
        &net.output_weights[size_t(output_bucket(popcount(pos.occupied()), net.outputs)) * 2 * hidden];
    int64_t sum = 0;
    for (Color perspective : {us, ~us}) {
        const Square king = pos.king_square(perspective);
        const int flip = perspective_flip(perspective, king);
        const size_t bucket = net.king_bucket[size_t(king ^ flip)];
        std::vector<int> accumulator(net.feature_bias.begin(), net.feature_bias.end());
        for (Square s = 0; s < 64; ++s) {
            if (pos.piece_on(s) == NO_PIECE) continue;
            const size_t row =
                bucket * FEATURES + size_t(feature_index(perspective, flip, pos.piece_on(s), s));
            for (size_t h = 0; h < hidden; ++h) accumulator[h] += net.feature_weights[row * hidden + h];
        }
        for (size_t h = 0; h < hidden; ++h) {
            const int64_t c = std::clamp(accumulator[h], 0, QA);
            sum += c * c * weights[h];
        }
        weights += hidden;
    }
    const int64_t bias = net.output_bias[size_t(output_bucket(popcount(pos.occupied()), net.outputs))];
    return int((sum / QA + bias) * EVAL_SCALE / (QA * QB));
}

std::optional<std::array<uint8_t, 64>> king_bucket_map(int buckets) {
    // Files a-d, first rank first; files e-h mirror them. In self-play games each of the four regions
    // holds the king 15-40 % of the time.
    static constexpr uint8_t FOUR[8][4] = {{0, 0, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {3, 3, 3, 3},
                                           {3, 3, 3, 3}, {3, 3, 3, 3}, {3, 3, 3, 3}, {3, 3, 3, 3}};
    static constexpr uint8_t EIGHT[8][4] = {{0, 0, 1, 2}, {3, 3, 4, 4}, {5, 5, 5, 5}, {6, 6, 6, 6},
                                            {7, 7, 7, 7}, {7, 7, 7, 7}, {7, 7, 7, 7}, {7, 7, 7, 7}};
    if (buckets != 1 && buckets != 4 && buckets != 8) return std::nullopt;
    std::array<uint8_t, 64> map{};
    for (Square s = 0; s < 64 && buckets > 1; ++s) {
        const int file = std::min(file_of(s), 7 - file_of(s));
        map[size_t(s)] = (buckets == 4 ? FOUR : EIGHT)[rank_of(s)][file];
    }
    return map;
}

}  // namespace remora::train
