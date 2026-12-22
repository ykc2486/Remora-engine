#include "nnue.h"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace remora {

// Defined in a file generated from nets/remora.rnn; the size is 0 if there is no such network.
extern const uint64_t EMBEDDED_NETWORK[];
extern const size_t EMBEDDED_NETWORK_SIZE;

namespace {

static_assert(std::endian::native == std::endian::little, "network files are little-endian");

constexpr int QA = 255, QB = 64, CENTIPAWNS = 400;
constexpr uint32_t MAX_HIDDEN = 1024;  // keeps the partial sums of simd::screlu_dot inside 32 bits
constexpr uint32_t MAX_BUCKETS = 32;   // no more king squares or piece counts can be told apart
constexpr int MAX_OUTPUT_WEIGHT = 128;
constexpr size_t HEADER_SIZE = 20 + 64;
constexpr uintmax_t MAX_FILE_SIZE = 64 << 20;

[[noreturn]] void fail(const std::string& source, const std::string& reason) {
    std::fprintf(stderr, "remora: cannot use %s: %s\n", source.c_str(), reason.c_str());
    std::exit(1);
}

std::string read_file(const std::string& path, const std::string& source) {
    std::error_code error;
    const uintmax_t size = std::filesystem::file_size(path, error);
    if (error) fail(source, error.message());
    if (size > MAX_FILE_SIZE) fail(source, "too large for a network");
    std::string bytes(size_t(size), '\0');
    std::ifstream in(path, std::ios::binary);
    if (!in.read(bytes.data(), std::streamsize(size))) fail(source, "read error");
    return bytes;
}

std::optional<Network> load_active() {
    std::string source = "the embedded network", bytes, error;
    if (const char* path = std::getenv("REMORA_NET")) {
        source = "REMORA_NET '" + std::string(path) + "'";
        bytes = read_file(path, source);
    } else if (EMBEDDED_NETWORK_SIZE) {
        bytes.assign(reinterpret_cast<const char*>(EMBEDDED_NETWORK), EMBEDDED_NETWORK_SIZE);
    } else {
        return std::nullopt;
    }
    std::optional<Network> network = Network::parse(bytes, error);
    if (!network) fail(source, error);
    return network;
}

}  // namespace

std::optional<Network> Network::parse(std::string_view bytes, std::string& error) {
    const auto reject = [&error](const char* reason) {
        error = reason;
        return std::nullopt;
    };
    if (bytes.size() < HEADER_SIZE) return reject("shorter than a network header");
    if (bytes.substr(0, 4) != "RMRA") return reject("not a Remora network");
    uint32_t header[4];
    std::memcpy(header, bytes.data() + 4, sizeof(header));
    const auto [version, hidden, king_buckets, output_buckets] = header;
    if (version != 1) return reject("unsupported format version");
    if (!hidden || hidden % 32 || hidden > MAX_HIDDEN) return reject("unsupported hidden layer size");
    if (!king_buckets || king_buckets > MAX_BUCKETS) return reject("unsupported number of king buckets");
    if (!output_buckets || output_buckets > MAX_BUCKETS)
        return reject("unsupported number of output buckets");

    Network net;
    net.blocks_ = int(hidden / 32);
    net.king_buckets_ = int(king_buckets);
    net.output_buckets_ = int(output_buckets);
    const size_t blocks = hidden / 32;
    const size_t feature_blocks = king_buckets * 768 * blocks, output_blocks = output_buckets * 2 * blocks;
    if (bytes.size() != HEADER_SIZE + (feature_blocks + blocks + output_blocks) * sizeof(Block) +
                            output_buckets * sizeof(int32_t))
        return reject("file size does not match the header");
    net.feature_weights_.resize(feature_blocks);
    net.feature_bias_.resize(blocks);
    net.output_weights_.resize(output_blocks);
    net.output_bias_.resize(output_buckets);

    const char* next = bytes.data() + 20;
    const auto read = [&next](auto& values) {
        const size_t size = values.size() * sizeof(values[0]);
        std::memcpy(values.data(), next, size);
        next += size;
    };
    read(net.king_bucket_);
    read(net.feature_weights_);
    read(net.feature_bias_);
    read(net.output_weights_);
    read(net.output_bias_);

    for (uint8_t bucket : net.king_bucket_)
        if (bucket >= king_buckets) return reject("king bucket out of range");
    for (const Block& block : net.output_weights_)
        for (int16_t weight : block.v)
            if (weight < -MAX_OUTPUT_WEIGHT || weight > MAX_OUTPUT_WEIGHT)
                return reject("output weight out of range");
    return net;
}

int64_t Network::output(const Block* side_to_move, const Block* opponent, int piece_count) const {
    const int bucket = (piece_count - 2) * output_buckets_ / 32;
    const Block* weights = &output_weights_[size_t(bucket * 2 * blocks_)];
    const int64_t sum = simd::screlu_dot(side_to_move, weights, blocks_) +
                        simd::screlu_dot(opponent, weights + blocks_, blocks_);
    return (sum / QA + output_bias_[size_t(bucket)]) * CENTIPAWNS / (QA * QB);
}

const Network* active_network() {
    static const std::optional<Network> network = load_active();
    return network ? &*network : nullptr;
}

}  // namespace remora
