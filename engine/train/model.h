// The trainable network, its gradients and the Adam optimiser.
//
// The network always computes with weights rounded as they are in the file, while the optimiser moves
// an unrounded copy of them. So what is trained and measured is what the engine will use; rounding only
// at the end would change evaluations by ten centipawns.
//
// Work is split over the hidden neurons first and over positions second: a task handles a tile of
// TILE neurons for one part of the batch. A tile's weights and gradients fit a core's L2 cache, which
// one gradient copy of the whole network per thread would not.
#pragma once

#include <span>
#include <string>
#include <vector>

#include "network.h"
#include "record.h"
#include "thread_pool.h"

namespace remora::train {

class Model {
   public:
    static constexpr int TILE = 32;

    // `hidden` is a multiple of TILE; `buckets` is one that king_bucket_map() knows.
    Model(int hidden, int buckets, int outputs);

    // Mean squared error between the predicted and the wanted expected score, where the latter is
    // result_weight * result + (1 - result_weight) * sigmoid(score / 400).
    double loss(std::span<const Record> batch, float result_weight, ThreadPool& pool);
    // The same, and leaves its gradient for step().
    double gradient(std::span<const Record> batch, float result_weight, ThreadPool& pool);
    // One Adam update with the last gradient. Keeps every weight within +-WEIGHT_LIMIT.
    void step(float learning_rate, ThreadPool& pool);

    // Raw outputs of the last batch; 400 times that is centipawns.
    const std::vector<float>& results() const { return result_; }
    NetworkFile quantise() const;

    // Every trainable number, for tests: a flat view of weights and matching gradients.
    size_t parameters() const { return weights_.size() * TILE; }
    float& parameter(size_t i) { return weights_[i / TILE].v[i % TILE]; }
    float gradient_of(size_t i) const;

    bool save(const std::string& path, int epoch) const;
    // Restores a model saved by save() and the epoch it was saved with.
    static std::optional<Model> load(const std::string& path, int& epoch);

   private:
    static constexpr int PARTS = 4;
    static constexpr float BETA1 = 0.9f, BETA2 = 0.999f, EPSILON = 1e-8f, DECAY = 0.01f;

    struct alignas(64) Row {
        float v[TILE];
    };

    // Each tile owns rows_ consecutive rows: features by king bucket, the bias, then two output rows
    // (side to move, opponent) per output bucket. One last row holds the output biases.
    size_t bias_row() const { return size_t(buckets_) * FEATURES; }
    size_t output_row(int bucket) const { return bias_row() + 1 + 2 * size_t(bucket); }
    int tiles() const { return hidden_ / TILE; }

    // `tile` counts one further than tiles(): that is the row of output biases.
    std::pair<size_t, size_t> rows_of(int tile) const;
    float scale(size_t row) const;  // of the integers in the file, by position in weights_
    void round_weights(int tile);
    void prepare(std::span<const Record> batch, float result_weight, int first, int last);
    void forward(int tile, int first, int last);
    void backward(int tile, int part, int first, int last);
    template <typename Task>
    void run_parts(int groups, ThreadPool& pool, const Task& task) const;

    int hidden_, buckets_, outputs_;
    std::array<uint8_t, 64> king_bucket_;
    size_t rows_;
    std::vector<Row> weights_, unrounded_, mean_, variance_;
    std::vector<Row> gradients_;  // PARTS copies
    int64_t steps_ = 0;

    // The current batch.
    int size_ = 0;
    std::vector<uint16_t> features_;  // 64 per position: side to move's rows, then the opponent's
    std::vector<uint8_t> pieces_, bucket_;
    std::vector<float> target_, result_, error_;
    std::vector<Row> hidden_values_;  // [tile][position][side]
    std::vector<float> partial_;      // [tile][position]
};

}  // namespace remora::train
