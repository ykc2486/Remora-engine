#include "model.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>

#include "vec.h"

namespace remora::train {

namespace {

constexpr char MAGIC[8] = {'R', 'M', 'R', 'A', 'C', 'K', 'P', '1'};
static_assert(MAX_OUTPUTS <= Model::TILE);  // the output biases share one row

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

Model::Model(int hidden, int buckets, int outputs)
    : hidden_(hidden),
      buckets_(buckets),
      outputs_(outputs),
      king_bucket_(king_bucket_map(buckets).value()),
      rows_(output_row(outputs)),
      weights_(size_t(tiles()) * rows_ + 1),
      unrounded_(weights_.size()),
      mean_(weights_.size()),
      variance_(weights_.size()),
      gradients_(weights_.size() * PARTS) {
    std::mt19937 rng(20261222);
    const auto uniform = [&](float limit) { return limit * (2 * float(rng() >> 8) / float(1 << 24) - 1); };
    for (int tile = 0; tile < tiles(); ++tile) {
        Row* rows = &unrounded_[size_t(tile) * rows_];
        for (size_t r = 0; r < rows_; ++r)
            for (float& w : rows[r].v) w = uniform(r < bias_row() ? 0.1f : 1 / std::sqrt(float(hidden)));
        for (float& w : rows[bias_row()].v) w = 0.25f;
        round_weights(tile);
    }
}

std::pair<size_t, size_t> Model::rows_of(int tile) const {
    const size_t begin = size_t(tile) * rows_;
    return {begin, std::min(begin + rows_, weights_.size())};
}

float Model::scale(size_t row) const {
    if (row == weights_.size() - 1) return QA * QB;
    return row % rows_ <= bias_row() ? QA : QB;
}

void Model::round_weights(int tile) {
    const auto [begin, end] = rows_of(tile);
    for (size_t r = begin; r < end; ++r) {
        const Vec up = Vec::all(scale(r)), down = Vec::all(1 / scale(r));
        for (int at = 0; at < TILE; at += Vec::SIZE)
            (round(Vec::load(unrounded_[r].v + at) * up) * down).store(weights_[r].v + at);
    }
}

template <typename Task>
void Model::run_parts(int groups, ThreadPool& pool, const Task& task) const {
    pool.run(groups * PARTS, [&](int i) {
        const int part = i % PARTS;
        task(i / PARTS, part, size_ * part / PARTS, size_ * (part + 1) / PARTS);
    });
}

void Model::prepare(std::span<const Record> batch, float result_weight, int first, int last) {
    for (int p = first; p < last; ++p) {
        const Record& record = batch[size_t(p)];
        Square squares[32], kings[2] = {};
        Piece pieces[32];
        int n = 0;
        for (Bitboard rest = record.occupied; rest; ++n) {
            squares[n] = pop_lsb(rest);
            pieces[n] = record.piece(n, squares[n]);
            if (type_of(pieces[n]) == KING) kings[color_of(pieces[n])] = squares[n];
        }
        uint16_t* out = &features_[size_t(p) * 64];
        for (Color side : {record.side_to_move(), ~record.side_to_move()}) {
            const int flip = perspective_flip(side, kings[side]);
            const int base = king_bucket_[size_t(kings[side] ^ flip)] * FEATURES;
            for (int i = 0; i < n; ++i)
                *out++ = uint16_t(base + feature_index(side, flip, pieces[i], squares[i]));
        }
        pieces_[size_t(p)] = uint8_t(n);
        bucket_[size_t(p)] = uint8_t(output_bucket(n, outputs_));
        target_[size_t(p)] = result_weight * float(record.result()) / 2 +
                             (1 - result_weight) * sigmoid(float(record.score) / EVAL_SCALE);
    }
}

void Model::forward(int tile, int first, int last) {
    const Row* rows = &weights_[size_t(tile) * rows_];
    const Vec zero = Vec::all(0), one = Vec::all(1);
    const Vec bias0 = Vec::load(rows[bias_row()].v), bias1 = Vec::load(rows[bias_row()].v + Vec::SIZE);
    for (int p = first; p < last; ++p) {
        const uint16_t* feature = &features_[size_t(p) * 64];
        const int n = pieces_[size_t(p)];
        const Row* output = rows + output_row(bucket_[size_t(p)]);
        Row* values = &hidden_values_[(size_t(tile) * size_t(size_) + size_t(p)) * 2];
        Vec sum = zero;
        for (int side = 0; side < 2; ++side, feature += n) {
            Vec a = bias0, b = bias1;
            for (int i = 0; i < n; ++i) {
                a = a + Vec::load(rows[feature[i]].v);
                b = b + Vec::load(rows[feature[i]].v + Vec::SIZE);
            }
            a = clamp(a, zero, one);
            b = clamp(b, zero, one);
            a.store(values[side].v);
            b.store(values[side].v + Vec::SIZE);
            sum = mul_add(a * a, Vec::load(output[side].v), sum);
            sum = mul_add(b * b, Vec::load(output[side].v + Vec::SIZE), sum);
        }
        partial_[size_t(tile) * size_t(size_) + size_t(p)] = sum.sum();
    }
}

void Model::backward(int tile, int part, int first, int last) {
    const Row* rows = &weights_[size_t(tile) * rows_];
    Row* gradients = &gradients_[size_t(part) * weights_.size() + size_t(tile) * rows_];
    const Vec one = Vec::all(1);
    const auto add = [](float* to, Vec x) { (Vec::load(to) + x).store(to); };
    for (int p = first; p < last; ++p) {
        const uint16_t* feature = &features_[size_t(p) * 64];
        const int n = pieces_[size_t(p)];
        const Row* output = rows + output_row(bucket_[size_t(p)]);
        Row* output_gradient = gradients + output_row(bucket_[size_t(p)]);
        const Row* values = &hidden_values_[(size_t(tile) * size_t(size_) + size_t(p)) * 2];
        const Vec error = Vec::all(error_[size_t(p)]);
        for (int side = 0; side < 2; ++side, feature += n) {
            Vec delta[2];
            for (int half = 0; half < 2; ++half) {
                const int at = half * Vec::SIZE;
                const Vec c = Vec::load(values[side].v + at), scaled = error * c;
                add(output_gradient[side].v + at, scaled * c);
                // Clamped neurons get none: at 0 because c is 0, at 1 by the comparison.
                delta[half] = keep_if_less((scaled + scaled) * Vec::load(output[side].v + at), c, one);
                add(gradients[bias_row()].v + at, delta[half]);
            }
            for (int i = 0; i < n; ++i) {
                add(gradients[feature[i]].v, delta[0]);
                add(gradients[feature[i]].v + Vec::SIZE, delta[1]);
            }
        }
    }
}

double Model::loss(std::span<const Record> batch, float result_weight, ThreadPool& pool) {
    size_ = int(batch.size());
    features_.resize(batch.size() * 64);
    pieces_.resize(batch.size());
    bucket_.resize(batch.size());
    target_.resize(batch.size());
    result_.resize(batch.size());
    error_.resize(batch.size());
    partial_.resize(size_t(tiles()) * batch.size());
    hidden_values_.resize(size_t(tiles()) * batch.size() * 2);

    run_parts(4, pool, [&](int group, int, int first, int last) {
        const int size = last - first;
        prepare(batch, result_weight, first + size * group / 4, first + size * (group + 1) / 4);
    });
    run_parts(tiles(), pool, [&](int tile, int, int first, int last) { forward(tile, first, last); });
    double losses[PARTS] = {};
    run_parts(1, pool, [&](int, int part, int first, int last) {
        const float* output_bias = weights_.back().v;
        for (int p = first; p < last; ++p) result_[size_t(p)] = output_bias[bucket_[size_t(p)]];
        for (int tile = 0; tile < tiles(); ++tile) {
            const float* partial = &partial_[size_t(tile) * size_t(size_)];
            for (int p = first; p < last; ++p) result_[size_t(p)] += partial[p];
        }
        for (int p = first; p < last; ++p) {
            const float expected = sigmoid(result_[size_t(p)]), miss = expected - target_[size_t(p)];
            error_[size_t(p)] = 2 * miss * expected * (1 - expected) / float(size_);
            losses[part] += miss * miss;
        }
    });
    double total = 0;
    for (double l : losses) total += l;
    return total / size_;
}

double Model::gradient(std::span<const Record> batch, float result_weight, ThreadPool& pool) {
    const double mean_loss = loss(batch, result_weight, pool);
    pool.run(PARTS * tiles(), [&](int i) {
        Row* rows = &gradients_[size_t(i % PARTS) * weights_.size() + size_t(i / PARTS) * rows_];
        std::fill(rows, rows + rows_, Row{});
    });
    run_parts(tiles(), pool,
              [&](int tile, int part, int first, int last) { backward(tile, part, first, last); });
    Row& output_bias = gradients_[weights_.size() - 1];
    output_bias = {};
    for (int p = 0; p < size_; ++p) output_bias.v[bucket_[size_t(p)]] += error_[size_t(p)];
    return mean_loss;
}

float Model::gradient_of(size_t i) const {
    float sum = 0;
    for (int part = 0; part < PARTS; ++part)
        sum += gradients_[size_t(part) * weights_.size() + i / TILE].v[i % TILE];
    return sum;
}

void Model::step(float learning_rate, ThreadPool& pool) {
    ++steps_;
    const Vec unbias1 = Vec::all(float(1 / (1 - std::pow(double(BETA1), double(steps_)))));
    const Vec unbias2 = Vec::all(float(1 / (1 - std::pow(double(BETA2), double(steps_)))));
    const Vec beta1 = Vec::all(BETA1), beta2 = Vec::all(BETA2), rest1 = Vec::all(1 - BETA1);
    const Vec rest2 = Vec::all(1 - BETA2), epsilon = Vec::all(EPSILON), rate = Vec::all(learning_rate);
    const Vec keep = Vec::all(1 - learning_rate * DECAY);
    const Vec low = Vec::all(-WEIGHT_LIMIT), high = Vec::all(WEIGHT_LIMIT);
    pool.run(tiles() + 1, [&](int tile) {
        const auto [begin, end] = rows_of(tile);
        for (size_t r = begin; r < end; ++r) {
            for (int at = 0; at < TILE; at += Vec::SIZE) {
                Vec g = Vec::load(gradients_[r].v + at);
                for (size_t part = 1; part < PARTS; ++part)
                    g = g + Vec::load(gradients_[part * weights_.size() + r].v + at);
                const Vec m = mul_add(Vec::load(mean_[r].v + at), beta1, g * rest1);
                const Vec v = mul_add(Vec::load(variance_[r].v + at), beta2, g * g * rest2);
                m.store(mean_[r].v + at);
                v.store(variance_[r].v + at);
                const Vec change = rate * m * unbias1 / (sqrt(v * unbias2) + epsilon);
                clamp(Vec::load(unrounded_[r].v + at) * keep - change, low, high).store(unrounded_[r].v + at);
            }
        }
        round_weights(tile);
    });
}

NetworkFile Model::quantise() const {
    NetworkFile net;
    net.hidden = hidden_;
    net.buckets = buckets_;
    net.outputs = outputs_;
    net.king_bucket = king_bucket_;
    // Joins row `r` of all tiles.
    const auto append = [&](std::vector<int16_t>& to, size_t r) {
        for (int tile = 0; tile < tiles(); ++tile)
            for (float w : weights_[size_t(tile) * rows_ + r].v)
                to.push_back(int16_t(std::lround(w * scale(r))));
    };
    for (size_t r = 0; r < bias_row(); ++r) append(net.feature_weights, r);
    append(net.feature_bias, bias_row());
    for (size_t r = output_row(0); r < rows_; ++r) append(net.output_weights, r);
    for (int o = 0; o < outputs_; ++o)
        net.output_bias.push_back(int32_t(std::lround(weights_.back().v[o] * scale(weights_.size() - 1))));
    return net;
}

bool Model::save(const std::string& path, int epoch) const {
    std::ofstream out(path, std::ios::binary);
    const int64_t header[5] = {hidden_, buckets_, outputs_, epoch, steps_};
    out.write(MAGIC, sizeof(MAGIC));
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    for (const auto* rows : {&unrounded_, &mean_, &variance_})
        out.write(reinterpret_cast<const char*>(rows->data()), std::streamsize(rows->size() * sizeof(Row)));
    out.close();
    return bool(out);
}

std::optional<Model> Model::load(const std::string& path, int& epoch) {
    std::ifstream in(path, std::ios::binary);
    char magic[8];
    int64_t header[5];
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in || !std::equal(magic, magic + 8, MAGIC)) return std::nullopt;
    const auto [hidden, buckets, outputs, saved_epoch, steps] = header;
    Model model{int(hidden), int(buckets), int(outputs)};
    epoch = int(saved_epoch);
    model.steps_ = steps;
    for (auto* rows : {&model.unrounded_, &model.mean_, &model.variance_})
        in.read(reinterpret_cast<char*>(rows->data()), std::streamsize(rows->size() * sizeof(Row)));
    if (!in) return std::nullopt;
    for (int tile = 0; tile <= model.tiles(); ++tile) model.round_weights(tile);
    return model;
}

}  // namespace remora::train
