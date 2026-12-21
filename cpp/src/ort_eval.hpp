#pragma once

#include "bitboard.hpp"
#include "encoder.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace draw_chess {

struct EvalResult {
    // Always White perspective: (P_white_win, P_draw, P_black_win)
    std::array<float, 3> wdl_white{0.333333f, 0.333333f, 0.333333f};
    std::array<float, POLICY_SIZE> policy_logits{};
};

class OrtGpuEvaluator {
public:
    OrtGpuEvaluator(
        const std::string& model_path,
        const std::string& provider = "cuda",
        int device_id = 0,
        int intra_op_threads = 4,
        bool wdl_is_probs = true
    );
    ~OrtGpuEvaluator();

    OrtGpuEvaluator(const OrtGpuEvaluator&) = delete;
    OrtGpuEvaluator& operator=(const OrtGpuEvaluator&) = delete;

    const std::string& active_provider() const { return active_provider_; }
    const std::string& model_path() const { return model_path_; }

    // Evaluate a single board (convenience wrapper over evaluate_batch).
    EvalResult evaluate(const Board& board);

    // Evaluate a batch of boards into `out` (resized to boards.size()).
    void evaluate_batch(const std::vector<const Board*>& boards, std::vector<EvalResult>& out);

    // Direct tensor evaluation for benchmarking (batch_size x 112 x 8 x 8 float32).
    void evaluate_raw_batch(
        const float* input_planes,
        int batch_size,
        const int* turns,  // WHITE=0 or BLACK=1 per item; nullptr assumes all WHITE
        std::vector<EvalResult>& out
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string model_path_;
    std::string active_provider_;
    bool wdl_is_probs_ = true;
};

}  // namespace draw_chess
