// Streams shuffled training batches from record files of any size, and holds out whole games for
// validation.
#pragma once

#include <future>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "record.h"

namespace remora::train {

class Dataset {
   public:
    // `pool_size` is how many positions are shuffled together (twice that are in memory). Reads
    // everything once: collects the validation set and drops blocks that hold damaged records.
    Dataset(const std::vector<std::string>& paths, size_t pool_size);

    // Empty if all is well.
    const std::string& error() const { return error_; }
    const std::vector<Record>& validation() const { return validation_; }
    size_t training_size() const { return training_size_; }

    // Starts a pass over the training positions, in an order that depends only on `epoch`.
    void start_epoch(int epoch);
    // The next `size` positions, valid until the next call; empty when fewer are left in this pass.
    std::span<const Record> next(size_t size);

   private:
    // Records come from disk in blocks of neighbours (some fifty games). A pool mixes many random blocks.
    static constexpr size_t BLOCK = 4096;
    struct Block {
        uint32_t file;
        uint32_t index;
    };

    // One game in 64.
    static bool held_out(const Record& r) { return r.game % 64 == 0; }
    bool read(Block block, std::vector<Record>& to) const;  // appends
    std::vector<Record> next_pool();

    std::vector<std::string> paths_;
    size_t pool_size_;
    std::string error_;
    std::vector<Block> blocks_;
    std::vector<Record> validation_;
    size_t training_size_ = 0;

    std::mt19937_64 rng_;
    std::vector<Block> order_;
    size_t next_block_ = 0;
    std::vector<Record> pool_;
    size_t used_ = 0;
    std::future<std::vector<Record>> upcoming_;  // last, so that it finishes before the rest goes away
};

}  // namespace remora::train
