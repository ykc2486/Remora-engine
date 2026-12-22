#include "dataset.h"

#include <algorithm>
#include <filesystem>
#include <fstream>

namespace remora::train {

Dataset::Dataset(const std::vector<std::string>& paths, size_t pool_size)
    : paths_(paths), pool_size_(pool_size) {
    std::vector<Record> records;
    for (uint32_t file = 0; file < paths_.size(); ++file) {
        std::error_code failure;
        const uint64_t bytes = std::filesystem::file_size(paths_[file], failure);
        if (failure) {
            error_ = "cannot read " + paths_[file];
            return;
        }
        const uint64_t blocks = (bytes / sizeof(Record) + BLOCK - 1) / BLOCK;
        for (uint32_t index = 0; index < blocks; ++index) {
            records.clear();
            if (!read({file, index}, records)) continue;
            if (!std::all_of(records.begin(), records.end(), is_sound)) continue;
            blocks_.push_back({file, index});
            for (const Record& r : records) {
                if (held_out(r)) validation_.push_back(r);
                else ++training_size_;
            }
        }
    }
    if (!training_size_ || validation_.empty()) error_ = "not enough data";
}

bool Dataset::read(Block block, std::vector<Record>& to) const {
    std::ifstream in(paths_[block.file], std::ios::binary);
    in.seekg(std::streamoff(block.index * BLOCK * sizeof(Record)));
    const size_t before = to.size();
    to.resize(before + BLOCK);
    in.read(reinterpret_cast<char*>(&to[before]), std::streamsize(BLOCK * sizeof(Record)));
    // The last block of a file may be short, and even end in a torn record.
    to.resize(before + size_t(in.gcount()) / sizeof(Record));
    return to.size() > before;
}

std::vector<Record> Dataset::next_pool() {
    std::vector<Record> pool, block;
    pool.reserve(std::min(pool_size_ + BLOCK, training_size_));
    while (next_block_ < order_.size() && pool.size() < pool_size_) {
        block.clear();
        read(order_[next_block_++], block);
        std::copy_if(block.begin(), block.end(), std::back_inserter(pool),
                     [](const Record& r) { return !held_out(r); });
    }
    std::shuffle(pool.begin(), pool.end(), rng_);
    return pool;
}

void Dataset::start_epoch(int epoch) {
    if (upcoming_.valid()) upcoming_.wait();
    rng_.seed(uint64_t(epoch));
    order_ = blocks_;
    std::shuffle(order_.begin(), order_.end(), rng_);
    next_block_ = 0;
    pool_.clear();
    used_ = 0;
    upcoming_ = std::async(std::launch::async, [this] { return next_pool(); });
}

std::span<const Record> Dataset::next(size_t size) {
    if (pool_.size() - used_ < size) {
        // What is left of this pool goes into the next one.
        std::vector<Record> pool = upcoming_.get();
        const bool finished = pool.empty();
        pool.insert(pool.end(), pool_.begin() + std::ptrdiff_t(used_), pool_.end());
        pool_ = std::move(pool);
        used_ = 0;
        upcoming_ = std::async(std::launch::async, [this] { return next_pool(); });
        if (finished || pool_.size() < size) return {};
    }
    used_ += size;
    return {&pool_[used_ - size], size};
}

}  // namespace remora::train
