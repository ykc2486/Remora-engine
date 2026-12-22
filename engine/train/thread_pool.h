// Runs numbered tasks on a fixed set of threads; tasks are handed out one at a time, so slow and fast
// cores stay busy.
#pragma once

#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace remora::train {

class ThreadPool {
   public:
    explicit ThreadPool(int threads) {
        for (int i = 1; i < threads; ++i) threads_.emplace_back([this] { loop(); });
    }
    ~ThreadPool() {
        task_ = nullptr;
        ++round_;
        round_.notify_all();
        for (std::thread& t : threads_) t.join();
    }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Calls task(0) ... task(count - 1), in any order, and returns when all are done.
    void run(int count, const std::function<void(int)>& task) {
        task_ = &task;
        count_ = count;
        next_ = 0;
        busy_ = int(threads_.size());
        ++round_;
        round_.notify_all();
        work();
        for (int left = busy_; left; left = busy_) busy_.wait(left);
    }

   private:
    void work() {
        for (int i = next_++; i < count_; i = next_++) (*task_)(i);
    }
    void loop() {
        for (unsigned seen = 0;;) {
            round_.wait(seen);
            ++seen;
            if (!task_) return;
            work();
            if (--busy_ == 0) busy_.notify_one();
        }
    }

    std::vector<std::thread> threads_;
    const std::function<void(int)>* task_ = nullptr;
    int count_ = 0;
    std::atomic<int> next_{0};
    std::atomic<int> busy_{0};
    std::atomic<unsigned> round_{0};
};

}  // namespace remora::train
