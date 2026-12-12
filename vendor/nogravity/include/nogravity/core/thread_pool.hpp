#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nogravity {

class ThreadPool {
public:
    explicit ThreadPool(std::size_t num_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t num_threads() const { return workers_.size(); }

    static ThreadPool& global();

    template <typename Fn>
    void parallel_for(std::size_t begin, std::size_t end, Fn&& fn, std::size_t min_grain = 64) {
        if (end <= begin) return;
        const std::size_t count = end - begin;
        if (workers_.empty() || count <= min_grain || is_worker_thread()) {
            fn(begin, end);
            return;
        }
        const std::size_t max_chunks = workers_.size() + 1;
        std::size_t num_chunks = std::min(max_chunks, (count + min_grain - 1) / min_grain);
        if (num_chunks <= 1) {
            fn(begin, end);
            return;
        }
        parallel_for_impl(begin, end, num_chunks, [&](std::size_t a, std::size_t b) { fn(a, b); });
    }

private:
    static bool is_worker_thread();
    void parallel_for_impl(std::size_t begin, std::size_t end, std::size_t num_chunks,
                           const std::function<void(std::size_t, std::size_t)>& fn);

    struct TaskBatch {
        const std::function<void(std::size_t, std::size_t)>* fn = nullptr;
        std::size_t begin = 0;
        std::size_t end = 0;
        std::size_t num_chunks = 0;
        std::atomic<std::size_t> next_chunk{0};
        std::atomic<std::size_t> active_workers{0};
        std::uint64_t epoch = 0;
    };

    std::vector<std::thread> workers_;
    std::mutex call_mutex_;
    std::mutex mutex_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    TaskBatch current_batch_;
    std::uint64_t epoch_ = 0;
    bool stop_ = false;
};

} // namespace nogravity
