#include "nogravity/core/thread_pool.hpp"

#include <algorithm>

namespace nogravity {

namespace {
thread_local bool tl_is_worker = false;
}

bool ThreadPool::is_worker_thread() {
    return tl_is_worker;
}

ThreadPool& ThreadPool::global() {
    static ThreadPool pool;
    return pool;
}

ThreadPool::ThreadPool(std::size_t num_threads) {
    if (num_threads == 0) {
        unsigned hw = std::thread::hardware_concurrency();
        num_threads = hw > 1 ? static_cast<std::size_t>(hw - 1) : 0;
    }
    workers_.reserve(num_threads);
    for (std::size_t i = 0; i < num_threads; ++i) {
        workers_.emplace_back([this]() {
            tl_is_worker = true;
            std::uint64_t seen_epoch = 0;
            while (true) {
                const std::function<void(std::size_t, std::size_t)>* fn = nullptr;
                std::size_t begin = 0, end = 0, num_chunks = 0;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    cv_start_.wait(lock, [&]() {
                        return stop_ || epoch_ != seen_epoch;
                    });
                    if (stop_) return;
                    seen_epoch = epoch_;
                    fn = current_batch_.fn;
                    begin = current_batch_.begin;
                    end = current_batch_.end;
                    num_chunks = current_batch_.num_chunks;
                }

                const std::size_t total = end - begin;
                while (true) {
                    std::size_t c = current_batch_.next_chunk.fetch_add(1, std::memory_order_relaxed);
                    if (c >= num_chunks) break;
                    std::size_t a = begin + (total * c) / num_chunks;
                    std::size_t b = begin + (total * (c + 1)) / num_chunks;
                    if (b > a) (*fn)(a, b);
                }

                if (current_batch_.active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    cv_done_.notify_one();
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        cv_start_.notify_all();
    }
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void ThreadPool::parallel_for_impl(
    std::size_t begin, std::size_t end, std::size_t num_chunks,
    const std::function<void(std::size_t, std::size_t)>& fn)
{
    std::lock_guard<std::mutex> caller_lock(call_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        current_batch_.fn = &fn;
        current_batch_.begin = begin;
        current_batch_.end = end;
        current_batch_.num_chunks = num_chunks;
        current_batch_.next_chunk.store(0, std::memory_order_relaxed);
        current_batch_.active_workers.store(workers_.size(), std::memory_order_relaxed);
        ++epoch_;
        cv_start_.notify_all();
    }

    // Calling thread also participates in chunks
    const std::size_t total = end - begin;
    while (true) {
        std::size_t c = current_batch_.next_chunk.fetch_add(1, std::memory_order_relaxed);
        if (c >= num_chunks) break;
        std::size_t a = begin + (total * c) / num_chunks;
        std::size_t b = begin + (total * (c + 1)) / num_chunks;
        if (b > a) fn(a, b);
    }

    std::unique_lock<std::mutex> lock(mutex_);
    cv_done_.wait(lock, [&]() {
        return current_batch_.active_workers.load(std::memory_order_acquire) == 0;
    });
}

} // namespace nogravity
