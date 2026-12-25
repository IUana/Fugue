#pragma once

#include "engine_state.h"
#include "request.h"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace fugue {

// Bounded two-class queue between HTTP workers (producers) and the engine thread (consumer).
// Each class may hold `capacity` waiting requests. When its class is full, try_push fails and the
// caller answers 429 instead of growing memory. The classes do not share places, so a full
// background queue never turns an interactive request away, nor the other way round.
//
// Order: interactive before background, and by submit time within a class. How long a request
// has waited does not matter, because that grows with the queue, not with how little background
// gets. The engine decides when background may go first (see BackgroundShare). `fifo` ignores the
// classes: it orders by submit time only, and `capacity` limits both together.
class RequestQueue {
public:
    enum class PushResult { kOk, kFull, kClosed };

    // What the next background request may do.
    enum class Background {
        kBlocked, // may not run, for example because only reserved slots are left
        kYields,  // runs if no interactive request waits
        kFirst,   // goes before interactive requests
    };

    explicit RequestQueue(size_t capacity, bool fifo = false) : capacity_(capacity), fifo_(fifo) {}

    PushResult try_push(std::shared_ptr<Request> req) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closed_) {
                return PushResult::kClosed;
            }
            if ((fifo_ ? interactive_.size() + background_.size() : deque_of(*req).size()) >= capacity_) {
                return PushResult::kFull;
            }
            deque_of(*req).push_back(std::move(req));
        }
        cv_.notify_one();
        return PushResult::kOk;
    }

    // Puts a preempted request back at its place by submit time. It was admitted once, so the
    // capacity limit does not apply. Returns false if the queue is closed.
    bool requeue(std::shared_ptr<Request> req) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closed_) {
                return false;
            }
            auto &     q  = deque_of(*req);
            const auto at = std::upper_bound(q.begin(), q.end(), req->t_submit,
                                             [](Clock::time_point t, const std::shared_ptr<Request> & r) { return t < r->t_submit; });
            q.insert(at, std::move(req));
        }
        cv_.notify_one();
        return true;
    }

    // Blocks until the queue is not empty. Returns false once the queue is closed.
    bool wait_nonempty() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return closed_ || !interactive_.empty() || !background_.empty(); });
        return !closed_;
    }

    // Removes and returns the request that should run next, or nullptr if it must wait.
    // A cancelled request at the head of a class leaves first, it needs no slot.
    // `fits(req)` says if the engine has room for req. The first eligible request in order
    // must fit, smaller ones behind it may not pass it, so a large request is not starved.
    template <class Fits>
    std::shared_ptr<Request> pop_next(Background bg, Fits && fits) {
        std::lock_guard<std::mutex> lk(mu_);
        Deque * q = pick(bg);
        if (q == nullptr || (!q->front()->cancelled.load() && !fits(*q->front()))) {
            return nullptr;
        }
        auto r = std::move(q->front());
        q->pop_front();
        return r;
    }

    // The request pop_next would look at, without removing it.
    std::shared_ptr<Request> peek_next(Background bg) {
        std::lock_guard<std::mutex> lk(mu_);
        Deque * q = pick(bg);
        return q ? q->front() : nullptr;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    std::vector<std::shared_ptr<Request>> drain() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::shared_ptr<Request>> out;
        for (auto * q : {&interactive_, &background_}) {
            for (auto & r : *q) {
                out.push_back(std::move(r));
            }
            q->clear();
        }
        return out;
    }

    // Every waiting request in queue order, for the dashboard. With kFirst only the oldest
    // background request goes first, because the ones after it yield again once it runs.
    // Reading `gen` is safe here: the engine changes it only before requeue() or after
    // pop_next(), and both take mu_.
    std::vector<QueueView> views(Background bg) const {
        std::vector<QueueView> out;
        {
            std::lock_guard<std::mutex> lk(mu_);
            out.reserve(interactive_.size() + background_.size());
            for (const auto * q : {&interactive_, &background_}) {
                for (const auto & r : *q) {
                    out.push_back({r->id, r->priority, static_cast<int>(r->prompt.size()), static_cast<int>(r->gen.generated.size()),
                                   r->gen.tm.preemptions, r->t_submit});
                }
            }
        }
        if (fifo_) {
            std::stable_sort(out.begin(), out.end(), [](const QueueView & a, const QueueView & b) { return a.t_submit < b.t_submit; });
        } else if (bg == Background::kFirst) {
            const auto first = std::find_if(out.begin(), out.end(), [](const QueueView & v) { return v.priority == Priority::kBackground; });
            if (first != out.end()) {
                std::rotate(out.begin(), first, first + 1);
            }
        }
        return out;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return interactive_.size() + background_.size();
    }

    size_t size(Priority p) const {
        std::lock_guard<std::mutex> lk(mu_);
        return (p == Priority::kInteractive ? interactive_ : background_).size();
    }

private:
    using Deque = std::deque<std::shared_ptr<Request>>;

    Deque & deque_of(const Request & r) { return r.priority == Priority::kInteractive ? interactive_ : background_; }

    // Caller holds mu_.
    Deque * pick(Background bg) {
        for (auto * q : {&interactive_, &background_}) {
            if (!q->empty() && q->front()->cancelled.load()) {
                return q;
            }
        }
        if (background_.empty() || bg == Background::kBlocked) {
            return interactive_.empty() ? nullptr : &interactive_;
        }
        if (interactive_.empty() || bg == Background::kFirst) {
            return &background_;
        }
        return fifo_ && background_.front()->t_submit < interactive_.front()->t_submit ? &background_ : &interactive_;
    }

    const size_t            capacity_;
    const bool              fifo_;
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    Deque                   interactive_;
    Deque                   background_;
    bool                    closed_ = false;
};

} // namespace fugue
