#pragma once

#include "engine_state.h"
#include "request.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace fugue {

// Bounded two-class queue between HTTP workers (producers) and the engine thread (consumer).
// When it is full, try_push fails and the caller answers 429 instead of growing memory.
//
// Order: by virtual arrival time. Interactive requests use t_submit, background ones use
// t_submit + aging. So background yields to interactive requests that arrive less than `aging`
// after it, and neither class can starve the other. aging = 0 is plain FIFO across classes.
class RequestQueue {
public:
    enum class PushResult { kOk, kFull, kClosed };

    RequestQueue(size_t capacity, std::chrono::milliseconds aging) : capacity_(capacity), aging_(aging) {}

    Clock::time_point vtime(const Request & r) const {
        return r.priority == Priority::kBackground ? r.t_submit + aging_ : r.t_submit;
    }

    PushResult try_push(std::shared_ptr<Request> req) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closed_) {
                return PushResult::kClosed;
            }
            if (interactive_.size() + background_.size() >= capacity_) {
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
    std::shared_ptr<Request> pop_next(bool background_allowed, Fits && fits) {
        std::lock_guard<std::mutex> lk(mu_);
        Deque * q = pick(background_allowed);
        if (q == nullptr || (!q->front()->cancelled.load() && !fits(*q->front()))) {
            return nullptr;
        }
        auto r = std::move(q->front());
        q->pop_front();
        return r;
    }

    // The request pop_next would look at, without removing it.
    std::shared_ptr<Request> peek_next(bool background_allowed) {
        std::lock_guard<std::mutex> lk(mu_);
        Deque * q = pick(background_allowed);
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

    // Every waiting request in queue order, for the dashboard. Reading `gen` is safe here: the
    // engine changes it only before requeue() or after pop_next(), and both take mu_.
    std::vector<QueueView> views() const {
        std::vector<QueueView> out;
        {
            std::lock_guard<std::mutex> lk(mu_);
            out.reserve(interactive_.size() + background_.size());
            for (const auto * q : {&interactive_, &background_}) {
                for (const auto & r : *q) {
                    out.push_back({r->id, r->priority, static_cast<int>(r->prompt.size()), static_cast<int>(r->gen.generated.size()),
                                   r->gen.tm.preemptions, r->t_submit, vtime(*r)});
                }
            }
        }
        std::stable_sort(out.begin(), out.end(), [](const QueueView & a, const QueueView & b) { return a.t_virtual < b.t_virtual; });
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
    Deque * pick(bool background_allowed) {
        for (auto * q : {&interactive_, &background_}) {
            if (!q->empty() && q->front()->cancelled.load()) {
                return q;
            }
        }
        const bool bg_first = !background_.empty() && (interactive_.empty() || vtime(*background_.front()) < vtime(*interactive_.front()));
        for (auto * q : {bg_first ? &background_ : &interactive_, bg_first ? &interactive_ : &background_}) {
            if (q->empty() || (q == &background_ && !background_allowed)) {
                continue;
            }
            return q;
        }
        return nullptr;
    }

    const size_t                    capacity_;
    const std::chrono::milliseconds aging_;
    mutable std::mutex              mu_;
    std::condition_variable         cv_;
    Deque                           interactive_;
    Deque                           background_;
    bool                            closed_ = false;
};

} // namespace fugue
