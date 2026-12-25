#pragma once

#include "request.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace fugue {

// What the scheduler did and what it holds now, for the dashboard. Only ids, token counts and
// times leave the engine: prompts can contain private data, so no text is ever copied here.

struct EngineEvent {
    enum class Kind { kAdmit, kResume, kFirstToken, kPreempt, kEvict, kFinish };

    uint64_t          id = 0; // 1, 2, 3, ... in the order they happened
    Clock::time_point t;
    Kind              kind     = Kind::kAdmit;
    uint64_t          req      = 0; // kEvict: last request that wrote the sequence
    Priority          priority = Priority::kInteractive;
    int               slot     = -1; // -1: the request had no slot
    int               seq      = -1;
    int               tokens   = 0;       // kAdmit, kResume: reused; kPreempt: KV held; kEvict: dropped; kFinish: generated
    int               redo     = 0;       // kResume: tokens to prefill again
    uint64_t          by       = 0;       // kPreempt: request that needed the slot or the KV
    double            ms       = 0;       // kAdmit: queue wait; kFirstToken: TTFT
    const char *      reason   = nullptr; // kFinish: static string
};

inline const char * event_name(EngineEvent::Kind k) {
    switch (k) {
        case EngineEvent::Kind::kAdmit: return "admit";
        case EngineEvent::Kind::kResume: return "resume";
        case EngineEvent::Kind::kFirstToken: return "first_token";
        case EngineEvent::Kind::kPreempt: return "preempt";
        case EngineEvent::Kind::kEvict: return "evict";
        case EngineEvent::Kind::kFinish: return "finish";
    }
    return "";
}

// Keeps the newest events. Not thread-safe; the owner locks.
class EventLog {
public:
    explicit EventLog(size_t capacity) : capacity_(capacity) {}

    void add(EngineEvent ev) {
        ev.id = ++last_id_;
        if (events_.size() == capacity_) {
            events_.pop_front();
        }
        events_.push_back(ev);
    }

    // Events with id > since, oldest first.
    std::vector<EngineEvent> after(uint64_t since) const {
        if (since >= last_id_) {
            return {};
        }
        const uint64_t n = std::min<uint64_t>(last_id_ - since, events_.size());
        return {events_.end() - static_cast<std::ptrdiff_t>(n), events_.end()};
    }

private:
    size_t                  capacity_;
    uint64_t                last_id_ = 0;
    std::deque<EngineEvent> events_;
};

struct SlotView {
    uint64_t          req         = 0;
    bool              busy        = false;
    Priority          priority    = Priority::kInteractive;
    int               seq         = -1;
    int               booked      = 0; // KV cells
    int               prompt      = 0; // tokens
    int               generated   = 0;
    int               max_new     = 0;
    int               preemptions = 0;
    Clock::time_point t_admit; // this admission
};

struct SeqView {
    int      tokens   = 0;
    bool     owned    = false;
    uint64_t last_req = 0; // last request that wrote it, 0 = empty
};

struct QueueView {
    uint64_t          req         = 0;
    Priority          priority    = Priority::kInteractive;
    int               prompt      = 0;
    int               generated   = 0; // > 0: preempted, waiting to continue
    int               preemptions = 0;
    Clock::time_point t_submit;
};

struct EngineState {
    Clock::time_point        t_start;
    std::vector<SlotView>    slots;
    std::vector<SeqView>     seqs;
    std::vector<QueueView>   queue; // in queue order
    std::array<uint64_t, 2>  tokens_out{}; // generated so far, by Priority
    uint64_t                 prompt_tokens     = 0;
    uint64_t                 cached_tokens     = 0;
    uint64_t                 recomputed_tokens = 0;
    uint64_t                 preemptions       = 0;
    uint64_t                 background_turns  = 0;
    bool                     background_turn   = false; // background is getting its guaranteed share now
    std::vector<EngineEvent> events;
};

} // namespace fugue
