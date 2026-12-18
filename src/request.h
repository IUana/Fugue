#pragma once

#include "llama.h"
#include "llama_handles.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace lantern {

using Clock = std::chrono::steady_clock;

enum class Priority { kInteractive, kBackground };

inline const char * priority_name(Priority p) {
    return p == Priority::kInteractive ? "interactive" : "background";
}

struct SamplingParams {
    float    temperature = 0.8f; // <= 0 means greedy
    float    min_p       = 0.05f;
    uint32_t seed        = LLAMA_DEFAULT_SEED;
    bool     json        = false; // constrain output to one JSON object
};

struct Timings {
    int    prompt_tokens     = 0;
    int    cached_tokens     = 0; // prompt tokens whose KV came from the prefix cache at first admission
    int    completion_tokens = 0;
    int    decode_steps      = 0;
    int    preemptions       = 0;
    int    recomputed_tokens = 0; // tokens prefilled again after a preemption
    double queue_ms          = 0; // submit -> first admitted to a slot
    double prefill_ms        = 0; // first admitted -> first token, includes steps shared with other slots
    double ttft_ms           = 0; // submit -> first token
    double decode_ms         = 0; // first token -> end
};

struct Event {
    enum class Kind { kToken, kDone, kError };

    Kind        kind = Kind::kToken;
    std::string text;          // kToken: piece, kError: message
    std::string finish_reason; // kDone: "stop" | "length" | "cancelled"
    Timings     timings;       // kDone
    int         status = 0;    // kError: HTTP status for a response that has not started yet

    static Event token(std::string piece) { return {Kind::kToken, std::move(piece), {}, {}, 0}; }
    static Event done(std::string reason, const Timings & t) { return {Kind::kDone, {}, std::move(reason), t, 0}; }
    static Event error(std::string msg, int status = 500) { return {Kind::kError, std::move(msg), {}, {}, status}; }
};

// The engine thread pushes, one HTTP worker pops. kDone or kError is always the last event.
class TokenChannel {
public:
    void push(Event ev) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(std::move(ev));
        }
        cv_.notify_one();
    }

    // Moves all pending events into out. Waits up to timeout when empty, returns false on timeout.
    template <class Rep, class Period>
    bool pop_all(std::vector<Event> & out, std::chrono::duration<Rep, Period> timeout) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!cv_.wait_for(lk, timeout, [this] { return !q_.empty(); })) {
            return false;
        }
        while (!q_.empty()) {
            out.push_back(std::move(q_.front()));
            q_.pop_front();
        }
        return true;
    }

private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::deque<Event>       q_;
};

// Generation progress. It lives in the request, not in the slot, so a preempted request can go
// back to the queue and continue later from where it stopped. Engine thread only.
struct GenState {
    bool                     started = false; // admitted at least once
    int                      max_new = 0;     // fixed at first admission
    std::vector<llama_token> generated;       // sampled tokens; the last one is not in the KV cache yet
    SamplerPtr               smpl;            // kept across preemption, so RNG and grammar state continue
    SamplerPtr               grammar;         // only for SamplingParams::json
    std::string              pending_utf8;
    int                      n_kv_at_preempt = 0; // tokens it had in the KV cache when last preempted
    Timings                  tm;
    Clock::time_point        t_admit; // first admission
    Clock::time_point        t_first;
    Clock::time_point        t_last_token;
};

// Shared by the HTTP worker and the engine thread. Either side may drop its reference first.
// The HTTP side writes the fields above `cancelled` before submit and only touches
// `cancelled` and `out` after it.
struct Request {
    uint64_t                 id = 0;
    std::vector<llama_token> prompt;
    int                      max_tokens = 256;
    SamplingParams           sampling;
    Priority                 priority = Priority::kInteractive;
    Clock::time_point        t_submit;

    std::atomic<bool> cancelled{false};
    TokenChannel      out;

    GenState gen;

    // The model input so far: prompt followed by the generated tokens.
    int         n_input() const { return static_cast<int>(prompt.size() + gen.generated.size()); }
    llama_token token_at(int i) const {
        const int n_prompt = static_cast<int>(prompt.size());
        return i < n_prompt ? prompt[static_cast<size_t>(i)] : gen.generated[static_cast<size_t>(i - n_prompt)];
    }
};

} // namespace lantern
