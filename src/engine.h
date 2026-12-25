#pragma once

#include "bg_share.h"
#include "engine_state.h"
#include "llama_handles.h"
#include "metrics.h"
#include "request.h"
#include "request_queue.h"
#include "tokenizer.h"

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fugue {

enum class KvAlloc {
    kConservative, // book prompt + max_new cells at admission; a running request never runs out
    kOptimistic,   // book prompt + kv_chunk, grow on demand, preempt the latest request when KV is full
};

struct EngineConfig {
    std::string model_path;
    int         n_ctx          = 4096;
    int         n_batch        = 512; // max tokens per llama_process call
    int         n_threads      = 0;   // 0 = llama.cpp default
    int         n_gpu_layers   = 0;
    int         n_slots        = 4;   // sequences decoded together
    int         n_reserved     = 1;   // slots background requests may not take
    int         prefill_chunk  = 256; // max prompt tokens added per step
    int         bg_share       = 10;    // percent of generated tokens background gets while interactive takes every slot
    bool        fifo           = false; // ignore priorities: submit order only, no share, no preemption by priority
    bool        kv_unified     = true; // one KV pool shared by all slots, else n_ctx / n_slots each
    size_t      queue_capacity = 64;   // waiting requests of each class before 429; of both together with fifo
    bool        prefix_cache   = true; // keep the KV of ended requests and reuse the longest matching prefix
    int         cache_seqs     = -1;   // extra sequence ids that only hold cached prefixes, -1 = n_slots
    bool        preempt        = false; // a waiting interactive request may evict a running background one
    KvAlloc     kv_alloc       = KvAlloc::kConservative;
    int         kv_chunk       = 64; // optimistic: cells added per growth
};

enum class SubmitResult { kOk, kQueueFull, kStopping };

// Owns the model and the only llama_context. All model compute runs on one engine thread.
// Each step puts one decode token from every running slot and a bounded prefill chunk into one
// batch (continuous batching), so new requests join without waiting for running ones to end.
//
// Slots are compute lanes. Sequence ids are KV handles and are not tied to a slot: a busy slot
// owns one sequence, and a sequence no slot owns is a cached prefix that a later request with
// the same leading tokens can take over (or share, with zero copy in the shared KV pool).
class Engine {
public:
    explicit Engine(EngineConfig cfg); // throws std::runtime_error if the model or context cannot be created
    ~Engine();

    Engine(const Engine &)             = delete;
    Engine & operator=(const Engine &) = delete;

    void         start();
    void         stop();
    SubmitResult submit(std::shared_ptr<Request> req);

    const Tokenizer & tokenizer() const { return *tokenizer_; }
    int               max_prompt_tokens() const { return n_ctx_seq_ - 1; }
    int               kv_capacity() const { return n_ctx_; }
    int               n_seqs() const { return static_cast<int>(seqs_.size()); }

    const EngineConfig & config() const { return cfg_; }

    // Values the engine thread publishes after every step; safe to call from any thread.
    struct Gauges {
        std::array<int, 2> busy{};          // by Priority
        int                kv_booked     = 0;
        int                kv_used       = 0; // tokens held by all sequences, a shared cell counts once per sequence
        int                cached_seqs   = 0;
        int                cached_tokens = 0;
        uint64_t           bg_turns      = 0;
        bool               bg_turn       = false;
    };
    Gauges      gauges() const;
    size_t      queued() const { return queue_.size(); }
    std::string metrics_text() const; // Prometheus text format
    EngineState state(uint64_t events_since) const; // for the dashboard; events with a larger id only

private:
    struct Seq {
        std::vector<llama_token> tokens; // tokens whose KV this sequence holds, at positions 0..size-1
        Clock::time_point        last_used;
        bool                     owned = false; // a busy slot decodes into it
        uint64_t                 last_req = 0;  // last request that wrote it, 0 = empty
    };

    struct Slot {
        std::shared_ptr<Request> req;
        llama_seq_id             seq     = -1;
        int                      booked  = 0;  // KV cells counted for this request
        int32_t                  i_batch = -1; // batch index of this slot's logits, -1 = none this step
        Clock::time_point        t_admit;      // this admission, orders prefill

        bool busy() const { return req != nullptr; }
    };

    // Where an admitted request gets its KV from, computed before it leaves the queue.
    struct Plan {
        bool         fits    = false;
        llama_seq_id target  = -1; // sequence the request will own
        llama_seq_id src     = -1; // sequence holding the longest matching prefix, -1 = none
        int          n_reuse = 0;  // leading input tokens whose KV is reused
        int          booked  = 0;
    };

    struct Stats {
        Stats();
        std::array<std::array<uint64_t, 4>, 2> finished{}; // [priority][stop, length, cancelled, error]
        std::array<uint64_t, 2>                rejected{}; // 429, by Priority
        uint64_t                               prompt_tokens     = 0;
        uint64_t                               cached_tokens     = 0;
        uint64_t                               completion_tokens = 0;
        uint64_t                               recomputed_tokens = 0;
        uint64_t                               preemptions       = 0;
        uint64_t                               evictions         = 0;
        uint64_t                               kv_grows          = 0;
        Histogram                              step_seconds;
        Histogram                              batch_tokens;
        std::array<Histogram, 2>               queue_seconds;
        std::array<Histogram, 2>               ttft_seconds;
        std::array<Histogram, 2>               itl_seconds;
        std::array<uint64_t, 2>                tokens_out{}; // like completion_tokens, but counted per token
        Gauges                                 gauges;
        std::vector<SlotView>                  slots;
        std::vector<SeqView>                   seqs;
        std::vector<QueueView>                 queue;
        EventLog                               events{1024};
    };

    RequestQueue::Background background_rule() const;
    // The running background request that uses up the current background turn, or nullptr. It may
    // not be evicted; else admit() would evict the request it has just let in, forever.
    const Slot * protected_background() const;

    void loop();
    void admit();
    Plan plan(const Request & req) const;
    void start_slot(Slot & s, std::shared_ptr<Request> req, const Plan & p);
    bool try_preempt(RequestQueue::Background bg);
    void preempt(Slot & s, uint64_t by); // by: id of the request that needs the room
    void grow_kv();
    void step();
    void sample(Slot & s);
    void finish(Slot & s, const char * reason);
    void fail(Slot & s, const std::string & msg);
    void release(Slot & s, bool keep_kv);
    void end_request(Request & req, const char * reason, int slot = -1); // final event; the caller frees the slot, if any
    void publish();
    void record(EngineEvent ev);
    void record_finish(const Request & req, const char * reason, int slot);
    int  slot_index(const Slot & s) const { return static_cast<int>(&s - slots_.data()); }

    llama_token sample_token(Slot & s);
    int         full_need(const Request & req) const; // prompt + max_new
    int         kv_booked() const;
    int         pick_free_seq(llama_seq_id exclude) const;
    bool        evict_lru(llama_seq_id keep = -1);
    void        drop_cached(llama_seq_id id);
    void        seq_clear(llama_seq_id id);
    bool        seq_trim(llama_seq_id id, int n);
    bool        should_stop(const Request & req) const;
    void        count_finished(Priority p, int reason_idx);

    EngineConfig cfg_;

    // Members are destroyed in reverse order: slots, tokenizer, batch and context go before the model.
    ModelPtr                   model_;
    ContextPtr                 ctx_;
    BatchPtr                   batch_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::vector<Slot>          slots_; // engine thread only
    std::vector<Seq>           seqs_;  // engine thread only, index = llama_seq_id
    int                        n_ctx_     = 0;
    int                        n_ctx_seq_ = 0;
    int                        n_batch_   = 0;
    int                        n_vocab_   = 0;
    int                        n_busy_    = 0; // engine thread only
    BackgroundShare            share_;         // engine thread only

    const Clock::time_point t_start_ = Clock::now();

    RequestQueue      queue_;
    std::atomic<bool> stopping_{false};
    std::thread       thread_;

    mutable std::mutex stats_mu_;
    Stats              stats_;
};

} // namespace fugue
