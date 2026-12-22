// Engine tests with a real model. Skipped (exit 77) when FUGUE_TEST_MODEL is not set.
// All requests are greedy, so outputs are deterministic for a fixed batch composition.

#include "engine.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

using namespace fugue;
using namespace std::chrono_literals;

namespace {

const char * g_model = nullptr;

const std::string kSystem =
    "You are a careful assistant for a personal agent. You answer briefly and precisely. "
    "Rules: never invent facts, say when you are unsure, keep answers under five sentences, "
    "prefer plain words, and use the metric system for all units.";
const std::string kCount = "Write the numbers from 1 to 200 in digits, one number per line, with no other text.";

EngineConfig base_config() {
    EngineConfig c;
    c.model_path = g_model;
    c.n_ctx      = 4096;
    c.n_threads  = 8;
    c.n_slots    = 2;
    c.n_reserved = 0;
    return c;
}

std::shared_ptr<Request> make(const Engine & e, const std::string & system, const std::string & user, int max_tokens,
                              Priority prio = Priority::kInteractive, bool json = false) {
    auto                     r = std::make_shared<Request>();
    std::vector<ChatMessage> msgs;
    if (!system.empty()) {
        msgs.push_back({"system", system});
    }
    msgs.push_back({"user", user});
    std::string err;
    CHECK(e.tokenizer().encode_chat(msgs, r->prompt, err));
    r->max_tokens           = max_tokens;
    r->priority             = prio;
    r->sampling.temperature = 0.0f;
    r->sampling.json        = json;
    return r;
}

struct Result {
    std::string text;
    int         n_pieces = 0;
    bool        done     = false;
    bool        error    = false;
    Event       last;
};

// Reads events until the request ends, or until it has produced at least min_pieces pieces.
void read(Request & r, Result & out, int min_pieces = -1) {
    std::vector<Event> evs;
    while (!out.done && !out.error && (min_pieces < 0 || out.n_pieces < min_pieces)) {
        evs.clear();
        CHECK(r.out.pop_all(evs, 120s));
        for (auto & ev : evs) {
            if (ev.kind == Event::Kind::kToken) {
                out.text += ev.text;
                ++out.n_pieces;
            } else {
                out.done  = ev.kind == Event::Kind::kDone;
                out.error = ev.kind == Event::Kind::kError;
                out.last  = ev;
            }
        }
    }
}

Result run(Engine & e, const std::shared_ptr<Request> & r) {
    CHECK(e.submit(r) == SubmitResult::kOk);
    Result out;
    read(*r, out);
    CHECK(out.done);
    return out;
}

void test_prefix_reuse() {
    Engine e(base_config());
    e.start();

    const std::string q1 = "What is a KV cache?";
    const std::string q2 = "Why do transformers need positions?";

    const auto a1 = run(e, make(e, kSystem, q1, 48));
    CHECK(a1.last.timings.cached_tokens == 0);

    // Same prompt again: everything but the last prompt token comes from the cache.
    auto       again = make(e, kSystem, q1, 48);
    const int  n     = static_cast<int>(again->prompt.size());
    const auto a2    = run(e, again);
    CHECK(a2.last.timings.cached_tokens == n - 1);

    // Same system prompt, new question: the system part is reused.
    auto       b   = make(e, kSystem, q2, 48);
    const auto b1  = run(e, b);
    const int  k   = b1.last.timings.cached_tokens;
    const int  sys = static_cast<int>(make(e, kSystem, "", 1)->prompt.size()) - 8; // the system block, roughly
    std::printf("  shared system prompt: cached %d of %zu prompt tokens\n", k, b->prompt.size());
    CHECK(k >= sys);
    e.stop();

    // The KV of a token depends on the batch it was computed in (batch-size dependent float
    // reduction order), so a cached run is compared with a cold run split at the same place:
    // they must match exactly. a1 vs a2 differ only in that split.
    auto cold_run = [](int chunk, const std::string & q) {
        auto cfg          = base_config();
        cfg.prefix_cache  = false;
        cfg.prefill_chunk = chunk;
        Engine cold(cfg);
        cold.start();
        const auto r = run(cold, make(cold, kSystem, q, 48));
        CHECK(r.last.timings.cached_tokens == 0);
        return r.text;
    };
    const auto a_ref = cold_run(n - 1, q1);
    const auto b_ref = cold_run(k, q2);
    std::printf("  repeat (cached %d/%d) vs cold split at %d: %s; vs cold in one chunk: %s\n", n - 1, n, n - 1, a2.text == a_ref ? "identical" : "DIFFERENT",
                a2.text == a1.text ? "identical" : "different");
    std::printf("  shared prefix vs cold split at %d: %s\n", k, b1.text == b_ref ? "identical" : "DIFFERENT");
    if (a2.text != a_ref || b1.text != b_ref) {
        std::printf("  a2:    [%s]\n  a_ref: [%s]\n  b1:    [%s]\n  b_ref: [%s]\n", a2.text.c_str(), a_ref.c_str(), b1.text.c_str(), b_ref.c_str());
    }
    CHECK(a2.text == a_ref);
    CHECK(b1.text == b_ref);
}

// One slot, so the interactive request can only run by preempting the background one.
void test_preemption(bool keep_kv) {
    auto cfg         = base_config();
    cfg.n_slots      = 1;
    cfg.preempt      = true;
    cfg.prefix_cache = keep_kv;
    cfg.aging_ms     = 60000;
    Engine e(cfg);
    e.start();

    const auto ref = run(e, make(e, "", kCount, 64, Priority::kBackground));

    auto bg = make(e, "", kCount, 64, Priority::kBackground);
    CHECK(e.submit(bg) == SubmitResult::kOk);
    Result bg_out;
    read(*bg, bg_out, 8); // background is decoding now

    const auto fg = run(e, make(e, kSystem, "Say hello.", 16));
    read(*bg, bg_out);
    CHECK(bg_out.done);

    const auto & t = bg_out.last.timings;
    std::printf("  keep_kv=%d: preemptions %d, recomputed %d, completion %d, output %s, fg ttft %.0f ms\n", keep_kv, t.preemptions, t.recomputed_tokens,
                t.completion_tokens, bg_out.text == ref.text ? "identical" : "DIFFERENT", fg.last.timings.ttft_ms);
    CHECK(t.preemptions >= 1);
    CHECK(t.completion_tokens == ref.last.timings.completion_tokens);
    if (keep_kv) {
        // The KV stayed in a spare sequence, so the resumed request decodes the same batches as the reference.
        CHECK(t.recomputed_tokens == 0);
        CHECK(bg_out.text == ref.text);
    } else {
        CHECK(t.recomputed_tokens > 0);
    }
}

// The dashboard rebuilds the slot timeline from events, so they must tell the whole story of a preemption.
void test_state_and_events() {
    auto cfg     = base_config();
    cfg.n_slots  = 1;
    cfg.preempt  = true;
    cfg.aging_ms = 60000;
    Engine e(cfg);
    CHECK(e.state(0).slots.size() == 1 && !e.state(0).slots[0].busy); // before the first request
    e.start();

    auto bg = make(e, "", kCount, 64, Priority::kBackground);
    auto fg = make(e, kSystem, "Say hello.", 16);
    bg->id  = 1;
    fg->id  = 2;
    CHECK(e.submit(bg) == SubmitResult::kOk);
    Result bg_out, fg_out;
    read(*bg, bg_out, 8);
    CHECK(e.submit(fg) == SubmitResult::kOk);
    read(*fg, fg_out, 1); // the interactive request holds the slot, the background one waits

    const auto mid = e.state(0);
    CHECK(mid.slots[0].busy && mid.slots[0].req == 2);
    CHECK(mid.queue.size() == 1 && mid.queue[0].req == 1 && mid.queue[0].generated >= 8 && mid.queue[0].preemptions == 1);
    int parked = 0;
    for (const auto & q : mid.seqs) {
        parked += !q.owned && q.last_req == 1 ? q.tokens : 0;
    }
    CHECK(parked > 0);

    read(*fg, fg_out);
    read(*bg, bg_out);
    e.stop();

    const auto st = e.state(0);
    using K       = EngineEvent::Kind;
    std::vector<std::pair<K, uint64_t>> got;
    for (const auto & ev : st.events) {
        got.push_back({ev.kind, ev.req});
        CHECK(ev.slot == 0);
        if (ev.kind == K::kPreempt) {
            CHECK(ev.by == 2 && ev.tokens == parked);
        } else if (ev.kind == K::kResume) {
            CHECK(ev.redo == 0 && ev.tokens == parked);
        }
    }
    CHECK((got == std::vector<std::pair<K, uint64_t>>{
                      {K::kAdmit, 1}, {K::kFirstToken, 1}, {K::kPreempt, 1}, {K::kAdmit, 2}, {K::kFirstToken, 2},
                      {K::kFinish, 2}, {K::kResume, 1}, {K::kFinish, 1}}));
    CHECK(st.tokens_out[0] == static_cast<uint64_t>(fg_out.last.timings.completion_tokens));
    CHECK(st.tokens_out[1] == static_cast<uint64_t>(bg_out.last.timings.completion_tokens));
    CHECK(!st.slots[0].busy && st.queue.empty());
}

// KV for about two full requests, four slots: optimistic booking admits all four and preempts as they grow.
void test_optimistic_under_pressure() {
    auto cfg     = base_config();
    cfg.n_ctx    = 512;
    cfg.n_slots  = 4;
    cfg.kv_alloc = KvAlloc::kOptimistic;
    cfg.kv_chunk = 16;
    Engine e(cfg);
    e.start();

    std::vector<std::shared_ptr<Request>> reqs;
    for (int i = 0; i < 4; ++i) {
        reqs.push_back(make(e, "", kCount, 200, Priority::kBackground));
        CHECK(e.submit(reqs.back()) == SubmitResult::kOk);
    }
    int preemptions = 0;
    for (auto & r : reqs) {
        Result out;
        read(*r, out);
        CHECK(out.done);
        CHECK(out.last.finish_reason == "length" || out.last.finish_reason == "stop");
        preemptions += out.last.timings.preemptions;
    }
    const auto m = e.metrics_text();
    std::printf("  optimistic, 4 x (~30 + 200) tokens in 512 cells: %d preemptions\n", preemptions);
    CHECK(preemptions > 0);
    CHECK(m.find("fugue_kv_grows_total") != std::string::npos);
}

void test_json_mode() {
    Engine e(base_config());
    e.start();
    const auto out = run(e, make(e, "", "Describe a cat called Mimi who is 3 years old, as JSON with keys name and age.", 64, Priority::kBackground, true));
    std::printf("  json: %s\n", out.text.c_str());
    CHECK(out.last.finish_reason == "stop");
    const auto j = nlohmann::json::parse(out.text);
    CHECK(j.is_object());
}

// All slots busy: a cancelled queued request still gets its final event at once.
void test_cancel_while_queued() {
    auto cfg    = base_config();
    cfg.n_slots = 1;
    Engine e(cfg);
    e.start();

    auto busy = make(e, "", kCount, 128, Priority::kBackground);
    CHECK(e.submit(busy) == SubmitResult::kOk);
    Result busy_out;
    read(*busy, busy_out, 2);

    auto waiting = make(e, "", "Hello", 16);
    CHECK(e.submit(waiting) == SubmitResult::kOk);
    waiting->cancelled = true;
    Result w;
    read(*waiting, w);
    CHECK(w.done && w.last.finish_reason == "cancelled");
    CHECK(w.n_pieces == 0);

    read(*busy, busy_out, busy_out.n_pieces + 1);
    CHECK(!busy_out.done); // still running: the cancel did not wait for it
    busy->cancelled = true;
    read(*busy, busy_out);
    CHECK(busy_out.done);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
    g_model = std::getenv("FUGUE_TEST_MODEL");
    if (g_model == nullptr || *g_model == '\0') {
        std::puts("FUGUE_TEST_MODEL not set, skipping");
        return 77;
    }
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    BackendGuard backend;

    std::puts("prefix_reuse");
    test_prefix_reuse();
    std::puts("preemption, KV kept");
    test_preemption(true);
    std::puts("preemption, recompute");
    test_preemption(false);
    std::puts("state and events");
    test_state_and_events();
    std::puts("optimistic_under_pressure");
    test_optimistic_under_pressure();
    std::puts("json_mode");
    test_json_mode();
    std::puts("cancel_while_queued");
    test_cancel_while_queued();
    std::puts("all engine tests passed");
    return 0;
}
