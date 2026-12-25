// Engine tests with a real model. Skipped (exit 77) when FUGUE_TEST_MODEL is not set.
// All requests are greedy, so outputs are deterministic for a fixed batch composition.
// Usage: test_engine [CASE...]   no names = all cases. ctest runs each case on its own; with
// FUGUE_TEST_THREADS=2, `ctest -j 8` runs them side by side, which helps a lot under sanitizers.

#include "engine.h"
#include "http_server.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            std::_Exit(1); /* no destructors: other threads still use the globals */      \
        }                                                                                 \
    } while (0)

using namespace fugue;
using namespace std::chrono_literals;

namespace {

const char * g_model   = nullptr;
int          g_threads = 8;

const std::string kSystem =
    "You are a careful assistant for a personal agent. You answer briefly and precisely. "
    "Rules: never invent facts, say when you are unsure, keep answers under five sentences, "
    "prefer plain words, and use the metric system for all units.";
const std::string kCount = "Write the numbers from 1 to 200 in digits, one number per line, with no other text.";

EngineConfig base_config() {
    EngineConfig c;
    c.model_path = g_model;
    c.n_ctx      = 4096;
    c.n_threads  = g_threads;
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
    CHECK(e.tokenizer().encode_chat(msgs, json, r->prompt, err));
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
        CHECK(r.out.pop_all(evs, 600s)); // a queued request gets no events, and TSan is slow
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

// One slot and interactive requests always waiting: background runs only in its guaranteed turns.
void test_background_share() {
    constexpr int kFgTokens = 24;

    // Returns how many interactive requests ended before the background one, and its turns and preemptions.
    auto go = [&](int share, bool fifo, int n_fg, int n_bg_tokens) {
        auto cfg     = base_config();
        cfg.n_slots  = 1;
        cfg.preempt  = !fifo;
        cfg.bg_share = share;
        cfg.fifo     = fifo;
        Engine e(cfg);
        e.start();

        std::vector<std::shared_ptr<Request>> fg;
        for (int i = 0; i < n_fg; ++i) {
            fg.push_back(make(e, "", kCount, kFgTokens));
        }
        auto   bg = make(e, "", kCount, n_bg_tokens, Priority::kBackground);
        Result first;
        bg->id = 1;
        CHECK(e.submit(fg[0]) == SubmitResult::kOk);
        read(*fg[0], first, 1); // the slot is taken before background arrives
        CHECK(e.submit(bg) == SubmitResult::kOk);
        for (int i = 1; i < n_fg; ++i) {
            CHECK(e.submit(fg[static_cast<size_t>(i)]) == SubmitResult::kOk);
        }

        Result bg_out;
        read(*bg, bg_out);
        CHECK(bg_out.done && bg_out.last.timings.completion_tokens == n_bg_tokens);
        read(*fg[0], first);
        for (int i = 1; i < n_fg; ++i) {
            Result out;
            read(*fg[static_cast<size_t>(i)], out);
            CHECK(out.done && out.last.timings.completion_tokens == kFgTokens);
        }
        e.stop();

        const auto st     = e.state(0);
        int        before = 0;
        CHECK(!st.background_turn); // background ended inside its last turn, and that closed the turn
        for (const auto & ev : st.events) {
            if (ev.kind == EngineEvent::Kind::kFinish) {
                if (ev.req == 1) {
                    break;
                }
                ++before;
            }
        }
        std::printf("  share %d%s: %d of %d interactive requests ended first, %llu turns, %d preemptions\n", share, fifo ? " fifo" : "", before, n_fg,
                    static_cast<unsigned long long>(st.background_turns), bg_out.last.timings.preemptions);
        return std::make_tuple(before, st.background_turns, bg_out.last.timings.preemptions);
    };

    // With 50 %, a turn comes after 128 interactive tokens and lasts 128 background tokens.
    const auto [before, turns, preemptions] = go(50, false, 14, 160);
    CHECK(before < 14);
    CHECK(turns == 2 && preemptions == 1); // 128 tokens in the first turn, evicted when it ends, the rest in the second

    CHECK((go(0, false, 8, 8) == std::make_tuple(8, uint64_t{0}, 0))); // no share: last
    CHECK((go(50, true, 3, 8) == std::make_tuple(1, uint64_t{0}, 0)));   // FIFO: right after the request that was running
}

// Interactive and background requests grow into the same small KV pool while turns come and go.
// The order that decides who loses its KV changes with every turn, and still all must finish.
void test_share_under_kv_pressure() {
    auto cfg     = base_config();
    cfg.n_ctx    = 256;
    cfg.n_slots  = 2;
    cfg.preempt  = true;
    cfg.bg_share = 30; // with one slot for each class, a turn ends after about 160 background tokens
    cfg.kv_alloc = KvAlloc::kOptimistic;
    cfg.kv_chunk = 16;
    Engine e(cfg);
    e.start();

    std::vector<std::shared_ptr<Request>> reqs;
    for (int i = 0; i < 8; ++i) {
        reqs.push_back(make(e, "", kCount, 150, i < 2 ? Priority::kBackground : Priority::kInteractive));
        CHECK(e.submit(reqs.back()) == SubmitResult::kOk);
    }
    int preemptions = 0;
    for (auto & r : reqs) {
        Result out;
        read(*r, out);
        CHECK(out.done && (out.last.finish_reason == "length" || out.last.finish_reason == "stop"));
        preemptions += out.last.timings.preemptions;
    }
    e.stop();
    const auto turns = e.state(0).background_turns;
    std::printf("  2 background + 6 interactive in 256 cells: %d preemptions, %llu turns\n", preemptions, static_cast<unsigned long long>(turns));
    CHECK(preemptions > 0 && turns >= 2);
}

// During its turn the background request keeps its KV, and the interactive ones must give way.
void test_turn_keeps_its_kv() {
    auto cfg     = base_config();
    cfg.n_ctx    = 256;
    cfg.n_slots  = 2;
    cfg.preempt  = true;
    cfg.bg_share = 50; // both slots get equal tokens during a turn, so it lasts until background is done
    cfg.kv_alloc = KvAlloc::kOptimistic;
    cfg.kv_chunk = 16;
    Engine e(cfg);
    e.start();

    std::vector<std::shared_ptr<Request>> fg;
    for (int i = 0; i < 5; ++i) {
        fg.push_back(make(e, "", kCount, 150));
    }
    std::vector<Result> out(fg.size());
    for (size_t i = 0; i < 2; ++i) { // both slots are taken before background arrives
        CHECK(e.submit(fg[i]) == SubmitResult::kOk);
        read(*fg[i], out[i], 1);
    }
    for (size_t i = 2; i < fg.size(); ++i) {
        CHECK(e.submit(fg[i]) == SubmitResult::kOk);
    }
    const auto bg     = run(e, make(e, "", kCount, 150, Priority::kBackground));
    int        fg_pre = 0;
    for (size_t i = 0; i < fg.size(); ++i) {
        read(*fg[i], out[i]);
        CHECK(out[i].done);
        fg_pre += out[i].last.timings.preemptions;
    }
    std::printf("  preemptions: background %d, interactive %d\n", bg.last.timings.preemptions, fg_pre);
    CHECK(e.state(0).background_turns == 1);
    CHECK(bg.last.timings.preemptions == 0 && fg_pre > 0);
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

// A port nobody uses, so that test runs at the same time do not get in each other's way.
int free_port() {
    const int   fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    socklen_t   len      = sizeof(addr);
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    CHECK(fd >= 0 && bind(fd, reinterpret_cast<sockaddr *>(&addr), len) == 0);
    CHECK(getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) == 0);
    close(fd);
    return ntohs(addr.sin_port);
}

// A real server on a local port, and clients that each wait for their answer in a thread.
class HttpFixture {
public:
    explicit HttpFixture(const EngineConfig & cfg) : engine(cfg), server_(engine, "test", HttpOptions::for_engine(cfg)), port_(free_port()) {
        CHECK(server_.bind("127.0.0.1", port_));
        thread_ = std::thread([this] { server_.run(); });
    }

    // Ends every request the engine still has, like main() on SIGINT, and returns all status codes.
    std::vector<int> stop() {
        engine.stop();
        CHECK(server_.wait_idle(60s));
        std::vector<int> codes = join_clients();
        server_.stop();
        thread_.join();
        return codes;
    }

    std::vector<int> join_clients() {
        for (auto & t : clients_) {
            t.join();
        }
        clients_.clear();
        return std::move(codes_);
    }

    httplib::Result get(const char * path) const { return client().Get(path); }

    httplib::Result chat(Priority prio, int max_tokens) const {
        const nlohmann::json body = {{"messages", {{{"role", "user"}, {"content", kCount}}}}, {"max_tokens", max_tokens}, {"temperature", 0},
                                     {"priority", priority_name(prio)}};
        return client().Post("/v1/chat/completions", body.dump(), "application/json");
    }

    void chat_async(int n, Priority prio, int max_tokens) {
        for (int i = 0; i < n; ++i) {
            clients_.emplace_back([=, this_ = this] {
                const auto                  r = this_->chat(prio, max_tokens);
                std::lock_guard<std::mutex> lk(this_->mu_);
                this_->codes_.push_back(r ? r->status : -1);
            });
        }
    }

    // Waits until ok() holds. No client may have been turned away before that.
    template <class Ok>
    void wait_for(Ok && ok) {
        for (int i = 0; !ok(); ++i) {
            CHECK(i < 6000);
            std::this_thread::sleep_for(100ms);
            std::lock_guard<std::mutex> lk(mu_);
            CHECK(codes_.empty());
        }
    }

    Engine engine;

private:
    httplib::Client client() const {
        httplib::Client c("127.0.0.1", port_);
        c.set_read_timeout(600, 0);
        return c;
    }

    HttpServer               server_;
    int                      port_;
    std::thread              thread_;
    std::vector<std::thread> clients_;
    std::mutex               mu_;
    std::vector<int>         codes_;
};

// Regression: a second server on the same port used to start and take part of the requests.
void test_http_port_in_use() {
    const auto cfg  = base_config();
    const auto opts = HttpOptions::for_engine(cfg);
    const int  port = free_port();
    Engine     e(cfg);
    {
        HttpServer first(e, "first", opts);
        CHECK(first.bind("127.0.0.1", port));
        HttpServer second(e, "second", opts);
        CHECK(!second.bind("127.0.0.1", port));

        std::thread     t([&] { first.run(); });
        httplib::Client c("127.0.0.1", port);
        const auto      r = c.Get("/v1/models");
        CHECK(r && r->status == 200 && r->body.find("first") != std::string::npos);
        first.stop(); // the server closes the connection first, so its side stays in TIME_WAIT
        t.join();
    }
    HttpServer again(e, "again", opts);
    CHECK(again.bind("127.0.0.1", port)); // a restart need not wait for that
}

// The engine does not run at first, so requests only fill the queue.
void test_http_queue_places() {
    constexpr int kPlaces = 40;
    auto          cfg     = base_config();
    cfg.queue_capacity    = kPlaces;
    HttpFixture f(cfg);

    f.chat_async(kPlaces, Priority::kBackground, 1);
    f.wait_for([&] { return f.engine.queued() == kPlaces; });
    auto r = f.chat(Priority::kBackground, 1);
    CHECK(r && r->status == 429 && r->body.find("background queue is full") != std::string::npos);

    f.chat_async(kPlaces, Priority::kInteractive, 1); // regression: a full background queue used to turn these away
    f.wait_for([&] { return f.engine.queued() == 2 * kPlaces; });
    r = f.chat(Priority::kInteractive, 1);
    CHECK(r && r->status == 429 && r->body.find("interactive queue is full") != std::string::npos);

    const auto m = f.engine.metrics_text();
    CHECK(m.find("fugue_requests_rejected_total{priority=\"interactive\"} 1\n") != std::string::npos);
    CHECK(m.find("fugue_requests_rejected_total{priority=\"background\"} 1\n") != std::string::npos);

    f.engine.start();
    const auto codes = f.join_clients();
    CHECK(codes.size() == 2 * kPlaces && std::all_of(codes.begin(), codes.end(), [](int c) { return c == 200; }));
    f.stop();
}

// As many unfinished requests as there can be, see HttpOptions::for_engine(). Each holds an HTTP
// worker, and still one must be left to answer.
void test_http_workers_at_worst() {
    constexpr int kN   = 40;
    auto          cfg  = base_config();
    cfg.n_ctx          = 8192;
    cfg.n_slots        = kN;
    cfg.queue_capacity = kN;
    cfg.preempt        = true;
    HttpFixture f(cfg);
    f.engine.start();

    const auto state_is = [&](int run_fg, int run_bg, size_t queued) {
        const auto g = f.engine.gauges();
        return g.busy[0] == run_fg && g.busy[1] == run_bg && f.engine.queued() == queued;
    };
    f.chat_async(kN, Priority::kBackground, 150);
    f.wait_for([&] { return state_is(0, kN, 0); });
    f.chat_async(kN, Priority::kBackground, 150);
    f.wait_for([&] { return state_is(0, kN, kN); });
    f.chat_async(kN, Priority::kInteractive, 150);
    f.wait_for([&] { return state_is(kN, 0, 2 * kN); });
    f.chat_async(kN, Priority::kInteractive, 150);
    f.wait_for([&] { return state_is(kN, 0, 3 * kN); });

    const auto t0 = Clock::now();
    const auto r  = f.get("/healthz");
    CHECK(r && r->status == 200);
    std::printf("  %d unfinished requests, /healthz answered after %lld ms\n", 4 * kN,
                static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count()));
    CHECK(state_is(kN, 0, 3 * kN)); // it did not have to wait for one of them

    const auto codes = f.stop();
    CHECK(codes.size() == 4 * kN && std::all_of(codes.begin(), codes.end(), [](int c) { return c == 200 || c == 503; }));
}

} // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
    g_model = std::getenv("FUGUE_TEST_MODEL");
    if (g_model == nullptr || *g_model == '\0') {
        std::puts("FUGUE_TEST_MODEL not set, skipping");
        return 77;
    }
    if (const char * n = std::getenv("FUGUE_TEST_THREADS")) {
        g_threads = std::atoi(n);
    }

    // CMakeLists.txt lists the same names.
    const std::vector<std::pair<std::string, void (*)()>> cases = {
        {"prefix_reuse", test_prefix_reuse},
        {"preempt_keep_kv", [] { test_preemption(true); }},
        {"preempt_recompute", [] { test_preemption(false); }},
        {"state_and_events", test_state_and_events},
        {"optimistic_under_pressure", test_optimistic_under_pressure},
        {"background_share", test_background_share},
        {"share_under_kv_pressure", test_share_under_kv_pressure},
        {"turn_keeps_its_kv", test_turn_keeps_its_kv},
        {"json_mode", test_json_mode},
        {"cancel_while_queued", test_cancel_while_queued},
        {"http_port_in_use", test_http_port_in_use},
        {"http_queue_places", test_http_queue_places},
        {"http_workers_at_worst", test_http_workers_at_worst},
    };
    std::vector<std::string> names(argv + 1, argv + argc);
    for (const auto & n : names) {
        if (std::none_of(cases.begin(), cases.end(), [&](const auto & c) { return c.first == n; })) {
            std::fprintf(stderr, "unknown case %s\n", n.c_str());
            return 1;
        }
    }

    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    BackendGuard backend;
    for (const auto & [name, fn] : cases) {
        if (names.empty() || std::find(names.begin(), names.end(), name) != names.end()) {
            std::puts(name.c_str());
            fn();
        }
    }
    std::puts("engine tests passed");
    return 0;
}
