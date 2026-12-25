#include "bg_share.h"
#include "metrics.h"
#include "request_queue.h"
#include "tokenizer.h"
#include "utf8.h"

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

std::shared_ptr<Request> make_req(Priority p, uint64_t id, Clock::time_point t_submit = Clock::now(), int n_prompt = 1) {
    auto r      = std::make_shared<Request>();
    r->id       = id;
    r->priority = p;
    r->t_submit = t_submit;
    r->prompt.assign(static_cast<size_t>(n_prompt), 0);
    return r;
}

using Bg = RequestQueue::Background;

const auto kAlwaysFits = [](const Request &) { return true; };

void test_json_answer_prefix() {
    // the end of the Qwen3 template, as it is stored in the model file
    CHECK(json_answer_prefix(R"({{- '<|im_start|>assistant\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %})") ==
          "<think>\n\n</think>\n\n");
    CHECK(json_answer_prefix(R"({{- '<|im_start|>assistant\n' }})").empty());          // Qwen2.5
    CHECK(json_answer_prefix(R"({{ '<|Assistant|><think>\n' }})").empty());           // always thinks: no way to turn it off
    CHECK(json_answer_prefix("chatml").empty());
}

void test_utf8_complete_prefix() {
    const std::string ni    = "\xE4\xBD\xA0";     // U+4F60, 3 bytes
    const std::string smile = "\xF0\x9F\x98\x80"; // U+1F600, 4 bytes

    CHECK(utf8_complete_prefix("") == 0);
    CHECK(utf8_complete_prefix("abc") == 3);
    CHECK(utf8_complete_prefix(ni) == 3);
    CHECK(utf8_complete_prefix(ni.substr(0, 1)) == 0);
    CHECK(utf8_complete_prefix(ni.substr(0, 2)) == 0);
    CHECK(utf8_complete_prefix("a" + ni.substr(0, 2)) == 1);
    CHECK(utf8_complete_prefix(ni + ni.substr(0, 1)) == 3);
    CHECK(utf8_complete_prefix(smile.substr(0, 3)) == 0);
    CHECK(utf8_complete_prefix(smile) == 4);
}

void test_utf8_invalid_bytes_pass_through() {
    CHECK(utf8_complete_prefix("a\x80") == 2);                  // stray continuation byte
    CHECK(utf8_complete_prefix("\x80\x80\x80\x80\x80") == 5);   // no lead byte in the last 4
    CHECK(utf8_complete_prefix("a\xFF") == 2);                  // 0xFF is never valid, not held back
    CHECK(utf8_complete_prefix(std::string("a\0b", 3)) == 3);   // NUL is a normal byte
    CHECK(utf8_complete_prefix("\xE4\xBD\xA0\xA0") == 4);       // too many continuation bytes
    CHECK(utf8_complete_prefix("ab\xC3") == 2);                 // held back until the next piece
}

void test_queue_capacity_and_close() {
    using R = RequestQueue::PushResult;
    // Each class has its own places: a full one turns away only its own requests.
    for (const auto full : {Priority::kBackground, Priority::kInteractive}) {
        const auto   other = full == Priority::kBackground ? Priority::kInteractive : Priority::kBackground;
        RequestQueue q(2);
        CHECK(q.try_push(make_req(full, 1)) == R::kOk);
        CHECK(q.try_push(make_req(full, 2)) == R::kOk);
        CHECK(q.requeue(make_req(full, 3))); // a preempted request may exceed the limit, but only that of its class
        CHECK(q.try_push(make_req(full, 4)) == R::kFull);
        CHECK(q.try_push(make_req(other, 5)) == R::kOk);
        CHECK(q.try_push(make_req(other, 6)) == R::kOk);
        CHECK(q.try_push(make_req(other, 7)) == R::kFull);
        CHECK(q.size(full) == 3 && q.size(other) == 2);
    }

    // FIFO ignores the classes, so they share the places.
    RequestQueue q(2, /*fifo=*/true);
    CHECK(q.try_push(make_req(Priority::kInteractive, 1)) == R::kOk);
    CHECK(q.try_push(make_req(Priority::kBackground, 2)) == R::kOk);
    CHECK(q.try_push(make_req(Priority::kInteractive, 3)) == R::kFull);
    CHECK(q.pop_next(Bg::kYields, kAlwaysFits)->id == 1);
    CHECK(q.try_push(make_req(Priority::kInteractive, 4)) == R::kOk);

    q.close();
    CHECK(!q.wait_nonempty());
    CHECK(q.try_push(make_req(Priority::kInteractive, 5)) == R::kClosed);
    CHECK(q.drain().size() == 2);
    CHECK(q.size() == 0);
}

void test_close_wakes_blocked_consumer() {
    RequestQueue q(4);
    std::thread  consumer([&] { CHECK(!q.wait_nonempty()); });
    std::this_thread::sleep_for(20ms);
    q.close();
    consumer.join();
}

void test_interactive_goes_first() {
    RequestQueue q(8);
    const auto   t0 = Clock::now();
    q.try_push(make_req(Priority::kBackground, 1, t0));
    q.try_push(make_req(Priority::kInteractive, 2, t0));
    q.try_push(make_req(Priority::kInteractive, 3, t0));
    CHECK(q.pop_next(Bg::kYields, kAlwaysFits)->id == 2);
    CHECK(q.pop_next(Bg::kYields, kAlwaysFits)->id == 3);
    CHECK(q.pop_next(Bg::kYields, kAlwaysFits)->id == 1);
    CHECK(q.pop_next(Bg::kYields, kAlwaysFits) == nullptr);
}

// Regression: waiting time grows with the queue, so under the old aging rule a long background
// queue ended up in front of interactive requests.
void test_waiting_long_gives_no_priority() {
    RequestQueue q(64);
    const auto   t0 = Clock::now();
    for (int i = 0; i < 5; ++i) {
        q.try_push(make_req(Priority::kBackground, 100 + i, t0 - 1h));
    }
    for (int i = 0; i < 5; ++i) {
        q.try_push(make_req(Priority::kInteractive, 1 + i, t0 + i * 1s));
        CHECK(q.pop_next(Bg::kYields, kAlwaysFits)->id == static_cast<uint64_t>(1 + i));
    }
    CHECK(q.pop_next(Bg::kYields, kAlwaysFits)->id == 100);
}

void test_background_first_when_told() {
    RequestQueue q(8);
    const auto   t0 = Clock::now();
    q.try_push(make_req(Priority::kInteractive, 1, t0));
    CHECK(q.peek_next(Bg::kFirst)->id == 1); // no background request waits
    q.try_push(make_req(Priority::kBackground, 2, t0 + 1s));
    CHECK(q.peek_next(Bg::kYields)->id == 1);
    const auto never = [](const Request &) { return false; };
    CHECK(q.pop_next(Bg::kFirst, never) == nullptr); // the interactive request may not pass it
    CHECK(q.pop_next(Bg::kFirst, kAlwaysFits)->id == 2);
    CHECK(q.pop_next(Bg::kFirst, kAlwaysFits)->id == 1);
}

void test_fifo_ignores_priority() {
    RequestQueue q(8, /*fifo=*/true);
    const auto   t0 = Clock::now();
    q.try_push(make_req(Priority::kBackground, 1, t0));
    q.try_push(make_req(Priority::kInteractive, 2, t0 + 1ms));
    q.try_push(make_req(Priority::kBackground, 3, t0 + 2ms));
    const auto views = q.views(Bg::kYields);
    for (uint64_t want = 1; want <= 3; ++want) {
        CHECK(views[want - 1].req == want);
        CHECK(q.pop_next(Bg::kYields, kAlwaysFits)->id == want);
    }
}

void add_tokens(BackgroundShare & s, Priority p, int n) {
    for (int i = 0; i < n; ++i) {
        s.on_token(p);
    }
}

void test_share_turn_starts_and_ends() {
    BackgroundShare s(10);
    add_tokens(s, Priority::kInteractive, 639);
    CHECK(!s.turn());
    s.on_token(Priority::kInteractive);
    CHECK(s.turn() && s.turns() == 1);

    add_tokens(s, Priority::kInteractive, 5000); // what is owed has a limit, so the turn does not get longer
    add_tokens(s, Priority::kBackground, 71);
    CHECK(s.turn());
    s.on_token(Priority::kBackground);
    CHECK(!s.turn());

    add_tokens(s, Priority::kBackground, 5000); // background cannot go into debt either
    add_tokens(s, Priority::kInteractive, 639);
    CHECK(!s.turn());
    s.on_token(Priority::kInteractive);
    CHECK(s.turn() && s.turns() == 2);
}

void test_share_is_not_saved_up() {
    BackgroundShare s(10);
    add_tokens(s, Priority::kInteractive, 639);
    s.reset(); // no background request exists
    add_tokens(s, Priority::kInteractive, 639);
    CHECK(!s.turn());
    s.on_token(Priority::kInteractive);
    CHECK(s.turn());
    s.reset();
    CHECK(!s.turn());
}

void test_share_long_run() {
    // One slot that both classes always want.
    for (const int percent : {1, 10, 50}) {
        BackgroundShare s(percent);
        int             n_bg = 0;
        constexpr int   kN   = 1000000;
        for (int i = 0; i < kN; ++i) {
            const auto p = s.turn() ? Priority::kBackground : Priority::kInteractive;
            n_bg += p == Priority::kBackground ? 1 : 0;
            s.on_token(p);
        }
        const double got = 100.0 * n_bg / kN;
        CHECK(got > percent * 0.95 && got < percent * 1.05);
    }

    // Background already gets more than its share, so it never needs a turn.
    BackgroundShare enough(10);
    for (int i = 0; i < 100000; ++i) {
        enough.on_token(i % 5 == 0 ? Priority::kBackground : Priority::kInteractive);
    }
    CHECK(enough.turns() == 0);

    BackgroundShare off(0);
    add_tokens(off, Priority::kInteractive, 1000000);
    CHECK(!off.turn());
}

void test_background_blocked_by_reserved_slots() {
    RequestQueue q(8);
    const auto   t0 = Clock::now();
    q.try_push(make_req(Priority::kBackground, 1, t0));
    CHECK(q.pop_next(Bg::kBlocked, kAlwaysFits) == nullptr);

    q.try_push(make_req(Priority::kInteractive, 2, t0 + 5s));
    CHECK(q.pop_next(Bg::kBlocked, kAlwaysFits)->id == 2);
    CHECK(q.pop_next(Bg::kYields, kAlwaysFits)->id == 1);
}

void test_head_that_does_not_fit_blocks_smaller_ones() {
    RequestQueue q(8);
    const auto   t0   = Clock::now();
    const auto   fits = [](const Request & r) { return r.prompt.size() <= 10; };
    q.try_push(make_req(Priority::kInteractive, 1, t0, 100));
    q.try_push(make_req(Priority::kInteractive, 2, t0, 1));
    q.try_push(make_req(Priority::kBackground, 3, t0, 1));
    CHECK(q.pop_next(Bg::kYields, fits) == nullptr);
    CHECK(q.size() == 3);
}

void test_cancelled_head_leaves_without_fitting() {
    RequestQueue q(8);
    const auto   t0  = Clock::now();
    auto         big = make_req(Priority::kInteractive, 1, t0, 100);
    q.try_push(big);
    q.try_push(make_req(Priority::kInteractive, 2, t0, 1));
    big->cancelled = true;
    const auto never = [](const Request &) { return false; };
    CHECK(q.pop_next(Bg::kBlocked, never)->id == 1);
    CHECK(q.pop_next(Bg::kBlocked, never) == nullptr);
}

void test_channel_keeps_order() {
    constexpr int kN = 10000;
    TokenChannel  ch;
    std::thread   producer([&] {
        for (int i = 0; i < kN; ++i) {
            ch.push(Event::token(std::to_string(i)));
        }
        ch.push(Event::done("stop", {}));
    });

    int                next = 0;
    bool               done = false;
    std::vector<Event> evs;
    while (!done) {
        evs.clear();
        CHECK(ch.pop_all(evs, 5s));
        for (const auto & ev : evs) {
            if (ev.kind == Event::Kind::kDone) {
                done = true;
                break;
            }
            CHECK(ev.text == std::to_string(next++));
        }
    }
    producer.join();
    CHECK(next == kN);
}

void test_many_producers_one_consumer() {
    constexpr int kProducers = 8;
    constexpr int kEach      = 200;
    RequestQueue  q(kProducers * kEach);

    std::vector<std::thread> producers;
    for (int p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p] {
            for (int i = 0; i < kEach; ++i) {
                const auto prio = (i % 2) ? Priority::kInteractive : Priority::kBackground;
                CHECK(q.try_push(make_req(prio, static_cast<uint64_t>(p * kEach + i))) == RequestQueue::PushResult::kOk);
            }
        });
    }

    std::vector<bool> seen(kProducers * kEach, false);
    int               got = 0;
    while (got < kProducers * kEach) {
        CHECK(q.wait_nonempty());
        while (auto r = q.pop_next(Bg::kYields, kAlwaysFits)) {
            CHECK(!seen[r->id]);
            seen[r->id] = true;
            ++got;
        }
    }
    for (auto & t : producers) {
        t.join();
    }
    CHECK(q.size() == 0);
}

void test_requeue_keeps_submit_order() {
    RequestQueue q(2);
    const auto   t0 = Clock::now();
    q.try_push(make_req(Priority::kBackground, 2, t0 + 2ms));
    q.try_push(make_req(Priority::kBackground, 3, t0 + 3ms));
    CHECK(q.try_push(make_req(Priority::kBackground, 9, t0 + 9ms)) == RequestQueue::PushResult::kFull);
    CHECK(q.requeue(make_req(Priority::kBackground, 1, t0 + 1ms))); // a preempted request is over capacity, still accepted
    CHECK(q.requeue(make_req(Priority::kBackground, 4, t0 + 4ms)));
    for (uint64_t want = 1; want <= 4; ++want) {
        CHECK(q.pop_next(Bg::kYields, kAlwaysFits)->id == want);
    }
    q.close();
    CHECK(!q.requeue(make_req(Priority::kBackground, 5, t0)));
}

void test_peek_matches_pop() {
    RequestQueue q(8);
    const auto   t0 = Clock::now();
    CHECK(q.peek_next(Bg::kYields) == nullptr);
    q.try_push(make_req(Priority::kBackground, 1, t0));
    CHECK(q.peek_next(Bg::kBlocked) == nullptr); // background may not take a slot
    CHECK(q.peek_next(Bg::kYields)->id == 1);
    q.try_push(make_req(Priority::kInteractive, 2, t0 + 10ms));
    CHECK(q.peek_next(Bg::kYields)->id == 2);
    CHECK(q.size(Priority::kInteractive) == 1 && q.size(Priority::kBackground) == 1);
    const auto never = [](const Request &) { return false; };
    CHECK(q.pop_next(Bg::kYields, never) == nullptr);
    CHECK(q.peek_next(Bg::kYields)->id == 2); // a head that does not fit stays
    CHECK(q.pop_next(Bg::kYields, kAlwaysFits)->id == 2);
}

void test_views_match_pop_order() {
    for (const auto bg : {Bg::kYields, Bg::kFirst}) {
        RequestQueue q(8);
        const auto   t0        = Clock::now();
        auto         preempted = make_req(Priority::kBackground, 1, t0, 5);
        preempted->gen.generated      = {7, 8};
        preempted->gen.tm.preemptions = 1;
        q.try_push(make_req(Priority::kBackground, 2, t0 + 100ms));
        q.try_push(make_req(Priority::kInteractive, 3, t0 + 500ms));
        q.try_push(make_req(Priority::kInteractive, 4, t0 + 2000ms));
        q.requeue(preempted);

        const auto views = q.views(bg);
        CHECK(views.size() == 4);
        const auto & v = views[bg == Bg::kFirst ? 0 : 2];
        CHECK(v.req == 1 && v.prompt == 5 && v.generated == 2 && v.preemptions == 1);
        for (size_t i = 0; i < views.size(); ++i) {
            // the engine goes back to kYields once one background request runs
            CHECK(q.pop_next(i == 0 ? bg : Bg::kYields, kAlwaysFits)->id == views[i].req);
        }
    }
}

void test_event_log_keeps_newest() {
    EventLog log(3);
    CHECK(log.after(0).empty());
    for (uint64_t req = 1; req <= 5; ++req) {
        EngineEvent ev;
        ev.req = req;
        log.add(ev);
    }
    const auto all = log.after(0); // 1 and 2 are gone
    CHECK(all.size() == 3 && all[0].id == 3 && all[0].req == 3 && all[2].id == 5);
    const auto last = log.after(4);
    CHECK(last.size() == 1 && last[0].id == 5);
    CHECK(log.after(5).empty());
    CHECK(log.after(99).empty()); // a client that is ahead, for example after a restart
}

void test_histogram_text() {
    Histogram h({1.0, 2.0});
    h.observe(0.5);
    h.observe(1.0); // le is inclusive
    h.observe(3.0);
    std::string out;
    h.render(out, "x_seconds", "priority=\"interactive\"");
    CHECK(out.find("x_seconds_bucket{priority=\"interactive\",le=\"1\"} 2\n") != std::string::npos);
    CHECK(out.find("x_seconds_bucket{priority=\"interactive\",le=\"2\"} 2\n") != std::string::npos);
    CHECK(out.find("x_seconds_bucket{priority=\"interactive\",le=\"+Inf\"} 3\n") != std::string::npos);
    CHECK(out.find("x_seconds_sum{priority=\"interactive\"} 4.5\n") != std::string::npos);
    CHECK(out.find("x_seconds_count{priority=\"interactive\"} 3\n") != std::string::npos);
}

} // namespace

int main() {
    test_json_answer_prefix();
    test_utf8_complete_prefix();
    test_utf8_invalid_bytes_pass_through();
    test_queue_capacity_and_close();
    test_close_wakes_blocked_consumer();
    test_interactive_goes_first();
    test_waiting_long_gives_no_priority();
    test_background_first_when_told();
    test_fifo_ignores_priority();
    test_share_turn_starts_and_ends();
    test_share_is_not_saved_up();
    test_share_long_run();
    test_background_blocked_by_reserved_slots();
    test_head_that_does_not_fit_blocks_smaller_ones();
    test_cancelled_head_leaves_without_fitting();
    test_channel_keeps_order();
    test_many_producers_one_consumer();
    test_requeue_keeps_submit_order();
    test_peek_matches_pop();
    test_views_match_pop_order();
    test_event_log_keeps_newest();
    test_histogram_text();
    std::puts("all tests passed");
    return 0;
}
