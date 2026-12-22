#include "metrics.h"
#include "request_queue.h"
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

const auto kAlwaysFits = [](const Request &) { return true; };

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
    RequestQueue q(2, 1000ms);
    CHECK(q.try_push(make_req(Priority::kInteractive, 1)) == RequestQueue::PushResult::kOk);
    CHECK(q.try_push(make_req(Priority::kBackground, 2)) == RequestQueue::PushResult::kOk);
    CHECK(q.try_push(make_req(Priority::kInteractive, 3)) == RequestQueue::PushResult::kFull);
    CHECK(q.pop_next(true, kAlwaysFits)->id == 1);
    CHECK(q.try_push(make_req(Priority::kInteractive, 4)) == RequestQueue::PushResult::kOk);

    q.close();
    CHECK(!q.wait_nonempty());
    CHECK(q.try_push(make_req(Priority::kInteractive, 5)) == RequestQueue::PushResult::kClosed);
    CHECK(q.drain().size() == 2);
    CHECK(q.size() == 0);
}

void test_close_wakes_blocked_consumer() {
    RequestQueue q(4, 1000ms);
    std::thread  consumer([&] { CHECK(!q.wait_nonempty()); });
    std::this_thread::sleep_for(20ms);
    q.close();
    consumer.join();
}

void test_interactive_goes_first() {
    RequestQueue q(8, 1000ms);
    const auto   t0 = Clock::now();
    q.try_push(make_req(Priority::kBackground, 1, t0));
    q.try_push(make_req(Priority::kInteractive, 2, t0));
    q.try_push(make_req(Priority::kInteractive, 3, t0));
    CHECK(q.pop_next(true, kAlwaysFits)->id == 2);
    CHECK(q.pop_next(true, kAlwaysFits)->id == 3);
    CHECK(q.pop_next(true, kAlwaysFits)->id == 1);
    CHECK(q.pop_next(true, kAlwaysFits) == nullptr);
}

void test_background_goes_first_only_if_much_older() {
    RequestQueue q(8, 1000ms);
    const auto   t0 = Clock::now();
    q.try_push(make_req(Priority::kBackground, 1, t0));
    q.try_push(make_req(Priority::kInteractive, 2, t0 + 900ms)); // inside the aging window
    CHECK(q.pop_next(true, kAlwaysFits)->id == 2);

    q.try_push(make_req(Priority::kInteractive, 3, t0 + 1100ms)); // outside the window
    CHECK(q.pop_next(true, kAlwaysFits)->id == 1);
    CHECK(q.pop_next(true, kAlwaysFits)->id == 3);
}

void test_zero_aging_is_fifo() {
    RequestQueue q(8, 0ms);
    const auto   t0 = Clock::now();
    q.try_push(make_req(Priority::kBackground, 1, t0));
    q.try_push(make_req(Priority::kInteractive, 2, t0 + 1ms));
    q.try_push(make_req(Priority::kBackground, 3, t0 + 2ms));
    CHECK(q.pop_next(true, kAlwaysFits)->id == 1);
    CHECK(q.pop_next(true, kAlwaysFits)->id == 2);
    CHECK(q.pop_next(true, kAlwaysFits)->id == 3);
}

// Regression: when only background could age, a steady flow of old background requests
// kept an interactive request waiting forever.
void test_old_background_flow_cannot_starve_interactive() {
    RequestQueue q(64, 1000ms);
    const auto   t0 = Clock::now();
    for (int i = 0; i < 5; ++i) {
        q.try_push(make_req(Priority::kBackground, 100 + i, t0 + i * 300ms));
    }
    q.try_push(make_req(Priority::kInteractive, 1, t0 + 2000ms));

    // Background requests sent before t0 + 1000ms go first, then the interactive one,
    // even though more background requests keep arriving.
    std::vector<uint64_t> order;
    for (int i = 0; i < 5; ++i) {
        order.push_back(q.pop_next(true, kAlwaysFits)->id);
        q.try_push(make_req(Priority::kBackground, 200 + i, t0 + 2500ms + i * 300ms));
    }
    CHECK((order == std::vector<uint64_t>{100, 101, 102, 103, 1}));
}

void test_background_blocked_by_reserved_slots() {
    RequestQueue q(8, 1000ms);
    const auto   t0 = Clock::now();
    q.try_push(make_req(Priority::kBackground, 1, t0));
    CHECK(q.pop_next(false, kAlwaysFits) == nullptr);

    q.try_push(make_req(Priority::kInteractive, 2, t0 + 5s)); // background is "older", still may not take the slot
    CHECK(q.pop_next(false, kAlwaysFits)->id == 2);
    CHECK(q.pop_next(true, kAlwaysFits)->id == 1);
}

void test_head_that_does_not_fit_blocks_smaller_ones() {
    RequestQueue q(8, 1000ms);
    const auto   t0   = Clock::now();
    const auto   fits = [](const Request & r) { return r.prompt.size() <= 10; };
    q.try_push(make_req(Priority::kInteractive, 1, t0, 100));
    q.try_push(make_req(Priority::kInteractive, 2, t0, 1));
    q.try_push(make_req(Priority::kBackground, 3, t0, 1));
    CHECK(q.pop_next(true, fits) == nullptr);
    CHECK(q.size() == 3);
}

void test_cancelled_head_leaves_without_fitting() {
    RequestQueue q(8, 1000ms);
    const auto   t0  = Clock::now();
    auto         big = make_req(Priority::kInteractive, 1, t0, 100);
    q.try_push(big);
    q.try_push(make_req(Priority::kInteractive, 2, t0, 1));
    big->cancelled = true;
    const auto never = [](const Request &) { return false; };
    CHECK(q.pop_next(false, never)->id == 1);
    CHECK(q.pop_next(false, never) == nullptr);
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
    RequestQueue  q(kProducers * kEach, 1000ms);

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
        while (auto r = q.pop_next(true, kAlwaysFits)) {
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
    RequestQueue q(2, 1000ms);
    const auto   t0 = Clock::now();
    q.try_push(make_req(Priority::kBackground, 2, t0 + 2ms));
    q.try_push(make_req(Priority::kBackground, 3, t0 + 3ms));
    CHECK(q.try_push(make_req(Priority::kBackground, 9, t0 + 9ms)) == RequestQueue::PushResult::kFull);
    CHECK(q.requeue(make_req(Priority::kBackground, 1, t0 + 1ms))); // a preempted request is over capacity, still accepted
    CHECK(q.requeue(make_req(Priority::kBackground, 4, t0 + 4ms)));
    for (uint64_t want = 1; want <= 4; ++want) {
        CHECK(q.pop_next(true, kAlwaysFits)->id == want);
    }
    q.close();
    CHECK(!q.requeue(make_req(Priority::kBackground, 5, t0)));
}

void test_peek_matches_pop() {
    RequestQueue q(8, 1000ms);
    const auto   t0 = Clock::now();
    CHECK(q.peek_next(true) == nullptr);
    q.try_push(make_req(Priority::kBackground, 1, t0));
    CHECK(q.peek_next(false) == nullptr); // background may not take a slot
    CHECK(q.peek_next(true)->id == 1);
    q.try_push(make_req(Priority::kInteractive, 2, t0 + 10ms));
    CHECK(q.peek_next(true)->id == 2);
    CHECK(q.size(Priority::kInteractive) == 1 && q.size(Priority::kBackground) == 1);
    const auto never = [](const Request &) { return false; };
    CHECK(q.pop_next(true, never) == nullptr);
    CHECK(q.peek_next(true)->id == 2); // a head that does not fit stays
    CHECK(q.pop_next(true, kAlwaysFits)->id == 2);
}

void test_views_match_pop_order() {
    RequestQueue q(8, 1000ms);
    const auto   t0        = Clock::now();
    auto         preempted = make_req(Priority::kBackground, 1, t0, 5);
    preempted->gen.generated     = {7, 8};
    preempted->gen.tm.preemptions = 1;
    q.try_push(make_req(Priority::kBackground, 2, t0 + 100ms));
    q.try_push(make_req(Priority::kInteractive, 3, t0 + 500ms));
    q.try_push(make_req(Priority::kInteractive, 4, t0 + 2000ms)); // later than both background requests plus aging
    q.requeue(preempted);

    const auto views = q.views();
    CHECK(views.size() == 4);
    CHECK(views[1].req == 1 && views[1].prompt == 5 && views[1].generated == 2 && views[1].preemptions == 1);
    for (const auto & v : views) {
        CHECK(q.pop_next(true, kAlwaysFits)->id == v.req);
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
    test_utf8_complete_prefix();
    test_utf8_invalid_bytes_pass_through();
    test_queue_capacity_and_close();
    test_close_wakes_blocked_consumer();
    test_interactive_goes_first();
    test_background_goes_first_only_if_much_older();
    test_zero_aging_is_fifo();
    test_old_background_flow_cannot_starve_interactive();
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
