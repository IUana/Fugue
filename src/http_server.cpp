#include "http_server.h"

#include "dashboard.h"
#include "engine.h"
#include "metrics.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <memory>
#include <vector>

namespace fugue {

using json = nlohmann::json;

namespace {

constexpr auto kPollInterval = std::chrono::milliseconds(50);

std::string dump(const json & j) {
    // replace, not throw: a stream cut by cancel can end with a broken UTF-8 tail
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

void send_error(httplib::Response & res, int status, const std::string & msg, const char * type = "invalid_request_error") {
    res.status = status;
    res.set_content(dump({{"error", {{"message", msg}, {"type", type}}}}), "application/json");
}

json usage_json(const Timings & t) {
    return {
        {"prompt_tokens", t.prompt_tokens},
        {"completion_tokens", t.completion_tokens},
        {"total_tokens", t.prompt_tokens + t.completion_tokens},
        {"prompt_tokens_details", {{"cached_tokens", t.cached_tokens}}},
    };
}

json timings_json(const Timings & t) {
    const double tps = t.decode_ms > 0 ? t.decode_steps * 1000.0 / t.decode_ms : 0.0;
    return {
        {"queue_ms", t.queue_ms},
        {"prefill_ms", t.prefill_ms},
        {"ttft_ms", t.ttft_ms},
        {"decode_ms", t.decode_ms},
        {"decode_tokens_per_s", tps},
        {"cached_tokens", t.cached_tokens},
        {"preemptions", t.preemptions},
        {"recomputed_tokens", t.recomputed_tokens},
    };
}

// Accepts a plain string, null (an assistant turn without text), or an array of {"type":"text","text":...} parts.
bool read_content(const json & c, std::string & out) {
    if (c.is_null()) {
        return true;
    }
    if (c.is_string()) {
        out = c.get<std::string>();
        return true;
    }
    if (!c.is_array()) {
        return false;
    }
    for (const auto & part : c) {
        if (!part.is_object() || part.value("type", "") != "text" || !part.contains("text") || !part["text"].is_string()) {
            return false;
        }
        out += part["text"].get<std::string>();
    }
    return true;
}

// Returns an error message, or an empty string on success.
// Priority comes from the body; the X-Priority header is the fallback for clients that cannot add body fields.
std::string parse_chat_request(const json & body, const std::string & header_priority, std::vector<ChatMessage> & msgs, Request & req, bool & stream) {
    if (!body.is_object() || !body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        return "'messages' must be a non-empty array";
    }
    // Ignoring these would give an agent loop answers it cannot parse, so refuse them clearly.
    if (body.contains("tools") && !body["tools"].is_null() && !(body["tools"].is_array() && body["tools"].empty())) {
        return "'tools' is not supported";
    }
    for (const auto & m : body["messages"]) {
        ChatMessage msg;
        if (!m.is_object() || !m.contains("role") || !m["role"].is_string() || !m.contains("content") || !read_content(m["content"], msg.content)) {
            return "each message needs a string 'role' and a text 'content'";
        }
        msg.role = m["role"].get<std::string>();
        msgs.push_back(std::move(msg));
    }

    auto get_or = [&](const char * key, auto fallback) {
        const auto it = body.find(key);
        return (it == body.end() || it->is_null()) ? fallback : it->template get<decltype(fallback)>();
    };

    req.max_tokens           = get_or("max_completion_tokens", get_or("max_tokens", req.max_tokens));
    req.sampling.temperature = get_or("temperature", req.sampling.temperature);
    req.sampling.min_p       = get_or("min_p", req.sampling.min_p);
    req.sampling.seed        = get_or("seed", req.sampling.seed);
    stream                   = get_or("stream", false);

    if (req.max_tokens <= 0) {
        return "'max_tokens' must be positive";
    }
    if (!std::isfinite(req.sampling.temperature) || req.sampling.temperature < 0.0f || req.sampling.temperature > 2.0f) {
        return "'temperature' must be in [0, 2]";
    }
    if (!std::isfinite(req.sampling.min_p) || req.sampling.min_p < 0.0f || req.sampling.min_p > 1.0f) {
        return "'min_p' must be in [0, 1]";
    }

    if (const auto it = body.find("response_format"); it != body.end() && !it->is_null()) {
        const std::string type = it->is_object() ? it->value("type", "") : "";
        if (type == "json_object") {
            req.sampling.json = true;
        } else if (type != "text") {
            return "'response_format' type must be 'text' or 'json_object'";
        }
    }

    const std::string prio = get_or("priority", header_priority.empty() ? std::string("interactive") : header_priority);
    if (prio == "interactive") {
        req.priority = Priority::kInteractive;
    } else if (prio == "background") {
        req.priority = Priority::kBackground;
    } else {
        return "'priority' must be 'interactive' or 'background'";
    }
    return {};
}

json chunk_with_delta(const std::string & id, int64_t created, const std::string & model, json delta, json finish_reason) {
    json choice = {{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", std::move(finish_reason)}};
    return {
        {"id", id},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", model},
        {"choices", json::array({std::move(choice)})},
    };
}

// Times are milliseconds since the engine was created, so the page needs no clock in common with the server.
json state_json(const Engine & engine, const std::string & model, uint64_t since) {
    const EngineState    st = engine.state(since);
    const EngineConfig & c  = engine.config();
    const auto           ms = [&](Clock::time_point t) { return std::chrono::duration<double, std::milli>(t - st.t_start).count(); };

    json slots = json::array();
    for (const auto & s : st.slots) {
        if (!s.busy) {
            slots.push_back(nullptr);
            continue;
        }
        slots.push_back({{"req", s.req}, {"priority", priority_name(s.priority)}, {"seq", s.seq}, {"booked", s.booked}, {"prompt", s.prompt},
                         {"generated", s.generated}, {"max_new", s.max_new}, {"preemptions", s.preemptions}, {"admit_ms", ms(s.t_admit)}});
    }
    json seqs = json::array();
    for (const auto & q : st.seqs) {
        seqs.push_back({{"tokens", q.tokens}, {"owned", q.owned}, {"last_req", q.last_req}});
    }
    json queue = json::array();
    for (const auto & q : st.queue) {
        queue.push_back({{"req", q.req}, {"priority", priority_name(q.priority)}, {"prompt", q.prompt}, {"generated", q.generated},
                         {"preemptions", q.preemptions}, {"submit_ms", ms(q.t_submit)}});
    }
    json events = json::array();
    for (const auto & e : st.events) {
        json j = {{"id", e.id}, {"t_ms", ms(e.t)}, {"kind", event_name(e.kind)}, {"req", e.req}, {"priority", priority_name(e.priority)},
                  {"slot", e.slot}, {"seq", e.seq}, {"tokens", e.tokens}};
        switch (e.kind) {
            case EngineEvent::Kind::kAdmit: j["queue_ms"] = e.ms; break;
            case EngineEvent::Kind::kResume: j["redo"] = e.redo; break;
            case EngineEvent::Kind::kFirstToken: j["ttft_ms"] = e.ms; break;
            case EngineEvent::Kind::kPreempt: j["by"] = e.by; break;
            case EngineEvent::Kind::kFinish: j["reason"] = e.reason; break;
            case EngineEvent::Kind::kEvict: break;
        }
        events.push_back(std::move(j));
    }
    return {
        {"boot", std::chrono::duration_cast<std::chrono::microseconds>(st.t_start.time_since_epoch()).count()}, // changes on restart
        {"now_ms", ms(Clock::now())},
        {"model", model},
        {"config",
         {{"slots", c.n_slots}, {"reserved", c.n_reserved}, {"prefill_chunk", c.prefill_chunk}, {"fifo", c.fifo}, {"bg_share", c.bg_share},
          {"preempt", c.preempt}, {"prefix_cache", c.prefix_cache}, {"kv_unified", c.kv_unified}, {"kv_optimistic", c.kv_alloc == KvAlloc::kOptimistic},
          {"kv_capacity", engine.kv_capacity()}}},
        {"totals",
         {{"tokens_interactive", st.tokens_out[0]}, {"tokens_background", st.tokens_out[1]}, {"prompt_tokens", st.prompt_tokens},
          {"cached_tokens", st.cached_tokens}, {"recomputed_tokens", st.recomputed_tokens}, {"preemptions", st.preemptions},
          {"background_turns", st.background_turns}}},
        {"background_turn", st.background_turn},
        {"slots", std::move(slots)},
        {"seqs", std::move(seqs)},
        {"queue", std::move(queue)},
        {"events", std::move(events)},
    };
}

bool write_sse(httplib::DataSink & sink, const json & payload) {
    const std::string line = "data: " + dump(payload) + "\n\n";
    return sink.write(line.data(), line.size());
}

} // namespace

HttpServer::InFlight::InFlight(HttpServer & srv) : srv_(srv) {
    std::lock_guard<std::mutex> lk(srv_.idle_mu_);
    ++srv_.in_flight_;
}

HttpServer::InFlight::~InFlight() {
    {
        std::lock_guard<std::mutex> lk(srv_.idle_mu_);
        --srv_.in_flight_;
    }
    srv_.idle_cv_.notify_all();
}

HttpOptions HttpOptions::for_engine(const EngineConfig & cfg) {
    HttpOptions o;
    // Unfinished requests at worst: background fills the slots and its queue, then interactive
    // requests preempt all of it, take the slots and fill their own queue as well.
    o.max_threads       = 2 * (static_cast<size_t>(cfg.n_slots) + cfg.queue_capacity) + 32;
    o.max_pending_conns = o.max_threads; // a burst waits briefly for a worker and gets 429, not a reset
    return o;
}

HttpServer::HttpServer(Engine & engine, std::string model_name, const HttpOptions & opts)
    : engine_(engine),
      model_name_(std::move(model_name)) {
    const size_t max_threads = opts.max_threads;
    const size_t max_pending = opts.max_pending_conns;
    svr_.new_task_queue      = [max_threads, max_pending] {
        return new httplib::ThreadPool(std::min<size_t>(8, max_threads), max_threads, max_pending);
    };
    // httplib's default is SO_REUSEPORT: a second server on the same port would start without an
    // error, and the kernel would split the requests between the two. SO_REUSEADDR only allows a
    // restart while old connections are still in TIME_WAIT.
    svr_.set_socket_options([](socket_t sock) { httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1); });
    svr_.set_payload_max_length(opts.max_body_bytes);
    svr_.set_read_timeout(opts.read_timeout_sec, 0);

    svr_.set_logger([this](const httplib::Request &, const httplib::Response & res) {
        std::lock_guard<std::mutex> lk(codes_mu_);
        ++codes_[res.status];
    });

    svr_.Get("/healthz", [this](const httplib::Request &, httplib::Response & res) {
        const auto g = engine_.gauges();
        res.set_content(dump({
                            {"status", "ok"},
                            {"queued", engine_.queued()},
                            {"active_slots", g.busy[0] + g.busy[1]},
                            {"kv_booked", g.kv_booked},
                            {"kv_used", g.kv_used},
                            {"kv_capacity", engine_.kv_capacity()},
                            {"cached_prefixes", g.cached_seqs},
                        }),
                        "application/json");
    });
    svr_.Get("/metrics", [this](const httplib::Request &, httplib::Response & res) {
        std::string out = engine_.metrics_text();
        prom_header(out, "fugue_http_responses_total", "counter", "HTTP responses by status code.");
        {
            std::lock_guard<std::mutex> lk(codes_mu_);
            for (const auto & [code, n] : codes_) {
                prom_sample(out, "fugue_http_responses_total", "code=\"" + std::to_string(code) + "\"", static_cast<double>(n));
            }
        }
        res.set_content(out, "text/plain; version=0.0.4");
    });
    svr_.Get("/dashboard", [](const httplib::Request &, httplib::Response & res) {
        res.set_header("Cache-Control", "no-cache");
        res.set_content(kDashboardHtml, "text/html; charset=utf-8");
    });
    // ?since=N returns only events with a larger id; without it, everything still in the log.
    svr_.Get("/dashboard/state", [this](const httplib::Request & req, httplib::Response & res) {
        const std::string since = req.get_param_value("since");
        if (since.size() > 19 || since.find_first_not_of("0123456789") != std::string::npos) {
            send_error(res, 400, "'since' must be a non-negative integer");
            return;
        }
        res.set_header("Cache-Control", "no-store");
        res.set_content(dump(state_json(engine_, model_name_, since.empty() ? 0 : std::stoull(since))), "application/json");
    });
    svr_.Get("/v1/models", [this](const httplib::Request &, httplib::Response & res) {
        json model = {{"id", model_name_}, {"object", "model"}};
        res.set_content(dump({{"object", "list"}, {"data", json::array({model})}}), "application/json");
    });
    svr_.Post("/v1/chat/completions", [this](const httplib::Request & req, httplib::Response & res) {
        handle_chat(req, res);
    });
}

bool HttpServer::bind(const std::string & host, int port) {
    return svr_.bind_to_port(host, port);
}

void HttpServer::run() {
    svr_.listen_after_bind();
}

void HttpServer::stop() {
    svr_.stop();
}

bool HttpServer::wait_idle(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(idle_mu_);
    return idle_cv_.wait_for(lk, timeout, [this] { return in_flight_ == 0; });
}

void HttpServer::handle_chat(const httplib::Request & http_req, httplib::Response & res) {
    auto                     req = std::make_shared<Request>();
    std::vector<ChatMessage> msgs;
    bool                     stream = false;
    std::string              err;

    try {
        err = parse_chat_request(json::parse(http_req.body), http_req.get_header_value("X-Priority"), msgs, *req, stream);
    } catch (const json::exception & e) {
        err = std::string("invalid request body: ") + e.what();
    }
    if (!err.empty()) {
        send_error(res, 400, err);
        return;
    }

    // Tokenize here so the engine thread spends its time only on the model.
    if (!engine_.tokenizer().encode_chat(msgs, req->sampling.json, req->prompt, err)) {
        send_error(res, 400, err);
        return;
    }
    if (static_cast<int>(req->prompt.size()) > engine_.max_prompt_tokens()) {
        send_error(res, 400, "prompt has " + std::to_string(req->prompt.size()) + " tokens, the limit is " + std::to_string(engine_.max_prompt_tokens()));
        return;
    }

    req->id = next_id_.fetch_add(1);
    switch (engine_.submit(req)) {
        case SubmitResult::kOk:
            break;
        case SubmitResult::kQueueFull:
            res.set_header("Retry-After", "1");
            send_error(res, 429, engine_.config().fifo ? "the request queue is full" : std::string("the ") + priority_name(req->priority) + " queue is full",
                       "rate_limit_error");
            return;
        case SubmitResult::kStopping:
            send_error(res, 503, "server is shutting down", "server_error");
            return;
    }

    const std::string id      = "chatcmpl-" + std::to_string(req->id);
    const int64_t     created = static_cast<int64_t>(std::time(nullptr));

    if (!stream) {
        InFlight           in_flight(*this);
        std::string        content;
        std::vector<Event> evs;
        for (;;) {
            evs.clear();
            if (!req->out.pop_all(evs, kPollInterval)) {
                if (http_req.is_connection_closed()) {
                    req->cancelled.store(true);
                    return; // the engine still holds its own reference to req
                }
                continue;
            }
            for (auto & ev : evs) {
                if (ev.kind == Event::Kind::kToken) {
                    content += ev.text;
                } else if (ev.kind == Event::Kind::kError) {
                    send_error(res, ev.status, ev.text, "server_error");
                    return;
                } else {
                    json choice = {{"index", 0}, {"message", {{"role", "assistant"}, {"content", content}}}, {"finish_reason", ev.finish_reason}};
                    json body   = {
                        {"id", id},
                        {"object", "chat.completion"},
                        {"created", created},
                        {"model", model_name_},
                        {"choices", json::array({choice})},
                        {"usage", usage_json(ev.timings)},
                        {"timings", timings_json(ev.timings)},
                    };
                    res.set_content(dump(body), "application/json");
                    return;
                }
            }
        }
    }

    // Shared by both callbacks; the count drops when httplib destroys them after the last write.
    auto in_flight = std::make_shared<InFlight>(*this);
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [req, id, created, model = model_name_, in_flight, sent_role = false](size_t, httplib::DataSink & sink) mutable {
            if (!sent_role) {
                sent_role = true;
                if (!write_sse(sink, chunk_with_delta(id, created, model, {{"role", "assistant"}, {"content", ""}}, nullptr))) {
                    return false;
                }
            }
            std::vector<Event> evs;
            if (!req->out.pop_all(evs, kPollInterval)) {
                return true; // nothing yet; httplib checks that the peer is alive, then calls again
            }
            for (auto & ev : evs) {
                if (ev.kind == Event::Kind::kToken) {
                    if (!write_sse(sink, chunk_with_delta(id, created, model, {{"content", ev.text}}, nullptr))) {
                        return false;
                    }
                    continue;
                }
                if (ev.kind == Event::Kind::kError) {
                    write_sse(sink, {{"error", {{"message", ev.text}, {"type", "server_error"}}}});
                    sink.done();
                    return true;
                }
                json last       = chunk_with_delta(id, created, model, json::object(), ev.finish_reason);
                last["usage"]   = usage_json(ev.timings);
                last["timings"] = timings_json(ev.timings);
                static const std::string kDone = "data: [DONE]\n\n";
                if (write_sse(sink, last)) {
                    sink.write(kDone.data(), kDone.size());
                }
                sink.done();
                return true;
            }
            return true;
        },
        [req, in_flight](bool success) {
            // false: the client left or the server is stopping before the stream ended
            if (!success) {
                req->cancelled.store(true);
            }
        });
}

} // namespace fugue
