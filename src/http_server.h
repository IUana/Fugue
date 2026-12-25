#pragma once

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>

namespace fugue {

class Engine;
struct EngineConfig;

struct HttpOptions {
    // cpp-httplib is a blocking thread pool: every open connection, queued requests included,
    // holds one worker. With too few of them, 429 and /healthz never get a worker under load,
    // so take the limits from for_engine().
    size_t max_threads       = 96;
    size_t max_pending_conns = 96;      // accepted connections waiting for a worker; beyond this they are closed
    size_t max_body_bytes    = 8 << 20; // 8 MiB
    int    read_timeout_sec  = 5;

    static HttpOptions for_engine(const EngineConfig & cfg);
};

// OpenAI-compatible HTTP front end.
class HttpServer {
public:
    HttpServer(Engine & engine, std::string model_name, const HttpOptions & opts);

    bool bind(const std::string & host, int port);
    void run(); // blocks until stop()
    void stop();

    // Waits until every accepted chat request has written its last byte. False on timeout.
    bool wait_idle(std::chrono::milliseconds timeout);

private:
    // Counts a chat request from submit until its response is fully written.
    class InFlight {
    public:
        explicit InFlight(HttpServer & srv);
        ~InFlight();
        InFlight(const InFlight &)             = delete;
        InFlight & operator=(const InFlight &) = delete;

    private:
        HttpServer & srv_;
    };

    void handle_chat(const httplib::Request & http_req, httplib::Response & res);

    Engine &              engine_;
    std::string           model_name_;
    httplib::Server       svr_;
    std::atomic<uint64_t> next_id_{1};

    std::mutex              idle_mu_;
    std::condition_variable idle_cv_;
    int                     in_flight_ = 0;

    std::mutex              codes_mu_;
    std::map<int, uint64_t> codes_; // responses by HTTP status, for /metrics
};

} // namespace fugue
