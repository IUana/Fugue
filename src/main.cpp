#include "engine.h"
#include "http_server.h"
#include "llama_handles.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

volatile std::sig_atomic_t g_signal = 0;

void on_signal(int sig) {
    g_signal = sig;
}

struct Args {
    fugue::EngineConfig engine;
    std::string           host    = "127.0.0.1";
    int                   port    = 8080;
    bool                  verbose = false;
};

void print_usage(const char * prog) {
    std::fprintf(stderr,
                 "usage: %s -m MODEL.gguf [options]\n"
                 "  -m, --model PATH      GGUF model file (required)\n"
                 "  -c, --ctx N           KV cache size in tokens (default 4096)\n"
                 "  -b, --batch N         max tokens per decode call (default 512)\n"
                 "  -t, --threads N       CPU threads, 0 = llama.cpp default (default 0)\n"
                 "  -ngl N                layers to offload to GPU, -1 = all, needs a GPU build (default 0)\n"
                 "  --slots N             sequences decoded together (default 4)\n"
                 "  --reserved N          slots kept free of background requests (default 1, 0 with one slot)\n"
                 "  --prefill-chunk N     max prompt tokens per step (default 256)\n"
                 "  --bg-share N          percent of generated tokens background still gets while interactive requests\n"
                 "                        take every slot, 0 = none, it can starve (default 10, max 50)\n"
                 "  --fifo                ignore priorities and run requests in submit order\n"
                 "  --kv-split            give each slot n_ctx/slots cells instead of one shared pool\n"
                 "  --no-prefix-cache     drop the KV of ended requests instead of reusing matching prefixes\n"
                 "  --cache-seqs N        extra sequences that only hold cached prefixes (default = slots, 0 with --kv-split)\n"
                 "  --preempt             a waiting interactive request may evict a running background one\n"
                 "  --kv-alloc MODE       conservative: book prompt + max_tokens at admission (default)\n"
                 "                        optimistic: book prompt + --kv-chunk, grow on demand, preempt when full\n"
                 "  --kv-chunk N          cells added per optimistic growth (default 64)\n"
                 "  --queue N             max queued requests before 429 (default 64)\n"
                 "  --host HOST           listen address (default 127.0.0.1)\n"
                 "  --port PORT           listen port (default 8080)\n"
                 "  -v, --verbose         print llama.cpp info logs\n",
                 prog);
}

// std::stoi accepts trailing junk and std::stoul wraps "-1" to a huge value, so parse strictly.
int parse_int(const std::string & key, const std::string & s, int lo, int hi) {
    size_t    used = 0;
    long long v    = 0;
    try {
        v = std::stoll(s, &used);
    } catch (const std::exception &) {
        used = 0;
    }
    if (used != s.size() || used == 0 || v < lo || v > hi) {
        throw std::invalid_argument(key + " expects an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "], got '" + s + "'");
    }
    return static_cast<int>(v);
}

bool parse_args(int argc, char ** argv, Args & a) {
    auto & e            = a.engine;
    bool   reserved_set = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string k     = argv[i];
            auto              value = [&]() -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for " + k);
                }
                return argv[++i];
            };
            if (k == "-m" || k == "--model") {
                e.model_path = value();
            } else if (k == "-c" || k == "--ctx") {
                e.n_ctx = parse_int(k, value(), 256, 1 << 20);
            } else if (k == "-b" || k == "--batch") {
                e.n_batch = parse_int(k, value(), 1, 1 << 16);
            } else if (k == "-t" || k == "--threads") {
                e.n_threads = parse_int(k, value(), 0, 1024);
            } else if (k == "-ngl") {
                e.n_gpu_layers = parse_int(k, value(), -1, 10000);
            } else if (k == "--slots") {
                e.n_slots = parse_int(k, value(), 1, 64);
            } else if (k == "--reserved") {
                e.n_reserved = parse_int(k, value(), 0, 63);
                reserved_set = true;
            } else if (k == "--prefill-chunk") {
                e.prefill_chunk = parse_int(k, value(), 1, 1 << 16);
            } else if (k == "--bg-share") {
                e.bg_share = parse_int(k, value(), 0, 50);
            } else if (k == "--fifo") {
                e.fifo = true;
            } else if (k == "--aging-ms") {
                throw std::invalid_argument("--aging-ms was removed: use --bg-share N, or --fifo instead of --aging-ms 0");
            } else if (k == "--kv-split") {
                e.kv_unified = false;
            } else if (k == "--no-prefix-cache") {
                e.prefix_cache = false;
            } else if (k == "--cache-seqs") {
                e.cache_seqs = parse_int(k, value(), 0, 128);
            } else if (k == "--preempt") {
                e.preempt = true;
            } else if (k == "--kv-alloc") {
                const std::string mode = value();
                if (mode == "conservative") {
                    e.kv_alloc = fugue::KvAlloc::kConservative;
                } else if (mode == "optimistic") {
                    e.kv_alloc = fugue::KvAlloc::kOptimistic;
                } else {
                    throw std::invalid_argument("--kv-alloc expects conservative or optimistic, got '" + mode + "'");
                }
            } else if (k == "--kv-chunk") {
                e.kv_chunk = parse_int(k, value(), 1, 1 << 16);
            } else if (k == "--queue") {
                e.queue_capacity = static_cast<size_t>(parse_int(k, value(), 1, 4096));
            } else if (k == "--host") {
                a.host = value();
            } else if (k == "--port") {
                a.port = parse_int(k, value(), 1, 65535);
            } else if (k == "-v" || k == "--verbose") {
                a.verbose = true;
            } else {
                throw std::invalid_argument("unknown option " + k);
            }
        }
        if (e.model_path.empty()) {
            throw std::invalid_argument("-m is required");
        }
        if (!reserved_set) {
            e.n_reserved = std::min(e.n_reserved, e.n_slots - 1);
        }
        if (e.n_reserved >= e.n_slots) {
            throw std::invalid_argument("--reserved must be smaller than --slots");
        }
        if (e.n_batch < e.n_slots) {
            throw std::invalid_argument("--batch must be at least --slots");
        }
        if (e.fifo && e.preempt) {
            throw std::invalid_argument("--preempt needs priorities, drop --fifo");
        }
        if (!e.kv_unified && e.kv_alloc == fugue::KvAlloc::kOptimistic) {
            throw std::invalid_argument("--kv-alloc optimistic needs the shared KV pool, drop --kv-split");
        }
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return false;
    }
    return true;
}

void quiet_llama_logs() {
    llama_log_set(
        [](ggml_log_level level, const char * text, void *) {
            // CONT lines continue the previous message, so they inherit its level
            thread_local ggml_log_level last = GGML_LOG_LEVEL_NONE;
            if (level != GGML_LOG_LEVEL_CONT) {
                last = level;
            }
            if (last == GGML_LOG_LEVEL_WARN || last == GGML_LOG_LEVEL_ERROR) {
                std::fputs(text, stderr);
            }
        },
        nullptr);
}

} // namespace

int main(int argc, char ** argv) {
    Args args;
    if (!parse_args(argc, argv, args)) {
        print_usage(argv[0]);
        return 1;
    }
    if (!args.verbose) {
        quiet_llama_logs();
    }

    fugue::HttpOptions http_opts;
    http_opts.max_threads       = static_cast<size_t>(args.engine.n_slots) + args.engine.queue_capacity + 32;
    http_opts.max_pending_conns = http_opts.max_threads; // a burst waits briefly for a worker and gets 429, not a reset

    fugue::BackendGuard backend;
    try {
        fugue::Engine     engine(args.engine);
        fugue::HttpServer server(engine, std::filesystem::path(args.engine.model_path).stem().string(), http_opts);
        if (!server.bind(args.host, args.port)) {
            std::fprintf(stderr, "fugue: cannot bind %s:%d\n", args.host.c_str(), args.port);
            return 1;
        }

        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);

        engine.start();
        std::thread http([&server] { server.run(); });
        const auto & e = args.engine;
        std::fprintf(stderr, "fugue: listening on http://%s:%d (slots=%d, seqs=%d, kv=%d %s %s, prefix cache %s, preempt %s, max prompt=%d)\n",
                     args.host.c_str(), args.port, e.n_slots, engine.n_seqs(), engine.kv_capacity(), e.kv_unified ? "shared" : "split",
                     e.kv_alloc == fugue::KvAlloc::kOptimistic ? "optimistic" : "conservative", e.prefix_cache ? "on" : "off",
                     e.preempt ? "on" : "off", engine.max_prompt_tokens());

        while (g_signal == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        // Order matters: the engine first gives every request a final event, then the server
        // lets handlers write it, and only then closes sockets.
        std::fprintf(stderr, "fugue: shutting down\n");
        engine.stop();
        if (!server.wait_idle(std::chrono::seconds(3))) {
            std::fprintf(stderr, "fugue: some responses did not finish in time\n");
        }
        server.stop();
        http.join();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fugue: %s\n", e.what());
        return 1;
    }
    return 0;
}
