#include "engine.h"

#include "utf8.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <tuple>

namespace fugue {

namespace {

constexpr const char * kReasons[] = {"stop", "length", "cancelled", "error"};
constexpr int          kError     = 3;

// Copied from llama.cpp grammars/json.gbnf.
constexpr const char * kJsonGrammar = R"(root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws

object ::=
  "{" ws (
            string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws

array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? "]" ws

string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4})
  )* "\"" ws

number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws

ws ::= | " " | "\n" [ \t]{0,20}
)";

const std::vector<double> kLatencyBounds = {0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30};
const std::vector<double> kItlBounds     = {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2.5};

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

size_t prio_idx(Priority p) {
    return p == Priority::kInteractive ? 0 : 1;
}

int reason_idx(const char * reason) {
    for (int i = 0; i < 4; ++i) {
        if (std::strcmp(reason, kReasons[i]) == 0) {
            return i;
        }
    }
    return kError;
}

SamplerPtr make_sampler(const SamplingParams & sp) {
    SamplerPtr smpl(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (sp.temperature <= 0.0f) {
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_min_p(sp.min_p, 1));
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_temp(sp.temperature));
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(sp.seed));
    }
    return smpl;
}

int common_prefix(const std::vector<llama_token> & cached, const Request & r) {
    const int n = std::min(static_cast<int>(cached.size()), r.n_input());
    int       i = 0;
    while (i < n && cached[static_cast<size_t>(i)] == r.token_at(i)) {
        ++i;
    }
    return i;
}

} // namespace

Engine::Stats::Stats()
    : step_seconds({0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2}),
      batch_tokens({1, 2, 4, 8, 16, 32, 64, 128, 256, 512}),
      queue_seconds{{Histogram(kLatencyBounds), Histogram(kLatencyBounds)}},
      ttft_seconds{{Histogram(kLatencyBounds), Histogram(kLatencyBounds)}},
      itl_seconds{{Histogram(kItlBounds), Histogram(kItlBounds)}} {}

Engine::Engine(EngineConfig cfg)
    : cfg_(std::move(cfg)),
      share_(cfg_.fifo ? 0 : cfg_.bg_share),
      queue_(cfg_.queue_capacity, cfg_.fifo) {
    if (!cfg_.kv_unified && cfg_.kv_alloc == KvAlloc::kOptimistic) {
        throw std::runtime_error("optimistic KV allocation needs the shared KV pool");
    }
    // In a split pool every sequence has its own n_ctx / n_seq cells, so extra cache sequences would shrink the slots.
    const int n_cache = (cfg_.prefix_cache && cfg_.kv_unified) ? (cfg_.cache_seqs < 0 ? cfg_.n_slots : cfg_.cache_seqs) : 0;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers       = cfg_.n_gpu_layers;
    model_.reset(llama_model_load_from_file(cfg_.model_path.c_str(), mp));
    if (!model_) {
        throw std::runtime_error("failed to load model: " + cfg_.model_path);
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                = static_cast<uint32_t>(cfg_.n_ctx);
    cp.n_batch              = static_cast<uint32_t>(cfg_.n_batch);
    cp.n_seq_max            = static_cast<uint32_t>(cfg_.n_slots + n_cache);
    cp.kv_unified           = cfg_.kv_unified;
    if (cfg_.n_threads > 0) {
        cp.n_threads       = cfg_.n_threads;
        cp.n_threads_batch = cfg_.n_threads;
    }
    ctx_.reset(llama_init_from_model(model_.get(), cp));
    if (!ctx_) {
        throw std::runtime_error("failed to create llama_context");
    }
    batch_.reset(llama_batch_ext_init(ctx_.get()));
    if (!batch_) {
        throw std::runtime_error("failed to create llama_batch_ext");
    }

    tokenizer_ = std::make_unique<Tokenizer>(model_.get());
    n_ctx_     = static_cast<int>(llama_n_ctx(ctx_.get()));
    n_ctx_seq_ = static_cast<int>(llama_n_ctx_seq(ctx_.get()));
    n_batch_   = static_cast<int>(llama_n_batch(ctx_.get()));
    n_vocab_   = llama_vocab_n_tokens(llama_model_get_vocab(model_.get()));
    if (n_batch_ < cfg_.n_slots) {
        throw std::runtime_error("n_batch must be at least n_slots");
    }

    slots_.resize(static_cast<size_t>(cfg_.n_slots));
    seqs_.resize(static_cast<size_t>(cfg_.n_slots + n_cache));
    publish(); // so the dashboard shows the empty slots before the first request
}

Engine::~Engine() {
    stop();
}

void Engine::start() {
    thread_ = std::thread([this] { loop(); });
}

void Engine::stop() {
    if (stopping_.exchange(true)) {
        return;
    }
    queue_.close();
    if (thread_.joinable()) {
        thread_.join();
    }
    for (auto & req : queue_.drain()) {
        if (req->gen.started) {
            end_request(*req, "cancelled"); // preempted: the client already has part of the answer
        } else {
            req->out.push(Event::error("server is shutting down", 503));
        }
    }
}

SubmitResult Engine::submit(std::shared_ptr<Request> req) {
    if (stopping_.load()) {
        return SubmitResult::kStopping;
    }
    req->t_submit   = Clock::now();
    const size_t pi = prio_idx(req->priority);
    switch (queue_.try_push(std::move(req))) {
        case RequestQueue::PushResult::kOk:
            return SubmitResult::kOk;
        case RequestQueue::PushResult::kFull: {
            std::lock_guard<std::mutex> lk(stats_mu_);
            ++stats_.rejected[pi];
            return SubmitResult::kQueueFull;
        }
        case RequestQueue::PushResult::kClosed:
            break;
    }
    return SubmitResult::kStopping;
}

void Engine::loop() {
    for (;;) {
        // With no busy slot the queue head always fits once cached prefixes are evicted, so admit() cannot spin here.
        if (n_busy_ == 0 && !queue_.wait_nonempty()) {
            break;
        }
        if (stopping_.load()) {
            break;
        }
        admit();
        publish(); // a step can take long, so show admissions and preemptions before it runs
        step();
        if (queue_.size(Priority::kBackground) == 0 &&
            std::none_of(slots_.begin(), slots_.end(), [](const Slot & s) { return s.busy() && s.req->priority == Priority::kBackground; })) {
            share_.reset();
        }
        publish();
    }
    for (auto & s : slots_) {
        if (s.busy()) {
            finish(s, "cancelled");
        }
    }
    publish();
}

bool Engine::should_stop(const Request & req) const {
    return req.cancelled.load(std::memory_order_relaxed) || stopping_.load(std::memory_order_relaxed);
}

int Engine::full_need(const Request & r) const {
    const int n_prompt = static_cast<int>(r.prompt.size());
    const int max_new  = r.gen.started ? r.gen.max_new : std::min(r.max_tokens, n_ctx_seq_ - n_prompt);
    return n_prompt + max_new;
}

int Engine::kv_booked() const {
    int n = 0;
    for (const auto & s : slots_) {
        n += s.busy() ? s.booked : 0;
    }
    for (const auto & q : seqs_) {
        n += q.owned ? 0 : static_cast<int>(q.tokens.size());
    }
    return n;
}

// An unowned sequence to write into: an empty one, else the least recently used.
int Engine::pick_free_seq(llama_seq_id exclude) const {
    int best = -1;
    for (size_t i = 0; i < seqs_.size(); ++i) {
        const Seq & q = seqs_[i];
        if (q.owned || static_cast<llama_seq_id>(i) == exclude) {
            continue;
        }
        if (q.tokens.empty()) {
            return static_cast<int>(i);
        }
        if (best < 0 || q.last_used < seqs_[static_cast<size_t>(best)].last_used) {
            best = static_cast<int>(i);
        }
    }
    return best;
}

bool Engine::evict_lru(llama_seq_id keep) {
    int victim = -1;
    for (size_t i = 0; i < seqs_.size(); ++i) {
        const Seq & q = seqs_[i];
        if (q.owned || q.tokens.empty() || static_cast<llama_seq_id>(i) == keep) {
            continue;
        }
        if (victim < 0 || q.last_used < seqs_[static_cast<size_t>(victim)].last_used) {
            victim = static_cast<int>(i);
        }
    }
    if (victim < 0) {
        return false;
    }
    drop_cached(victim);
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.evictions;
    return true;
}

// seq_clear for a cached prefix that has to make room; the dashboard shows it.
void Engine::drop_cached(llama_seq_id id) {
    const Seq & q = seqs_[static_cast<size_t>(id)];
    if (!q.tokens.empty()) {
        EngineEvent ev;
        ev.kind   = EngineEvent::Kind::kEvict;
        ev.req    = q.last_req;
        ev.seq    = id;
        ev.tokens = static_cast<int>(q.tokens.size());
        record(ev);
    }
    seq_clear(id);
}

void Engine::seq_clear(llama_seq_id id) {
    llama_memory_seq_rm(llama_get_memory(ctx_.get()), id, -1, -1);
    seqs_[static_cast<size_t>(id)].tokens.clear();
    seqs_[static_cast<size_t>(id)].last_req = 0;
}

// Keeps the first n tokens. Returns false if it had to drop the whole sequence instead.
bool Engine::seq_trim(llama_seq_id id, int n) {
    Seq & q = seqs_[static_cast<size_t>(id)];
    if (n >= static_cast<int>(q.tokens.size())) {
        return true;
    }
    if (n <= 0 || !llama_memory_seq_rm(llama_get_memory(ctx_.get()), id, n, -1)) {
        seq_clear(id);
        return n <= 0;
    }
    q.tokens.resize(static_cast<size_t>(n));
    return true;
}

RequestQueue::Background Engine::background_rule() const {
    int n_bg = 0;
    for (const auto & s : slots_) {
        n_bg += s.busy() && s.req->priority == Priority::kBackground ? 1 : 0;
    }
    if (n_bg >= cfg_.n_slots - cfg_.n_reserved) {
        return RequestQueue::Background::kBlocked;
    }
    // One running background request is enough for its turn.
    return share_.turn() && n_bg == 0 ? RequestQueue::Background::kFirst : RequestQueue::Background::kYields;
}

const Engine::Slot * Engine::protected_background() const {
    const Slot * first = nullptr;
    if (share_.turn()) {
        for (const auto & s : slots_) {
            if (s.busy() && s.req->priority == Priority::kBackground && (!first || s.req->t_submit < first->req->t_submit)) {
                first = &s;
            }
        }
    }
    return first;
}

void Engine::admit() {
    for (;;) {
        const auto free_slot = std::find_if(slots_.begin(), slots_.end(), [](const Slot & s) { return !s.busy(); });
        const auto bg        = background_rule();

        // A cancelled head leaves even without a free slot; any other head needs a slot and room in the KV pool.
        Plan p;
        auto req = queue_.pop_next(bg, [&](const Request & r) {
            if (free_slot == slots_.end()) {
                return false;
            }
            p = plan(r);
            return p.fits;
        });
        if (!req) {
            if (try_preempt(bg)) {
                continue;
            }
            return;
        }
        if (req->cancelled.load()) {
            end_request(*req, "cancelled");
            continue;
        }
        start_slot(*free_slot, std::move(req), p);
    }
}

Engine::Plan Engine::plan(const Request & r) const {
    Plan      p;
    const int n_input = r.n_input();
    const int full    = full_need(r);
    p.booked          = cfg_.kv_alloc == KvAlloc::kOptimistic ? std::min(full, n_input + cfg_.kv_chunk) : full;

    int best = 0;
    if (cfg_.prefix_cache) {
        for (size_t i = 0; i < seqs_.size(); ++i) {
            const Seq & q = seqs_[i];
            if (q.owned && !cfg_.kv_unified) {
                continue; // a split pool can only copy whole sequences between streams
            }
            const int n = common_prefix(q.tokens, r);
            // on a tie prefer a sequence nobody owns: it is taken over instead of shared
            if (n > best || (n == best && n > 0 && !q.owned && seqs_[static_cast<size_t>(p.src)].owned)) {
                best  = n;
                p.src = static_cast<llama_seq_id>(i);
            }
        }
    }
    // the last input token is always decoded again, its logits give the next token
    p.n_reuse = std::min(best, n_input - 1);
    if (p.n_reuse <= 0) {
        p.n_reuse = 0;
        p.src     = -1;
    }

    // Taking over a cached sequence drops its tokens after the match; sharing its prefix into
    // another free sequence (no copy in a shared pool) drops what that one holds instead.
    // Pick whichever loses fewer cached tokens.
    p.target = pick_free_seq(-1);
    if (p.src >= 0 && !seqs_[static_cast<size_t>(p.src)].owned) {
        const int lose_takeover = static_cast<int>(seqs_[static_cast<size_t>(p.src)].tokens.size()) - p.n_reuse;
        const int alt           = cfg_.kv_unified ? pick_free_seq(p.src) : -1;
        const bool share        = alt >= 0 && static_cast<int>(seqs_[static_cast<size_t>(alt)].tokens.size()) < lose_takeover;
        p.target                = share ? alt : p.src;
    }
    if (!cfg_.kv_unified) {
        p.fits = true; // each sequence has its own n_ctx_seq cells and the request is never longer
        return p;
    }

    // Booked cells after admission, if every other cached prefix were evicted.
    int after = kv_booked() - static_cast<int>(seqs_[static_cast<size_t>(p.target)].tokens.size()) + p.booked;
    for (size_t i = 0; i < seqs_.size(); ++i) {
        if (!seqs_[i].owned && static_cast<llama_seq_id>(i) != p.target) {
            after -= static_cast<int>(seqs_[i].tokens.size());
        }
    }
    p.fits = after <= n_ctx_;
    return p;
}

void Engine::start_slot(Slot & s, std::shared_ptr<Request> req, const Plan & p) {
    auto &     g        = req->gen;
    const auto now      = Clock::now();
    const bool first    = !g.started;
    const int  n_prompt = static_cast<int>(req->prompt.size());
    if (first) {
        g.started = true;
        g.max_new = std::min(req->max_tokens, n_ctx_seq_ - n_prompt);
        g.smpl    = make_sampler(req->sampling);
        if (req->sampling.json) {
            g.grammar.reset(llama_sampler_init_grammar(llama_model_get_vocab(model_.get()), kJsonGrammar, "root"));
        }
        g.t_admit          = now;
        g.tm.prompt_tokens = n_prompt;
        g.tm.queue_ms      = ms_between(req->t_submit, now);
    }
    if (req->sampling.json && !g.grammar) {
        req->out.push(Event::error("failed to build the JSON grammar"));
        count_finished(req->priority, kError);
        return;
    }

    int   n_reuse = p.n_reuse;
    Seq & t       = seqs_[static_cast<size_t>(p.target)];
    if (p.target == p.src) {
        if (!seq_trim(p.target, n_reuse)) {
            n_reuse = 0;
        }
    } else {
        drop_cached(p.target); // with every sequence in use, this can hit the parked KV of a preempted request
        if (n_reuse > 0) {
            // same KV stream: the cells get one more owner, no data is copied
            llama_memory_seq_cp(llama_get_memory(ctx_.get()), p.src, p.target, 0, n_reuse);
            const auto & src = seqs_[static_cast<size_t>(p.src)].tokens;
            t.tokens.assign(src.begin(), src.begin() + n_reuse);
        }
    }
    t.owned     = true;
    t.last_used = now;
    t.last_req  = req->id;

    const Priority prio  = req->priority;
    const int      redo  = first ? 0 : std::max(0, g.n_kv_at_preempt - n_reuse);
    g.tm.recomputed_tokens += redo;
    if (first) {
        g.tm.cached_tokens = n_reuse;
    }

    s.req     = std::move(req);
    s.seq     = p.target;
    s.booked  = p.booked;
    s.i_batch = -1;
    s.t_admit = now;
    ++n_busy_;

    EngineEvent ev;
    ev.kind     = first ? EngineEvent::Kind::kAdmit : EngineEvent::Kind::kResume;
    ev.t        = now;
    ev.req      = s.req->id;
    ev.priority = prio;
    ev.slot     = slot_index(s);
    ev.seq      = s.seq;
    ev.tokens   = n_reuse;
    ev.redo     = redo;
    ev.ms       = first ? g.tm.queue_ms : 0;
    record(ev);

    if (cfg_.kv_unified) {
        while (kv_booked() > n_ctx_ && evict_lru(p.target)) {
        }
    }

    std::lock_guard<std::mutex> lk(stats_mu_);
    if (first) {
        stats_.prompt_tokens += static_cast<uint64_t>(n_prompt);
        stats_.cached_tokens += static_cast<uint64_t>(n_reuse);
        stats_.queue_seconds[prio_idx(prio)].observe(g.tm.queue_ms / 1000.0);
    }
    stats_.recomputed_tokens += static_cast<uint64_t>(redo);
}

bool Engine::try_preempt(RequestQueue::Background bg) {
    if (!cfg_.preempt || cfg_.fifo) {
        return false;
    }
    const auto head = queue_.peek_next(bg);
    if (!head || head->cancelled.load() || head->priority != Priority::kInteractive) {
        return false;
    }
    // Any running background request may be evicted, except the one that uses up the background turn.
    const Slot * keep     = protected_background();
    const auto   eligible = [&](const Slot & s) { return s.busy() && s.req->priority == Priority::kBackground && &s != keep; };

    // Do not evict anything if even evicting every eligible request leaves too little KV.
    if (cfg_.kv_unified) {
        int floor = cfg_.kv_alloc == KvAlloc::kOptimistic ? std::min(full_need(*head), head->n_input() + cfg_.kv_chunk) : full_need(*head);
        for (const auto & s : slots_) {
            floor += (s.busy() && !eligible(s)) ? s.booked : 0;
        }
        if (floor > n_ctx_) {
            return false;
        }
    }

    Slot * victim = nullptr;
    for (auto & s : slots_) {
        if (eligible(s) && (!victim || s.req->t_submit > victim->req->t_submit)) {
            victim = &s;
        }
    }
    if (!victim) {
        return false;
    }
    preempt(*victim, head->id);
    return true;
}

void Engine::preempt(Slot & s, uint64_t by) {
    auto   req = std::move(s.req);
    auto & g   = req->gen;
    Seq &  q   = seqs_[static_cast<size_t>(s.seq)];

    g.n_kv_at_preempt = static_cast<int>(q.tokens.size());
    ++g.tm.preemptions;
    // The KV stays as a cached prefix. If nothing evicts it before the request comes back,
    // resuming costs one decode step instead of a full prefill.
    q.owned     = false;
    q.last_used = Clock::now();

    EngineEvent ev;
    ev.kind     = EngineEvent::Kind::kPreempt;
    ev.req      = req->id;
    ev.priority = req->priority;
    ev.slot     = slot_index(s);
    ev.seq      = s.seq;
    ev.tokens   = g.n_kv_at_preempt;
    ev.by       = by;
    record(ev);

    if (!cfg_.prefix_cache) {
        seq_clear(s.seq);
    }
    s.seq     = -1;
    s.booked  = 0;
    s.i_batch = -1;
    --n_busy_;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        ++stats_.preemptions;
    }
    if (!queue_.requeue(req)) {
        end_request(*req, "cancelled"); // the queue closed during shutdown
    }
}

// Optimistic allocation: give each decoding slot a cell for its next token. The background
// request that uses up a background turn is served first, then the others in queue order. When
// the pool is full, cached prefixes go first, then the last running request in that order is
// preempted (possibly the one that asked). The first one is never preempted, and the order only
// changes after a number of generated tokens, so the engine always moves forward.
void Engine::grow_kv() {
    std::vector<Slot *> order;
    for (auto & s : slots_) {
        if (s.busy()) {
            order.push_back(&s);
        }
    }
    const Slot * keep = protected_background();
    const auto   rank = [&](const Slot * s) { return s == keep || cfg_.fifo ? 0 : s->req->priority == Priority::kInteractive ? 1 : 2; };
    std::sort(order.begin(), order.end(), [&](const Slot * a, const Slot * b) {
        return std::make_tuple(rank(a), a->req->t_submit, a->t_admit) < std::make_tuple(rank(b), b->req->t_submit, b->t_admit);
    });

    for (Slot * s : order) {
        if (!s->busy() || s->req->n_input() <= s->booked) {
            continue;
        }
        const int grow = std::min(cfg_.kv_chunk, full_need(*s->req) - s->booked);
        while (s->busy() && kv_booked() + grow > n_ctx_) {
            if (evict_lru()) {
                continue;
            }
            Slot * victim = nullptr;
            for (Slot * o : order) {
                victim = o->busy() ? o : victim;
            }
            preempt(*victim, s->req->id);
        }
        if (s->busy()) {
            s->booked += grow;
            std::lock_guard<std::mutex> lk(stats_mu_);
            ++stats_.kv_grows;
        }
    }
}

void Engine::step() {
    for (auto & s : slots_) {
        if (s.busy() && should_stop(*s.req)) {
            finish(s, "cancelled");
        }
    }
    if (cfg_.kv_alloc == KvAlloc::kOptimistic) {
        grow_kv();
    }

    llama_batch_ext * batch = batch_.get();
    llama_batch_ext_clear(batch);
    std::vector<Slot *> in_batch;
    int                 n_tokens = 0;

    // Adds input token i of slot s. The last input token asks for logits.
    auto add = [&](Slot & s, int i) {
        const llama_token tok = s.req->token_at(i);
        const llama_pos   pos = i;
        const int32_t     idx = llama_batch_ext_add_token(batch, s.seq, tok);
        if (idx < 0) {
            return false;
        }
        llama_batch_ext_set_pos(batch, idx, &pos);
        if (i == s.req->n_input() - 1) {
            llama_batch_ext_set_output_logits(batch, idx, true);
            s.i_batch = idx;
        }
        seqs_[static_cast<size_t>(s.seq)].tokens.push_back(tok);
        ++n_tokens;
        return true;
    };

    // 1. one decode token for every slot that has only its last sampled token left
    std::vector<Slot *> prefill;
    for (auto & s : slots_) {
        s.i_batch = -1;
        if (!s.busy()) {
            continue;
        }
        const int n_past = static_cast<int>(seqs_[static_cast<size_t>(s.seq)].tokens.size());
        if (s.req->n_input() - n_past > 1) {
            prefill.push_back(&s);
            continue;
        }
        if (!add(s, n_past)) {
            fail(s, "batch is full");
            continue;
        }
        if (s.req->gen.t_first != Clock::time_point{}) {
            ++s.req->gen.tm.decode_steps;
        }
        in_batch.push_back(&s);
    }

    // 2. input chunks in the space left, interactive first, then by admission time
    std::sort(prefill.begin(), prefill.end(), [](const Slot * a, const Slot * b) {
        if (a->req->priority != b->req->priority) {
            return a->req->priority == Priority::kInteractive;
        }
        return a->t_admit < b->t_admit;
    });

    // The budget is per step, not per slot: it caps how long running slots wait for this step.
    int budget = std::min(cfg_.prefill_chunk, n_batch_ - n_tokens);
    for (Slot * s : prefill) {
        if (budget <= 0) {
            break;
        }
        const int n_past = static_cast<int>(seqs_[static_cast<size_t>(s->seq)].tokens.size());
        const int end    = n_past + std::min(budget, s->req->n_input() - n_past);
        for (int i = n_past; i < end && add(*s, i); ++i) {
            --budget;
        }
        in_batch.push_back(s);
    }

    if (n_tokens == 0) {
        return;
    }

    const auto t0  = Clock::now();
    const int  ret = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch);
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.step_seconds.observe(ms_between(t0, Clock::now()) / 1000.0);
        stats_.batch_tokens.observe(n_tokens);
    }
    if (ret != 0) {
        const std::string msg = "llama_process failed with code " + std::to_string(ret);
        for (Slot * s : in_batch) {
            if (s->busy()) {
                fail(*s, msg);
            }
        }
        return;
    }

    for (auto & s : slots_) {
        if (s.busy() && s.i_batch >= 0) {
            sample(s);
        }
    }
}

llama_token Engine::sample_token(Slot & s) {
    auto &            g   = s.req->gen;
    const llama_token tok = llama_sampler_sample(g.smpl.get(), ctx_.get(), s.i_batch);
    if (!g.grammar) {
        return tok;
    }

    // Fast path: the grammar usually allows the sampled token, so check only that one.
    llama_token_data       one = {tok, 1.0f, 0.0f};
    llama_token_data_array arr = {&one, 1, -1, false};
    llama_sampler_apply(g.grammar.get(), &arr);
    if (!(std::isinf(one.logit) && one.logit < 0)) {
        llama_sampler_accept(g.grammar.get(), tok);
        return tok;
    }

    // Slow path: mask the whole vocabulary, then sample again. The chain already accepted tok,
    // which is harmless: none of its samplers keeps per-token state.
    const float *                 logits = llama_get_logits_ith(ctx_.get(), s.i_batch);
    std::vector<llama_token_data> cur(static_cast<size_t>(n_vocab_));
    for (llama_token i = 0; i < n_vocab_; ++i) {
        cur[static_cast<size_t>(i)] = {i, logits[i], 0.0f};
    }
    arr = {cur.data(), cur.size(), -1, false};
    llama_sampler_apply(g.grammar.get(), &arr);
    llama_sampler_apply(g.smpl.get(), &arr);
    const llama_token fixed = arr.data[arr.selected].id;
    llama_sampler_accept(g.grammar.get(), fixed);
    return fixed;
}

void Engine::sample(Slot & s) {
    auto &            g   = s.req->gen;
    const llama_token tok = sample_token(s);
    const auto        now = Clock::now();
    const bool        eog = tokenizer_->is_eog(tok);
    const size_t      pi  = prio_idx(s.req->priority);

    if (g.t_first == Clock::time_point{}) {
        g.t_first       = now;
        g.tm.prefill_ms = ms_between(g.t_admit, now);
        g.tm.ttft_ms    = ms_between(s.req->t_submit, now);
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.ttft_seconds[pi].observe(g.tm.ttft_ms / 1000.0);
        }
        EngineEvent ev;
        ev.kind     = EngineEvent::Kind::kFirstToken;
        ev.t        = now;
        ev.req      = s.req->id;
        ev.priority = s.req->priority;
        ev.slot     = slot_index(s);
        ev.seq      = s.seq;
        ev.ms       = g.tm.ttft_ms;
        record(ev);
    } else if (!eog) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.itl_seconds[pi].observe(ms_between(g.t_last_token, now) / 1000.0);
    }
    g.t_last_token = now;

    if (eog) {
        finish(s, "stop");
        return;
    }
    g.generated.push_back(tok);
    share_.on_token(s.req->priority);
    g.tm.completion_tokens = static_cast<int>(g.generated.size());
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        ++stats_.tokens_out[pi];
    }

    g.pending_utf8 += tokenizer_->piece(tok);
    const size_t n_ok = utf8_complete_prefix(g.pending_utf8);
    if (n_ok > 0) {
        s.req->out.push(Event::token(g.pending_utf8.substr(0, n_ok)));
        g.pending_utf8.erase(0, n_ok);
    }

    if (g.tm.completion_tokens >= g.max_new) {
        finish(s, "length");
    }
}

void Engine::finish(Slot & s, const char * reason) {
    end_request(*s.req, reason, slot_index(s));
    release(s, cfg_.prefix_cache);
}

void Engine::fail(Slot & s, const std::string & msg) {
    s.req->out.push(Event::error(msg));
    count_finished(s.req->priority, kError);
    record_finish(*s.req, kReasons[kError], slot_index(s));
    release(s, false);
}

void Engine::release(Slot & s, bool keep_kv) {
    Seq & q     = seqs_[static_cast<size_t>(s.seq)];
    q.owned     = false;
    q.last_used = Clock::now();
    if (!keep_kv) {
        seq_clear(s.seq);
    }
    s.req->gen.smpl.reset();
    s.req->gen.grammar.reset();
    s.req.reset();
    s.seq     = -1;
    s.booked  = 0;
    s.i_batch = -1;
    --n_busy_;
}

void Engine::end_request(Request & req, const char * reason, int slot) {
    auto &     g   = req.gen;
    const auto now = Clock::now();
    if (!g.started) {
        g.tm.prompt_tokens = static_cast<int>(req.prompt.size());
        g.tm.queue_ms      = ms_between(req.t_submit, now);
    }
    if (!g.pending_utf8.empty()) {
        req.out.push(Event::token(g.pending_utf8));
        g.pending_utf8.clear();
    }
    if (g.t_first != Clock::time_point{}) {
        g.tm.decode_ms = ms_between(g.t_first, now);
    }
    req.out.push(Event::done(reason, g.tm));
    g.smpl.reset();
    g.grammar.reset();

    record_finish(req, reason, slot);
    count_finished(req.priority, reason_idx(reason));
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.completion_tokens += static_cast<uint64_t>(g.tm.completion_tokens);
}

void Engine::count_finished(Priority p, int reason) {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.finished[prio_idx(p)][static_cast<size_t>(reason)];
}

void Engine::record(EngineEvent ev) {
    if (ev.t == Clock::time_point{}) {
        ev.t = Clock::now();
    }
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.events.add(ev);
}

void Engine::record_finish(const Request & req, const char * reason, int slot) {
    EngineEvent ev;
    ev.kind     = EngineEvent::Kind::kFinish;
    ev.req      = req.id;
    ev.priority = req.priority;
    ev.slot     = slot;
    ev.tokens   = req.gen.tm.completion_tokens;
    ev.reason   = kReasons[reason_idx(reason)];
    record(ev);
}

void Engine::publish() {
    std::vector<SlotView> slots(slots_.size());
    std::vector<SeqView>  seqs(seqs_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        const Slot & s = slots_[i];
        if (s.busy()) {
            const auto & g = s.req->gen;
            slots[i]       = {s.req->id, true, s.req->priority, s.seq, s.booked, static_cast<int>(s.req->prompt.size()),
                              static_cast<int>(g.generated.size()), g.max_new, g.tm.preemptions, s.t_admit};
        }
    }
    for (size_t i = 0; i < seqs_.size(); ++i) {
        seqs[i] = {static_cast<int>(seqs_[i].tokens.size()), seqs_[i].owned, seqs_[i].last_req};
    }
    auto queue = queue_.views(background_rule());

    Gauges gg;
    gg.bg_turns = share_.turns();
    gg.bg_turn  = share_.turn();
    for (const auto & s : slots_) {
        if (s.busy()) {
            ++gg.busy[prio_idx(s.req->priority)];
            gg.kv_booked += s.booked;
        }
    }
    for (const auto & q : seqs_) {
        const int n = static_cast<int>(q.tokens.size());
        gg.kv_used += n;
        if (!q.owned && n > 0) {
            ++gg.cached_seqs;
            gg.cached_tokens += n;
            gg.kv_booked += n;
        }
    }
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.gauges = gg;
    stats_.slots  = std::move(slots);
    stats_.seqs   = std::move(seqs);
    stats_.queue  = std::move(queue);
}

EngineState Engine::state(uint64_t events_since) const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    EngineState                 st;
    st.t_start           = t_start_;
    st.slots             = stats_.slots;
    st.seqs              = stats_.seqs;
    st.queue             = stats_.queue;
    st.tokens_out        = stats_.tokens_out;
    st.prompt_tokens     = stats_.prompt_tokens;
    st.cached_tokens     = stats_.cached_tokens;
    st.recomputed_tokens = stats_.recomputed_tokens;
    st.preemptions       = stats_.preemptions;
    st.background_turns  = stats_.gauges.bg_turns;
    st.background_turn   = stats_.gauges.bg_turn;
    st.events            = stats_.events.after(events_since);
    return st;
}

Engine::Gauges Engine::gauges() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return stats_.gauges;
}

std::string Engine::metrics_text() const {
    const double queued[2] = {static_cast<double>(queue_.size(Priority::kInteractive)), static_cast<double>(queue_.size(Priority::kBackground))};

    std::lock_guard<std::mutex> lk(stats_mu_);
    const Stats &               st = stats_;
    const Gauges &              g  = st.gauges;
    const auto                  pl = [](size_t i) {
        return std::string("priority=\"") + priority_name(i == 0 ? Priority::kInteractive : Priority::kBackground) + "\"";
    };

    std::string out;
    auto        gauge = [&](const char * name, const char * help, double v) {
        prom_header(out, name, "gauge", help);
        prom_sample(out, name, "", v);
    };
    auto counter = [&](const char * name, const char * help, uint64_t v) {
        prom_header(out, name, "counter", help);
        prom_sample(out, name, "", static_cast<double>(v));
    };

    prom_header(out, "fugue_queue_depth", "gauge", "Requests waiting for a slot.");
    for (size_t i = 0; i < 2; ++i) {
        prom_sample(out, "fugue_queue_depth", pl(i), queued[i]);
    }
    gauge("fugue_slots_total", "Slots (sequences decoded together).", cfg_.n_slots);
    prom_header(out, "fugue_slots_busy", "gauge", "Slots running a request.");
    for (size_t i = 0; i < 2; ++i) {
        prom_sample(out, "fugue_slots_busy", pl(i), g.busy[i]);
    }
    gauge("fugue_kv_capacity_cells", "KV cache size in cells (tokens).", n_ctx_);
    gauge("fugue_kv_booked_cells", "Cells booked by running requests plus cells held by cached prefixes.", g.kv_booked);
    gauge("fugue_kv_used_cells", "Tokens held by all sequences; a shared cell counts once per sequence.", g.kv_used);
    gauge("fugue_prefix_cache_sequences", "Sequences that only hold a cached prefix.", g.cached_seqs);
    gauge("fugue_prefix_cache_cells", "Tokens held by cached prefixes.", g.cached_tokens);

    gauge("fugue_background_turn", "1 while background gets its guaranteed share, else 0.", g.bg_turn ? 1 : 0);
    counter("fugue_background_turns_total", "Times background got its guaranteed share because interactive requests had taken it.", g.bg_turns);

    prom_header(out, "fugue_requests_finished_total", "counter", "Requests that ended, by finish reason.");
    for (size_t i = 0; i < 2; ++i) {
        for (size_t r = 0; r < 4; ++r) {
            prom_sample(out, "fugue_requests_finished_total", pl(i) + ",reason=\"" + kReasons[r] + "\"", static_cast<double>(st.finished[i][r]));
        }
    }
    prom_header(out, "fugue_requests_rejected_total", "counter", "Requests answered with 429 because the queue was full.");
    for (size_t i = 0; i < 2; ++i) {
        prom_sample(out, "fugue_requests_rejected_total", pl(i), static_cast<double>(st.rejected[i]));
    }
    counter("fugue_prompt_tokens_total", "Prompt tokens of admitted requests.", st.prompt_tokens);
    counter("fugue_prompt_cached_tokens_total", "Prompt tokens served from the prefix cache.", st.cached_tokens);
    counter("fugue_completion_tokens_total", "Generated tokens.", st.completion_tokens);
    counter("fugue_recomputed_tokens_total", "Tokens prefilled again after a preemption.", st.recomputed_tokens);
    counter("fugue_preemptions_total", "Running requests sent back to the queue.", st.preemptions);
    counter("fugue_prefix_cache_evictions_total", "Cached prefixes dropped to free a sequence or KV cells.", st.evictions);
    counter("fugue_kv_grows_total", "Optimistic KV bookings extended by one chunk.", st.kv_grows);

    prom_header(out, "fugue_step_duration_seconds", "histogram", "Time of one llama_process call.");
    st.step_seconds.render(out, "fugue_step_duration_seconds", "");
    prom_header(out, "fugue_step_batch_tokens", "histogram", "Tokens in one llama_process call.");
    st.batch_tokens.render(out, "fugue_step_batch_tokens", "");
    prom_header(out, "fugue_queue_wait_seconds", "histogram", "Submit to first admission.");
    for (size_t i = 0; i < 2; ++i) {
        st.queue_seconds[i].render(out, "fugue_queue_wait_seconds", pl(i));
    }
    prom_header(out, "fugue_ttft_seconds", "histogram", "Submit to first token.");
    for (size_t i = 0; i < 2; ++i) {
        st.ttft_seconds[i].render(out, "fugue_ttft_seconds", pl(i));
    }
    prom_header(out, "fugue_inter_token_latency_seconds", "histogram", "Time between two tokens of one request.");
    for (size_t i = 0; i < 2; ++i) {
        st.itl_seconds[i].render(out, "fugue_inter_token_latency_seconds", pl(i));
    }
    return out;
}

} // namespace fugue
