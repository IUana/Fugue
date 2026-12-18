#pragma once

#include "llama.h"

#include <memory>

namespace lantern {

struct ModelDeleter {
    void operator()(llama_model * p) const noexcept { llama_model_free(p); }
};
struct ContextDeleter {
    void operator()(llama_context * p) const noexcept { llama_free(p); }
};
struct SamplerDeleter {
    void operator()(llama_sampler * p) const noexcept { llama_sampler_free(p); }
};
struct BatchDeleter {
    void operator()(llama_batch_ext * p) const noexcept { llama_batch_ext_free(p); }
};

using ModelPtr   = std::unique_ptr<llama_model, ModelDeleter>;
using ContextPtr = std::unique_ptr<llama_context, ContextDeleter>;
using SamplerPtr = std::unique_ptr<llama_sampler, SamplerDeleter>;
using BatchPtr   = std::unique_ptr<llama_batch_ext, BatchDeleter>;

// llama_backend_init/free must wrap every other llama call in the process.
class BackendGuard {
public:
    BackendGuard() { llama_backend_init(); }
    ~BackendGuard() { llama_backend_free(); }

    BackendGuard(const BackendGuard &)             = delete;
    BackendGuard & operator=(const BackendGuard &) = delete;
};

} // namespace lantern
