#pragma once

#include "llama.h"

#include <string>
#include <vector>

namespace lantern {

struct ChatMessage {
    std::string role;
    std::string content;
};

// Read-only view of the vocab and chat template. Safe to use from many threads at once.
class Tokenizer {
public:
    explicit Tokenizer(const llama_model * model);

    // Applies the chat template (ending with the assistant prefix) and tokenizes the result.
    bool encode_chat(const std::vector<ChatMessage> & msgs, std::vector<llama_token> & out, std::string & err) const;

    std::string piece(llama_token tok) const;
    bool        is_eog(llama_token tok) const { return llama_vocab_is_eog(vocab_, tok); }

private:
    const llama_vocab * vocab_;
    const char *        tmpl_;
};

} // namespace lantern
