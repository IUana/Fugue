#pragma once

#include "llama.h"

#include <string>
#include <vector>

namespace fugue {

struct ChatMessage {
    std::string role;
    std::string content;
};

// What a JSON answer has to start after. Qwen3 opens every answer with <think>, which the JSON grammar
// forbids; the model then often ends at once with "{}". Its template has an empty think block for
// answers without thinking, but llama_chat_apply_template leaves it out. Empty for other templates.
std::string json_answer_prefix(const std::string & chat_template);

// Read-only view of the vocab and chat template. Safe to use from many threads at once.
class Tokenizer {
public:
    explicit Tokenizer(const llama_model * model);

    // Applies the chat template (ending with the assistant prefix) and tokenizes the result.
    // json: the answer is held to JSON, so the model must not start by thinking.
    bool encode_chat(const std::vector<ChatMessage> & msgs, bool json, std::vector<llama_token> & out, std::string & err) const;

    std::string piece(llama_token tok) const;
    bool        is_eog(llama_token tok) const { return llama_vocab_is_eog(vocab_, tok); }

private:
    const llama_vocab * vocab_;
    const char *        tmpl_;
    std::string         json_prefix_;
};

} // namespace fugue
