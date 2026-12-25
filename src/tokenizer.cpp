#include "tokenizer.h"

#include <climits>

namespace fugue {

std::string json_answer_prefix(const std::string & chat_template) {
    // The template is Jinja source, so its line breaks are written as backslash-n.
    return chat_template.find("<think>\\n\\n</think>\\n\\n") == std::string::npos ? "" : "<think>\n\n</think>\n\n";
}

Tokenizer::Tokenizer(const llama_model * model)
    : vocab_(llama_model_get_vocab(model)),
      tmpl_(llama_model_chat_template(model, nullptr)) {
    if (tmpl_ == nullptr) {
        tmpl_ = "chatml";
    }
    json_prefix_ = json_answer_prefix(tmpl_);
}

bool Tokenizer::encode_chat(const std::vector<ChatMessage> & msgs, bool json, std::vector<llama_token> & out, std::string & err) const {
    std::vector<llama_chat_message> chat;
    chat.reserve(msgs.size());
    for (const auto & m : msgs) {
        chat.push_back({m.role.c_str(), m.content.c_str()});
    }

    std::vector<char> buf(4096);
    int32_t n = llama_chat_apply_template(tmpl_, chat.data(), chat.size(), true, buf.data(), static_cast<int32_t>(buf.size()));
    if (n > static_cast<int32_t>(buf.size())) {
        buf.resize(n);
        n = llama_chat_apply_template(tmpl_, chat.data(), chat.size(), true, buf.data(), static_cast<int32_t>(buf.size()));
    }
    if (n < 0) {
        err = "failed to apply the chat template";
        return false;
    }

    std::string text(buf.data(), static_cast<size_t>(n));
    if (json) {
        text += json_prefix_;
    }
    const auto len = static_cast<int32_t>(text.size());

    // A negative return is minus the needed size; INT32_MIN means overflow and cannot be negated.
    const int32_t need = llama_tokenize(vocab_, text.data(), len, nullptr, 0, true, true);
    if (need >= 0 || need == INT32_MIN) {
        err = need == 0 ? "prompt produced no tokens" : "failed to tokenize the prompt";
        return false;
    }
    out.resize(static_cast<size_t>(-need));
    if (llama_tokenize(vocab_, text.data(), len, out.data(), -need, true, true) < 0) {
        err = "failed to tokenize the prompt";
        return false;
    }

    // Some templates already start with BOS; add_special then adds a second one.
    const llama_token bos = llama_vocab_bos(vocab_);
    if (llama_vocab_get_add_bos(vocab_) && out.size() >= 2 && out[0] == bos && out[1] == bos) {
        out.erase(out.begin());
    }
    return true;
}

std::string Tokenizer::piece(llama_token tok) const {
    char    buf[128];
    int32_t n = llama_token_to_piece(vocab_, tok, buf, sizeof(buf), 0, false);
    if (n >= 0) {
        return std::string(buf, n);
    }
    std::string s(static_cast<size_t>(-n), '\0');
    n = llama_token_to_piece(vocab_, tok, s.data(), static_cast<int32_t>(s.size()), 0, false);
    s.resize(n > 0 ? static_cast<size_t>(n) : 0);
    return s;
}

} // namespace fugue
