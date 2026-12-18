#pragma once

#include <cstddef>
#include <string_view>

namespace lantern {

// Length of the longest prefix of s that does not end inside a multi-byte UTF-8 sequence.
// One token can carry only part of a CJK character or emoji; the rest arrives with the next token.
inline size_t utf8_complete_prefix(std::string_view s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        const auto c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0) == 0x80) {
            continue; // continuation byte
        }
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) {
            need = 2;
        } else if ((c & 0xF0) == 0xE0) {
            need = 3;
        } else if ((c & 0xF8) == 0xF0) {
            need = 4;
        }
        return back < need ? n - back : n;
    }
    return n; // no lead byte in the last 4 bytes: invalid input, pass it through
}

} // namespace lantern
