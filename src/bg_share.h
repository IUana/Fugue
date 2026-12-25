#pragma once

#include "request.h"

#include <algorithm>
#include <cstdint>

namespace fugue {

// Interactive requests always go before background ones. This counter gives background a floor
// anyway, so it cannot starve while interactive requests take every slot.
//
// While background has work, each generated interactive token adds `percent` / 100 of a token to
// what background is owed, and each background token pays back the rest of a token. At kQuantum
// owed tokens background gets a turn, which ends when nothing is owed. With 10 %, that is 72
// background tokens after 640 interactive ones.
//
// Only generated tokens count, not prefill or time: a turn then always moves a request forward,
// however long its prompt is, and a long queue alone never gives background a turn.
// Engine thread only.
class BackgroundShare {
public:
    static constexpr int kQuantum = 64;

    explicit BackgroundShare(int percent) : percent_(percent) {} // 0: no floor, background can starve

    void on_token(Priority p) {
        if (percent_ == 0) {
            return;
        }
        owed_ = std::clamp(owed_ + (p == Priority::kInteractive ? percent_ : percent_ - 100), 0, kLimit);
        if (!turn_ && owed_ == kLimit) {
            turn_ = true;
            ++turns_;
        } else if (owed_ == 0) {
            turn_ = false;
        }
    }

    // Background has nothing waiting or running, so nothing is owed: it cannot save up a share.
    void reset() {
        owed_ = 0;
        turn_ = false;
    }

    bool     turn() const { return turn_; }
    uint64_t turns() const { return turns_; }

private:
    static constexpr int kLimit = kQuantum * 100;

    const int percent_;
    int       owed_  = 0; // hundredths of a token
    bool      turn_  = false;
    uint64_t  turns_ = 0;
};

} // namespace fugue
