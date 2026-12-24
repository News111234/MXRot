#pragma once

#include <cstdint>

// Mirrors the EDA RTL fixture: 2ns accelerator clock, DDR4-2400, one
// in-flight 64B close-page burst, and no request-side injected stalls.
inline std::uint64_t ddr_wait_cycles(std::uint64_t cycle, bool write) {
    const std::uint64_t tick = (12 * cycle + 10) / 5;
    const std::uint64_t phase = tick % 4680;
    const std::uint64_t occupancy = write ? 70 : 55;
    std::uint64_t queue = 0;
    if (tick >= 4680 && phase < 313) {
        queue = 313 - phase;
    } else if (phase + occupancy > 4680) {
        queue = 4680 - phase + 313;
    }
    return (5 * (occupancy + queue) + 11) / 12;
}
