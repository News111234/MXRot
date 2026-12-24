#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <ostream>
#include <stdexcept>

class RankRowPolicy {
    using Tick = std::uint64_t;
    static constexpr int banks = 16;
    static constexpr Tick bursts_per_row = 128;
    static constexpr Tick tRP = 16, tRCD = 16, tREFI = 4680, tRFC = 313;

    std::array<Tick, banks> rows{};
    unsigned open_mask = 0;
    Tick ready = 0, active_since = 0, next_refresh = tREFI;
    const Tick idle_timeout;
    const Tick clock_num, clock_den;
    const Tick read_link_cycles;
    const unsigned bank_xor_shift;
    std::ostream* trace;

    void emit(Tick tick, const char* op, int bank = 0) {
        if (trace) *trace << tick << ',' << op << ',' << bank << '\n';
    }

    void close_rank(Tick tick) {
        if (!open_mask) return;
        active_cycles += tick - active_since;
        emit(tick, "PREA");
        open_mask = 0;
    }

    void close_on_idle(Tick tick) {
        if (open_mask && tick >= ready + idle_timeout) {
            const Tick precharge = ready + idle_timeout;
            close_rank(precharge);
            ready = precharge + tRP;
        }
    }

    void refresh() {
        const Tick cutoff = next_refresh - tRP;
        close_on_idle(cutoff);
        if (ready > next_refresh || (open_mask && ready > cutoff)) {
            throw std::logic_error("DDR refresh overlaps an outstanding command");
        }
        close_rank(cutoff);
        emit(next_refresh, "REF");
        ++refreshes;
        active_cycles += tRFC - tRP;
        ready = next_refresh + tRFC;
        next_refresh += tREFI;
    }

    void sleep_during_read_return() {
        constexpr Tick tXP = 8, tCKE = 6, entry_margin = 2;
        const Tick bus_gap = read_link_cycles * clock_num / clock_den;
        const Tick awake_by = std::min({ready + bus_gap, next_refresh - tRP, ready + idle_timeout});
        const Tick sleep_at = ready + entry_margin;
        if (awake_by < sleep_at + tXP + tCKE) return;
        const Tick wake_at = awake_by - tXP;
        emit(sleep_at, "PDN_F_ACT");
        emit(wake_at, "PUP_ACT");
        active_pd_cycles += wake_at - sleep_at;
    }

public:
    Tick acts = 0, active_cycles = 0, refreshes = 0, active_pd_cycles = 0;

    explicit RankRowPolicy(Tick idle, std::ostream* log, Tick num = 12, Tick den = 5,
                           Tick read_link = 0, unsigned xor_shift = 0)
        : idle_timeout(idle), clock_num(num), clock_den(den), read_link_cycles(read_link),
          bank_xor_shift(xor_shift), trace(log) {
        if (xor_shift && (xor_shift < 4 || xor_shift >= 64))
            throw std::invalid_argument("Bank XOR must use bits above the bank field");
    }

    Tick request(Tick relative, Tick address, bool write) {
        const Tick arrival = (clock_num * (2 * relative + 1) + 2 * clock_den - 1) / (2 * clock_den);
        const Tick line = address / 64;
        const int bank = (bank_xor_shift ? line ^ (line >> bank_xor_shift) : line) % banks;
        const Tick row = line / (banks * bursts_per_row);
        const unsigned mask = 1u << bank;
        const Tick column_to_precharge = write ? 38 : 23;
        while (true) {
            const Tick cutoff = next_refresh - tRP;
            close_on_idle(std::min(arrival, cutoff));
            Tick command = std::max(arrival, ready);
            const bool bank_open = open_mask & mask;
            const bool hit = bank_open && rows[bank] == row;
            const Tick column = command + (hit ? 0 : tRCD + (bank_open ? tRP : 0));
            if (column + column_to_precharge > cutoff) {
                refresh();
                continue;
            }
            if (!hit) {
                if (bank_open) {
                    emit(command, "PRE", bank);
                    open_mask ^= mask;
                    if (!open_mask) active_cycles += command - active_since;
                    command += tRP;
                }
                if (!open_mask) active_since = command;
                emit(command, "ACT", bank);
                rows[bank] = row;
                open_mask |= mask;
                ++acts;
            }
            emit(column, write ? "WR" : "RD", bank);
            ready = column + column_to_precharge;
            if (!write && read_link_cycles) sleep_during_read_return();
            return (clock_den * (ready - arrival) + clock_num - 1) / clock_num;
        }
    }

    void finish(Tick cycles) {
        const Tick end = clock_num * cycles / clock_den;
        if (ready > end) throw std::logic_error("DDR request extends beyond the RTL window");
        while (next_refresh + tRFC <= end) refresh();
        close_on_idle(end);
        close_rank(end);
        emit(end, "END");
    }
};
