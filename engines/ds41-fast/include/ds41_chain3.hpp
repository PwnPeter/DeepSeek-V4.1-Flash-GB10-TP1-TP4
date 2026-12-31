#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ds41::comm {

inline constexpr int kChain3Ranks = 3;

// Logical peer order stays cyclic. Only the two edges incident on rank 1 have QPs.
inline constexpr bool chain3_edge(int a, int b) noexcept {
    return (a == 1 && (b == 0 || b == 2)) || (b == 1 && (a == 0 || a == 2));
}

template <class LinkT>
struct Chain3Links {
    int rank;
    LinkT* next;
    LinkT* prev;

    size_t capacity() const noexcept {
        if (rank < 0 || rank > 2 || (next != nullptr) != (rank != 2) ||
            (prev != nullptr) != (rank != 0) || next == prev) return 0;
        if (!prev || !next) return (next ? next : prev)->direct_wire_capacity_bytes();
        return std::min(next->direct_wire_capacity_bytes(), prev->direct_wire_capacity_bytes());
    }

    bool round(size_t bytes, uint32_t seq) const {
        if (!bytes || bytes > capacity()) return false;
        const bool a = next && next->post_exchange_full_duplex(bytes, seq, false);
        const bool b = prev && (!next || a) && prev->post_exchange_full_duplex(bytes, seq, false);
        const bool wa = a && next->wait_exchange_full_duplex();
        const bool wb = b && prev->wait_exchange_full_duplex();
        return (!next || wa) && (!prev || wb);
    }

    // Stage by destination, consume in logical (next, prev) order. With distinct payloads an
    // end sends [to Mid, to other end]. Full-duplex wires require padding in the reverse direction.
    template <class Stage, class Take, class Sync>
    bool exchange(size_t n, bool distinct, uint32_t& seq, Stage stage, Take take, Sync sync) const {
        if (!n || n > capacity() / (distinct ? 2 : 1)) return false;
        const size_t wire = distinct ? 2 * n : n;
        if (rank == 1) {
            auto* to2 = next->direct_wire_send_ptr();
            auto* to0 = prev->direct_wire_send_ptr();
            if (distinct) {
                std::memset(to0 + n, 0, n);
                std::memset(to2 + n, 0, n);
            }
            if (!stage(0, to0) || !stage(2, to2) || !sync() || !round(wire, seq++)) return false;
            const auto* from2 = next->direct_wire_recv_ptr();
            const auto* from0 = prev->direct_wire_recv_ptr();
            std::memcpy(to0, from2 + (wire - n), n);
            std::memcpy(to2, from0 + (wire - n), n);
            return take(from2, from0) && sync() && round(n, seq++);
        }
        auto* link = next ? next : prev;
        auto* tx = link->direct_wire_send_ptr();
        if (!stage(1, tx) || (distinct && !stage(2 - rank, tx + n)) || !sync() || !round(wire, seq++)) return false;
        // Keep Mid's part in the now free TX buffer across the second receive, even on a single-buffer link.
        std::memcpy(tx, link->direct_wire_recv_ptr(), n);
        if (!round(n, seq++)) return false;
        const auto* far = link->direct_wire_recv_ptr();
        return (rank == 0 ? take(tx, far) : take(far, tx)) && sync();
    }
};

} // namespace ds41::comm
