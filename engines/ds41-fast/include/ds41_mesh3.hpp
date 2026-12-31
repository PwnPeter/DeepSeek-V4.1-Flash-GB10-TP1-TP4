#pragma once

// ============================================================================
// ds41_mesh3.hpp: world_size 3 host-side mesh pieces used by ClusterMesh.
//
// Kept outside src/engine/*.cuh so they compile and run in host tests without CUDA.
//
//   1. Cabling. In a 3-node ring each peer is behind a different QSFP port:
//        rank r port 0 <-> rank (r + 1) % 3 port 1
//      Each port shows up as two RDMA devices (one per PCIe Gen5 x4 link), so a rank needs
//      four devices, two per cable. TP4 behind a switch reaches every peer through one port,
//      and so do three ranks with DS41_TP3_SWITCHED=1: two devices, shared by both links.
//   2. Two-sided collectives over the two peer links. Both links run at the same time; every
//      call is one round. The open chain omits edge 2-0 and relays at 1 in two rounds.
//
// `LinkT` is DualRailRoceLink or a test double with the same wire-buffer methods.
// `par(count, body)` must run body(begin, end) over [0, count) and return when all of it is done.
// `exchange(next, prev, nbytes, seq)` is Ring3Exchange, or a wrapper that also measures it.
// ============================================================================

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace ds41::comm {

struct Ring3Cable {
    std::string rail0;
    std::string rail1;
    int         gid = 3; // one GID index per cable, used by both rails
};

struct Ring3Cabling {
    Ring3Cable next{"rocep1s0f0", "roceP2p1s0f0", 3}; // port 0, to (rank + 1) % 3
    Ring3Cable prev{"rocep1s0f1", "roceP2p1s0f1", 3}; // port 1, to (rank + 2) % 3
};

// "1" selects one switched port per node, for bring-up behind the switch of a four-node cluster.
// Unset, empty or "0" keeps the direct cables. All ranks must agree (ctrl_handshake_magic).
inline constexpr const char* kTp3SwitchedEnv = "DS41_TP3_SWITCHED";

inline constexpr const char* kTp3Chain2Env = "DS41_TP3_CHAIN2";

inline bool ring3_parse_flag(const char* key, const char* value, bool& enabled, std::string& err) {
    const std::string v(value ? value : "");
    enabled = v == "1";
    err.clear();
    if (enabled || v.empty() || v == "0") return true;
    err = std::string(key) + " must be 0 or 1, got '" + v + "'";
    return false;
}

inline bool ring3_parse_switched(const char* value, bool& switched, std::string& err) {
    return ring3_parse_flag(kTp3SwitchedEnv, value, switched, err);
}

inline bool ring3_parse_chain2(const char* value, bool& chain2, std::string& err, int world = 3) {
    if (!ring3_parse_flag(kTp3Chain2Env, value, chain2, err)) return false;
    if (!chain2 || world == kChain3Ranks) return true;
    err = "DS41_TP3_CHAIN2=1 requires three ranks";
    return false;
}

// Parses "next0:gid,next1:gid,prev0:gid,prev1:gid", or "rail0:gid,rail1:gid" if `switched`. Null or
// empty keeps the defaults: the four devices above, or the two of port 0. Any other number of
// devices is an error: two devices for direct cables would send both peers through one of them.
inline bool ring3_parse_verbs(const char* verbs, bool switched, Ring3Cabling& out, std::string& err) {
    out = Ring3Cabling{};
    err.clear();
    if (switched) out.prev = out.next;
    if (!verbs || verbs[0] == '\0') return true;
    const std::string s(verbs);
    const int count = switched ? 2 : 4;
    std::string dev[4];
    int gid[4] = {0, 0, 0, 0};
    size_t pos = 0u;
    for (int i = 0; i < count; ++i) {
        const size_t comma = s.find(',', pos);
        if ((comma == std::string::npos) != (i == count - 1)) {
            err = switched ? "DS41_TP3_SWITCHED=1 needs exactly two <dev>:<gid> entries, the devices of the switched port"
                           : "world_size 3 needs exactly four <dev>:<gid> entries (next rail 0, next rail 1, prev rail 0, "
                             "prev rail 1), or DS41_TP3_SWITCHED=1 and two entries behind a switch";
            err += ", got '" + s + "'";
            return false;
        }
        const std::string item = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = comma + 1u;
        const size_t colon = item.find(':');
        const std::string num = colon == std::string::npos ? std::string() : item.substr(colon + 1u);
        const bool digits = !num.empty() && num.size() <= 3u && num.find_first_not_of("0123456789") == std::string::npos;
        if (colon == 0u || !digits || std::atoi(num.c_str()) > 255) {
            err = "bad verbs entry '" + item + "', expected <dev>:<gid>";
            return false;
        }
        dev[i] = item.substr(0, colon);
        gid[i] = std::atoi(num.c_str());
        for (int j = 0; j < i; ++j) {
            if (dev[j] == dev[i]) {
                err = "verbs device '" + dev[i] + "' is listed twice";
                return false;
            }
        }
    }
    if (gid[0] != gid[1] || gid[2] != gid[3]) {
        err = "both rails of a cable must use the same GID index";
        return false;
    }
    out.next = {dev[0], dev[1], gid[0]};
    out.prev = switched ? out.next : Ring3Cable{dev[2], dev[3], gid[2]};
    return true;
}

inline bool ring3_parse_verbs(const char* verbs, bool switched, bool chain2, Ring3Cabling& out, std::string& err) {
    if (switched && chain2) {
        err = "DS41_TP3_CHAIN2 and DS41_TP3_SWITCHED are mutually exclusive";
        return false;
    }
    // Both direct topologies use the same four entries, including the unused end ports.
    return ring3_parse_verbs(verbs, switched, out, err);
}

inline const Ring3Cable& ring3_cable(const Ring3Cabling& c, int self, int peer) noexcept {
    return ds41::tp::peer_index(self, peer, 3) == 0 ? c.next : c.prev;
}

// Exchanges `nbytes` already staged in both send buffers. A posted link is always waited for,
// so a failure on one cable does not leave the other link mid-exchange.
struct Ring3Exchange {
    template <typename LinkT>
    bool operator()(LinkT& next, LinkT& prev, size_t nbytes, uint32_t seq) const {
        if (nbytes == 0u || nbytes > next.direct_wire_capacity_bytes() || nbytes > prev.direct_wire_capacity_bytes()) {
            return false;
        }
        const bool p0 = next.post_exchange_full_duplex(nbytes, seq);
        const bool p1 = p0 && prev.post_exchange_full_duplex(nbytes, seq);
        const bool w0 = p0 && next.wait_exchange_full_duplex();
        const bool w1 = p1 && prev.wait_exchange_full_duplex();
        return w0 && w1;
    }
};

// out_all[r * bytes] = rank r's local_in, on every rank.
template <typename LinkT, typename ExchangeFn = Ring3Exchange>
bool ring3_host_allgather(
    int rank, LinkT& next, LinkT& prev, const void* local_in, void* out_all, size_t bytes, uint32_t seq,
    ExchangeFn exchange = {}
) {
    if (bytes == 0u) return true;
    if (bytes > next.direct_wire_capacity_bytes() || bytes > prev.direct_wire_capacity_bytes()) return false;
    std::memcpy(next.direct_wire_send_ptr(), local_in, bytes);
    std::memcpy(prev.direct_wire_send_ptr(), local_in, bytes);
    if (!exchange(next, prev, bytes, seq)) return false;
    auto* dst = static_cast<uint8_t*>(out_all);
    // memmove: local_in may already be this rank's slice of out_all.
    std::memmove(dst + static_cast<size_t>(rank) * bytes, local_in, bytes);
    std::memcpy(dst + static_cast<size_t>(ds41::tp::peer_rank(rank, 0, 3)) * bytes, next.direct_wire_recv_ptr(), bytes);
    std::memcpy(dst + static_cast<size_t>(ds41::tp::peer_rank(rank, 1, 3)) * bytes, prev.direct_wire_recv_ptr(), bytes);
    return true;
}

// buf[i] = (r0[i] + r1[i]) + r2[i] on every rank. Uses one sequence number per chunk.
template <typename LinkT, typename ParFn, typename ExchangeFn = Ring3Exchange>
bool ring3_host_allreduce_f32(
    int rank, LinkT& next, LinkT& prev, float* buf, size_t n, uint32_t seq, ParFn&& par, ExchangeFn exchange = {}
) {
    const size_t cap =
        std::min<size_t>(next.direct_wire_capacity_bytes(), prev.direct_wire_capacity_bytes()) / sizeof(float);
    if (cap == 0u) return false;
    for (size_t off = 0u; off < n; off += cap, ++seq) {
        const size_t cnt = std::min(cap, n - off);
        float* const mine = buf + off;
        auto* tx0 = reinterpret_cast<float*>(next.direct_wire_send_ptr());
        auto* tx1 = reinterpret_cast<float*>(prev.direct_wire_send_ptr());
        par(cnt, [=](size_t b, size_t e) {
            std::memcpy(tx0 + b, mine + b, (e - b) * sizeof(float));
            std::memcpy(tx1 + b, mine + b, (e - b) * sizeof(float));
        });
        if (!exchange(next, prev, cnt * sizeof(float), seq)) return false;
        const float* r[3]{};
        r[rank]           = tx0;
        r[ds41::tp::peer_rank(rank, 0, 3)] = reinterpret_cast<const float*>(next.direct_wire_recv_ptr());
        r[ds41::tp::peer_rank(rank, 1, 3)] = reinterpret_cast<const float*>(prev.direct_wire_recv_ptr());
        const float *r0 = r[0], *r1 = r[1], *r2 = r[2];
        par(cnt, [=](size_t b, size_t e) {
            float* __restrict out = mine;
            for (size_t i = b; i < e; ++i) out[i] = (r0[i] + r1[i]) + r2[i];
        });
    }
    return true;
}

// Engram gather: every row was filled by exactly one rank and is all zero bits on the other two.
// buf[i] = (r0[i] | r1[i]) | r2[i], so all ranks end with the owner's exact bits.
// Advances `seq` by one per chunk; all ranks pass the same `n` and `max_chunk_bytes`.
template <typename LinkT, typename ParFn>
bool ring3_host_gather_disjoint_u16(
    int rank, LinkT& next, LinkT& prev, uint16_t* buf, size_t n, size_t max_chunk_bytes, uint32_t& seq, ParFn&& par
) {
    const size_t cap = std::min(max_chunk_bytes,
                                std::min<size_t>(next.direct_wire_capacity_bytes(), prev.direct_wire_capacity_bytes())) /
                       sizeof(uint16_t);
    if (cap == 0u) return false;
    for (size_t off = 0u; off < n; off += cap) {
        const size_t cnt = std::min(cap, n - off);
        uint16_t* const mine = buf + off;
        auto* tx0 = reinterpret_cast<uint16_t*>(next.direct_wire_send_ptr());
        auto* tx1 = reinterpret_cast<uint16_t*>(prev.direct_wire_send_ptr());
        par(cnt, [=](size_t b, size_t e) {
            std::memcpy(tx0 + b, mine + b, (e - b) * sizeof(uint16_t));
            std::memcpy(tx1 + b, mine + b, (e - b) * sizeof(uint16_t));
        });
        if (!Ring3Exchange{}(next, prev, cnt * sizeof(uint16_t), seq++)) return false;
        const uint16_t* r[3]{};
        r[rank]           = tx0;
        r[ds41::tp::peer_rank(rank, 0, 3)] = reinterpret_cast<const uint16_t*>(next.direct_wire_recv_ptr());
        r[ds41::tp::peer_rank(rank, 1, 3)] = reinterpret_cast<const uint16_t*>(prev.direct_wire_recv_ptr());
        const uint16_t *r0 = r[0], *r1 = r[1], *r2 = r[2];
        par(cnt, [=](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) mine[i] = static_cast<uint16_t>((r0[i] | r1[i]) | r2[i]);
        });
    }
    return true;
}

// Sparse Engram exchange: every rank has one list of `entry_bytes` entries for each peer.
//
// Three ranks cannot be paired up, so both links run in every round. Ring3Exchange sends the same
// size over both, so all ranks run the same rounds, as long as the longest of the six lists. The first
// round gives every rank all six lengths. Shorter lists are padded with zero bytes, which on_rx never sees.
//
// `on_rx(entries, n)` gets each received part, straight from the wire buffer, and returns false to fail the
// call. A peer that announces more than `max_rx` entries fails it before any entry is read. `par` and `seq`
// as in ring3_host_gather_disjoint_u16.
struct Ring3Entries {
    const uint8_t* data = nullptr;
    size_t         n    = 0;
};
template <typename LinkT, typename ParFn, typename OnRxFn>
bool ring3_host_exchange_entries(
    LinkT& next, LinkT& prev, Ring3Entries to_next, Ring3Entries to_prev, size_t entry_bytes, size_t max_rx,
    size_t max_chunk_bytes, uint32_t& seq, ParFn&& par, OnRxFn&& on_rx, size_t* rx_total = nullptr
) {
    if (rx_total) *rx_total = 0u;
    const size_t wire = std::min<size_t>(next.direct_wire_capacity_bytes(), prev.direct_wire_capacity_bytes());
    const size_t cap  = entry_bytes == 0u ? 0u : std::min(max_chunk_bytes, wire) / entry_bytes;
    const uint64_t mine[2] = {to_next.n, to_prev.n}; // {to the next rank, to the previous rank}
    if (cap == 0u || wire < sizeof(mine)) return false;

    LinkT* const link[2]  = {&next, &prev};
    const Ring3Entries tx[2] = {to_next, to_prev};
    uint64_t theirs[2][2] = {};
    for (LinkT* l : link) std::memcpy(l->direct_wire_send_ptr(), mine, sizeof(mine));
    if (!Ring3Exchange{}(next, prev, sizeof(mine), seq++)) return false;
    for (int k = 0; k < 2; ++k) std::memcpy(theirs[k], link[k]->direct_wire_recv_ptr(), sizeof(theirs[k]));
    // This rank is the previous one of `next` and the next one of `prev`.
    const uint64_t rx[2] = {theirs[0][1], theirs[1][0]};
    if (rx[0] > max_rx || rx[1] > max_rx) return false;
    uint64_t longest = std::max(mine[0], mine[1]);
    for (const auto& t : theirs) longest = std::max(longest, std::max(t[0], t[1]));

    for (uint64_t off = 0u; off < longest; off += cap) {
        const size_t cnt = static_cast<size_t>(std::min<uint64_t>(cap, longest - off));
        const auto part = [&](uint64_t n) { return off < n ? static_cast<size_t>(std::min<uint64_t>(cnt, n - off)) : size_t(0); };
        for (int k = 0; k < 2; ++k) {
            uint8_t* const dst = link[k]->direct_wire_send_ptr();
            const size_t bytes = part(tx[k].n) * entry_bytes;
            if (bytes > 0u) {
                const uint8_t* const src = tx[k].data + static_cast<size_t>(off) * entry_bytes;
                par(bytes, [=](size_t b, size_t e) { std::memcpy(dst + b, src + b, e - b); });
            }
            std::memset(dst + bytes, 0, cnt * entry_bytes - bytes);
        }
        if (!Ring3Exchange{}(next, prev, cnt * entry_bytes, seq++)) return false;
        for (int k = 0; k < 2; ++k) {
            const size_t n = part(rx[k]);
            if (n == 0u) continue;
            if (!on_rx(static_cast<const uint8_t*>(link[k]->direct_wire_recv_ptr()), n)) return false;
            if (rx_total) *rx_total += n;
        }
    }
    return true;
}

// Sequence-parallel prefill over the host links, for runs without the GPU ring.
//
// `Mem` moves bytes between the caller's memory (GPU or host) and host buffers. Copies may be queued;
// sync() returns after all of them are done. The three functions return false if one of them fails.
//   bool to_wire(void* wire, const void* src, size_t n);
//   bool from_wire(void* dst, const void* wire, size_t n);
//   bool sync();
// Every rank passes the same sizes. Each chunk is one round on both cables with its own sequence number.
//
// stage(off, n) fills both send buffers, take(off, n) reads both receive buffers.
template <typename LinkT, typename Mem, typename StageFn, typename TakeFn>
bool ring3_chunked_exchange(
    LinkT& next, LinkT& prev, size_t bytes, size_t max_chunk_bytes, uint32_t seq, Mem& mem, StageFn&& stage, TakeFn&& take
) {
    // 16-byte chunks: a chunk border never splits a float4.
    const size_t cap = std::min(max_chunk_bytes, std::min<size_t>(next.direct_wire_capacity_bytes(),
                                                                  prev.direct_wire_capacity_bytes())) & ~size_t(15);
    if (cap == 0u) return false;
    for (size_t off = 0u; off < bytes; off += cap, ++seq) {
        const size_t n = std::min(cap, bytes - off);
        if (!stage(off, n) || !mem.sync() || !Ring3Exchange{}(next, prev, n, seq) || !take(off, n) || !mem.sync()) {
            return false;
        }
    }
    return true;
}

// out[r * bytes] = rank r's `mine`, on every rank. `mine` may already be this rank's slice of `out`.
template <typename LinkT, typename Mem>
bool ring3_chunked_allgather(
    int rank, LinkT& next, LinkT& prev, const uint8_t* mine, uint8_t* out, size_t bytes, size_t max_chunk_bytes,
    uint32_t seq, Mem& mem
) {
    uint8_t* const self   = out + static_cast<size_t>(rank) * bytes;
    uint8_t* const from_n = out + static_cast<size_t>((rank + 1) % 3) * bytes;
    uint8_t* const from_p = out + static_cast<size_t>((rank + 2) % 3) * bytes;
    if (mine != self && !mem.from_wire(self, mine, bytes)) return false;
    return ring3_chunked_exchange(
        next, prev, bytes, max_chunk_bytes, seq, mem,
        [&](size_t off, size_t n) {
            return mem.to_wire(next.direct_wire_send_ptr(), mine + off, n) &&
                   mem.to_wire(prev.direct_wire_send_ptr(), mine + off, n);
        },
        [&](size_t off, size_t n) {
            return mem.from_wire(from_n + off, next.direct_wire_recv_ptr(), n) &&
                   mem.from_wire(from_p + off, prev.direct_wire_recv_ptr(), n);
        });
}

// out[src * bytes] = slice `rank` of rank src's `in`, for the two peers. The caller keeps its own slice.
// `in` and `out` do not overlap.
template <typename LinkT, typename Mem>
bool ring3_chunked_alltoall(
    int rank, LinkT& next, LinkT& prev, const uint8_t* in, uint8_t* out, size_t bytes, size_t max_chunk_bytes,
    uint32_t seq, Mem& mem
) {
    const size_t n_off = static_cast<size_t>((rank + 1) % 3) * bytes, p_off = static_cast<size_t>((rank + 2) % 3) * bytes;
    return ring3_chunked_exchange(
        next, prev, bytes, max_chunk_bytes, seq, mem,
        [&](size_t off, size_t n) {
            return mem.to_wire(next.direct_wire_send_ptr(), in + n_off + off, n) &&
                   mem.to_wire(prev.direct_wire_send_ptr(), in + p_off + off, n);
        },
        [&](size_t off, size_t n) {
            return mem.from_wire(out + n_off + off, next.direct_wire_recv_ptr(), n) &&
                   mem.from_wire(out + p_off + off, prev.direct_wire_recv_ptr(), n);
        });
}

// out[i] = reduce(x0[i], x1[i], x2[i]), where x_r is slice `rank` (of `elems`) of rank r's `in`.
// `h_own` and `h_out` are host buffers of one chunk (at most `elems`). reduce(x0, x1, x2, h_out, n) forms the
// canonical (x0 + x1) + x2 and writes n values of type OutT.
template <typename OutT, typename LinkT, typename Mem, typename ReduceFn>
bool ring3_chunked_reducescatter(
    int rank, LinkT& next, LinkT& prev, const float* in, OutT* out, size_t elems, size_t max_chunk_bytes, uint32_t seq,
    Mem& mem, float* h_own, OutT* h_out, ReduceFn&& reduce
) {
    const float* const own  = in + static_cast<size_t>(rank) * elems;
    const float* const to_n = in + static_cast<size_t>((rank + 1) % 3) * elems;
    const float* const to_p = in + static_cast<size_t>((rank + 2) % 3) * elems;
    return ring3_chunked_exchange(
        next, prev, elems * sizeof(float), max_chunk_bytes, seq, mem,
        [&](size_t off, size_t n) {
            const size_t i = off / sizeof(float);
            return mem.to_wire(next.direct_wire_send_ptr(), to_n + i, n) &&
                   mem.to_wire(prev.direct_wire_send_ptr(), to_p + i, n) && mem.to_wire(h_own, own + i, n);
        },
        [&](size_t off, size_t n) {
            const float* x[3]{};
            x[rank]           = h_own;
            x[(rank + 1) % 3] = reinterpret_cast<const float*>(next.direct_wire_recv_ptr());
            x[(rank + 2) % 3] = reinterpret_cast<const float*>(prev.direct_wire_recv_ptr());
            const size_t cnt = n / sizeof(float);
            reduce(x[0], x[1], x[2], h_out, cnt);
            return mem.from_wire(out + off / sizeof(float), h_out, cnt * sizeof(OutT));
        });
}

// Best (score, then lowest token_id) candidate per row over the three ranks.
// Always fails closed on raw NaN. When `enforce_shards` is set with a valid `self_rank`
// in 0..2, finite non-empty candidates are also validated against each rank's vocab shard;
// otherwise arbitrary non-vocab payload IDs (such as block-verify row positions) pass through.
template <typename LinkT, typename CandidateT, typename ExchangeFn = Ring3Exchange>
bool ring3_host_argmax(
    LinkT& next, LinkT& prev, CandidateT* cands, int rows, uint32_t seq, ExchangeFn exchange = {},
    int self_rank = -1, bool enforce_shards = false
) {
    if (rows <= 0) return true;
    const size_t bytes = static_cast<size_t>(rows) * sizeof(CandidateT);
    if (bytes > next.direct_wire_capacity_bytes() || bytes > prev.direct_wire_capacity_bytes()) return false;

    const bool shard_check = enforce_shards && self_rank >= 0 && self_rank < 3;
    const auto bounds_for = [&](int r) noexcept -> ds41::tp::Range {
        return shard_check ? ds41::tp::vocab_range(r, 3) : ds41::tp::Range{0, 0};
    };
    const ds41::tp::Range self_rng = bounds_for(self_rank);
    const ds41::tp::Range next_rng = bounds_for((self_rank + 1) % 3);
    const ds41::tp::Range prev_rng = bounds_for((self_rank + 2) % 3);

    for (int m = 0; m < rows; ++m) {
        cands[m] = ds41::numeric_guard::sanitize_argmax_cand(
            cands[m], static_cast<int32_t>(self_rng.begin()), static_cast<int32_t>(self_rng.end()));
    }
    std::memcpy(next.direct_wire_send_ptr(), cands, bytes);
    std::memcpy(prev.direct_wire_send_ptr(), cands, bytes);
    if (!exchange(next, prev, bytes, seq)) return false;

    const auto merge_peer = [&](const uint8_t* wire, const ds41::tp::Range& rng) {
        const auto* rem = reinterpret_cast<const CandidateT*>(wire);
        const int32_t lo = static_cast<int32_t>(rng.begin());
        const int32_t hi = static_cast<int32_t>(rng.end());
        for (int m = 0; m < rows; ++m) {
            const CandidateT peer = ds41::numeric_guard::sanitize_argmax_cand(rem[m], lo, hi);
            cands[m] = ds41::numeric_guard::merge_argmax_cand(cands[m], peer);
        }
    };
    merge_peer(static_cast<const uint8_t*>(next.direct_wire_recv_ptr()), next_rng);
    merge_peer(static_cast<const uint8_t*>(prev.direct_wire_recv_ptr()), prev_rng);
    return true;
}

// The open chain. Both cables run concurrently, and Mid is the only rank doing arithmetic.
template <class LinkT, class T, class ParFn, class Combine>
bool chain3_reduce(Chain3Links<LinkT> links, T* buf, size_t n, size_t max_bytes, uint32_t& seq, ParFn& par, Combine combine) {
    const size_t cap = std::min(max_bytes, links.capacity()) / sizeof(T);
    if (!cap || (n && !buf) || n > SIZE_MAX / sizeof(T)) return false;
    auto* end = links.rank == 0 ? links.next : links.prev;
    for (size_t off = 0; off < n; off += cap) {
        const size_t count = std::min(cap, n - off);
        const size_t bytes = count * sizeof(T);
        T* mine = buf + off;
        if (links.rank == 1) {
            std::memset(links.prev->direct_wire_send_ptr(), 0, bytes);
            std::memset(links.next->direct_wire_send_ptr(), 0, bytes);
        } else {
            std::memcpy(end->direct_wire_send_ptr(), mine, bytes);
        }
        if (!links.round(bytes, seq++)) return false;
        if (links.rank == 1) {
            const auto* x0 = reinterpret_cast<const T*>(links.prev->direct_wire_recv_ptr());
            const auto* x2 = reinterpret_cast<const T*>(links.next->direct_wire_recv_ptr());
            auto* to0 = reinterpret_cast<T*>(links.prev->direct_wire_send_ptr());
            auto* to2 = reinterpret_cast<T*>(links.next->direct_wire_send_ptr());
            par(count, [=](size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) mine[i] = combine(x0[i], mine[i], x2[i]);
                std::memcpy(to0 + b, mine + b, (e - b) * sizeof(T));
                std::memcpy(to2 + b, mine + b, (e - b) * sizeof(T));
            });
        }
        if (!links.round(bytes, seq++)) return false;
        if (links.rank != 1) std::memcpy(mine, end->direct_wire_recv_ptr(), bytes);
    }
    return true;
}

template <class LinkT, class ParFn>
bool chain3_host_allreduce_f32(Chain3Links<LinkT> links, float* buf, size_t n, uint32_t seq, ParFn&& par) {
    return chain3_reduce(links, buf, n, links.capacity(), seq, par, [](float a, float b, float c) { return (a + b) + c; });
}

template <class LinkT, class ParFn>
bool chain3_host_gather_disjoint_u16(
    Chain3Links<LinkT> links, uint16_t* buf, size_t n, size_t max_bytes, uint32_t& seq, ParFn&& par
) {
    return chain3_reduce(links, buf, n, max_bytes, seq, par,
                         [](uint16_t a, uint16_t b, uint16_t c) { return uint16_t(a | b | c); });
}

template <class LinkT, class CandidateT>
bool chain3_host_argmax(Chain3Links<LinkT> links, CandidateT* cands, int rows, uint32_t seq, bool enforce_shards = false) {
    if (rows <= 0) return true;
    if (!cands || size_t(rows) > links.capacity() / sizeof(CandidateT)) return false;
    const auto clean = [&](CandidateT c, int rank) {
        const auto rng = enforce_shards ? ds41::tp::vocab_range(rank, 3) : ds41::tp::Range{0, 0};
        return ds41::numeric_guard::sanitize_argmax_cand(c, rng.begin(), rng.end());
    };
    for (int i = 0; i < rows; ++i) cands[i] = clean(cands[i], links.rank);
    const size_t bytes = size_t(rows) * sizeof(CandidateT);
    return links.exchange(bytes, false, seq,
        [&](int, uint8_t* tx) { std::memcpy(tx, cands, bytes); return true; },
        [&](const uint8_t* next, const uint8_t* prev) {
            for (int k = 0; k < 2; ++k) {
                const auto* rem = reinterpret_cast<const CandidateT*>(k == 0 ? next : prev);
                for (int i = 0; i < rows; ++i) {
                    const auto peer = clean(rem[i], ring_peer_rank(links.rank, k, 3));
                    cands[i] = ds41::numeric_guard::merge_argmax_cand(cands[i], peer);
                }
            }
            return true;
        }, [] { return true; });
}

template <class LinkT, class Mem>
bool chain3_chunked_copy(Chain3Links<LinkT> links, const uint8_t* in, uint8_t* out, size_t bytes, size_t max_bytes,
                         uint32_t seq, Mem& mem, bool distinct) {
    if (!bytes) return true;
    const size_t cap = std::min(max_bytes, links.capacity() / (distinct ? 2 : 1));
    if (!cap || !in || !out || bytes > SIZE_MAX / 3) return false;
    auto* self = out + size_t(links.rank) * bytes;
    if (!distinct && in != self && !mem.from_wire(self, in, bytes)) return false;
    for (size_t off = 0; off < bytes; off += cap) {
        const size_t n = std::min(cap, bytes - off);
        if (!links.exchange(n, distinct, seq,
                [&](int peer, uint8_t* tx) { return mem.to_wire(tx, in + (distinct ? peer * bytes : 0) + off, n); },
                [&](const uint8_t* next, const uint8_t* prev) {
                    return mem.from_wire(out + ((links.rank + 1) % 3) * bytes + off, next, n) &&
                           mem.from_wire(out + ((links.rank + 2) % 3) * bytes + off, prev, n);
                }, [&] { return mem.sync(); })) return false;
    }
    return true;
}

template <class LinkT, class Mem>
bool chain3_chunked_allgather(Chain3Links<LinkT> links, const uint8_t* in, uint8_t* out, size_t bytes, size_t max_bytes,
                              uint32_t seq, Mem& mem) {
    return chain3_chunked_copy(links, in, out, bytes, max_bytes, seq, mem, false);
}

template <class LinkT, class Mem>
bool chain3_chunked_alltoall(Chain3Links<LinkT> links, const uint8_t* in, uint8_t* out, size_t bytes, size_t max_bytes,
                             uint32_t seq, Mem& mem) {
    return chain3_chunked_copy(links, in, out, bytes, max_bytes, seq, mem, true);
}

template <class LinkT>
bool chain3_host_allgather(Chain3Links<LinkT> links, const void* in, void* out, size_t bytes, uint32_t seq) {
    struct HostCopy {
        bool to_wire(void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); return true; }
        bool from_wire(void* dst, const void* src, size_t n) { std::memmove(dst, src, n); return true; }
        bool sync() { return true; }
    } mem;
    return chain3_chunked_allgather(links, static_cast<const uint8_t*>(in), static_cast<uint8_t*>(out),
                                    bytes, links.capacity(), seq, mem);
}

template <class OutT, class LinkT, class Mem, class Reduce>
bool chain3_chunked_reducescatter(Chain3Links<LinkT> links, const float* in, OutT* out, size_t elems, size_t max_bytes,
                                  uint32_t seq, Mem& mem, float* h_own, OutT* h_out, Reduce&& reduce) {
    const size_t cap = (std::min(max_bytes, links.capacity() / 2) & ~size_t(15)) / sizeof(float);
    if (!cap || elems > SIZE_MAX / (3 * sizeof(float)) || (elems && (!in || !out || !h_own || !h_out))) return false;
    for (size_t off = 0; off < elems; off += cap) {
        const size_t n = std::min(cap, elems - off);
        const size_t bytes = n * sizeof(float);
        if (!mem.to_wire(h_own, in + links.rank * elems + off, bytes) ||
            !links.exchange(bytes, true, seq,
                [&](int peer, uint8_t* tx) { return mem.to_wire(tx, in + peer * elems + off, bytes); },
                [&](const uint8_t* next, const uint8_t* prev) {
                    const float* x[3];
                    x[links.rank] = h_own;
                    x[(links.rank + 1) % 3] = reinterpret_cast<const float*>(next);
                    x[(links.rank + 2) % 3] = reinterpret_cast<const float*>(prev);
                    reduce(x[0], x[1], x[2], h_out, n);
                    return mem.from_wire(out + off, h_out, n * sizeof(OutT));
                }, [&] { return mem.sync(); })) return false;
    }
    return true;
}

// Split prefill can give rank 2 fewer rows. Agree on each destination's limit before sending any rows.
template <class LinkT, class ParFn, class OnRxFn>
bool chain3_host_exchange_entries(
    Chain3Links<LinkT> links, Ring3Entries to_next, Ring3Entries to_prev, size_t entry_bytes, size_t max_rx,
    size_t max_chunk_bytes, uint32_t& seq, ParFn&& par, OnRxFn&& on_rx, size_t* rx_total = nullptr
) {
    if (rx_total) *rx_total = 0;
    const size_t wire = links.capacity();
    const size_t cap = entry_bytes ? std::min(max_chunk_bytes, wire / 2) / entry_bytes : 0;
    struct Counts { uint64_t tx[2], max_rx; };
    const Counts mine{{to_next.n, to_prev.n}, max_rx};
    Counts counts[3]{};
    if (!cap || wire < sizeof(mine) || !chain3_host_allgather(links, &mine, counts, sizeof(mine), seq)) return false;
    seq += 2;
    size_t longest = 0;
    for (int src = 0; src < 3; ++src) for (int k = 0; k < 2; ++k) {
        const uint64_t n = counts[src].tx[k];
        if (n > counts[ring_peer_rank(src, k, 3)].max_rx || n > SIZE_MAX / entry_bytes) return false;
        longest = std::max(longest, size_t(n));
    }
    const Ring3Entries tx[2] = {to_next, to_prev};
    for (size_t off = 0; off < longest; off += cap) {
        const size_t count = std::min(cap, longest - off);
        const auto part = [&](size_t n) { return n > off ? std::min(count, n - off) : size_t(0); };
        if (!links.exchange(count * entry_bytes, true, seq,
                [&](int peer, uint8_t* dst) {
                    const auto& list = tx[ring_peer_index(links.rank, peer, 3)];
                    const size_t bytes = part(list.n) * entry_bytes;
                    if (bytes) {
                        if (!list.data) return false;
                        const auto* src = list.data + off * entry_bytes;
                        par(bytes, [=](size_t b, size_t e) { std::memcpy(dst + b, src + b, e - b); });
                    }
                    std::memset(dst + bytes, 0, count * entry_bytes - bytes);
                    return true;
                },
                [&](const uint8_t* next, const uint8_t* prev) {
                    for (int k = 0; k < 2; ++k) {
                        const size_t n = part(counts[ring_peer_rank(links.rank, k, 3)].tx[1 - k]);
                        if (n && !on_rx(k == 0 ? next : prev, n)) return false;
                        if (rx_total) *rx_total += n;
                    }
                    return true;
                }, [] { return true; })) return false;
    }
    return true;
}

} // namespace ds41::comm
