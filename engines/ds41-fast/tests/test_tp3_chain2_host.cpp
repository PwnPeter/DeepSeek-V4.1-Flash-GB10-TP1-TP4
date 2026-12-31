// Only 0-1 and 1-2 exist. Each check derives the expected values from the original rank inputs.
#include "ds41_engram_hot_cache.hpp"
#include "ds41_mesh3.hpp"
#include "ds41_tp3_moe_2wave.hpp"
#include "ring3_fabric.hpp"

using namespace ds41::comm;
using namespace ring3_test;

namespace {

void test_allocator() {
    GpuDirectRingAllocation a;
    CHECK(!alloc_host_numa_buffer(0, a) && !alloc_host_numa_buffer(SIZE_MAX, a), "invalid wire sizes");
    CHECK(!GpuDirectRingAllocator::allocate_raw(1, -2, -1, false, false, true, a), "invalid device");
    CHECK(!GpuDirectRingAllocator::allocate_raw(1, -1, -2, false, false, true, a), "invalid node");
    for (bool vmm : {true, false}) {
        CHECK(alloc_host_numa_buffer(4097, a, vmm), "host fallback");
        CHECK(a.backend == RingAllocBackend::POSIX_MEMALIGN && a.total_bytes == 4097 && a.aligned_bytes == 8192 &&
              uintptr_t(a.host_ptr) % kGpuDirectRingPageAlign == 0, "wire allocation metadata");
        auto* p = static_cast<uint8_t*>(a.host_ptr);
        for (size_t i = 0; i < a.aligned_bytes; ++i) CHECK(p[i] == 0, "uninitialized byte %zu", i);
        CHECK(!alloc_host_numa_buffer(1, a) && a.host_ptr == p, "overwrote a live handle");
        free_host_numa_buffer(a);
        free_host_numa_buffer(a);
        CHECK(!a.host_ptr && !a.dev_ptr && !a.vmm_handle && !a.aligned_bytes && a.backend == RingAllocBackend::NONE,
              "free did not reset allocation");
    }
    GpuDirectRingSlabConfig cfg;
    GpuDirectRingAllocator slab;
    cfg.tp3_chain2 = true;
    CHECK(!slab.allocate_ring_slab(cfg), "accepted chain on four ranks");
    cfg.world_size = 3;
    cfg.slot_tx_bytes = cfg.slot_rx_bytes = cfg.slot_aux_bytes = 4096;
    CHECK(slab.allocate_ring_slab(cfg), "open chain");
    const size_t bytes = slab.slab_bytes();
    CHECK(bytes == ring_slab_bytes(3, 4096, 4096, 4096, true), "chain sizing must include relay buffers");
    for (int w : {1, 2, 4}) CHECK(!ring_slab_bytes(w, 4096, 4096, 4096, true), "chain estimate for world %d", w);
    const uint64_t checksum = slab.layout_checksum();
    cfg.tp3_chain2 = false;
    CHECK(slab.allocate_ring_slab(cfg) && slab.layout_checksum() != checksum &&
          slab.slab_bytes() + 2 * kGpuDirectRingSlots * cfg.slot_rx_bytes == bytes, "relay space only on chain");
    cfg.slot_rx_bytes = SIZE_MAX;
    CHECK(!slab.allocate_ring_slab(cfg), "overflow rounding up RX");
    std::puts("[PASS] wire allocation, fallback, release and relay layout");
}

void test_topology() {
    bool enabled = true;
    std::string err;
    CHECK(std::strcmp(kTp3Chain2Env, "DS41_TP3_CHAIN2") == 0, "launcher name");
    for (const char* off : {static_cast<const char*>(nullptr), "", "0"}) {
        CHECK(ring3_parse_chain2(off, enabled, err) && !enabled && err.empty(), "default topology");
    }
    for (int w : {1, 2, 4}) CHECK(!ring3_parse_chain2("1", enabled, err, w) && !err.empty(), "world %d", w);
    for (const char* bad : {"on", "01", "2", "1 "})
        CHECK(!ring3_parse_chain2(bad, enabled, err) && !err.empty(), "accepted '%s'", bad);
    CHECK(ring3_parse_chain2("1", enabled, err) && enabled, "opt-in");
    CHECK(ds41::tp::parse_enable_tp3(nullptr, "1") && ds41::tp::parse_enable_tp3("1", "1"), "chain opts in");
    CHECK(!ds41::tp::parse_enable_tp3("0", "1") && !ds41::tp::parse_enable_tp3(nullptr, "01") &&
          !ds41::tp::parse_enable_tp3(nullptr, "0"), "explicit refusal or invalid topology");
    Ring3Cabling cab;
    CHECK(!ring3_parse_verbs(nullptr, true, true, cab, err), "switched chain");
    CHECK(!ring3_parse_verbs("a:3,b:3", false, true, cab, err), "missing cable");
    CHECK(ring3_parse_verbs("a:3,b:3,c:5,d:5", false, true, cab, err), "four devices");
    for (int r = 0; r < 3; ++r) {
        for (int p = 0; p < 3; ++p) {
            CHECK(chain3_edge(r, p) == (std::abs(r - p) == 1), "%d -> %d", r, p);
            if (chain3_edge(r, p)) CHECK(ring3_cable(cab, r, p).gid == (p > r ? 3 : 5), "port %d -> %d", r, p);
        }
    }

    DirectFabric df;
    InProcessDirect4Fabric pf;
    Link a(df, pf, 0, 1, 64), b(df, pf, 0, 2, 64);
    Link* links[]{&a, &b, nullptr};
    RdmaDirect4MeshT<Link> mesh;
    CHECK(!mesh.init(0, 3, links, false, true) && !mesh.init(0, 4, links, false, true), "spurious link or TP4");
    links[1] = nullptr;
    CHECK(!mesh.init(0, 3, links, true, true) && !mesh.init(1, 3, links, false, true), "shared port or missing link");
    CHECK(mesh.init(0, 3, links, false, true) && mesh.supports_direct_mr() && mesh.max_msg_bytes() == 32, "end link");
    CHECK(!mesh.post_direct_write_with_flag(2, 0, 0, 0, 0, 0, 1, 1), "direct 0 -> 2");
    std::puts("[PASS] topology, cable order and missing-link checks");
}

constexpr auto serial = [](size_t n, auto body) { body(0, n); };

void test_sparse(Chain3Links<Link> links, size_t entry_bytes) {
    constexpr size_t counts[3][3] = {{0, 0, 23}, {9, 0, 2}, {13, 5, 0}};
    const int r = links.rank;
    uint32_t seq = UINT32_MAX;
    std::vector<uint8_t> lists[3];
    for (int d = 0; d < 3; ++d) {
        for (size_t i = 0; i < counts[r][d]; ++i) {
            lists[d].push_back(uint8_t(64 * r + i));
            for (size_t j = 1; j < entry_bytes; ++j) lists[d].push_back(byte_value(i, r, d, j));
        }
    }
    const auto to = [&](int d) { return Ring3Entries{lists[d].data(), lists[d].size() / entry_bytes}; };
    size_t seen[3]{}, total = 0;
    const auto take = [&](const uint8_t* src, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            const auto* row = src + i * entry_bytes;
            const int s = row[0] / 64;
            CHECK(s < 3 && seen[s] < counts[s][r] && row[0] % 64 == seen[s], "sparse rank %d", r);
            for (size_t j = 1; j < entry_bytes; ++j)
                CHECK(row[j] == byte_value(seen[s], s, r, j), "sparse data %d -> %d byte %zu", s, r, j);
            ++seen[s];
        }
        return true;
    };
    const auto exchange = [&](size_t limit) {
        return chain3_host_exchange_entries(links, to((r + 1) % 3), to((r + 2) % 3), entry_bytes,
                                            limit, 7 * entry_bytes, seq, serial, take, &total);
    };
    CHECK(exchange(23) && seq == 9, "four chunks plus lengths, two rounds each");
    for (int s = 0; s < 3; ++s) CHECK(seen[s] == counts[s][r], "sparse %d -> %d", s, r);
    CHECK(total == seen[0] + seen[1] + seen[2], "entry count");
    CHECK(!exchange(22) && total == 0 && seq == 11, "reject oversized list before payload");
    // Each destination has a different number of rows in a split prefill.
    constexpr size_t limits[3] = {13, 9, 23};
    std::fill_n(seen, 3, 0);
    CHECK(exchange(limits[r]) && seq == 21, "valid uneven destination limits on rank %d", r);
    for (int s = 0; s < 3; ++s) CHECK(seen[s] == counts[s][r], "uneven sparse %d -> %d", s, r);
    CHECK(total == seen[0] + seen[1] + seen[2], "uneven entry count");
    CHECK(!exchange(limits[r] - (r == 0)) && total == 0 && seq == 23, "all ranks must reject 2 -> 0");
    for (auto& list : lists) list.clear();
    CHECK(exchange(0) && total == 0 && seq == 25, "all empty");
}

void test_host_collectives() {
    DirectFabric df;
    df.chain2 = true;
    InProcessDirect4Fabric pf;
    on_ranks([&](int r) {
        std::unique_ptr<Link> next, prev;
        if (r < 2) next = std::make_unique<Link>(df, pf, r, r + 1, 64);
        if (r > 0) prev = std::make_unique<Link>(df, pf, r, r - 1, 64);
        Chain3Links<Link> links{r, next.get(), prev.get()};
        constexpr size_t n = 67;
        float f[3 * n];
        uint16_t heads[n]{};
        for (size_t i = 0; i < 3 * n; ++i) f[i] = value(7, r, i);
        for (size_t i = r; i < n; i += 3) heads[i] = uint16_t(0x8001 + i);
        uint32_t seq = 0;
        CHECK(chain3_host_gather_disjoint_u16(links, heads, n, 32, seq, serial) && seq == 10, "gather");
        for (size_t i = 0; i < n; ++i) CHECK(heads[i] == 0x8001 + i, "head %zu", i);
        QueuedMem mem;
        float own[n], tmp[n], result[n];
        CHECK(chain3_chunked_reducescatter(links, f, result, n, 63, 20, mem, own, tmp,
            [](const float* a, const float* b, const float* c, float* out, size_t count) {
                for (size_t i = 0; i < count; ++i) out[i] = (a[i] + b[i]) + c[i];
            }), "reduce-scatter");
        CHECK(chain3_host_allreduce_f32(links, f, n, 50, serial), "all-reduce");
        for (size_t i = 0; i < n; ++i) {
            CHECK(bits(result[i]) == bits(ref_sum(7, r * n + i)), "slice %d index %zu", r, i);
            CHECK(bits(f[i]) == bits(ref_sum(7, i)), "sum %d index %zu", r, i);
        }
        uint8_t in[3 * n], out[3 * n]{};
        for (int d = 0; d < 3; ++d)
            for (size_t i = 0; i < n; ++i) in[d * n + i] = byte_value(1, r, d, i);
        std::memcpy(out + r * n, in, n);
        CHECK(chain3_chunked_allgather(links, out + r * n, out, n, 17, 100, mem), "in-place gather");
        for (int s = 0; s < 3; ++s)
            for (size_t i = 0; i < n; ++i) CHECK(out[s * n + i] == byte_value(1, s, 0, i), "gather from %d", s);
        std::memcpy(out + r * n, in + r * n, n);
        CHECK(chain3_chunked_alltoall(links, in, out, n, 64, 120, mem) && mem.pending.empty(), "all-to-all");
        for (int s = 0; s < 3; ++s)
            for (size_t i = 0; i < n; ++i) CHECK(out[s * n + i] == byte_value(1, s, r, i), "%d -> %d", s, r);

        struct Candidate { double score; int32_t token_id; };
        const int id = ds41::tp::vocab_range(r, 3).begin();
        Candidate c[] = {{double(r), id}, {1, id}, {1, r == 2 ? 0 : id}, {r == 0 ? NAN : 1.0, id}};
        CHECK(chain3_host_argmax(links, c, 4, 140, true), "argmax");
        CHECK(c[0].token_id == ds41::tp::vocab_range(2, 3).begin() && c[1].token_id == 0, "winner and tie");
        CHECK(c[2].score == ds41::numeric_guard::fault_score() && c[3].score == ds41::numeric_guard::fault_score(),
              "invalid token or NaN lost in transit");
        test_sparse(links, 1);
        mem.fail_after = mem.syncs;
        CHECK(!chain3_chunked_allgather(links, in, out, n, 32, 200, mem), "failed copy");
    });
    on_ranks([&](int r) {
        std::unique_ptr<Link> next, prev;
        if (r < 2) next = std::make_unique<Link>(df, pf, r, r + 1, 4096);
        if (r > 0) prev = std::make_unique<Link>(df, pf, r, r - 1, 4096);
        test_sparse({r, next.get(), prev.get()}, ds41::engram::kSparseA2aEntryBytes);
    });
    std::puts("[PASS] chunked host collectives, sparse traffic, argmax and copy failures");
}

void test_unequal_transfers() {
    // Two-sided transfers have independent logical lengths within a common padded round.
    constexpr size_t lengths[3][3] = {{0, 0, 24577}, {128, 0, 13}, {511, 4096, 0}};
    Cluster3 c(false, 65536, 65536, 0, 0, 65536, false, 3, false, true);
    on_ranks([&](int r) {
        RingPeerTransfer x[2]{};
        std::vector<uint8_t> tx[2], rx[2];
        for (int k = 0; k < 2; ++k) {
            const int p = ring_peer_rank(r, k, 3);
            for (size_t i = 0; i < lengths[r][p]; ++i) tx[k].push_back(byte_value(7, r, p, i));
            rx[k].assign(lengths[p][r] + 1, 0xa5);
            x[k].peer_rank = p;
            x[k].tx_ptr = tx[k].data();
            x[k].tx_bytes = lengths[r][p];
            x[k].rx_ptr = rx[k].data();
            x[k].rx_bytes = lengths[p][r];
            x[k].wire_bytes = 24577;
            x[k].seq = 1;
        }
        CHECK(c.mesh[r].exchange_round(x, 2), "unequal round %d", r);
        for (int k = 0; k < 2; ++k) {
            const int p = x[k].peer_rank;
            CHECK(rx[k].back() == 0xa5, "padding copied to rank %d", r);
            for (size_t i = 0; i < lengths[p][r]; ++i)
                CHECK(rx[k][i] == byte_value(7, p, r, i), "unequal %d -> %d index %zu", p, r, i);
        }
    });
    std::puts("[PASS] six unequal transfer lengths, including an empty slice and guarded tails");
}

void test_two_waves() {
    namespace w2 = ds41::tp3_moe_2wave;
    constexpr int rows = w2::kMinM;
    constexpr size_t bytes = w2::total_bytes(rows);
    Cluster3 c(true, bytes, bytes, 0, UINT64_MAX - 2, 65536, false, 3, false, true);
    c.direct_fabric.start_async(71);
    on_ranks([&](int r) {
        for (unsigned op = 0; op < 6; ++op) {
            uint64_t seq = 0;
            auto* slot = w2::host_begin(c.ctrl(r), rows, kRingFlagRsbalDualRail, &seq);
            CHECK(slot, "submit wave rank %d", r);
            Held held(c.ctrl(r), seq);
            for (int i = 0; i < 2; ++i) {
                const int w = (r + op + i) % 2;
                const auto part = w2::wave(rows, w);
                std::memset(slot->tx_buf + part.off, 10 * op + 2 * r + w, part.bytes);
                w2::host_ring_wave(*slot, w, seq);
            }
            CHECK(ring_host_wait_slot(c.ctrl(r), seq), "wave rank %d fault %u", r, c.ctrl(r)->fault);
            for (int k = 0; k < 2; ++k) {
                const int src = ring_peer_rank(r, k, 3);
                for (size_t i = 0; i < bytes; ++i)
                    CHECK(slot->rx_buf[k][i] == 10 * op + 2 * src + (i >= w2::wave(rows, 1).off), "wave %d -> %d", src, r);
            }
        }
    });
    CHECK(!c.direct_fabric.early_writes && !c.direct_fabric.overwrites && c.direct_fabric.rail_payloads[1] > 0,
          "dual-rail receive credits");
    std::puts("[PASS] two-wave forwarding, delayed NIC, slot reuse and sequence wrap");
}

} // namespace

int main() {
    test_allocator();
    test_topology();
    test_host_collectives();
    test_unequal_transfers();
    test_two_waves();
    std::puts("[ALL PASS] test_tp3_chain2_host");
}
