// Host unit tests for worker idle-housekeeping zero-spin guard, opt-in
// hardware bus-bounded post-arrival L2 prefetch (`DS41_L2PF_POST_BOUNDED`),
// router 16-byte X/W alignment predicate (`router_u4_aligned`), startup
// checkout-binary digest guard, and strict opt-in default preservation.

#include "ds41_ctrl_fastpath.hpp"
#include "ds41_decode_fused.cuh"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_l2pf_windows.hpp"
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_ring4_opt.hpp"
#include "ds41_spec.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

namespace {

std::string slurp(const char* path) {
    std::ifstream in(path, std::ios::binary);
    assert(in.good() && "expected repository file readable from engines/ds41-fast");
    return std::string(std::istreambuf_iterator<char>(in), {});
}

void test_worker_idle_housekeeping_zero_spin() {
    using ds41::ctrl::is_idle_housekeeping_op;
    using ds41::ctrl::next_ctrl_spin_active;

    // Exact 7 idle/housekeeping opcodes matching StepCmdOp in src/engine/05_ctrl_protocol.cuh.
    const uint32_t housekeeping[] = {0u, 2u, 3u, 9u, 14u, 19u, 21u};
    for (uint32_t op : housekeeping) {
        assert(is_idle_housekeeping_op(op));
        // An already-idle worker MUST NOT arm the 2 ms busy-spin loop on housekeeping.
        assert(!next_ctrl_spin_active(false, op));
        // An already-hot batch preserves spinning across housekeeping except CMD_SHUTDOWN (3).
        if (op == 3u) {
            assert(!next_ctrl_spin_active(true, op));
        } else {
            assert(next_ctrl_spin_active(true, op));
        }
    }

    // Active compute / sampling / draft / vision opcodes MUST arm spinning from idle.
    const uint32_t active[] = {1u, 4u, 5u, 6u, 7u, 8u, 10u, 11u, 12u, 13u, 15u, 16u, 17u,
                               18u, 20u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u};
    for (uint32_t op : active) {
        assert(!is_idle_housekeeping_op(op));
        assert(next_ctrl_spin_active(false, op));
        assert(next_ctrl_spin_active(true, op));
    }

    // Verify 06_cluster_mesh.cuh routes both RDMA and TCP control paths through next_ctrl_spin_active.
    const std::string mesh = slurp("src/engine/06_cluster_mesh.cuh");
    const size_t first = mesh.find("ds41::ctrl::next_ctrl_spin_active(ctrl_spin_active_, hdr.op)");
    assert(first != std::string::npos);
    const size_t second = mesh.find("ds41::ctrl::next_ctrl_spin_active(ctrl_spin_active_, hdr.op)", first + 1);
    assert(second != std::string::npos);
}

void test_l2pf_post_bounded_policy_and_ptx() {
    using ds41::l2pf_windows::parse_post_bounded;
    using ds41::l2pf_windows::post_bounded_recognised;

    assert(parse_post_bounded(nullptr) == 1);
    assert(parse_post_bounded("") == 1);
    assert(parse_post_bounded("0") == 0);
    assert(parse_post_bounded("off") == 0);
    assert(parse_post_bounded("OFF") == 0);
    assert(parse_post_bounded("false") == 0);
    assert(parse_post_bounded("FALSE") == 0);
    assert(parse_post_bounded("2") == 1);
    assert(parse_post_bounded("garbage") == 1);

    assert(parse_post_bounded("1") == 1);
    assert(parse_post_bounded("on") == 1);
    assert(parse_post_bounded("ON") == 1);
    assert(parse_post_bounded("true") == 1);
    assert(parse_post_bounded("TRUE") == 1);

    assert(post_bounded_recognised(nullptr));
    assert(post_bounded_recognised(""));
    assert(post_bounded_recognised("0"));
    assert(post_bounded_recognised("1"));
    assert(post_bounded_recognised("on"));
    assert(post_bounded_recognised("off"));
    assert(post_bounded_recognised("true"));
    assert(post_bounded_recognised("false"));
    assert(!post_bounded_recognised("2"));
    assert(!post_bounded_recognised("yes"));

    // Verify PTX non-allocating load and opaque scoreboard dependency in ds41_l2pf_post.cuh.
    const std::string post_cuh = slurp("include/ds41_l2pf_post.cuh");
    assert(post_cuh.find("ld.global.nc.L1::no_allocate.u32") != std::string::npos);
    assert(post_cuh.find("and.b32 %0, %1, 0;") != std::string::npos);
    assert(post_cuh.find("l2pf_post_kernel<true>") != std::string::npos);
    assert(post_cuh.find("l2pf_post_kernel<false>") != std::string::npos);
}

void test_router_u4_alignment_guard() {
    using ds41::decode_fused::router_u4_aligned;
    alignas(16) uint8_t x_buf[64]{};
    alignas(16) uint8_t w_buf[64]{};

    assert(router_u4_aligned(x_buf, w_buf, 5120));
    assert(router_u4_aligned(x_buf, w_buf, 8));
    assert(!router_u4_aligned(nullptr, w_buf, 5120));
    assert(!router_u4_aligned(x_buf, nullptr, 5120));
    assert(!router_u4_aligned(x_buf, w_buf, 0));
    assert(!router_u4_aligned(x_buf, w_buf, -8));
    assert(!router_u4_aligned(x_buf, w_buf, 5124)); // not multiple of 8 BF16 (16 B)
    assert(!router_u4_aligned(x_buf + 2, w_buf, 5120));
    assert(!router_u4_aligned(x_buf, w_buf + 8, 5120));
    assert(!router_u4_aligned(x_buf + 4, w_buf + 4, 5120));

    const std::string moe = slurp("src/runtime/26_moe.cuh");
    assert(moe.find("ds41::decode_fused::router_u4_aligned(d_x_in, lw.ffn_gate_weight.data, H)") != std::string::npos);
}

void test_opt_in_guards_and_cluster_digest_pinning() {
    ::unsetenv("DS41_RING4_WORMHOLE_PAIRED_RS");
    ::unsetenv("DS41_L2PF_POST_BOUNDED");
    ::unsetenv("DS41_ENGRAM_DRAFT_PF_INFLIGHT");
    ::unsetenv("DS41_ENGRAM_DRAFT_PF_DEPTH");
    ::unsetenv("DS41_GRAPH_NODE_PRIO");

    assert(ds41::ring4_opt::from_env(true).wormhole_paired_rs_min_bytes == 0u);
    assert(ds41::l2pf_windows::post_bounded_from_env() == 1);
    assert(ds41::engram_dpf::parse_draft_pf_inflight(std::getenv("DS41_ENGRAM_DRAFT_PF_INFLIGHT")) == 0);
    assert(ds41::engram_dpf::parse_draft_pf_depth(std::getenv("DS41_ENGRAM_DRAFT_PF_DEPTH")) == 0);
    assert(!ds41::mhc_behind_ar::env_graph_node_prio());

    const std::string cluster_sh = slurp("scripts/cluster_start.sh");
    assert(cluster_sh.find("DS41_EXPECT_BIN_SHA256") != std::string::npos);
    assert(cluster_sh.find("DS41_EXPECT_LIB_SHA256") != std::string::npos);
    assert(cluster_sh.find("DS41_CHECK_LOCAL_BUILD") != std::string::npos);
}

} // namespace

int main() {
    test_worker_idle_housekeeping_zero_spin();
    test_l2pf_post_bounded_policy_and_ptx();
    test_router_u4_alignment_guard();
    test_opt_in_guards_and_cluster_digest_pinning();
    std::printf("PASS: test_ctrl_l2pf_router_guards_host\n");
    return 0;
}
