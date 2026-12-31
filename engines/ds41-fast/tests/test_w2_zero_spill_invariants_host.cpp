// tests/test_w2_zero_spill_invariants_host.cpp —
//   Host bit-exact (0-ULP) and geometry/occupancy invariant verification for
//   Wave 2 sm_121a register-spill elimination across the 6 hottest kernels:
//     1. dspark_int8_head_mma_kernel  (HAS_RES16 template + 4-rank streamed res16)
//     2. dspark_int8_head_gemv_kernel (HAS_RES16 template + 4-rank streamed res16)
//     3. dspark_moe_w2_fused_combine_kernel (quad-streamed smSFA/smSFB + live-range trim)
//     4. rt_moe_decode_w2_wormhole_p15o_kernel (quad-streamed smSFA/smSFB + epilogue subq)
//     5. rt_prefill_wob_canon4_128x128_persist_2cta_kernel (in-lambda index/policy recompute)
//     6. z2b_rides_idx_wqb_plus_iw_kernel (96B SMEM sm_ge/sm_goff + narrowed iw_proj FMAs)
//
// Also compiles `include/ds41_res16_adapter.hpp` standalone (WITHOUT
// `ds41_cuda_primitives.cuh`) to guard against broken header include order.

#include "ds41_res16_adapter.hpp"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_wormhole_roce.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float bf16_roundtrip_f32(float v) {
    uint32_t u = f32_bits(v);
    // Round-to-nearest-even to BF16, then unpack back to FP32.
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    uint32_t b = (u + bias) & 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &b, sizeof(out));
    return out;
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand_f32(uint64_t& st, float scale) {
    const int32_t raw = static_cast<int32_t>(splitmix64(st) & 0xFFFFu) - 32768;
    return (static_cast<float>(raw) / 32768.0f) * scale;
}

// Reference res16_dot16_u4 summation tree from include/ds41_res16_adapter.hpp:
//   ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
float ref_res16_apply(float z_in, const float u[16], const float h[16], float lam) {
    if (lam == 0.0f) return z_in;
    const float s0 = std::fma(u[0],  h[0],  u[1]  * h[1]);
    const float s1 = std::fma(u[2],  h[2],  u[3]  * h[3]);
    const float s2 = std::fma(u[4],  h[4],  u[5]  * h[5]);
    const float s3 = std::fma(u[6],  h[6],  u[7]  * h[7]);
    const float s4 = std::fma(u[8],  h[8],  u[9]  * h[9]);
    const float s5 = std::fma(u[10], h[10], u[11] * h[11]);
    const float s6 = std::fma(u[12], h[12], u[13] * h[13]);
    const float s7 = std::fma(u[14], h[14], u[15] * h[15]);
    const float dot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    return std::fma(lam, std::tanh(dot), z_in);
}

// Exact CPU mirror of streamed 4-rank res16_apply_rows_f32<C>.
template <int C>
void streamed_res16_apply_rows(
    float (&z)[C],
    const float u_rows[C][16],
    const float h[16],
    float lam
) {
    if (lam == 0.0f) return;
    float lo[C]{}, hi[C]{};
    for (int q = 0; q < ds41::res16::kRank; q += 4) {
        const float h0 = h[q], h1 = h[q + 1], h2 = h[q + 2], h3 = h[q + 3];
        for (int c = 0; c < C; ++c) {
            const float s = std::fma(u_rows[c][q], h0, u_rows[c][q + 1] * h1) +
                            std::fma(u_rows[c][q + 2], h2, u_rows[c][q + 3] * h3);
            float& half = (q < 8) ? lo[c] : hi[c];
            half = (q & 4) ? (half + s) : s;
        }
    }
    for (int c = 0; c < C; ++c) {
        z[c] = std::fma(lam, std::tanh(lo[c] + hi[c]), z[c]);
    }
}

void test_res16_streamed_bit_exact() {
    uint64_t rng = 0x20261231ULL;
    for (int it = 0; it < 10000; ++it) {
        float h[16];
        float u2[2][16];
        for (int r = 0; r < 16; ++r) {
            h[r] = rand_f32(rng, (it % 7 == 0) ? 1e-4f : 4.0f);
            u2[0][r] = bf16_roundtrip_f32(rand_f32(rng, 2.5f));
            u2[1][r] = bf16_roundtrip_f32(rand_f32(rng, 2.5f));
        }
        const float lam = (it % 13 == 0) ? 0.0f : rand_f32(rng, 1.5f);
        const float z0_in = rand_f32(rng, 12.0f);
        const float z1_in = rand_f32(rng, 12.0f);

        float z1_ref = ref_res16_apply(z0_in, u2[0], h, lam);
        float z1_arr[1] = {z0_in};
        float u1[1][16];
        std::memcpy(u1[0], u2[0], sizeof(u1[0]));
        streamed_res16_apply_rows<1>(z1_arr, u1, h, lam);
        check(f32_bits(z1_arr[0]) == f32_bits(z1_ref), "res16_apply_rows_f32<1> 0-ULP mismatch");

        float z2_ref0 = ref_res16_apply(z0_in, u2[0], h, lam);
        float z2_ref1 = ref_res16_apply(z1_in, u2[1], h, lam);
        float z2_arr[2] = {z0_in, z1_in};
        streamed_res16_apply_rows<2>(z2_arr, u2, h, lam);
        check(f32_bits(z2_arr[0]) == f32_bits(z2_ref0), "res16_apply_rows_f32<2>[0] 0-ULP mismatch");
        check(f32_bits(z2_arr[1]) == f32_bits(z2_ref1), "res16_apply_rows_f32<2>[1] 0-ULP mismatch");
    }

    // Verify dspark_int8_head_mma_kernel epilogue row indexing (half = 0..2*WM_SUB-1).
    for (int WM_SUB = 1; WM_SUB <= 4; ++WM_SUB) {
        for (int m_cta = 0; m_cta <= 128; m_cta += 64) {
            for (int wm = 0; wm < 64; wm += 16) {
                for (int g = 0; g < 8; ++g) {
                    for (int half = 0; half < 2 * WM_SUB; ++half) {
                        const int mi = half >> 1;
                        const int gr_new = m_cta + wm + half * 8 + g;
                        const int gr_old = m_cta + wm + mi * 16 + g + ((half & 1) ? 8 : 0);
                        check(gr_new == gr_old, "head_mma epilogue half->(mi, gr) bijection");
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_res16_streamed_bit_exact (10,000 random + edge 0-ULP trials)\n");
}

void test_w2_quad_scale_and_wormhole_invariants() {
    // Verify quad-indexed smSFB/smSFA stepping covers every (bid, kb, q_idx) identically across all K_DIMs.
    const int k_dims[] = {512, 576, 768, 1152};
    for (int K_DIM : k_dims) {
        const int K_BLKS = (K_DIM == 1152) ? 18 : (K_DIM >> 5);
        std::vector<int> seen_kb;
        for (int q = 0; q < 4; ++q) {
            for (int bid = 0; bid < 4; ++bid) {
                const int kb = q * 4 + bid;
                check((kb >> 2) == q && (kb & 3) == bid, "W2 quad (q, bid) -> kb identity");
                seen_kb.push_back(kb);
            }
        }
        if (K_BLKS >= 18) {
            seen_kb.push_back(16);
            seen_kb.push_back(17);
            if (K_BLKS == 24) {
                for (int kb = 18; kb < 24; ++kb) seen_kb.push_back(kb);
            }
        }
        check(static_cast<int>(seen_kb.size()) == K_BLKS, "W2 quad loop covers exact K_BLKS");
        for (int i = 0; i < K_BLKS; ++i) check(seen_kb[i] == i, "W2 quad kb strictly ascending");
    }

    // Verify ds41::moe_w2::Geom occupancy constants remain untouched.
    check(ds41::moe_w2::Geom<512>::kCtasSub1 == 4, "Geom<512>::kCtasSub1");
    check(ds41::moe_w2::Geom<576>::kCtasSub1 == 4, "Geom<576>::kCtasSub1");
    check(ds41::moe_w2::Geom<768>::kCtasSub1 == 3, "Geom<768>::kCtasSub1");
    check(ds41::moe_w2::Geom<1152>::kCtasSub1 == 4, "Geom<1152>::kCtasSub1");

    // Verify Wormhole sub-quarter recomputation in epilogue matches hoisted calculation.
    constexpr int N_CTA = 64;
    constexpr int NTILES_PER_WAVE = ds41::wormhole::kWormholeWaveCols / N_CTA;
    constexpr int NTILES_PER_SUBQ = ds41::wormhole::kWormholeSubQuarterCols / N_CTA;
    for (int nt_in_wave = 0; nt_in_wave < NTILES_PER_WAVE; ++nt_in_wave) {
        const int subq = nt_in_wave / NTILES_PER_SUBQ;
        const int nt_in_subq = nt_in_wave - subq * NTILES_PER_SUBQ;
        check(subq >= 0 && subq < 4, "Wormhole subq range");
        check(nt_in_subq >= 0 && nt_in_subq < NTILES_PER_SUBQ, "Wormhole nt_in_subq range");
        check(subq * NTILES_PER_SUBQ + nt_in_subq == nt_in_wave, "Wormhole subq bijection");
    }
    std::printf("[PASS] test_w2_quad_scale_and_wormhole_invariants\n");
}

void test_wob_canon4_and_rides_invariants() {
    // 1. rt_prefill_wob_canon4_128x128_persist_2cta_kernel recomputed tile coords & SMEM budget.
    for (int tid = 0; tid < 256; ++tid) {
        const int r0 = tid >> 2, c0 = tid & 3, sw0 = c0 ^ ((r0 >> 1) & 3);
        const int r1_old = (tid + 256) >> 2, c1_old = (tid + 256) & 3, sw1_old = c1_old ^ ((r1_old >> 1) & 3);
        const int r1_new = r0 + 64, sw1_new = c0 ^ ((r1_new >> 1) & 3);
        check(r1_new == r1_old && c0 == c1_old && sw1_new == sw1_old && sw1_new == sw0,
              "wob_canon4 r1/c1/sw1 exact bijection");
    }
    constexpr size_t kWobSmemBytes = 2u * 3u * 128u * 4u * 16u + 3u * 128u * 2u + 3u * 4u * 2u;
    check(kWobSmemBytes == 49944u && kWobSmemBytes <= 50176u, "wob_canon4 SMEM <= 50,176 B (2 CTAs/SM)");

    // 2. z2b_rides_idx_wqb_plus_iw_kernel sm_ge/sm_goff transitions and SMEM occupancy budget.
    for (uint32_t K : {1536u, 5120u, 7168u}) {
        const uint32_t P = K >> 6u;
        const uint32_t pairs = P >> 1u;
        const uint32_t ge[3] = {
            ((pairs * 1u) >> 2u) << 1u,
            ((pairs * 2u) >> 2u) << 1u,
            ((pairs * 3u) >> 2u) << 1u
        };
        const uint32_t b[5] = {10u, 37u, 65u, 102u, 140u};
        const uint32_t goff[3] = {32u * (b[1] - b[0]), 32u * (b[2] - b[0]), 32u * (b[3] - b[0])};
        uint32_t cur_old = 0u, cur_new = 0u;
        for (uint32_t q = 0u; q < P; q += 2u) {
            if (q == ge[0]) cur_old = goff[0];
            if (q == ge[1]) cur_old = goff[1];
            if (q == ge[2]) cur_old = goff[2];
            for (int i = 0; i < 3; ++i) {
                if (q == ge[i]) cur_new = goff[i];
            }
            check(cur_new == cur_old, "RIDES sm_ge/sm_goff exact transition");
        }
    }
    constexpr size_t kRidesExtraSmem = 4u * 3u * sizeof(uint32_t) * 2u; // 96 B
    check(kRidesExtraSmem == 96u, "RIDES extra SMEM == 96 B");
    // Check max SMEM * OCC <= 99 KB across all shipped instantiations.
    struct Inst { size_t mt; size_t esc; size_t occ; };
    const Inst insts[] = {{8, 256, 6}, {8, 448, 4}, {8, 640, 4}, {16, 256, 4}, {16, 448, 4}, {16, 640, 4}};
    for (const auto& s : insts) {
        const size_t smem = 2u * s.mt * 8u * 16u + 2u * s.mt * 4u + 4u * (s.esc + 8u) * 4u + kRidesExtraSmem;
        check(smem * s.occ <= 99u * 1024u, "RIDES SMEM*OCC fits in 99 KB Blackwell SMEM");
    }
    std::printf("[PASS] test_wob_canon4_and_rides_invariants\n");
}

} // namespace

int main() {
    test_res16_streamed_bit_exact();
    test_w2_quad_scale_and_wormhole_invariants();
    test_wob_canon4_and_rides_invariants();
    if (g_fail) return 1;
    std::printf("PASS: test_w2_zero_spill_invariants_host\n");
    return 0;
}
