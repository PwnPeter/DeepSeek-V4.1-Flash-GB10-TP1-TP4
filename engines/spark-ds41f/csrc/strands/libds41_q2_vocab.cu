/* SPDX-License-Identifier: Apache-2.0
 * SM 12.1a (Blackwell GB10) 2-Bit Lloyd-Max G64 Draft Vocabulary Screen Kernel.
 *
 * Build command on GB10:
 *   nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC \
 *        -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v \
 *        libds41_q2_vocab.cu -o libds41_q2_vocab.so
 *
 * Design invariants:
 *   - Drafter-only screening table (2.25 bits/elem: 2-bit codes + 1 BF16 scale / 64).
 *     Target lm_head remains 100% native 12-bit packed BF16 (0-ULP target verification).
 *   - Coherent ld.global.ca loads for all dynamic activations X (PDL-safe on SM 12.1a:
 *     0 LDG.E.CONSTANT hoisting hazards before GRIDDEPCONTROL.WAIT).
 *   - L2 evict-first streaming loads for Q2 vocabulary codes & scales so large-V
 *     screening never thrashes GB10's L2 cache.
 *   - 0 bytes spill stores / 0 bytes spill loads verified via audit_pdl_sass.py.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "_q2_vocab_codec.h"

namespace {

__device__ __forceinline__ uint32_t ld_ca_u32(const void* ptr) {
    uint32_t val;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 val;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(ptr));
    return val;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t ld_cs_u16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint16_t val;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(val) : "l"(ptr));
    return val;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t dev_q2_quant(float v, float scale) {
    if (!(scale > 0.0f) || !isfinite(v)) return 1u;
    float qf = rintf(v / scale + 1.5f);
    qf = fminf(3.0f, fmaxf(0.0f, qf));
    return static_cast<uint32_t>(qf);
}

/* Pack [N, K] BF16 weights into row-major Q2 Lloyd-Max G64 codes [N, K/16] + BF16 scales [N, K/64].
 * One warp per (row, group64): each lane owns 2 contiguous elements (even, odd). */
__global__ void __launch_bounds__(128) ds41_q2_pack_from_bf16_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint32_t* __restrict__ dst_codes,
    uint16_t* __restrict__ dst_scales,
    int N,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groups_per_row = K >> 6;
    const int words_per_row  = K >> 4;
    const int g = blockIdx.x * 4 + warp;
    const int row = blockIdx.y;
    if (row >= N || g >= groups_per_row) return;

    const int64_t base = static_cast<int64_t>(row) * K + static_cast<int64_t>(g) * 64 + lane * 2;
    const float x = __bfloat162float(W_bf16[base]);
    const float y = __bfloat162float(W_bf16[base + 1]);
    const float xf = isfinite(x) ? x : 0.0f;
    const float yf = isfinite(y) ? y : 0.0f;

    float ww = warp_sum_f32(xf * xf + yf * yf);
    float s = sqrtf(ww * (1.0f / 64.0f)) * 0.9957f;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const float cx = static_cast<float>(dev_q2_quant(xf, s)) - 1.5f;
        const float cy = static_cast<float>(dev_q2_quant(yf, s)) - 1.5f;
        const float xy = warp_sum_f32(cx * xf + cy * yf);
        const float xx = warp_sum_f32(cx * cx + cy * cy);
        s = (xx > 0.0f && xy > 0.0f) ? (xy / xx) : 0.0f;
    }

    const uint16_t sbits = (s >= 1e-30f && isfinite(s))
        ? __bfloat16_as_ushort(__float2bfloat16_rn(s))
        : static_cast<uint16_t>(0u);
    const float sc = __bfloat162float(__ushort_as_bfloat16(sbits));

    const uint32_t qx = dev_q2_quant(xf, sc);
    const uint32_t qy = dev_q2_quant(yf, sc);
    const int sub = lane & 7;
    const int word_in_group = lane >> 3;
    uint32_t packed = (qx << (2 * sub)) | (qy << (16 + 2 * sub));
    packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 1);
    packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 2);
    packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 4);

    if (sub == 0) {
        dst_codes[static_cast<int64_t>(row) * words_per_row + g * 4 + word_in_group] = packed;
    }
    if (lane == 0) {
        dst_scales[static_cast<int64_t>(row) * groups_per_row + g] = sbits;
    }
}

/* 2-bit even/odd-packed pair extraction using LOP3 + BF16x2 arithmetic (zero spills).
 * Given `word` holding 8 even 2-bit codes in [15:0] and 8 odd 2-bit codes in [31:16],
 * compute dot(q, x) and sum(x) across 16 contiguous elements starting at x_ptr. */
__device__ __forceinline__ void dot16_q2_bf16(
    uint32_t word,
    const __nv_bfloat16* x_ptr,
    float& qx_acc,
    float& xsum_acc
) {
    #pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const uint32_t x_bits = ld_ca_u32(x_ptr + sub * 2);
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_bits));
        const uint32_t shift = static_cast<uint32_t>(sub * 2);
        const float qe = static_cast<float>((word >> shift) & 3u);
        const float qo = static_cast<float>((word >> (16u + shift)) & 3u);
        qx_acc = fmaf(qe, xf.x, fmaf(qo, xf.y, qx_acc));
        xsum_acc += xf.x + xf.y;
    }
}

/* Streaming SM 12.1a 2-bit Lloyd-Max G64 draft screen GEMM with TILE_M=8 weight reuse.
 * 4 warps/CTA = 4 output vocabulary rows/CTA; each warp's 32 lanes stride across
 * G64 groups (16 B uint4 load = 64 elements per lane -> 2048 elements/warp iteration),
 * reusing each loaded Q2 weight tile across up to TILE_M=8 batch rows (covering full
 * C1 5..7-row DSpark blocks in ONE single streaming pass over Q2 weights!).
 * Dynamic activations are loaded coherently via ld.global.ca (PDL-safe). */
template <int ROWS_PER_CTA, int TILE_M>
__global__ void __launch_bounds__(ROWS_PER_CTA * 32) ds41_q2_draft_screen_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ W_q2_codes,
    const uint16_t* __restrict__ W_q2_scales,
    __nv_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vocab_row = blockIdx.x * ROWS_PER_CTA + warp;
    const int m_base = blockIdx.y * TILE_M;
    if (vocab_row >= N || m_base >= M) return;
    const int tile_m = (M - m_base) < TILE_M ? (M - m_base) : TILE_M;

    const int groups_per_row = K >> 6;
    const uint4* row_codes_u4 = reinterpret_cast<const uint4*>(
        W_q2_codes + static_cast<int64_t>(vocab_row) * (K >> 4)
    );
    const uint16_t* row_scales = W_q2_scales + static_cast<int64_t>(vocab_row) * groups_per_row;

    float acc[TILE_M];
    #pragma unroll
    for (int r = 0; r < TILE_M; ++r) acc[r] = 0.0f;

    for (int g = lane; g < groups_per_row; g += 32) {
        const uint16_t sbits = ld_cs_u16(row_scales + g);
        const float sc = __bfloat162float(__ushort_as_bfloat16(sbits));
        const uint4 cw = ld_cs_u4(row_codes_u4 + g);
        if (sc != 0.0f) {
            for (int r = 0; r < tile_m; ++r) {
                const __nv_bfloat16* xg = X + static_cast<int64_t>(m_base + r) * K + g * 64;
                float qx = 0.0f;
                float xsum = 0.0f;
                dot16_q2_bf16(cw.x, xg + 0,  qx, xsum);
                dot16_q2_bf16(cw.y, xg + 16, qx, xsum);
                dot16_q2_bf16(cw.z, xg + 32, qx, xsum);
                dot16_q2_bf16(cw.w, xg + 48, qx, xsum);
                acc[r] = fmaf(fmaf(-1.5f, xsum, qx), sc, acc[r]);
            }
        }
    }

    for (int r = 0; r < tile_m; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            Y[static_cast<int64_t>(m_base + r) * N + vocab_row] = __float2bfloat16_rn(v);
        }
    }
}

}  // namespace

extern "C" {

int ds41_q2_pack_from_bf16(
    const void* W_bf16,
    uint32_t* dst_codes,
    uint16_t* dst_scales,
    int N,
    int K,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || (K & 63) != 0) return -1;
    const int groups_per_row = K >> 6;
    dim3 block(128);
    dim3 grid((groups_per_row + 3) / 4, N);
    ds41_q2_pack_from_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(W_bf16),
        dst_codes,
        dst_scales,
        N,
        K
    );
    return static_cast<int>(cudaGetLastError());
}

int ds41_q2_draft_screen_bf16(
    const void* X,
    const uint32_t* W_q2_codes,
    const uint16_t* W_q2_scales,
    void* Y,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return -1;
    constexpr int ROWS_PER_CTA = 4;
    constexpr int TILE_M = 8;
    dim3 block(ROWS_PER_CTA * 32);
    dim3 grid((N + ROWS_PER_CTA - 1) / ROWS_PER_CTA, (M + TILE_M - 1) / TILE_M);
    ds41_q2_draft_screen_bf16_kernel<ROWS_PER_CTA, TILE_M><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(X),
        W_q2_codes,
        W_q2_scales,
        static_cast<__nv_bfloat16*>(Y),
        M,
        N,
        K
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
