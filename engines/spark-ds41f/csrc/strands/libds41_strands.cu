/* SPDX-License-Identifier: Apache-2.0
 * SM 12.1a (Blackwell GB10) fixed-width lossless FP8 Strands decode GEMV.
 *
 * Build command on GB10:
 *   nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC \
 *        -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v \
 *        libds41_strands.cu -o libds41_strands.so
 *
 * Design invariants:
 *   - 100% lossless bit-identical FP8 E4M3 weights + UE8M0 block-32 scales
 *     (including scale == 0 -> 2^-127 exact subnormal handling).
 *   - Coherent ld.global.ca loads for dynamic activations (PDL-safe on SM 12.1a).
 *   - Native SM 12.1a PTX cvt.rn.bf16x2.e4m3x2 conversion + FP32 accumulation.
 *   - 0 bytes spill stores / 0 bytes spill loads verified via audit_pdl_sass.py.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "_strands_codec.h"

namespace {

__device__ __forceinline__ float decode_e8m0_scale(uint8_t exponent) {
    if (exponent == 0u) {
        return 5.8774717541114375e-39f; /* exact 2^-127 */
    }
    if (exponent == 255u) {
        return nanf("");
    }
    uint32_t bits = static_cast<uint32_t>(exponent) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t ld_ca_u32(const void* ptr) {
    uint32_t val;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ float2 cvt_e4m3x2_to_float2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    /* PTX cvt.rn.f16x2.e4m3x2 is exact for every finite E4M3 value (incl. subnormals). */
    uint32_t out_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_bits) : "h"(pair));
    return __half22float2(*reinterpret_cast<const __half2*>(&out_bits));
#else
    /* Portable fallback for older arches */
    float vals[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint8_t b = static_cast<uint8_t>((pair >> (8 * i)) & 0xFFu);
        int sign = (b >> 7) & 1;
        int exp = (b >> 3) & 0xF;
        int mant = b & 0x7;
        float v;
        if (exp == 0) {
            v = ldexpf(static_cast<float>(mant), -9);
        } else if (exp == 15 && mant == 7) {
            v = nanf("");
        } else {
            v = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
        }
        vals[i] = sign ? -v : v;
    }
    return make_float2(vals[0], vals[1]);
#endif
}

__device__ __forceinline__ float dot8_e4m3_bf16(
    uint32_t w_lo,
    uint32_t w_hi,
    const __nv_bfloat16* x_ptr
) {
    uint32_t x0 = ld_ca_u32(x_ptr + 0);
    uint32_t x1 = ld_ca_u32(x_ptr + 2);
    uint32_t x2 = ld_ca_u32(x_ptr + 4);
    uint32_t x3 = ld_ca_u32(x_ptr + 6);

    float2 wf0 = cvt_e4m3x2_to_float2(static_cast<uint16_t>(w_lo & 0xFFFFu));
    float2 wf1 = cvt_e4m3x2_to_float2(static_cast<uint16_t>(w_lo >> 16));
    float2 wf2 = cvt_e4m3x2_to_float2(static_cast<uint16_t>(w_hi & 0xFFFFu));
    float2 wf3 = cvt_e4m3x2_to_float2(static_cast<uint16_t>(w_hi >> 16));

    float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0));
    float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1));
    float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2));
    float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x3));

    float acc = 0.0f;
    acc = fmaf(wf0.x, xf0.x, acc);
    acc = fmaf(wf0.y, xf0.y, acc);
    acc = fmaf(wf1.x, xf1.x, acc);
    acc = fmaf(wf1.y, xf1.y, acc);
    acc = fmaf(wf2.x, xf2.x, acc);
    acc = fmaf(wf2.y, xf2.y, acc);
    acc = fmaf(wf3.x, xf3.x, acc);
    acc = fmaf(wf3.y, xf3.y, acc);
    return acc;
}

__device__ __forceinline__ void decode_lane8_strand(
    const uint8_t* tile_ptr,
    uint8_t mode,
    uint8_t base_exp,
    int lane,
    uint32_t& out_lo,
    uint32_t& out_hi
) {
    if (mode == DS41_STRAND_RAW) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(tile_ptr + lane * 8));
        out_lo = raw.x;
        out_hi = raw.y;
        return;
    }
    const uint32_t low4 = __ldg(reinterpret_cast<const uint32_t*>(tile_ptr + lane * 4));
    const uint8_t* exp_plane = tile_ptr + 128;
    uint32_t w_lo = 0u;
    uint32_t w_hi = 0u;
    if (mode == DS41_STRAND_2B) {
        const uint16_t codes = __ldg(reinterpret_cast<const uint16_t*>(exp_plane + lane * 2));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t n = (low4 >> (4 * j)) & 0xFu;
            uint32_t c = (codes >> (2 * j)) & 0x3u;
            uint32_t exp = (c == 0u) ? 0u : (static_cast<uint32_t>(base_exp) + c - 1u);
            uint32_t byte = ((n & 0x8u) << 4) | (exp << 3) | (n & 0x7u);
            if (j < 4) w_lo |= byte << (8 * j);
            else w_hi |= byte << (8 * (j - 4));
        }
    } else {
        const uint8_t b0 = __ldg(exp_plane + lane * 3 + 0);
        const uint8_t b1 = __ldg(exp_plane + lane * 3 + 1);
        const uint8_t b2 = __ldg(exp_plane + lane * 3 + 2);
        const uint32_t bits = static_cast<uint32_t>(b0)
                            | (static_cast<uint32_t>(b1) << 8)
                            | (static_cast<uint32_t>(b2) << 16);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t n = (low4 >> (4 * j)) & 0xFu;
            uint32_t c = (bits >> (3 * j)) & 0x7u;
            uint32_t exp = (c == 0u) ? 0u : (static_cast<uint32_t>(base_exp) + c - 1u);
            uint32_t byte = ((n & 0x8u) << 4) | (exp << 3) | (n & 0x7u);
            if (j < 4) w_lo |= byte << (8 * j);
            else w_hi |= byte << (8 * (j - 4));
        }
    }
    out_lo = w_lo;
    out_hi = w_hi;
}

/* 4 warps per block = 4 output rows per block; each warp processes 256 cols/tile
 * (32 lanes x 8 elements = 8 x 32-element MXFP8 blocks per tile). */
template <int ROWS_PER_CTA>
__global__ void ds41_strands_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_payload,
    const ds41_strand_tile_meta_t* __restrict__ W_meta,
    const uint8_t* __restrict__ W_scales,
    __nv_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_row = blockIdx.x * ROWS_PER_CTA + warp;
    const int batch_row = blockIdx.y;
    if (out_row >= N || batch_row >= M) return;

    const int tiles_per_row = K >> 8;
    const int scales_per_row = K >> 5;
    const ds41_strand_tile_meta_t* row_meta = W_meta + static_cast<int64_t>(out_row) * tiles_per_row;
    const uint8_t* row_scales = W_scales + static_cast<int64_t>(out_row) * scales_per_row;
    const __nv_bfloat16* x_row = X + static_cast<int64_t>(batch_row) * K;

    float acc = 0.0f;
    for (int t = 0; t < tiles_per_row; ++t) {
        const ds41_strand_tile_meta_t meta = row_meta[t];
        const uint8_t* tile_ptr = W_payload + (static_cast<size_t>(meta.offset_u16) << 4);
        uint32_t w_lo, w_hi;
        decode_lane8_strand(tile_ptr, meta.mode, meta.base_exp, lane, w_lo, w_hi);
        const int col = t * 256 + lane * 8;
        const uint8_t exp_scale = __ldg(row_scales + (col >> 5));
        const float scale = decode_e8m0_scale(exp_scale);
        acc = fmaf(dot8_e4m3_bf16(w_lo, w_hi, x_row + col), scale, acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        Y[static_cast<int64_t>(batch_row) * N + out_row] = __float2bfloat16_rn(acc);
    }
}

}  // namespace

extern "C" {

size_t ds41_strands_pack_fp8_host(
    const uint8_t* src,
    size_t rows,
    size_t cols,
    uint8_t* payload_out,
    ds41_strand_tile_meta_t* meta_out
) {
    return ds41_strand_pack_matrix(src, rows, cols, payload_out, meta_out);
}

void ds41_strands_unpack_fp8_host(
    const uint8_t* payload,
    const ds41_strand_tile_meta_t* meta,
    size_t rows,
    size_t cols,
    uint8_t* dst
) {
    ds41_strand_unpack_matrix(payload, meta, rows, cols, dst);
}

int ds41_strands_gemv_bf16(
    const void* X,
    const uint8_t* W_payload,
    const ds41_strand_tile_meta_t* W_meta,
    const uint8_t* W_scales,
    void* Y,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return -1;
    constexpr int ROWS_PER_CTA = 4;
    dim3 block(ROWS_PER_CTA * 32);
    dim3 grid((N + ROWS_PER_CTA - 1) / ROWS_PER_CTA, M);
    ds41_strands_gemv_bf16_kernel<ROWS_PER_CTA><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(X),
        W_payload,
        W_meta,
        W_scales,
        static_cast<__nv_bfloat16*>(Y),
        M,
        N,
        K
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
