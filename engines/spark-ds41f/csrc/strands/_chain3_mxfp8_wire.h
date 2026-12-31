/* SPDX-License-Identifier: Apache-2.0
 * Packed MXFP8 Activation Wire Codec for 3-Node 2-Cable Open Chain (chain3 / net-sircl).
 *
 * On a 2-cable TP3 open daisy-chain (rank 0 <-> rank 1 [hub relay] <-> rank 2),
 * rank 1 relays all 0 <-> 2 traffic via CX-7 RoCEv2 hairpin, making wire bytes
 * the primary bottleneck.
 *
 * Wire layout per activation row of width K (K multiple of 128, e.g. K = 5120):
 *   - Raw BF16 wire row:          K * 2 bytes                  = 10,240 B/row
 *   - Packed MXFP8 wire packet:   K (E4M3) + K / 32 (UE8M0)    =  5,280 B/row
 *     * -48.4375% wire bytes (-4,960 B/row) over the 2-cable bottleneck!
 *     * 16-byte aligned per row (5280 % 16 == 0) for coalesced RDMA / uint4 copies.
 *     * Coalesces (values, scales) into 1 single contiguous wire slab -> cuts
 *       split PyNCCL all_gather collective launches by 50% on net-sircl!
 *     * Exact UE8M0 scale == 0 -> 2^-127 handling and finite-safe clamping.
 */

#ifndef SPARK_DS41_CHAIN3_MXFP8_WIRE_H
#define SPARK_DS41_CHAIN3_MXFP8_WIRE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define DS41_CHAIN3_SF_BLOCK 32u

static inline size_t ds41_chain3_bf16_row_bytes(size_t hidden) {
    return hidden * 2u;
}

static inline size_t ds41_chain3_wire_row_bytes(size_t hidden) {
    return hidden + (hidden / DS41_CHAIN3_SF_BLOCK);
}

static inline double ds41_chain3_wire_savings_pct(size_t hidden) {
    if (hidden == 0u) return 0.0;
    double bf16 = (double)ds41_chain3_bf16_row_bytes(hidden);
    double wire = (double)ds41_chain3_wire_row_bytes(hidden);
    return ((bf16 - wire) / bf16) * 100.0;
}

static inline float ds41_chain3_bf16_to_f32(uint16_t bits16) {
    uint32_t bits32 = (uint32_t)bits16 << 16;
    float out = 0.0f;
    memcpy(&out, &bits32, sizeof(out));
    return out;
}

static inline uint16_t ds41_chain3_f32_to_bf16_rn(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return (bits & 0x007FFFFFu) ? (uint16_t)((bits >> 16) | 0x0040u) : (uint16_t)(bits >> 16);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t)((bits + 0x00007FFFu + lsb) >> 16);
}

static inline float ds41_chain3_ue8m0_to_f32(uint8_t exp_u8) {
    if (exp_u8 == 0u) return 5.8774717541114375e-39f; /* exact 2^-127 */
    if (exp_u8 == 255u) return 0.0f;
    uint32_t bits = (uint32_t)exp_u8 << 23;
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint8_t ds41_chain3_ue8m0_ceil(float scale_f) {
    if (!(scale_f > 0.0f) || !isfinite(scale_f)) return 0u;
    uint32_t bits = 0u;
    memcpy(&bits, &scale_f, sizeof(bits));
    int e = (int)((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) e += 1;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    return (uint8_t)e;
}

/* IEEE FP8 E4M3FN (bias=7, max normal=448.0, no inf, 0x7F/0xFF=NaN) encode/decode. */
static inline float ds41_chain3_e4m3_to_f32(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp  = (b >> 3) & 0xF;
    int mant = b & 0x7;
    float v;
    if (exp == 0) {
        v = ldexpf((float)mant, -9);
    } else if (exp == 15 && mant == 7) {
        v = 0.0f;
    } else {
        v = ldexpf(1.0f + (float)mant * 0.125f, exp - 7);
    }
    return sign ? -v : v;
}

static inline uint8_t ds41_chain3_f32_to_e4m3(float x) {
    if (!isfinite(x) || x == 0.0f) return 0u;
    uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    /* Subnormal region: < 2^-6 = 0.015625, step 2^-9. */
    if (ax < 0.015625f) {
        int m = (int)rintf(ax * 512.0f);
        if (m <= 0) return sign;
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)m);
    }
    int e_unb = 0;
    float frac = frexpf(ax, &e_unb); /* ax = frac * 2^e_unb, frac in [0.5, 1.0) */
    int exp = (e_unb - 1) + 7;
    float sig = (frac * 2.0f - 1.0f) * 8.0f; /* in [0, 8) */
    int mant = (int)rintf(sig);
    if (mant >= 8) {
        mant = 0;
        exp += 1;
    }
    if (exp >= 15 && mant >= 7) {
        return (uint8_t)(sign | 0x7Eu);
    }
    if (exp <= 0) return sign;
    return (uint8_t)(sign | ((uint8_t)exp << 3) | (uint8_t)(mant & 7));
}

/* Bit-exact lossless pack of pre-quantized MXFP8Rows (values [rows, hidden], scales [rows, hidden/32])
 * into a single 16-byte-aligned contiguous wire buffer [rows, hidden + hidden/32]. */
static inline int ds41_chain3_pack_mxfp8_rows(
    const uint8_t *values,
    const uint8_t *scales,
    size_t rows,
    size_t hidden,
    uint8_t *wire_out
) {
    if ((hidden & 127u) != 0u) return -1;
    size_t sf_cols = hidden / DS41_CHAIN3_SF_BLOCK;
    size_t wire_stride = hidden + sf_cols;
    for (size_t r = 0u; r < rows; r++) {
        uint8_t *dst = wire_out + r * wire_stride;
        memcpy(dst, values + r * hidden, hidden);
        memcpy(dst + hidden, scales + r * sf_cols, sf_cols);
    }
    return 0;
}

/* Bit-exact lossless unpack of wire buffer [rows, hidden + hidden/32] back into
 * separate MXFP8Rows tensors (values [rows, hidden], scales [rows, hidden/32]). */
static inline int ds41_chain3_unpack_mxfp8_rows(
    const uint8_t *wire_in,
    size_t rows,
    size_t hidden,
    uint8_t *values_out,
    uint8_t *scales_out
) {
    if ((hidden & 127u) != 0u) return -1;
    size_t sf_cols = hidden / DS41_CHAIN3_SF_BLOCK;
    size_t wire_stride = hidden + sf_cols;
    for (size_t r = 0u; r < rows; r++) {
        const uint8_t *src = wire_in + r * wire_stride;
        memcpy(values_out + r * hidden, src, hidden);
        memcpy(scales_out + r * sf_cols, src + hidden, sf_cols);
    }
    return 0;
}

/* Quantize BF16 activations [rows, hidden] into packed MXFP8 wire packets (-48.4% wire bytes). */
static inline int ds41_chain3_bf16_to_wire_mxfp8(
    const uint16_t *src_bf16,
    size_t rows,
    size_t hidden,
    uint8_t *wire_out
) {
    if ((hidden & 127u) != 0u) return -1;
    size_t sf_cols = hidden / DS41_CHAIN3_SF_BLOCK;
    size_t wire_stride = hidden + sf_cols;
    for (size_t r = 0u; r < rows; r++) {
        const uint16_t *row_in = src_bf16 + r * hidden;
        uint8_t *val_dst = wire_out + r * wire_stride;
        uint8_t *sf_dst  = val_dst + hidden;
        for (size_t b = 0u; b < sf_cols; b++) {
            float blk[DS41_CHAIN3_SF_BLOCK];
            float amax = 0.0f;
            for (unsigned i = 0u; i < DS41_CHAIN3_SF_BLOCK; i++) {
                float v = ds41_chain3_bf16_to_f32(row_in[b * DS41_CHAIN3_SF_BLOCK + i]);
                if (!isfinite(v)) v = 0.0f;
                blk[i] = v;
                float av = fabsf(v);
                if (av > amax) amax = av;
            }
            uint8_t exp_u8 = ds41_chain3_ue8m0_ceil(amax / 448.0f);
            sf_dst[b] = exp_u8;
            float inv_scale = 0.0f;
            if (exp_u8 > 0u) {
                uint32_t inv_bits = (uint32_t)(254u - exp_u8) << 23;
                memcpy(&inv_scale, &inv_bits, sizeof(inv_scale));
            }
            for (unsigned i = 0u; i < DS41_CHAIN3_SF_BLOCK; i++) {
                val_dst[b * DS41_CHAIN3_SF_BLOCK + i] = ds41_chain3_f32_to_e4m3(blk[i] * inv_scale);
            }
        }
    }
    return 0;
}

/* Dequantize packed MXFP8 wire packets back to BF16 [rows, hidden]. */
static inline int ds41_chain3_wire_mxfp8_to_bf16(
    const uint8_t *wire_in,
    size_t rows,
    size_t hidden,
    uint16_t *dst_bf16
) {
    if ((hidden & 127u) != 0u) return -1;
    size_t sf_cols = hidden / DS41_CHAIN3_SF_BLOCK;
    size_t wire_stride = hidden + sf_cols;
    for (size_t r = 0u; r < rows; r++) {
        const uint8_t *val_src = wire_in + r * wire_stride;
        const uint8_t *sf_src  = val_src + hidden;
        uint16_t *row_out = dst_bf16 + r * hidden;
        for (size_t b = 0u; b < sf_cols; b++) {
            float sc = ds41_chain3_ue8m0_to_f32(sf_src[b]);
            for (unsigned i = 0u; i < DS41_CHAIN3_SF_BLOCK; i++) {
                float v = ds41_chain3_e4m3_to_f32(val_src[b * DS41_CHAIN3_SF_BLOCK + i]) * sc;
                row_out[b * DS41_CHAIN3_SF_BLOCK + i] = ds41_chain3_f32_to_bf16_rn(v);
            }
        }
    }
    return 0;
}

#endif /* SPARK_DS41_CHAIN3_MXFP8_WIRE_H */
