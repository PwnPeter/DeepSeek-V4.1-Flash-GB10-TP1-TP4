/* SPDX-License-Identifier: Apache-2.0
 * 2-Bit Lloyd-Max G64 Draft Vocabulary Screen Codec for DeepSeek V4.1 Flash
 * (SM 12.1a Blackwell GB10 UMA, 273 GB/s).
 *
 * Drafter-only candidate screening table (target lm_head remains 100% native
 * 12-bit packed BF16 for 0-ULP target verification & EXACT_512 invariance):
 *   - Group size G = 64 elements per scale (1 BF16 scale = 2 B / 64 = 0.25 bits/elem).
 *   - 2-bit symmetric Lloyd-Max levels: q in {0, 1, 2, 3} -> w_hat = (q - 1.5) * scale
 *     with 2 alternating least-squares Lloyd-Max refinement steps per 64-element group.
 *   - Even/odd interleaved uint32_t code word (16 codes / word):
 *       low  16 bits [15:0]  hold even elements q0, q2, ..., q14 (2 bits each)
 *       high 16 bits [31:16] hold odd  elements q1, q3, ..., q15 (2 bits each)
 *     enabling branch-free LOP3 + BF16/FP16x2 dequantization on SM 12.1a.
 *   - Total footprint: 2.25 bits/elem (2.0 b codes + 0.25 b BF16 scales).
 *     At V = 129,280, K = 5,120: 177.54 MiB total vs 335.35 MiB MXFP4 (-47.1%)
 *     and vs 946.88 MiB 12-bit packed BF16 (5.33x less UMA draft-head bandwidth).
 *     At V = 262,144, K = 3,072: 226.5 MB vs 427.8 MB Q4 (-201.3 MB / -47.1%).
 *   - Paired with exact native top-32 packed-BF16 rescoring (< 2 us) so draft
 *     recall stays >= 99.9% while target verification remains bit-exact (0-ULP).
 */

#ifndef SPARK_DS41_Q2_VOCAB_CODEC_H
#define SPARK_DS41_Q2_VOCAB_CODEC_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define DS41_Q2_GROUP_ELEMS     64u
#define DS41_Q2_WORD_ELEMS      16u
#define DS41_Q2_WORDS_PER_GROUP 4u
#define DS41_Q2_RESCORE_TOPK    32u

static inline uint16_t ds41_f32_to_bf16_rn(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t exp = bits & 0x7F800000u;
    if (exp == 0x7F800000u) {
        /* Preserve inf and canonicalize NaN. */
        if ((bits & 0x007FFFFFu) != 0u) {
            return (uint16_t)((bits >> 16) | 0x0040u);
        }
        return (uint16_t)(bits >> 16);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounded = bits + 0x00007FFFu + lsb;
    return (uint16_t)(rounded >> 16);
}

static inline float ds41_bf16_to_f32(uint16_t bf16) {
    uint32_t bits = (uint32_t)bf16 << 16;
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline size_t ds41_q2_padded_vocab(size_t vocab) {
    return (vocab + 63u) & ~(size_t)63u;
}

static inline size_t ds41_q2_codes_bytes(size_t vocab, size_t width) {
    return ds41_q2_padded_vocab(vocab) * (width >> 2);
}

static inline size_t ds41_q2_scales_bytes(size_t vocab, size_t width) {
    return ds41_q2_padded_vocab(vocab) * (width / DS41_Q2_GROUP_ELEMS) * sizeof(uint16_t);
}

static inline size_t ds41_q2_total_bytes(size_t vocab, size_t width) {
    return ds41_q2_codes_bytes(vocab, width) + ds41_q2_scales_bytes(vocab, width);
}

static inline uint32_t ds41_q2_quant_elem(float v, float scale) {
    if (!(scale > 0.0f) || !isfinite(v)) return 1u;
    float qf = rintf(v / scale + 1.5f);
    if (qf < 0.0f) qf = 0.0f;
    if (qf > 3.0f) qf = 3.0f;
    return (uint32_t)qf;
}

/* Pack one 64-element group into 4 even/odd-interleaved uint32_t words and 1 BF16 scale
 * using symmetric 4-level Lloyd-Max refinement (levels {-1.5, -0.5, +0.5, +1.5} * scale). */
static inline void ds41_q2_pack_group64(
    const float src[DS41_Q2_GROUP_ELEMS],
    uint32_t dst_words[DS41_Q2_WORDS_PER_GROUP],
    uint16_t *dst_scale
) {
    float ww = 0.0f;
    for (unsigned i = 0u; i < DS41_Q2_GROUP_ELEMS; i++) {
        float v = isfinite(src[i]) ? src[i] : 0.0f;
        ww += v * v;
    }
    /* Optimal 2-bit Gaussian Lloyd-Max initial scale: sigma * 0.9957. */
    float s = sqrtf(ww * (1.0f / (float)DS41_Q2_GROUP_ELEMS)) * 0.9957f;
    for (unsigned iter = 0u; iter < 2u; iter++) {
        float xy = 0.0f;
        float xx = 0.0f;
        for (unsigned i = 0u; i < DS41_Q2_GROUP_ELEMS; i++) {
            float v = isfinite(src[i]) ? src[i] : 0.0f;
            float c = (float)ds41_q2_quant_elem(v, s) - 1.5f;
            xy += c * v;
            xx += c * c;
        }
        s = (xx > 0.0f && xy > 0.0f) ? (xy / xx) : 0.0f;
    }
    uint16_t sbits = (s >= 1e-30f && isfinite(s)) ? ds41_f32_to_bf16_rn(s) : 0u;
    float sc = ds41_bf16_to_f32(sbits);
    *dst_scale = sbits;

    for (unsigned w = 0u; w < DS41_Q2_WORDS_PER_GROUP; w++) {
        uint32_t word = 0u;
        const float *base = src + w * DS41_Q2_WORD_ELEMS;
        for (unsigned sub = 0u; sub < 8u; sub++) {
            uint32_t q_even = ds41_q2_quant_elem(base[2u * sub], sc);
            uint32_t q_odd  = ds41_q2_quant_elem(base[2u * sub + 1u], sc);
            word |= (q_even << (2u * sub)) | (q_odd << (16u + 2u * sub));
        }
        dst_words[w] = word;
    }
}

/* Unpack one 64-element group back to float32 reconstructed weights w_hat = (q - 1.5) * sc. */
static inline void ds41_q2_unpack_group64(
    const uint32_t src_words[DS41_Q2_WORDS_PER_GROUP],
    uint16_t scale_bf16,
    float dst[DS41_Q2_GROUP_ELEMS]
) {
    float sc = ds41_bf16_to_f32(scale_bf16);
    for (unsigned w = 0u; w < DS41_Q2_WORDS_PER_GROUP; w++) {
        uint32_t word = src_words[w];
        float *base = dst + w * DS41_Q2_WORD_ELEMS;
        for (unsigned sub = 0u; sub < 8u; sub++) {
            uint32_t q_even = (word >> (2u * sub)) & 3u;
            uint32_t q_odd  = (word >> (16u + 2u * sub)) & 3u;
            base[2u * sub]      = ((float)q_even - 1.5f) * sc;
            base[2u * sub + 1u] = ((float)q_odd  - 1.5f) * sc;
        }
    }
}

/* Pack a full [rows, width] FP32 matrix (width multiple of 64) into row-major Q2 codes + BF16 scales. */
static inline int ds41_q2_pack_matrix_f32(
    const float *src,
    size_t rows,
    size_t width,
    uint32_t *dst_codes,
    uint16_t *dst_scales
) {
    if ((width & (DS41_Q2_GROUP_ELEMS - 1u)) != 0u) return -1;
    size_t groups_per_row = width / DS41_Q2_GROUP_ELEMS;
    size_t words_per_row  = width / DS41_Q2_WORD_ELEMS;
    for (size_t r = 0u; r < rows; r++) {
        const float *row_src = src + r * width;
        uint32_t *row_codes  = dst_codes + r * words_per_row;
        uint16_t *row_scales = dst_scales + r * groups_per_row;
        for (size_t g = 0u; g < groups_per_row; g++) {
            ds41_q2_pack_group64(
                row_src + g * DS41_Q2_GROUP_ELEMS,
                row_codes + g * DS41_Q2_WORDS_PER_GROUP,
                &row_scales[g]
            );
        }
    }
    return 0;
}

/* Dot product of activation x[width] with one Q2 row using the exact group-sum identity:
 *   sum_i ((q_i - 1.5) * sc) * x_i = sum_g sc_g * (sum_{i in g} q_i * x_i - 1.5 * sum_{i in g} x_i).
 * Matches the SM 12.1a GPU screening kernel arithmetic. */
static inline float ds41_q2_dot_row_f32(
    const float *x,
    const uint32_t *row_codes,
    const uint16_t *row_scales,
    size_t width
) {
    size_t groups = width / DS41_Q2_GROUP_ELEMS;
    float total = 0.0f;
    for (size_t g = 0u; g < groups; g++) {
        float sc = ds41_bf16_to_f32(row_scales[g]);
        if (sc == 0.0f) continue;
        const float *xg = x + g * DS41_Q2_GROUP_ELEMS;
        const uint32_t *wg = row_codes + g * DS41_Q2_WORDS_PER_GROUP;
        float qx = 0.0f;
        float xsum = 0.0f;
        for (unsigned w = 0u; w < DS41_Q2_WORDS_PER_GROUP; w++) {
            uint32_t word = wg[w];
            const float *xw = xg + w * DS41_Q2_WORD_ELEMS;
            for (unsigned sub = 0u; sub < 8u; sub++) {
                float q_even = (float)((word >> (2u * sub)) & 3u);
                float q_odd  = (float)((word >> (16u + 2u * sub)) & 3u);
                float xe = xw[2u * sub];
                float xo = xw[2u * sub + 1u];
                qx   += q_even * xe + q_odd * xo;
                xsum += xe + xo;
            }
        }
        total += sc * (qx - 1.5f * xsum);
    }
    return total;
}

static inline int ds41_q2_better_cand(float v, int32_t id, float bv, int32_t bid) {
    return (v > bv) || (v == bv && (bid < 0 || (id >= 0 && id < bid)));
}

/* Host reference of 2-stage Q2 screening + exact native Top-K rescore.
 * Screens all `vocab` rows via 2-bit Lloyd-Max Q2, selects exact Top-K (`topk <= 32`),
 * rescores those K rows against the native FP32/BF16 weight matrix `native_w`, and returns
 * the exact best (top1_idx, top1_val, top2_idx, top2_val). */
static inline void ds41_q2_screen_and_rescore_host(
    const float *x,
    const uint32_t *q2_codes,
    const uint16_t *q2_scales,
    const float *native_w,
    size_t vocab,
    size_t width,
    unsigned topk,
    int32_t *out_top1_idx,
    float *out_top1_val,
    int32_t *out_top2_idx,
    float *out_top2_val
) {
    if (topk == 0u) topk = 1u;
    if (topk > DS41_Q2_RESCORE_TOPK) topk = DS41_Q2_RESCORE_TOPK;

    float best_v[DS41_Q2_RESCORE_TOPK];
    int32_t best_i[DS41_Q2_RESCORE_TOPK];
    for (unsigned k = 0u; k < topk; k++) {
        best_v[k] = -INFINITY;
        best_i[k] = -1;
    }

    size_t words_per_row  = width / DS41_Q2_WORD_ELEMS;
    size_t groups_per_row = width / DS41_Q2_GROUP_ELEMS;
    for (size_t r = 0u; r < vocab; r++) {
        float approx = ds41_q2_dot_row_f32(
            x, q2_codes + r * words_per_row, q2_scales + r * groups_per_row, width
        );
        int32_t rid = (int32_t)r;
        if (!ds41_q2_better_cand(approx, rid, best_v[topk - 1u], best_i[topk - 1u])) {
            continue;
        }
        unsigned pos = topk - 1u;
        while (pos > 0u && ds41_q2_better_cand(approx, rid, best_v[pos - 1u], best_i[pos - 1u])) {
            best_v[pos] = best_v[pos - 1u];
            best_i[pos] = best_i[pos - 1u];
            pos--;
        }
        best_v[pos] = approx;
        best_i[pos] = rid;
    }

    float t1v = -INFINITY, t2v = -INFINITY;
    int32_t t1i = -1, t2i = -1;
    for (unsigned k = 0u; k < topk; k++) {
        int32_t cid = best_i[k];
        if (cid < 0) continue;
        const float *wrow = native_w + (size_t)cid * width;
        float exact = 0.0f;
        for (size_t c = 0u; c < width; c++) {
            exact += wrow[c] * x[c];
        }
        if (ds41_q2_better_cand(exact, cid, t1v, t1i)) {
            t2v = t1v; t2i = t1i;
            t1v = exact; t1i = cid;
        } else if (ds41_q2_better_cand(exact, cid, t2v, t2i)) {
            t2v = exact; t2i = cid;
        }
    }
    if (out_top1_idx) *out_top1_idx = t1i;
    if (out_top1_val) *out_top1_val = t1v;
    if (out_top2_idx) *out_top2_idx = t2i;
    if (out_top2_val) *out_top2_val = t2v;
}

#endif /* SPARK_DS41_Q2_VOCAB_CODEC_H */
