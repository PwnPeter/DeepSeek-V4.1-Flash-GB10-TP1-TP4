/* SPDX-License-Identifier: Apache-2.0
 * Fixed-width 100% lossless FP8 E4M3 exponent-strand codec for SM 12.1a decode GEMV.
 *
 * Each 256-element tile (8 x 32-element MXFP8 scale blocks) is stored with 16-byte
 * (uint4) payload alignment in one of three exact, bit-identical modes:
 *   - DS41_STRAND_RAW (0): 256 B raw E4M3 bytes (16 x uint4)
 *   - DS41_STRAND_3B  (1): 128 B sign+mantissa nibbles + 96 B 3-bit exp codes = 224 B (14 x uint4, 87.5%)
 *   - DS41_STRAND_2B  (2): 128 B sign+mantissa nibbles + 64 B 2-bit exp codes = 192 B (12 x uint4, 75.0%)
 *
 * Code 0 always represents exp == 0 (preserving +0.0, -0.0, and all E4M3 subnormals
 * bit-for-bit). Nonzero code c represents exp = base_exp + (c - 1). Any tile whose
 * nonzero exponents exceed the 3-bit span (7 levels) automatically uses RAW mode,
 * guaranteeing 100% exact round-trip across all 256 E4M3 encodings.
 */

#ifndef SPARK_DS41_STRANDS_CODEC_H
#define SPARK_DS41_STRANDS_CODEC_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define DS41_STRAND_TILE_ELEMS 256u
#define DS41_STRAND_RAW 0u
#define DS41_STRAND_3B  1u
#define DS41_STRAND_2B  2u

#define DS41_STRAND_RAW_BYTES 256u
#define DS41_STRAND_3B_BYTES  224u
#define DS41_STRAND_2B_BYTES  192u

/* Compact 8-byte descriptor per 256-element tile. */
typedef struct {
    uint32_t offset_u16; /* payload offset in 16-byte (uint4) units */
    uint8_t mode;        /* DS41_STRAND_{RAW,3B,2B} */
    uint8_t base_exp;    /* minimum nonzero exponent in [1..15], or 1 if all zero */
    uint16_t reserved;
} ds41_strand_tile_meta_t;

static inline uint32_t ds41_strand_mode_bytes(uint8_t mode) {
    if (mode == DS41_STRAND_2B) return DS41_STRAND_2B_BYTES;
    if (mode == DS41_STRAND_3B) return DS41_STRAND_3B_BYTES;
    return DS41_STRAND_RAW_BYTES;
}

/* Pack one 256-element E4M3 tile losslessly into ``dst`` (at least 256 B available).
 * Returns exact bytes written (192, 224, or 256) and fills ``meta->mode`` and ``meta->base_exp``. */
static inline uint32_t ds41_strand_pack_tile(
    const uint8_t *src,
    uint8_t *dst,
    ds41_strand_tile_meta_t *meta
) {
    uint8_t min_exp = 16u;
    uint8_t max_exp = 0u;
    for (unsigned i = 0; i < DS41_STRAND_TILE_ELEMS; i++) {
        uint8_t exp = (uint8_t)((src[i] >> 3) & 0x0Fu);
        if (exp > 0u) {
            if (exp < min_exp) min_exp = exp;
            if (exp > max_exp) max_exp = exp;
        }
    }
    uint8_t base_exp = (min_exp <= 15u) ? min_exp : 1u;
    unsigned span = (min_exp <= 15u) ? (unsigned)(max_exp - min_exp) : 0u;
    uint8_t mode = DS41_STRAND_RAW;
    if (span <= 2u && base_exp <= 13u) {
        mode = DS41_STRAND_2B;
    } else if (span <= 6u && base_exp <= 9u) {
        mode = DS41_STRAND_3B;
    }
    meta->mode = mode;
    meta->base_exp = base_exp;
    meta->reserved = 0u;

    if (mode == DS41_STRAND_RAW) {
        memcpy(dst, src, DS41_STRAND_RAW_BYTES);
        return DS41_STRAND_RAW_BYTES;
    }

    /* Plane 0 (128 B): 2 nibbles/byte where each nibble = (sign << 3) | mantissa. */
    uint8_t *low_plane = dst;
    for (unsigned i = 0; i < DS41_STRAND_TILE_ELEMS; i += 2u) {
        uint8_t a = src[i];
        uint8_t b = src[i + 1u];
        uint8_t na = (uint8_t)(((a >> 4) & 0x08u) | (a & 0x07u));
        uint8_t nb = (uint8_t)(((b >> 4) & 0x08u) | (b & 0x07u));
        low_plane[i >> 1] = (uint8_t)(na | (nb << 4));
    }

    uint8_t *exp_plane = dst + 128u;
    if (mode == DS41_STRAND_2B) {
        /* Plane 1 (64 B): 4 x 2-bit exponent codes per byte. */
        for (unsigned i = 0; i < DS41_STRAND_TILE_ELEMS; i += 4u) {
            uint8_t packed = 0u;
            for (unsigned j = 0; j < 4u; j++) {
                uint8_t exp = (uint8_t)((src[i + j] >> 3) & 0x0Fu);
                uint8_t code = (exp == 0u) ? 0u : (uint8_t)(exp - base_exp + 1u);
                packed |= (uint8_t)(code << (2u * j));
            }
            exp_plane[i >> 2] = packed;
        }
        return DS41_STRAND_2B_BYTES;
    }

    /* DS41_STRAND_3B: Plane 1 (96 B): 8 x 3-bit exponent codes packed into 3 bytes. */
    for (unsigned g = 0; g < DS41_STRAND_TILE_ELEMS / 8u; g++) {
        uint32_t bits = 0u;
        for (unsigned j = 0; j < 8u; j++) {
            uint8_t exp = (uint8_t)((src[g * 8u + j] >> 3) & 0x0Fu);
            uint32_t code = (exp == 0u) ? 0u : (uint32_t)(exp - base_exp + 1u);
            bits |= (code & 0x7u) << (3u * j);
        }
        exp_plane[g * 3u + 0u] = (uint8_t)(bits & 0xFFu);
        exp_plane[g * 3u + 1u] = (uint8_t)((bits >> 8) & 0xFFu);
        exp_plane[g * 3u + 2u] = (uint8_t)((bits >> 16) & 0xFFu);
    }
    return DS41_STRAND_3B_BYTES;
}

/* Unpack one 256-element E4M3 tile back into ``dst`` (256 B) bit-for-bit. */
static inline void ds41_strand_unpack_tile(
    const uint8_t *src,
    const ds41_strand_tile_meta_t *meta,
    uint8_t *dst
) {
    if (meta->mode == DS41_STRAND_RAW) {
        memcpy(dst, src, DS41_STRAND_RAW_BYTES);
        return;
    }
    const uint8_t *low_plane = src;
    const uint8_t *exp_plane = src + 128u;
    const uint8_t base_exp = meta->base_exp;

    if (meta->mode == DS41_STRAND_2B) {
        for (unsigned i = 0; i < DS41_STRAND_TILE_ELEMS; i += 4u) {
            uint8_t codes = exp_plane[i >> 2];
            uint8_t low01 = low_plane[i >> 1];
            uint8_t low23 = low_plane[(i >> 1) + 1u];
            uint8_t nib[4] = {
                (uint8_t)(low01 & 0x0Fu),
                (uint8_t)((low01 >> 4) & 0x0Fu),
                (uint8_t)(low23 & 0x0Fu),
                (uint8_t)((low23 >> 4) & 0x0Fu),
            };
            for (unsigned j = 0; j < 4u; j++) {
                uint8_t c = (uint8_t)((codes >> (2u * j)) & 0x03u);
                uint8_t exp = (c == 0u) ? 0u : (uint8_t)(base_exp + c - 1u);
                uint8_t n = nib[j];
                dst[i + j] = (uint8_t)(((n & 0x08u) << 4) | (exp << 3) | (n & 0x07u));
            }
        }
        return;
    }

    for (unsigned g = 0; g < DS41_STRAND_TILE_ELEMS / 8u; g++) {
        uint32_t bits = (uint32_t)exp_plane[g * 3u + 0u]
                      | ((uint32_t)exp_plane[g * 3u + 1u] << 8)
                      | ((uint32_t)exp_plane[g * 3u + 2u] << 16);
        for (unsigned j = 0; j < 8u; j++) {
            unsigned idx = g * 8u + j;
            uint8_t low_byte = low_plane[idx >> 1];
            uint8_t n = (idx & 1u) ? (uint8_t)((low_byte >> 4) & 0x0Fu)
                                   : (uint8_t)(low_byte & 0x0Fu);
            uint8_t c = (uint8_t)((bits >> (3u * j)) & 0x07u);
            uint8_t exp = (c == 0u) ? 0u : (uint8_t)(base_exp + c - 1u);
            dst[idx] = (uint8_t)(((n & 0x08u) << 4) | (exp << 3) | (n & 0x07u));
        }
    }
}

/* Pack a full [N, K] row-major E4M3 matrix (K multiple of 256).
 * Caller supplies ``payload_out`` of size >= N * K and ``meta_out`` of size
 * (N * (K / 256)). Returns total compressed payload bytes written (16 B aligned). */
static inline size_t ds41_strand_pack_matrix(
    const uint8_t *src,
    size_t rows,
    size_t cols,
    uint8_t *payload_out,
    ds41_strand_tile_meta_t *meta_out
) {
    if ((cols & (DS41_STRAND_TILE_ELEMS - 1u)) != 0u) return 0u;
    size_t tiles_per_row = cols / DS41_STRAND_TILE_ELEMS;
    size_t total_tiles = rows * tiles_per_row;
    size_t byte_off = 0u;
    for (size_t t = 0; t < total_tiles; t++) {
        meta_out[t].offset_u16 = (uint32_t)(byte_off >> 4);
        uint32_t written = ds41_strand_pack_tile(
            src + t * DS41_STRAND_TILE_ELEMS,
            payload_out + byte_off,
            &meta_out[t]
        );
        byte_off += written;
    }
    return byte_off;
}

static inline void ds41_strand_unpack_matrix(
    const uint8_t *payload,
    const ds41_strand_tile_meta_t *meta,
    size_t rows,
    size_t cols,
    uint8_t *dst
) {
    size_t tiles_per_row = cols / DS41_STRAND_TILE_ELEMS;
    size_t total_tiles = rows * tiles_per_row;
    for (size_t t = 0; t < total_tiles; t++) {
        ds41_strand_unpack_tile(
            payload + ((size_t)meta[t].offset_u16 << 4),
            &meta[t],
            dst + t * DS41_STRAND_TILE_ELEMS
        );
    }
}

#endif /* SPARK_DS41_STRANDS_CODEC_H */
