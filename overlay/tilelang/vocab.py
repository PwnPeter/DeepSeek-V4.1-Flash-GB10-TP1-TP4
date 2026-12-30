# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang vocabulary heads: the exact 12-bit packed BF16 head and BF16 heads.

The packed row layout is B12X's: ``K`` sign-and-mantissa bytes, then ``K / 2``
code bytes. Byte ``j`` of a 128-column group's 64 code bytes holds the 4-bit
exponent code of column ``j`` in its low nibble and of column ``j + 64`` in its
high nibble; code 0 is exponent 0 and code ``c`` is ``base + c - 1``. The rare
values outside that window sit in the packed bytes as +0, and their exact BF16
bits in a per-row exception list (``row_offsets`` indexes it by row; each
entry is the value's bits in the low half and its column in the high half).

Each output is its row's 128-column groups in order, then its exceptions in
list order. Neither depends on the token count or the tile, so a token's
logits are the same bits in any batch.

Plain BF16 heads (DS4.1's 256-wide DSpark Markov projection) run TileLang's
BF16 GEMM with the same token tiles. Every head declares one kernel per token
tile; its owner declares it when the worker prepares kernels, after loading.
"""

import ctypes
from dataclasses import dataclass
import functools
from math import prod
import os
from pathlib import Path

import tilelang
import tilelang.language as T
import torch
from torch import nn

from vllm.utils.math_utils import round_up
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
    retain_cuda_graph_capture_resource,
)

from . import pdl, prepare
from .gemm import bf16_gemm, bf16_gemm_decode

GROUP = 128  # columns per code group
HALF = GROUP // 2  # one code byte holds a column of each half
WINDOW = 15  # exponents encoded per tensor (codes 1..15; code 0 is exponent 0)
VEC = 16  # columns of each half one thread decodes at a time
_PACK_BLOCK_ROWS = 1_024
# Token tiles: one decode row in a 16-row tile reads the weights once, like 64;
# 65-128 verification rows read the packed weight shard once in a 128-row tile.
ROW_TILES = (16, 32, 64, 128)
NVFP4_GROUP = 16  # columns per FP8 E4M3 scale byte in NVFP4
NVFP4_PACKED = NVFP4_GROUP // 2  # packed E2M1 bytes per NVFP4 group
SHARED_MEMORY = 101_376  # dynamic shared memory per block on SM120 / SM121
# dspark.greedy._BLOCK: greedy_markov_shard_pair keeps one partial per part of
# this many shard columns, so the runner-up of its top-2 pairs is the best
# maximum of the row's other parts. Vocabulary tiles divide it.
GREEDY_PART = 2048


def nvfp4_shared_memory_bytes(
    block_M: int,
    block_N: int,
    num_stages: int,
    step_groups: int = 1,
    act_stages: int | None = None,
) -> int:
    """Shared memory for ``nvfp4_vocab_projection`` across ``step_groups`` groups
    per step."""
    a_stages = num_stages if act_stages is None else act_stages
    act = a_stages * (block_M * GROUP * 2)
    packed = num_stages * (block_N * (GROUP // 2 + GROUP // NVFP4_GROUP))
    decoded = block_N * GROUP * 2
    return step_groups * (act + packed + decoded)


@dataclass(frozen=True)
class PackedBf16Weight:
    """A packed ``[out_features, in_features]`` BF16 weight."""

    values: torch.Tensor
    exponent_base: int
    exception_rows: torch.Tensor
    exception_entries: torch.Tensor
    row_offsets: torch.Tensor
    exceptions: int

    @property
    def out_features(self) -> int:
        return int(self.values.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.values.shape[1]) * 2 // 3


_PACK_HEADER = r"""
template <int GROUP>
__device__ __forceinline__ void vllm_packed_bf16_histogram(
    const unsigned short* __restrict__ weight,
    int* __restrict__ histogram,
    int row, int K, int tx,
    int* __restrict__ s_hist) {
  s_hist[tx] = 0;
  s_hist[tx + GROUP] = 0;
  __syncthreads();
  const unsigned short* row_ptr = weight + (long long)row * K;
  for (int col = tx; col < K; col += GROUP) {
    const int exp = ((int)row_ptr[col] >> 7) & 0xFF;
    atomicAdd(&s_hist[exp], 1);
  }
  __syncthreads();
  const int c0 = s_hist[tx];
  const int c1 = s_hist[tx + GROUP];
  if (c0 != 0) atomicAdd(&histogram[tx], c0);
  if (c1 != 0) atomicAdd(&histogram[tx + GROUP], c1);
}

template <int GROUP, int WINDOW>
__device__ __forceinline__ void vllm_packed_bf16_exception_count(
    const unsigned short* __restrict__ weight,
    int* __restrict__ counts,
    int row, int K, int base, int tx,
    int* __restrict__ s_count) {
  if (tx == 0) s_count[0] = 0;
  __syncthreads();
  const unsigned short* row_ptr = weight + (long long)row * K;
  int local_count = 0;
  for (int col = tx; col < K; col += GROUP) {
    const int exp = ((int)row_ptr[col] >> 7) & 0xFF;
    if (exp != 0 && (exp < base || exp >= base + WINDOW)) {
      local_count += 1;
    }
  }
  if (local_count != 0) atomicAdd(&s_count[0], local_count);
  __syncthreads();
  if (tx == 0) counts[row] = s_count[0];
}

template <int GROUP, int WINDOW>
__device__ __forceinline__ void vllm_packed_bf16_pack_row(
    const unsigned short* __restrict__ weight,
    unsigned char* __restrict__ values,
    const int* __restrict__ offsets,
    int* __restrict__ rows,
    int* __restrict__ entries,
    int* __restrict__ mismatches,
    int prog_row, int row_start, int K, int base, int tx,
    int* __restrict__ s_warp_counts) {
  constexpr int HALF = GROUP / 2;
  const int row_index = row_start + prog_row;
  const unsigned short* source = weight + (long long)row_index * K;
  unsigned char* out = values + (long long)prog_row * (K + K / 2);
  int written = offsets[row_index];
  int bad = 0;
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const unsigned int lane_mask = (1u << lane) - 1u;
  for (int group = 0; group < K / GROUP; ++group) {
    const int column = group * GROUP;
    const int col_a = column + tx;
    const int bits_a = (int)source[col_a] & 0xFFFF;
    const int exp_a = (bits_a >> 7) & 0xFF;
    const bool out_a = (exp_a != 0) && (exp_a < base || exp_a >= base + WINDOW);
    const int code_a = (exp_a != 0 && !out_a) ? (exp_a - base + 1) : 0;
    const int low_a = out_a ? 0 : (((bits_a >> 8) & 0x80) | (bits_a & 0x7F));
    const int dec_a = ((low_a & 0x80) << 8) |
                      (((code_a == 0) ? 0 : (code_a + base - 1)) << 7) |
                      (low_a & 0x7F);
    if (!out_a && dec_a != bits_a) bad += 1;
    const unsigned int mask_a = __ballot_sync(0xffffffffu, out_a);
    if (lane == 0) s_warp_counts[warp_id] = __popc(mask_a);
    __syncthreads();
    const int pos_a = written + (warp_id ? s_warp_counts[0] : 0) +
                      __popc(mask_a & lane_mask);
    if (out_a) {
      rows[pos_a] = row_index;
      entries[pos_a] = (col_a << 16) | bits_a;
    }
    written += s_warp_counts[0] + s_warp_counts[1];
    __syncthreads();

    const int col_b = column + HALF + tx;
    const int bits_b = (int)source[col_b] & 0xFFFF;
    const int exp_b = (bits_b >> 7) & 0xFF;
    const bool out_b = (exp_b != 0) && (exp_b < base || exp_b >= base + WINDOW);
    const int code_b = (exp_b != 0 && !out_b) ? (exp_b - base + 1) : 0;
    const int low_b = out_b ? 0 : (((bits_b >> 8) & 0x80) | (bits_b & 0x7F));
    const int dec_b = ((low_b & 0x80) << 8) |
                      (((code_b == 0) ? 0 : (code_b + base - 1)) << 7) |
                      (low_b & 0x7F);
    if (!out_b && dec_b != bits_b) bad += 1;
    const unsigned int mask_b = __ballot_sync(0xffffffffu, out_b);
    if (lane == 0) s_warp_counts[warp_id] = __popc(mask_b);
    __syncthreads();
    const int pos_b = written + (warp_id ? s_warp_counts[0] : 0) +
                      __popc(mask_b & lane_mask);
    if (out_b) {
      rows[pos_b] = row_index;
      entries[pos_b] = (col_b << 16) | bits_b;
    }
    written += s_warp_counts[0] + s_warp_counts[1];
    __syncthreads();

    out[col_a] = (unsigned char)low_a;
    out[col_b] = (unsigned char)low_b;
    out[K + group * HALF + tx] = (unsigned char)(code_a | (code_b << 4));
  }
  if (tx == 0 && written != offsets[row_index + 1]) bad += 1;
  if (bad != 0) atomicAdd(mismatches, bad);
}
"""


@functools.lru_cache(maxsize=None)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_bf16_histogram(K: int):
    """Per-tensor 256-bin exponent histogram over ``weight[M, K]``."""
    assert K > 0 and K % GROUP == 0
    M = T.dynamic("M")

    @T.prim_func
    def vocab_packed_histogram(
        weight: T.Tensor((M, K), T.uint16),
        histogram: T.Tensor((256,), T.int32),
    ):
        with T.Kernel(M, threads=GROUP) as (row,):
            T.import_source(_PACK_HEADER)
            s_hist = T.alloc_shared((256,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_packed_bf16_histogram<{GROUP}>",
                T.address_of(weight[0, 0]),
                T.address_of(histogram[0]),
                row,
                K,
                tx,
                T.address_of(s_hist[0]),
            )

    return vocab_packed_histogram


@functools.lru_cache(maxsize=None)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_bf16_exception_count(K: int):
    """Per-row count of nonzero exponents outside ``base..base + WINDOW - 1``."""
    assert K > 0 and K % GROUP == 0
    M = T.dynamic("M")

    @T.prim_func
    def vocab_packed_exception_count(
        weight: T.Tensor((M, K), T.uint16),
        counts: T.Tensor((M,), T.int32),
        base: T.int32,
    ):
        with T.Kernel(M, threads=GROUP) as (row,):
            T.import_source(_PACK_HEADER)
            s_count = T.alloc_shared((1,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_packed_bf16_exception_count<{GROUP}, {WINDOW}>",
                T.address_of(weight[0, 0]),
                T.address_of(counts[0]),
                row,
                K,
                base,
                tx,
                T.address_of(s_count[0]),
            )

    return vocab_packed_exception_count


@functools.lru_cache(maxsize=None)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_bf16_pack_rows(K: int):
    """Pack rows ``row_start .. row_start + M - 1`` of ``weight[N, K]`` into ``values[M, K + K // 2]``."""
    assert K > 0 and K % GROUP == 0
    row_bytes = K + K // 2
    N = T.dynamic("N")
    M = T.dynamic("M")
    O = T.dynamic("O")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_pack_rows(
        weight: T.Tensor((N, K), T.uint16),
        values: T.Tensor((M, row_bytes), T.uint8),
        offsets: T.Tensor((O,), T.int32),
        rows: T.Tensor((E,), T.int32),
        entries: T.Tensor((E,), T.int32),
        mismatches: T.Tensor((1,), T.int32),
        base: T.int32,
        row_start: T.int32,
    ):
        with T.Kernel(M, threads=HALF) as (prog_row,):
            T.import_source(_PACK_HEADER)
            s_warp_counts = T.alloc_shared((2,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_packed_bf16_pack_row<{GROUP}, {WINDOW}>",
                T.address_of(weight[0, 0]),
                T.address_of(values[0, 0]),
                T.address_of(offsets[0]),
                T.address_of(rows[0]),
                T.address_of(entries[0]),
                T.address_of(mismatches[0]),
                prog_row,
                row_start,
                K,
                base,
                tx,
                T.address_of(s_warp_counts[0]),
            )

    return vocab_packed_pack_rows


def _check_pack_weight(weight: torch.Tensor) -> None:
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        raise TypeError("packing needs a 2-D torch.bfloat16 weight")
    if not weight.is_cuda or not weight.is_contiguous():
        raise ValueError("packing needs a contiguous CUDA weight")
    if weight.shape[0] == 0 or weight.shape[1] == 0 or weight.shape[1] % GROUP:
        raise ValueError(
            f"packing needs rows and K divisible by {GROUP}, got {tuple(weight.shape)}"
        )


def pack_bf16_weight(
    weight: torch.Tensor, *, in_place: bool = False
) -> PackedBf16Weight:
    """Pack ``weight`` into exact 12-bit storage using TileLang; raise if any value
    would not round-trip.

    ``in_place=True`` writes the packed rows into the first three quarters of
    ``weight``'s own storage using a 1,024-row staging buffer.
    """
    _check_pack_weight(weight)
    out_features, in_features = map(int, weight.shape)
    width = in_features + in_features // 2
    device = weight.device
    bits = weight.view(torch.uint16)
    histogram = torch.zeros(256, dtype=torch.int32, device=device)
    packed_bf16_histogram(in_features)(bits, histogram)
    hist = histogram.to(torch.int64).cpu()
    hist[0] = 0
    windows = hist.unfold(0, WINDOW, 1).sum(1)
    windows[0] = -1
    base = int(windows.argmax())
    row_offsets = torch.zeros(out_features + 1, dtype=torch.int32, device=device)
    packed_bf16_exception_count(in_features)(bits, row_offsets[1:], base)
    row_offsets[1:] = torch.cumsum(row_offsets[1:], 0, dtype=torch.int32)
    exceptions = int(row_offsets[-1])
    rows = torch.zeros(max(exceptions, 1), dtype=torch.int32, device=device)
    entries = torch.zeros_like(rows)
    mismatches = torch.zeros(1, dtype=torch.int32, device=device)
    pack_kernel = packed_bf16_pack_rows(in_features)
    if in_place:
        values = (
            weight.view(torch.uint8)
            .view(-1)[: out_features * width]
            .view(out_features, width)
        )
        staging = torch.empty(
            (min(_PACK_BLOCK_ROWS, out_features), width),
            dtype=torch.uint8,
            device=device,
        )
        for start in range(0, out_features, _PACK_BLOCK_ROWS):
            count = min(_PACK_BLOCK_ROWS, out_features - start)
            pack_kernel(
                bits,
                staging[:count],
                row_offsets,
                rows,
                entries,
                mismatches,
                base,
                start,
            )
            values[start : start + count].copy_(staging[:count])
        del staging
    else:
        values = torch.empty((out_features, width), dtype=torch.uint8, device=device)
        pack_kernel(
            bits,
            values,
            row_offsets,
            rows,
            entries,
            mismatches,
            base,
            0,
        )
    if int(mismatches) != 0:
        raise ValueError(
            f"packed BF16 weight does not round-trip ({int(mismatches)} mismatches)"
        )
    return PackedBf16Weight(values, base, rows, entries, row_offsets, exceptions)


def unpack_bf16_weight(packed: PackedBf16Weight) -> torch.Tensor:
    """The exact BF16 weight that ``packed`` stores (for tests and inspection)."""
    count, width = packed.values.shape
    k = width * 2 // 3
    low = packed.values[:, :k].to(torch.int32)
    codes = packed.values[:, k:].to(torch.int32).view(count, k // GROUP, 1, GROUP // 2)
    code = torch.cat((codes & 0xF, codes >> 4), dim=2).reshape(count, k)
    exponent = torch.where(code == 0, 0, code + packed.exponent_base - 1)
    bits = ((low & 0x80) << 8) | (exponent << 7) | (low & 0x7F)
    if packed.exceptions:
        entries = packed.exception_entries[: packed.exceptions]
        bits[
            packed.exception_rows[: packed.exceptions].long(),
            (entries >> 16).long(),
        ] = entries & 0xFFFF
    return bits.to(torch.int16).view(torch.bfloat16)


pack = pack_bf16_weight
unpack = unpack_bf16_weight


def shared_memory_bytes(
    block_M: int,
    block_N: int,
    num_stages: int,
    step_groups: int = 1,
    act_stages: int | None = None,
) -> int:
    """One buffer per pipeline stage of the activations and the packed bytes
    and codes, and one of the decoded weights, for ``step_groups`` groups per
    step. ``act_stages`` overrides the activation buffer count when smaller
    than ``num_stages``."""
    a_stages = num_stages if act_stages is None else act_stages
    act = a_stages * (block_M * GROUP * 2)
    packed = num_stages * (block_N * (GROUP + HALF))
    decoded = block_N * GROUP * 2
    return step_groups * (act + packed + decoded)


# Vocabulary tile, threads, groups per step and pipeline depth for each token
# tile, measured on GB10 for DS4.1's TP4 and TP3 vocabulary shards (K = 5,120).
TILE_CONFIGS = {
    16: dict(block_N=32, threads=128, step_groups=2, num_stages=4),
    32: dict(block_N=16, threads=128, step_groups=2, num_stages=4),
    64: dict(block_N=32, threads=256, step_groups=1, num_stages=4),
    128: dict(block_N=32, threads=256, step_groups=1, num_stages=4, act_stages=2),
}


# BF16 heads: vocabulary tile and K block for each token tile (K = 256).
BF16_HEAD_CONFIGS = {
    16: dict(block_N=64, block_K=256),
    32: dict(block_N=64, block_K=256),
    64: dict(block_N=64, block_K=128),
    128: dict(block_N=64, block_K=128),
}


def tile_config(block_M: int, k: int) -> dict:
    """The token tile's configuration; one group per step when two do not divide K."""
    if k <= 2 * GROUP:
        return dict(block_N=32, threads=128, step_groups=1, num_stages=1)
    config = dict(TILE_CONFIGS[block_M])
    if k % (GROUP * config["step_groups"]):
        config["step_groups"] = 1
    if k // (GROUP * config["step_groups"]) < config["num_stages"]:
        config["num_stages"] = max(1, k // (GROUP * config["step_groups"]))
        if config.get("act_stages") is not None:
            config["act_stages"] = min(config["act_stages"], config["num_stages"])
    return config


def row_tile(rows: int) -> int:
    """The smallest token tile that holds ``rows`` (128 beyond that)."""
    for block_M in ROW_TILES:
        if rows <= block_M:
            return block_M
    return ROW_TILES[-1]


def _decode(low, code, base_minus_one):
    """The BF16 value of a sign-and-mantissa byte and its exponent code."""
    low = T.Cast(T.int32, low)
    code = T.Cast(T.int32, code)
    exponent = T.if_then_else(code == 0, 0, code + base_minus_one)
    bits = ((low & 0x80) << 8) | (exponent << 7) | (low & 0x7F)
    return T.reinterpret(T.Cast(T.uint16, bits), T.bfloat16)


def _decode_e2m1(nibble):
    """The FP32 value of a 4-bit E2M1 nibble (1 sign bit + 3 magnitude bits)."""
    n = T.Cast(T.int32, nibble)
    mag = n & 0x07
    sign = (n >> 3) & 1
    fp32_bits = 0x3F000000 + (mag << 22)
    val = T.reinterpret(T.Cast(T.uint32, fp32_bits), T.float32)
    val = T.if_then_else(mag == 0, T.float32(0.0), val)
    val = T.if_then_else(mag == 1, T.float32(0.5), val)
    return T.if_then_else(sign == 1, -val, val)


_GREEDY_HEADER = r"""
#include <math_constants.h>

template <int BASE_MINUS_ONE>
__device__ __forceinline__ void vllm_vocab_decode_vec16(
    const void* __restrict__ low_a_ptr,
    const void* __restrict__ low_b_ptr,
    const void* __restrict__ codes_ptr,
    void* __restrict__ out_a_ptr,
    void* __restrict__ out_b_ptr) {
  const uint4 low_a4 = *reinterpret_cast<const uint4*>(low_a_ptr);
  const uint4 low_b4 = *reinterpret_cast<const uint4*>(low_b_ptr);
  const uint4 codes4 = *reinterpret_cast<const uint4*>(codes_ptr);
  const unsigned int* la = reinterpret_cast<const unsigned int*>(&low_a4);
  const unsigned int* lb = reinterpret_cast<const unsigned int*>(&low_b4);
  const unsigned int* cd = reinterpret_cast<const unsigned int*>(&codes4);
  unsigned int* oa = reinterpret_cast<unsigned int*>(out_a_ptr);
  unsigned int* ob = reinterpret_cast<unsigned int*>(out_b_ptr);
  constexpr unsigned int BASE_SCALAR = (unsigned int)(BASE_MINUS_ONE & 0xFFFF);

  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    const unsigned int c_word = cd[w];
    const unsigned int la_word = la[w];
    const unsigned int lb_word = lb[w];

    const unsigned int c01 = __byte_perm(c_word, 0u, 0x4140u);
    const unsigned int c23 = __byte_perm(c_word, 0u, 0x4342u);

    const unsigned int ca01 = c01 & 0x000F000Fu;
    const unsigned int cb01 = (c01 >> 4) & 0x000F000Fu;
    const unsigned int ca23 = c23 & 0x000F000Fu;
    const unsigned int cb23 = (c23 >> 4) & 0x000F000Fu;

    const unsigned int nza01 = ((ca01 + 0x000F000Fu) >> 4) & 0x00010001u;
    const unsigned int nzb01 = ((cb01 + 0x000F000Fu) >> 4) & 0x00010001u;
    const unsigned int nza23 = ((ca23 + 0x000F000Fu) >> 4) & 0x00010001u;
    const unsigned int nzb23 = ((cb23 + 0x000F000Fu) >> 4) & 0x00010001u;

    const unsigned int expa01 = (ca01 + nza01 * BASE_SCALAR) << 7;
    const unsigned int expb01 = (cb01 + nzb01 * BASE_SCALAR) << 7;
    const unsigned int expa23 = (ca23 + nza23 * BASE_SCALAR) << 7;
    const unsigned int expb23 = (cb23 + nzb23 * BASE_SCALAR) << 7;

    const unsigned int la01 = __byte_perm(la_word, 0u, 0x1100u);
    const unsigned int la23 = __byte_perm(la_word, 0u, 0x3322u);
    const unsigned int lb01 = __byte_perm(lb_word, 0u, 0x1100u);
    const unsigned int lb23 = __byte_perm(lb_word, 0u, 0x3322u);

    oa[2 * w + 0] = (la01 & 0x807F807Fu) | expa01;
    oa[2 * w + 1] = (la23 & 0x807F807Fu) | expa23;
    ob[2 * w + 0] = (lb01 & 0x807F807Fu) | expb01;
    ob[2 * w + 1] = (lb23 & 0x807F807Fu) | expb23;
  }
}

__device__ __forceinline__ int vllm_vocab_first_argmax_keep(
    float av, int ai, float bv, int bi) {
  const bool a_nan = av != av;
  const bool b_nan = bv != bv;
  return (a_nan & (!b_nan | (ai < bi))) |
         (!a_nan & !b_nan & ((av > bv) | ((av == bv) & (ai < bi))));
}

template <int BM, int BN, int THREADS>
__device__ __forceinline__ void vllm_vocab_tile_argmax(
    const float* __restrict__ c_frag,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int by, int bx, int M, int vocab, int num_tiles, int tx) {
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = (BM == 16) ? 0 : (warp_id & 1);
  const int warp_n = (BM == 16) ? warp_id : (warp_id >> 1);
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) * 2;
  const int base_col = bx * BN + warp_n * (MMA_N * 8) + lane_col;

  #pragma unroll
  for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
    #pragma unroll
    for (int r_half = 0; r_half < 2; ++r_half) {
      const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
      float best_v = -CUDART_INF_F;
      int best_i = 2147483647;
      #pragma unroll
      for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
        const int col0 = base_col + n_tile * 8;
        const int idx0 = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
        if (col0 < vocab) {
          const float v0 = c_frag[idx0];
          if (vllm_vocab_first_argmax_keep(v0, col0, best_v, best_i)) {
            best_v = v0;
            best_i = col0;
          }
        }
        const int col1 = col0 + 1;
        if (col1 < vocab) {
          const float v1 = c_frag[idx0 + 1];
          if (vllm_vocab_first_argmax_keep(v1, col1, best_v, best_i)) {
            best_v = v1;
            best_i = col1;
          }
        }
      }
      #pragma unroll
      for (int offset = 2; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (WARPS_N == 1) {
        const int row = by * BM + r;
        if ((lane & 3) == 0 && row < M) {
          const int slot = row * num_tiles + bx;
          partial_vals[slot] = best_v;
          partial_idxs[slot] = best_i;
        }
      } else {
        if ((lane & 3) == 0) {
          smem_v[r * WARPS_N + warp_n] = best_v;
          smem_i[r * WARPS_N + warp_n] = best_i;
        }
      }
    }
  }
  if (WARPS_N > 1) {
    __syncthreads();
    for (int r = tx; r < BM; r += THREADS) {
      const int row = by * BM + r;
      if (row < M) {
        float best_v = smem_v[r * WARPS_N];
        int best_i = smem_i[r * WARPS_N];
        #pragma unroll
        for (int wn = 1; wn < WARPS_N; ++wn) {
          const float v = smem_v[r * WARPS_N + wn];
          const int i = smem_i[r * WARPS_N + wn];
          if (vllm_vocab_first_argmax_keep(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
          }
        }
        const int slot = row * num_tiles + bx;
        partial_vals[slot] = best_v;
        partial_idxs[slot] = best_i;
      }
    }
  }
}
#define vllm_vocab_tile_argmax_clocal(BM, BN, THREADS, smem_v, smem_i, pvals, pidxs, by, bx, M, vocab, num_tiles, tx) \
  vllm_vocab_tile_argmax<BM, BN, THREADS>(C_local, smem_v, smem_i, pvals, pidxs, by, bx, M, vocab, num_tiles, tx)

template <int THREADS, int PAIR_WIDTH>
__device__ __forceinline__ void vllm_vocab_finish_argmax(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    float* __restrict__ pairs,
    int row, int num_tiles, int vocab_start, int tx,
    float* __restrict__ smem_v, int* __restrict__ smem_i) {
  float best_v = -CUDART_INF_F;
  int best_i = 2147483647;
  const int base = row * num_tiles;
  for (int t = tx; t < num_tiles; t += THREADS) {
    const float v = partial_vals[base + t];
    const int idx = partial_idxs[base + t];
    if (vllm_vocab_first_argmax_keep(v, idx, best_v, best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  const int lane = tx & 31;
  const int warp_id = tx >> 5;
  constexpr int WARPS = THREADS >> 5;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
    const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
    if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    smem_v[warp_id] = best_v;
    smem_i[warp_id] = best_i;
  }
  __syncthreads();
  if (warp_id == 0) {
    best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
    best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
    #pragma unroll
    for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
      if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      pairs[row * PAIR_WIDTH + 0] = best_v;
      pairs[row * PAIR_WIDTH + 1] = (float)(best_i + vocab_start);
    }
  }
}

// The block's first maximum of ``count`` (value, shard index) partials outside
// the PART-column part ``skip_part`` (-1: none), in every thread.
template <int THREADS, int PART>
__device__ __forceinline__ void vllm_vocab_block_first_argmax(
    const float* __restrict__ vals,
    const int* __restrict__ idxs,
    int count, int skip_part, int tx,
    float* __restrict__ smem_v, int* __restrict__ smem_i,
    float& out_v, int& out_i) {
  float best_v = -CUDART_INF_F;
  int best_i = 2147483647;
  for (int t = tx; t < count; t += THREADS) {
    const float v = vals[t];
    const int idx = idxs[t];
    if (idx / PART != skip_part &&
        vllm_vocab_first_argmax_keep(v, idx, best_v, best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  const int lane = tx & 31;
  const int warp_id = tx >> 5;
  constexpr int WARPS = THREADS >> 5;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
    const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
    if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    smem_v[warp_id] = best_v;
    smem_i[warp_id] = best_i;
  }
  __syncthreads();
  best_v = smem_v[0];
  best_i = smem_i[0];
  #pragma unroll
  for (int w = 1; w < WARPS; ++w) {
    if (vllm_vocab_first_argmax_keep(smem_v[w], smem_i[w], best_v, best_i)) {
      best_v = smem_v[w];
      best_i = smem_i[w];
    }
  }
  __syncthreads();
  out_v = best_v;
  out_i = best_i;
}

// vllm_vocab_finish_argmax and the row's runner-up as
// dspark.greedy.greedy_markov_shard_pair(top2=True) reports it: the first
// maximum of the tiles outside the pair's PART-column part, into columns 2 and
// 3 (index 2**30 when the shard has no other part).
template <int THREADS, int PAIR_WIDTH, int PART>
__device__ __forceinline__ void vllm_vocab_finish_argmax_top2(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    float* __restrict__ pairs,
    int row, int num_tiles, int vocab_start, int tx,
    float* __restrict__ smem_v, int* __restrict__ smem_i) {
  const int base = row * num_tiles;
  float best_v, second_v;
  int best_i, second_i;
  vllm_vocab_block_first_argmax<THREADS, PART>(
      partial_vals + base, partial_idxs + base, num_tiles, -1, tx, smem_v, smem_i,
      best_v, best_i);
  vllm_vocab_block_first_argmax<THREADS, PART>(
      partial_vals + base, partial_idxs + base, num_tiles, best_i / PART, tx,
      smem_v, smem_i, second_v, second_i);
  if (tx == 0) {
    pairs[row * PAIR_WIDTH + 0] = best_v;
    pairs[row * PAIR_WIDTH + 1] = (float)(best_i + vocab_start);
    pairs[row * PAIR_WIDTH + 2] = second_v;
    pairs[row * PAIR_WIDTH + 3] = second_i < 2147483647
                                      ? (float)(second_i + vocab_start)
                                      : (float)(1 << 30);
  }
}
"""


@tilelang.jit
def packed_vocab_projection(
    N: int,
    K: int,
    exponent_base: int,
    block_M: int = 16,
    block_N: int = 64,
    num_stages: int = 3,
    threads: int = 128,
    step_groups: int = 1,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    """``C[M, N] = A @ W^T`` for BF16 ``A[M, K]`` and the packed ``W``, accumulated
    in FP32 and written as ``out_dtype`` (FP32 keeps the reference head's logits).

    Each pipeline step loads ``step_groups`` consecutive groups: longer
    contiguous runs of each row's bytes and codes.
    """
    assert K % (GROUP * step_groups) == 0
    assert (
        shared_memory_bytes(
            block_M, block_N, num_stages, step_groups, act_stages=act_stages
        )
        <= SHARED_MEMORY
    )
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    slices = HALF // VEC
    items = block_N * step_groups * slices
    M = T.dynamic("M")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_projection(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_rows: T.Tensor((E,), T.int32),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        C: T.Tensor((M, N), out_dtype),
    ):
        # Token tiles vary fastest: both tiles of a 96-row step read a vocabulary
        # block's packed weights back to back, the second from L2, instead of the
        # whole shard twice from DRAM. Each block computes the same as before.
        with T.Kernel(
            T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=threads
        ) as (by, bx):
            T.import_source(_GREEDY_HEADER)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            low_shared = T.alloc_shared((block_N, STEP), T.uint8)
            code_shared = T.alloc_shared((block_N, STEP // 2), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            # The copies run num_stages - 1 steps ahead; decoding and the GEMM
            # share the last stage, so the decoded weights need one buffer.
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3, 4], stage=[act_stage, 0, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W[bx * block_N, s * STEP], low_shared)
                T.copy(W[bx * block_N, K + s * (STEP // 2)], code_shared)
                # Each item is 16 columns of a group's low half and the same
                # 16 of its high half, which share 16 code bytes.
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = low_shared[j, g * GROUP + c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = low_shared[j, g * GROUP + HALF + c + v]
                        for v in T.vectorized(VEC):
                            codes[v] = code_shared[j, g * HALF + c + v]
                        T.call_extern(
                            "handle",
                            f"vllm_vocab_decode_vec16<{base_minus_one}>",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            # Out-of-window values, added after the dot product in list order.
            # Only the exception's own row changes; the others are selected
            # unchanged, so no other output gains a +0.0 (which would turn a
            # -0.0 into +0.0).
            if E > 0:
                first = bx * block_N
                start = T.alloc_var(T.int32, init=row_offsets[first])
                end = T.alloc_var(T.int32, init=row_offsets[T.min(first + block_N, N)])
                if start < end:
                    for index in T.serial(start, end):
                        row = T.alloc_var(T.int32, init=exception_rows[index] - first)
                        entry = T.alloc_var(T.int32, init=exception_entries[index])
                        value = T.alloc_var(
                            T.float32,
                            init=T.Cast(
                                T.float32,
                                T.reinterpret(T.Cast(T.uint16, entry & 0xFFFF), T.bfloat16),
                            ),
                        )
                        column = T.alloc_var(T.int32, init=entry >> 16)
                        for i, j in T.Parallel(block_M, block_N):
                            if j == row:
                                token = T.min(by * block_M + i, M - 1)
                                C_local[i, j] = C_local[i, j] + value * T.Cast(
                                    T.float32, A[token, column]
                                )
            T.copy(C_local, C[by * block_M, bx * block_N])

    return vocab_packed_projection


@tilelang.jit
def packed_vocab_greedy_partials(
    N: int,
    K: int,
    exponent_base: int,
    block_M: int = 16,
    block_N: int = 64,
    num_stages: int = 3,
    threads: int = 128,
    step_groups: int = 1,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    """Per-tile ``(max, shard index)`` of ``A @ W^T`` for BF16 ``A[M, K]`` and the
    packed ``W``, reduced in each CTA's epilogue without writing the ``[M, N]``
    logits tensor to DRAM."""
    assert K % (GROUP * step_groups) == 0
    assert (
        shared_memory_bytes(
            block_M, block_N, num_stages, step_groups, act_stages=act_stages
        )
        <= SHARED_MEMORY
    )
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_greedy_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_rows: T.Tensor((E,), T.int32),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        vocab: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=threads
        ) as (by, bx):
            T.import_source(_GREEDY_HEADER)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            low_shared = T.alloc_shared((block_N, STEP), T.uint8)
            code_shared = T.alloc_shared((block_N, STEP // 2), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_round = T.alloc_fragment((block_M, block_N), out_dtype)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3, 4], stage=[act_stage, 0, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W[bx * block_N, s * STEP], low_shared)
                T.copy(W[bx * block_N, K + s * (STEP // 2)], code_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = low_shared[j, g * GROUP + c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = low_shared[j, g * GROUP + HALF + c + v]
                        for v in T.vectorized(VEC):
                            codes[v] = code_shared[j, g * HALF + c + v]
                        T.call_extern(
                            "handle",
                            f"vllm_vocab_decode_vec16<{base_minus_one}>",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            if E > 0:
                first = bx * block_N
                start = T.alloc_var(T.int32, init=row_offsets[first])
                end = T.alloc_var(T.int32, init=row_offsets[T.min(first + block_N, N)])
                if start < end:
                    for index in T.serial(start, end):
                        row = T.alloc_var(T.int32, init=exception_rows[index] - first)
                        entry = T.alloc_var(T.int32, init=exception_entries[index])
                        value = T.alloc_var(
                            T.float32,
                            init=T.Cast(
                                T.float32,
                                T.reinterpret(T.Cast(T.uint16, entry & 0xFFFF), T.bfloat16),
                            ),
                        )
                        column = T.alloc_var(T.int32, init=entry >> 16)
                        for i, j in T.Parallel(block_M, block_N):
                            if j == row:
                                token = T.min(by * block_M + i, M - 1)
                                C_local[i, j] = C_local[i, j] + value * T.Cast(
                                    T.float32, A[token, column]
                                )
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            T.call_extern(
                "handle",
                "vllm_vocab_tile_argmax_clocal",
                        block_M,
                        block_N,
                        threads,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                by,
                bx,
                M,
                vocab,
                num_tiles,
                tx,
            )

    return vocab_packed_greedy_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_vocab_markov_greedy_partials(
    N: int,
    K: int,
    exponent_base: int,
    block_M: int = 16,
    block_N: int = 64,
    num_stages: int = 1,
    threads: int = 128,
    step_groups: int = 1,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    """Per-tile ``(max, shard index)`` of ``Base + A @ W^T`` for BF16 Markov
    embeddings ``A[M, K]``, 12-bit packed weights ``W``, and strided base logits
    ``Base[M, N]``, reduced in each CTA's epilogue without materializing the
    ``[M, N]`` Markov bias tensor."""
    assert K % (GROUP * step_groups) == 0
    assert (
        shared_memory_bytes(
            block_M, block_N, num_stages, step_groups, act_stages=act_stages
        )
        <= SHARED_MEMORY
    )
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    E = T.dynamic("E")
    base_stride = T.dynamic("base_stride", "int64")

    @T.prim_func
    def vocab_packed_markov_greedy_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_rows: T.Tensor((E,), T.int32),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        Base: T.StridedTensor((M, N), (base_stride, 1), out_dtype),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        vocab: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            low_shared = T.alloc_shared((block_N, STEP), T.uint8)
            code_shared = T.alloc_shared((block_N, STEP // 2), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_round = T.alloc_fragment((block_M, block_N), out_dtype)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3, 4], stage=[act_stage, 0, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W[bx * block_N, s * STEP], low_shared)
                T.copy(W[bx * block_N, K + s * (STEP // 2)], code_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = low_shared[j, g * GROUP + c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = low_shared[j, g * GROUP + HALF + c + v]
                        for v in T.vectorized(VEC):
                            codes[v] = code_shared[j, g * HALF + c + v]
                        T.call_extern(
                            "handle",
                            f"vllm_vocab_decode_vec16<{base_minus_one}>",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            if E > 0:
                first = bx * block_N
                start = T.alloc_var(T.int32, init=row_offsets[first])
                end = T.alloc_var(T.int32, init=row_offsets[T.min(first + block_N, N)])
                if start < end:
                    for index in T.serial(start, end):
                        row = T.alloc_var(T.int32, init=exception_rows[index] - first)
                        entry = T.alloc_var(T.int32, init=exception_entries[index])
                        value = T.alloc_var(
                            T.float32,
                            init=T.Cast(
                                T.float32,
                                T.reinterpret(T.Cast(T.uint16, entry & 0xFFFF), T.bfloat16),
                            ),
                        )
                        column = T.alloc_var(T.int32, init=entry >> 16)
                        for i, j in T.Parallel(block_M, block_N):
                            if j == row:
                                token = T.min(by * block_M + i, M - 1)
                                C_local[i, j] = C_local[i, j] + value * T.Cast(
                                    T.float32, A[token, column]
                                )
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            for i, j in T.Parallel(block_M, block_N):
                row = T.min(by * block_M + i, M - 1)
                col = T.min(bx * block_N + j, N - 1)
                C_local[i, j] = T.Cast(T.float32, Base[row, col]) + C_local[i, j]
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            T.call_extern(
                "handle",
                "vllm_vocab_tile_argmax_clocal",
                        block_M,
                        block_N,
                        threads,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                by,
                bx,
                M,
                vocab,
                num_tiles,
                tx,
            )

    return vocab_packed_markov_greedy_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def bf16_vocab_markov_greedy_partials(
    N: int,
    K: int,
    block_M: int = 16,
    block_N: int = 64,
    block_K: int = 256,
    num_stages: int = 2,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
):
    """Per-tile ``(max, shard index)`` of ``Base + A @ B^T`` for BF16 Markov
    embeddings ``A[M, K]``, BF16 weights ``B[N, K]``, and strided base logits
    ``Base[M, N]``, reduced in each CTA's epilogue without materializing the
    ``[M, N]`` Markov bias tensor."""
    k_blocks = tilelang.cdiv(K, block_K)
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    base_stride = T.dynamic("base_stride", "int64")

    @T.prim_func
    def vocab_bf16_markov_greedy_partials(
        A: T.Tensor((M, K), T.bfloat16),
        B: T.Tensor((N, K), T.bfloat16),
        Base: T.StridedTensor((M, N), (base_stride, 1), out_dtype),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        vocab: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            A_shared = T.alloc_shared((block_M, block_K), T.bfloat16)
            B_shared = T.alloc_shared((block_N, block_K), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_round = T.alloc_fragment((block_M, block_N), out_dtype)
            tx = T.get_thread_binding()
            T.clear(C_local)
            for ko in (
                T.serial(k_blocks)
                if num_stages <= 1
                else T.Pipelined(k_blocks, num_stages=num_stages)
            ):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            for i, j in T.Parallel(block_M, block_N):
                row = T.min(by * block_M + i, M - 1)
                col = T.min(bx * block_N + j, N - 1)
                C_local[i, j] = T.Cast(T.float32, Base[row, col]) + C_local[i, j]
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            T.call_extern(
                "handle",
                "vllm_vocab_tile_argmax_clocal",
                        block_M,
                        block_N,
                        threads,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                by,
                bx,
                M,
                vocab,
                num_tiles,
                tx,
            )

    return vocab_bf16_markov_greedy_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def finish_vocab_greedy_pairs(
    num_tiles: int,
    pair_width: int = 4,
    threads: int = 256,
    top2: bool = False,
):
    """Reduce per-tile ``(max, shard index)`` partials into each row's ``(max, global
    index)`` pair in the first two columns of ``pairs[M, pair_width]``; with
    ``top2``, also the runner-up ``greedy_markov_shard_pair(top2=True)`` reports
    (the best maximum of the row's other ``GREEDY_PART``-column parts) in columns
    2 and 3."""
    assert not top2 or pair_width >= 4
    warps = threads // 32
    finish = (
        f"vllm_vocab_finish_argmax_top2<{threads}, {pair_width}, {GREEDY_PART}>"
        if top2
        else f"vllm_vocab_finish_argmax<{threads}, {pair_width}>"
    )
    M = T.dynamic("M")

    @T.prim_func
    def vocab_greedy_finish(
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        pairs: T.Tensor((M, pair_width), T.float32),
        vocab_start: T.int32,
    ):
        with T.Kernel(M, threads=threads) as (row,):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            smem_v = T.alloc_shared((warps,), T.float32)
            smem_i = T.alloc_shared((warps,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                finish,
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(pairs[0, 0]),
                row,
                num_tiles,
                vocab_start,
                tx,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
            )

    return vocab_greedy_finish


@tilelang.jit
def nvfp4_vocab_projection(
    N: int,
    K: int,
    block_M: int = 16,
    block_N: int = 64,
    num_stages: int = 3,
    threads: int = 128,
    step_groups: int = 1,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    """``C[M, N] = A @ W^T`` for BF16 ``A[M, K]`` and online NVFP4 ``W``
    (packed E2M1 nibbles ``W[N, K // 2]``, group-16 E4M3 scales
    ``W_scale[N, K // 16]``, and FP32 ``W_global_scale[1]``), accumulated in FP32
    and written as ``out_dtype``."""
    assert K % (GROUP * step_groups) == 0
    assert (
        nvfp4_shared_memory_bytes(
            block_M, block_N, num_stages, step_groups, act_stages=act_stages
        )
        <= SHARED_MEMORY
    )
    STEP = GROUP * step_groups
    steps = K // STEP
    packed_cols = K // 2
    scale_cols = K // NVFP4_GROUP
    step_packed = STEP // 2
    step_scales = STEP // NVFP4_GROUP
    items = block_N * step_scales
    M = T.dynamic("M")

    @T.prim_func
    def vocab_nvfp4_projection(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, packed_cols), T.uint8),
        W_scale: T.Tensor((N, scale_cols), T.float8_e4m3fn),
        W_global_scale: T.Tensor((1,), T.float32),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(
            T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=threads
        ) as (by, bx):
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            packed_shared = T.alloc_shared((block_N, step_packed), T.uint8)
            scale_shared = T.alloc_shared((block_N, step_scales), T.float8_e4m3fn)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            packed_local = T.alloc_local((NVFP4_PACKED,), T.uint8)
            out_local = T.alloc_local((NVFP4_GROUP,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3, 4], stage=[act_stage, 0, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W[bx * block_N, s * step_packed], packed_shared)
                T.copy(W_scale[bx * block_N, s * step_scales], scale_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if item < items:
                        j = item // step_scales
                        g = item % step_scales
                        scale = T.Cast(T.float32, scale_shared[j, g])
                        for v in T.vectorized(NVFP4_PACKED):
                            packed_local[v] = packed_shared[j, g * NVFP4_PACKED + v]
                        for v in T.unroll(NVFP4_PACKED):
                            out_local[2 * v] = T.Cast(
                                T.bfloat16, _decode_e2m1(packed_local[v] & 0xF) * scale
                            )
                            out_local[2 * v + 1] = T.Cast(
                                T.bfloat16, _decode_e2m1(packed_local[v] >> 4) * scale
                            )
                        for v in T.vectorized(NVFP4_GROUP):
                            B_shared[j, g * NVFP4_GROUP + v] = out_local[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            global_scale = W_global_scale[0]
            for i, j in T.Parallel(block_M, block_N):
                C_local[i, j] = C_local[i, j] * global_scale
            T.copy(C_local, C[by * block_M, bx * block_N])

    return vocab_nvfp4_projection


@tilelang.jit
def nvfp4_vocab_greedy_partials(
    N: int,
    K: int,
    block_M: int = 16,
    block_N: int = 64,
    num_stages: int = 3,
    threads: int = 128,
    step_groups: int = 1,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    """Per-tile ``(max, shard index)`` of ``A @ W^T`` for BF16 ``A[M, K]`` and
    online NVFP4 ``W``, reduced in each CTA's epilogue without writing ``[M, N]``
    logits to DRAM."""
    assert K % (GROUP * step_groups) == 0
    assert (
        nvfp4_shared_memory_bytes(
            block_M, block_N, num_stages, step_groups, act_stages=act_stages
        )
        <= SHARED_MEMORY
    )
    STEP = GROUP * step_groups
    steps = K // STEP
    packed_cols = K // 2
    scale_cols = K // NVFP4_GROUP
    step_packed = STEP // 2
    step_scales = STEP // NVFP4_GROUP
    items = block_N * step_scales
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")

    @T.prim_func
    def vocab_nvfp4_greedy_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, packed_cols), T.uint8),
        W_scale: T.Tensor((N, scale_cols), T.float8_e4m3fn),
        W_global_scale: T.Tensor((1,), T.float32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        vocab: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=threads
        ) as (by, bx):
            T.import_source(_GREEDY_HEADER)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            packed_shared = T.alloc_shared((block_N, step_packed), T.uint8)
            scale_shared = T.alloc_shared((block_N, step_scales), T.float8_e4m3fn)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            packed_local = T.alloc_local((NVFP4_PACKED,), T.uint8)
            out_local = T.alloc_local((NVFP4_GROUP,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3, 4], stage=[act_stage, 0, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W[bx * block_N, s * step_packed], packed_shared)
                T.copy(W_scale[bx * block_N, s * step_scales], scale_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if item < items:
                        j = item // step_scales
                        g = item % step_scales
                        scale = T.Cast(T.float32, scale_shared[j, g])
                        for v in T.vectorized(NVFP4_PACKED):
                            packed_local[v] = packed_shared[j, g * NVFP4_PACKED + v]
                        for v in T.unroll(NVFP4_PACKED):
                            out_local[2 * v] = T.Cast(
                                T.bfloat16, _decode_e2m1(packed_local[v] & 0xF) * scale
                            )
                            out_local[2 * v + 1] = T.Cast(
                                T.bfloat16, _decode_e2m1(packed_local[v] >> 4) * scale
                            )
                        for v in T.vectorized(NVFP4_GROUP):
                            B_shared[j, g * NVFP4_GROUP + v] = out_local[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            global_scale = W_global_scale[0]
            for i, j in T.Parallel(block_M, block_N):
                val = C_local[i, j] * global_scale
                if out_dtype == T.bfloat16:
                    val = T.Cast(T.float32, T.Cast(T.bfloat16, val))
                C_local[i, j] = val
            T.call_extern(
                "handle",
                "vllm_vocab_tile_argmax_clocal",
                        block_M,
                        block_N,
                        threads,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                by,
                bx,
                M,
                vocab,
                num_tiles,
                tx,
            )

    return vocab_nvfp4_greedy_partials


_OUT = {torch.bfloat16: T.bfloat16, torch.float32: T.float32}


def _head_row_tiles(layer: nn.Module) -> tuple[int, ...]:
    """The token tiles a head can launch: up to ``tilelang_max_rows`` when set."""
    max_rows = getattr(layer, "tilelang_max_rows", None)
    return tuple(
        block_M
        for i, block_M in enumerate(ROW_TILES)
        if i == 0 or max_rows is None or max_rows > ROW_TILES[i - 1]
    )


def _packed_head_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """A packed head's projection for every token tile, as calls (its exponent base
    comes from the packed weights)."""
    n, k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
    return {
        block_M: prepare.call(
            packed_vocab_projection,
            n,
            k,
            layer.packed_bf16_exponent_base,
            block_M=block_M,
            out_dtype=_OUT[out_dtype],
            **tile_config(block_M, k),
        )
        for block_M in _head_row_tiles(layer)
    }


def _packed_head_greedy_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """A packed head's fused greedy-pair projection and reduction for every token
    tile, as calls."""
    n, k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
    partials = {}
    finishes = {}
    for block_M in _head_row_tiles(layer):
        config = tile_config(block_M, k)
        num_tiles = (n + config["block_N"] - 1) // config["block_N"]
        partials[block_M] = prepare.call(
            packed_vocab_greedy_partials,
            n,
            k,
            layer.packed_bf16_exponent_base,
            block_M=block_M,
            out_dtype=_OUT[out_dtype],
            **config,
        )
        finishes.setdefault(
            num_tiles,
            prepare.call(finish_vocab_greedy_pairs, num_tiles),
        )
    return {"partials": partials, "finishes": finishes}


def _nvfp4_head_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """An online NVFP4 head's projection for every token tile, as calls."""
    n = int(layer.weight.shape[0])
    k = getattr(layer, "nvfp4_in_features", int(layer.weight.shape[1]) * 2)
    return {
        block_M: prepare.call(
            nvfp4_vocab_projection,
            n,
            k,
            block_M=block_M,
            out_dtype=_OUT[out_dtype],
            **tile_config(block_M, k),
        )
        for block_M in _head_row_tiles(layer)
    }


def _nvfp4_head_greedy_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """An online NVFP4 head's fused greedy-pair projection and reduction for every
    token tile, as calls."""
    n = int(layer.weight.shape[0])
    k = getattr(layer, "nvfp4_in_features", int(layer.weight.shape[1]) * 2)
    partials = {}
    finishes = {}
    for block_M in _head_row_tiles(layer):
        config = tile_config(block_M, k)
        num_tiles = (n + config["block_N"] - 1) // config["block_N"]
        partials[block_M] = prepare.call(
            nvfp4_vocab_greedy_partials,
            n,
            k,
            block_M=block_M,
            out_dtype=_OUT[out_dtype],
            **config,
        )
        finishes.setdefault(
            num_tiles,
            prepare.call(finish_vocab_greedy_pairs, num_tiles),
        )
    return {"partials": partials, "finishes": finishes}


def _bf16_head_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """A BF16 head's projection for every token tile, as calls."""
    n, k = map(int, layer.weight.shape)
    kernels = {}
    for block_M in _head_row_tiles(layer):
        config = dict(BF16_HEAD_CONFIGS[block_M])
        if k % config["block_K"]:
            config["block_K"] = 64
        single_k_block = k <= config["block_K"]
        kernels[block_M] = prepare.call(
            bf16_gemm_decode if single_k_block else bf16_gemm,
            n,
            k,
            block_M=block_M,
            num_stages=1 if single_k_block else 2,
            out_dtype=_OUT[out_dtype],
            **config,
        )
    return kernels


def _markov_greedy_finishes(finishes: dict, num_tiles: int) -> None:
    """The pair finish of ``num_tiles`` partials (the call the other greedy heads
    declare) and its top-2 variant, keyed ``(num_tiles, top2)``."""
    finishes.setdefault(
        (num_tiles, False), prepare.call(finish_vocab_greedy_pairs, num_tiles)
    )
    finishes.setdefault(
        (num_tiles, True),
        prepare.call(finish_vocab_greedy_pairs, num_tiles, top2=True),
    )


def _packed_head_markov_greedy_kernels(
    layer: nn.Module, out_dtype: torch.dtype
) -> dict:
    """A packed Markov head's fused Markov-bias projection, base-logit addition and
    per-tile greedy reduction for every token tile, as calls."""
    n, k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
    partials = {}
    finishes = {}
    tiles = {}
    for block_M in _head_row_tiles(layer):
        config = tile_config(block_M, k)
        assert GREEDY_PART % config["block_N"] == 0
        tiles[block_M] = (n + config["block_N"] - 1) // config["block_N"]
        partials[block_M] = prepare.call(
            packed_vocab_markov_greedy_partials,
            n,
            k,
            layer.packed_bf16_exponent_base,
            block_M=block_M,
            out_dtype=_OUT[out_dtype],
            **config,
        )
        _markov_greedy_finishes(finishes, tiles[block_M])
    return {"partials": partials, "finishes": finishes, "tiles": tiles}


def _bf16_head_greedy_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """A BF16 head's fused Markov-bias projection, base-logit addition and
    per-tile greedy reduction for every token tile, as calls."""
    n, k = map(int, layer.weight.shape)
    partials = {}
    finishes = {}
    tiles = {}
    for block_M in _head_row_tiles(layer):
        config = dict(BF16_HEAD_CONFIGS[block_M])
        if k % config["block_K"]:
            config["block_K"] = 64
        stages = 1 if k <= config["block_K"] else 2
        assert GREEDY_PART % config["block_N"] == 0
        tiles[block_M] = (n + config["block_N"] - 1) // config["block_N"]
        partials[block_M] = prepare.call(
            bf16_vocab_markov_greedy_partials,
            n,
            k,
            block_M=block_M,
            num_stages=stages,
            out_dtype=_OUT[out_dtype],
            **config,
        )
        _markov_greedy_finishes(finishes, tiles[block_M])
    return {"partials": partials, "finishes": finishes, "tiles": tiles}


def _declare_markov_greedy(layer: nn.Module, kernels: dict) -> None:
    """Declare a Markov head's fused greedy calls, bound as
    ``layer.tilelang_vocab_markov_greedy[block_M]`` = (partials, pair finish,
    top-2 finish, tiles)."""
    partials = kernels["partials"]
    finishes = kernels["finishes"]
    tiles = kernels["tiles"]

    def bind() -> None:
        compiled = {
            key: function(*args, **kwargs)
            for key, (function, args, kwargs) in finishes.items()
        }
        layer.tilelang_vocab_markov_greedy = {
            block_M: (
                function(*args, **kwargs),
                compiled[tiles[block_M], False],
                compiled[tiles[block_M], True],
                tiles[block_M],
            )
            for block_M, (function, args, kwargs) in partials.items()
        }

    prepare.declare(
        lambda: list(partials.values()) + list(finishes.values()), bind=bind
    )


def _declare_head(layer: nn.Module, kernels: dict, out_dtype: torch.dtype) -> None:
    layer.tilelang_vocab_dtype = out_dtype

    def bind() -> None:
        layer.tilelang_vocab = {
            block_M: function(*args, **kwargs)
            for block_M, (function, args, kwargs) in kernels.items()
        }

    prepare.declare(lambda: list(kernels.values()), bind=bind)


def prepare_packed_head(
    layer: nn.Module, out_dtype: torch.dtype = torch.bfloat16
) -> None:
    """Declare a packed head's projection and fused greedy pairs for every token
    tile, writing ``out_dtype`` logits (BF16, or FP32 as DeepSeek's reference head
    computes them). The head must be packed: the kernels depend on its exponent base."""
    _declare_head(layer, _packed_head_kernels(layer, out_dtype), out_dtype)
    greedy = _packed_head_greedy_kernels(layer, out_dtype)
    partials = greedy["partials"]
    finishes = greedy["finishes"]

    def bind_greedy() -> None:
        n, k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
        compiled_finishes = {
            num_tiles: function(*args, **kwargs)
            for num_tiles, (function, args, kwargs) in finishes.items()
        }
        layer.tilelang_vocab_greedy = {
            block_M: (
                function(*args, **kwargs),
                compiled_finishes[
                    (n + tile_config(block_M, k)["block_N"] - 1)
                    // tile_config(block_M, k)["block_N"]
                ],
                (n + tile_config(block_M, k)["block_N"] - 1)
                // tile_config(block_M, k)["block_N"],
            )
            for block_M, (function, args, kwargs) in partials.items()
        }

    prepare.declare(
        lambda: list(partials.values()) + list(finishes.values()),
        bind=bind_greedy,
    )
    if getattr(layer, "tilelang_markov_head", False):
        _declare_markov_greedy(
            layer, _packed_head_markov_greedy_kernels(layer, out_dtype)
        )


def prepare_nvfp4_head(
    layer: nn.Module, out_dtype: torch.dtype = torch.bfloat16
) -> None:
    """Declare an online NVFP4 head's projection and fused greedy pairs for every
    token tile, writing ``out_dtype`` logits."""
    if not hasattr(layer, "nvfp4_in_features"):
        layer.nvfp4_in_features = int(layer.weight.shape[1]) * 2
    _declare_head(layer, _nvfp4_head_kernels(layer, out_dtype), out_dtype)
    greedy = _nvfp4_head_greedy_kernels(layer, out_dtype)
    partials = greedy["partials"]
    finishes = greedy["finishes"]

    def bind_greedy() -> None:
        n, k = int(layer.weight.shape[0]), layer.nvfp4_in_features
        compiled_finishes = {
            num_tiles: function(*args, **kwargs)
            for num_tiles, (function, args, kwargs) in finishes.items()
        }
        layer.tilelang_vocab_greedy = {
            block_M: (
                function(*args, **kwargs),
                compiled_finishes[
                    (n + tile_config(block_M, k)["block_N"] - 1)
                    // tile_config(block_M, k)["block_N"]
                ],
                (n + tile_config(block_M, k)["block_N"] - 1)
                // tile_config(block_M, k)["block_N"],
            )
            for block_M, (function, args, kwargs) in partials.items()
        }

    prepare.declare(
        lambda: list(partials.values()) + list(finishes.values()),
        bind=bind_greedy,
    )


def prepare_bf16_head(
    layer: nn.Module, out_dtype: torch.dtype = torch.bfloat16
) -> None:
    """Declare a BF16 head's projection for every token tile, writing
    ``out_dtype``, and a Markov head's fused Markov greedy pairs."""
    _declare_head(layer, _bf16_head_kernels(layer, out_dtype), out_dtype)
    if getattr(layer, "tilelang_markov_head", False):
        _declare_markov_greedy(layer, _bf16_head_greedy_kernels(layer, out_dtype))


def project_head(
    layer: nn.Module, x: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Logits of ``x[rows, K]`` through a prepared head, in its prepared dtype."""
    if not x.is_contiguous():
        x = x.contiguous()
    rows = x.shape[0]
    if out is None:
        out = torch.empty(
            (rows, layer.weight.shape[0]),
            dtype=getattr(layer, "tilelang_vocab_dtype", torch.bfloat16),
            device=x.device,
        )
    kernel = layer.tilelang_vocab[row_tile(rows)]
    if hasattr(layer, "packed_bf16_exponent_base"):
        kernel(
            x,
            layer.weight,
            layer.weight_exception_rows,
            layer.weight_exception_entries,
            layer.weight_row_offsets,
            out,
        )
    elif hasattr(layer, "nvfp4_in_features"):
        kernel(
            x,
            layer.weight,
            layer.weight_scale.view(torch.float8_e4m3fn),
            layer.weight_global_scale.reshape(1),
            out,
        )
    else:
        kernel(x, layer.weight, out)
    return out


def _vocab_greedy_buffers(
    layer: nn.Module,
    rows: int,
    num_tiles: int,
    pair_width: int,
    device: torch.device,
    *,
    scratch_pairs: bool = False,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    val_shape = (rows, num_tiles)
    pair_shape = (rows, pair_width)
    specs: list[tuple[tuple[int, ...], torch.dtype]] = [
        (val_shape, torch.float32),
        (val_shape, torch.int32),
    ]
    if out is None and scratch_pairs:
        specs.append((pair_shape, torch.float32))
    if is_workspace_manager_initialized():
        manager = current_workspace_manager()
        required_bytes = sum(round_up(prod(s) * d.itemsize, 256) for s, d in specs)
        if (
            manager._device.type == device.type
            and manager._device.index in (None, device.index)
            and (not manager.is_locked() or manager.available_bytes() >= required_bytes)
        ):
            buffers = manager.get_simultaneous(*specs)
            if out is not None:
                return buffers[0], buffers[1], out
            if scratch_pairs:
                return buffers[0], buffers[1], buffers[2]
            pairs = torch.empty(pair_shape, dtype=torch.float32, device=device)
            return buffers[0], buffers[1], pairs
    part_elems = rows * num_tiles
    pair_elems = rows * pair_width
    scratch = getattr(layer, "_tilelang_vocab_greedy_scratch", None)
    if (
        scratch is None
        or scratch[0].device != device
        or scratch[0].numel() < part_elems
        or scratch[2].numel() < pair_elems
    ):
        cap_parts = max(part_elems, scratch[0].numel() if scratch is not None else 0)
        cap_pairs = max(pair_elems, scratch[2].numel() if scratch is not None else 0)
        scratch = (
            torch.empty(cap_parts, dtype=torch.float32, device=device),
            torch.empty(cap_parts, dtype=torch.int32, device=device),
            torch.empty(cap_pairs, dtype=torch.float32, device=device),
        )
        layer._tilelang_vocab_greedy_scratch = scratch
    partial_vals = scratch[0][:part_elems].view(rows, num_tiles)
    partial_idxs = scratch[1][:part_elems].view(rows, num_tiles)
    if out is not None:
        pairs = out
    elif scratch_pairs:
        pairs = scratch[2][:pair_elems].view(rows, pair_width)
    else:
        pairs = torch.empty(pair_shape, dtype=torch.float32, device=device)
    return partial_vals, partial_idxs, pairs


def project_head_greedy_pairs(
    layer: nn.Module,
    x: torch.Tensor,
    vocab: int | None = None,
    vocab_start: int = 0,
    pair_width: int = 4,
    *,
    scratch_pairs: bool = False,
) -> torch.Tensor:
    """Each row's ``(max, global index)`` pair of ``x[rows, K]`` through a prepared
    packed head over its ``vocab`` real columns starting at ``vocab_start``, written
    into the first two columns of ``[rows, pair_width]`` FP32 without materializing
    the shard's logits."""
    if not x.is_contiguous():
        x = x.contiguous()
    rows = x.shape[0]
    n = int(layer.weight.shape[0])
    if vocab is None:
        vocab = n
    partials_kernel, finish_kernel, num_tiles = layer.tilelang_vocab_greedy[
        row_tile(rows)
    ]
    partial_vals, partial_idxs, pairs = _vocab_greedy_buffers(
        layer,
        rows,
        num_tiles,
        pair_width,
        x.device,
        scratch_pairs=scratch_pairs,
    )
    if hasattr(layer, "nvfp4_in_features"):
        partials_kernel(
            x,
            layer.weight,
            layer.weight_scale.view(torch.float8_e4m3fn),
            layer.weight_global_scale.reshape(1),
            partial_vals,
            partial_idxs,
            vocab,
        )
    else:
        partials_kernel(
            x,
            layer.weight,
            layer.weight_exception_rows,
            layer.weight_exception_entries,
            layer.weight_row_offsets,
            partial_vals,
            partial_idxs,
            vocab,
        )
    finish_kernel(partial_vals, partial_idxs, pairs, vocab_start)
    return pairs


def project_head_markov_greedy_pairs(
    layer: nn.Module,
    x: torch.Tensor,
    base_logits: torch.Tensor,
    vocab: int | None = None,
    vocab_start: int = 0,
    pair_width: int = 4,
    out: torch.Tensor | None = None,
    *,
    top2: bool = False,
) -> torch.Tensor:
    """Each row's ``(max, global index)`` pair of ``base_logits + x @ W^T``
    through a prepared Markov head over its ``vocab`` real columns starting
    at ``vocab_start``, written into the first two columns of ``[rows, pair_width]``
    FP32 without materializing the Markov bias tensor: the pairs
    ``greedy_markov_shard_pair`` writes from the materialized bias, to the bit
    (with ``top2``, its runner-up in columns 2 and 3 too)."""
    if not x.is_contiguous():
        x = x.contiguous()
    rows = x.shape[0]
    n = int(layer.weight.shape[0])
    if vocab is None:
        vocab = n
    partials_kernel, finish_kernel, finish_top2_kernel, num_tiles = (
        layer.tilelang_vocab_markov_greedy[row_tile(rows)]
    )
    partial_vals, partial_idxs, pairs = _vocab_greedy_buffers(
        layer,
        rows,
        num_tiles,
        pair_width,
        x.device,
        out=out,
    )
    if hasattr(layer, "packed_bf16_exponent_base"):
        partials_kernel(
            x,
            layer.weight,
            layer.weight_exception_rows,
            layer.weight_exception_entries,
            layer.weight_row_offsets,
            base_logits,
            partial_vals,
            partial_idxs,
            vocab,
        )
    else:
        partials_kernel(
            x,
            layer.weight,
            base_logits,
            partial_vals,
            partial_idxs,
            vocab,
        )
    (finish_top2_kernel if top2 else finish_kernel)(
        partial_vals, partial_idxs, pairs, vocab_start
    )
    return pairs


__all__ = [
    "BF16_HEAD_CONFIGS",
    "GREEDY_PART",
    "GROUP",
    "NVFP4_GROUP",
    "PackedBf16Weight",
    "ROW_TILES",
    "TILE_CONFIGS",
    "WINDOW",
    "bf16_vocab_markov_greedy_partials",
    "finish_vocab_greedy_pairs",
    "nvfp4_shared_memory_bytes",
    "nvfp4_vocab_greedy_partials",
    "nvfp4_vocab_projection",
    "pack",
    "pack_bf16_weight",
    "packed_bf16_exception_count",
    "packed_bf16_histogram",
    "packed_bf16_pack_rows",
    "packed_vocab_greedy_partials",
    "packed_vocab_markov_greedy_partials",
    "packed_vocab_projection",
    "prepare_bf16_head",
    "prepare_nvfp4_head",
    "prepare_packed_head",
    "project_head",
    "project_head_greedy_pairs",
    "project_head_markov_greedy_pairs",
    "row_tile",
    "shared_memory_bytes",
    "tile_config",
    "unpack",
    "unpack_bf16_weight",
]


# ============================================================================
# Wave 2: Drafter-Only 2-Bit Lloyd-Max Q2 G64 Screen + Exact Top-32 Rescore
# ============================================================================

DRAFTER_Q2_GROUP = 64
DRAFTER_Q2_RESCORE_TOPK = 32


def is_drafter_q2_screen_enabled() -> bool:
    """Whether DSpark drafter-only 2-bit Lloyd-Max Q2 G64 vocabulary screening +
    exact native top-32 packed-BF16 rescoring is enabled (default ON; opt-out via
    ``SPARK_DS41_DRAFTER_Q2_SCREEN=0``)."""
    raw = os.environ.get("SPARK_DS41_DRAFTER_Q2_SCREEN", "0").strip().lower()
    return raw not in ("0", "false", "no", "off")


def q2_draft_screen_bytes(vocab_size: int, hidden_size: int) -> dict[str, int]:
    """UMA byte footprint of the 2-bit Lloyd-Max G64 draft vocab screen vs MXFP4
    and native 12-bit packed BF16."""
    if vocab_size <= 0 or hidden_size <= 0 or hidden_size % DRAFTER_Q2_GROUP != 0:
        raise ValueError(
            f"vocab_size ({vocab_size}) must be > 0 and hidden_size ({hidden_size}) "
            f"divisible by {DRAFTER_Q2_GROUP}"
        )
    v_pad = ((vocab_size + 63) // 64) * 64
    q2_codes = v_pad * (hidden_size // 4)
    q2_scales = v_pad * (hidden_size // DRAFTER_Q2_GROUP) * 2
    q2_total = q2_codes + q2_scales
    mxfp4_total = v_pad * (hidden_size // 2) + v_pad * (hidden_size // 32)
    packed12_total = vocab_size * (hidden_size + hidden_size // 2)
    bf16_total = vocab_size * hidden_size * 2
    return {
        "q2_codes_bytes": q2_codes,
        "q2_scales_bytes": q2_scales,
        "q2_total_bytes": q2_total,
        "mxfp4_total_bytes": mxfp4_total,
        "packed12_total_bytes": packed12_total,
        "bf16_total_bytes": bf16_total,
        "saved_vs_mxfp4_bytes": mxfp4_total - q2_total,
        "saved_vs_packed12_bytes": packed12_total - q2_total,
    }


_DRAFTER_SF_BLOCK = 32

_DRAFTER_PACKED_TO_MX_HEADER = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

// Coherent L1/L2 global loads with memory clobber for dynamic activations read
// inside PDL-chained kernels (SM 12.0a / SM 12.1a ptxas may hoist __ldg /
// LDG.E.CONSTANT above GRIDDEPCONTROL.WAIT, reading stale producer outputs).
__device__ __forceinline__ int vllm_ld_ca_s32(const int* ptr) {
  int val;
  asm volatile("ld.global.ca.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ float vllm_ld_ca_f32(const float* ptr) {
  float val;
  asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ long long vllm_ld_ca_s64(const int64_t* ptr) {
  long long val;
  asm volatile("ld.global.ca.s64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ __nv_bfloat16 vllm_ld_ca_bf16(const __nv_bfloat16* ptr) {
  unsigned short bits;
  asm volatile("ld.global.ca.u16 %0, [%1];" : "=h"(bits) : "l"(ptr) : "memory");
  return *reinterpret_cast<const __nv_bfloat16*>(&bits);
}

__device__ __forceinline__ __nv_bfloat162 vllm_ld_ca_bf162(const __nv_bfloat16* ptr) {
  unsigned int bits;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(bits) : "l"(ptr) : "memory");
  return *reinterpret_cast<const __nv_bfloat162*>(&bits);
}

template <int BASE_MINUS_ONE>
__device__ __forceinline__ float vllm_drafter_decode_12b(unsigned char low, int code) {
  const int exp = (code == 0) ? 0 : (code + BASE_MINUS_ONE);
  const unsigned short bits =
      (unsigned short)(((low & 0x80) << 8) | (exp << 7) | (low & 0x7F));
  __nv_bfloat16 bf;
  *reinterpret_cast<unsigned short*>(&bf) = bits;
  return __bfloat162float(bf);
}

__device__ __forceinline__ int vllm_drafter_ue8m0_ceil(float scale_f) {
  if (!(scale_f > 0.0f)) return 0;
  unsigned int bits = __float_as_uint(scale_f);
  int e = (int)((bits >> 23) & 0xFF);
  if ((bits & 0x7FFFFFu) != 0u) e += 1;
  if (e < 1) e = 1;
  if (e > 254) e = 254;
  return e;
}

__device__ __forceinline__ uint8_t vllm_drafter_float_to_e2m1(float x) {
  uint8_t sign = (x < 0.0f) ? 8u : 0u;
  float ax = fabsf(x);
  uint8_t code;
  if (ax <= 0.25f) code = 0u;
  else if (ax < 0.75f) code = 1u;
  else if (ax <= 1.25f) code = 2u;
  else if (ax < 1.75f) code = 3u;
  else if (ax <= 2.5f) code = 4u;
  else if (ax < 3.5f) code = 5u;
  else if (ax <= 5.0f) code = 6u;
  else code = 7u;
  return sign | code;
}

template <int BASE_MINUS_ONE>
__device__ __forceinline__ void vllm_drafter_packed_bf16_to_mxfp4_row(
    const unsigned char* __restrict__ W_packed,
    const int* __restrict__ exc_entries,
    const int* __restrict__ row_offsets,
    unsigned char* __restrict__ W_q,
    unsigned char* __restrict__ W_sf,
    int row, int N, int K, int tx,
    float* __restrict__ s_row) {
  const int row_bytes = K + (K >> 1);
  if (row >= N) {
    for (int i = tx; i < (K >> 1); i += 128) W_q[(long long)row * (K >> 1) + i] = 0;
    for (int i = tx; i < (K >> 5); i += 128) W_sf[(long long)row * (K >> 5) + i] = 127;
    return;
  }
  const unsigned char* src = W_packed + (long long)row * row_bytes;
  const int num_groups = K >> 7;
  for (int g = 0; g < num_groups; ++g) {
    if (tx < 64) {
      const int col_a = g * 128 + tx;
      const int col_b = col_a + 64;
      const unsigned char code = src[K + g * 64 + tx];
      s_row[col_a] = vllm_drafter_decode_12b<BASE_MINUS_ONE>(src[col_a], code & 0xF);
      s_row[col_b] = vllm_drafter_decode_12b<BASE_MINUS_ONE>(src[col_b], (code >> 4) & 0xF);
    }
  }
  __syncthreads();
  const int start = row_offsets[row];
  const int end = row_offsets[row + 1];
  for (int e = start + tx; e < end; e += 128) {
    const int entry = exc_entries[e];
    const int col = (entry >> 16) & 0xFFFF;
    const unsigned short bits = (unsigned short)(entry & 0xFFFF);
    __nv_bfloat16 bf;
    *reinterpret_cast<unsigned short*>(&bf) = bits;
    s_row[col] = __bfloat162float(bf);
  }
  __syncthreads();
  const int num_blocks = K >> 5;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  unsigned char* q_out = W_q + (long long)row * (K >> 1);
  unsigned char* sf_out = W_sf + (long long)row * num_blocks;
  for (int b = warp; b < num_blocks; b += 4) {
    const float v = s_row[b * 32 + lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    int exp_u8 = vllm_drafter_ue8m0_ceil(amax / 6.0f);
    float inv_scale = (exp_u8 == 0) ? 0.0f : __uint_as_float((unsigned int)(254 - exp_u8) << 23);
    uint8_t q4 = vllm_drafter_float_to_e2m1(v * inv_scale);
    uint8_t q4_hi = __shfl_down_sync(0xffffffffu, q4, 1);
    if ((lane & 1) == 0) {
      q_out[b * 16 + (lane >> 1)] = (uint8_t)(q4 | (q4_hi << 4));
    }
    if (lane == 0) {
      sf_out[b] = (uint8_t)exp_u8;
    }
  }
}

template <int BASE_MINUS_ONE>
__device__ __forceinline__ void vllm_drafter_packed_bf16_to_mxfp8_row(
    const unsigned char* __restrict__ W_packed,
    const int* __restrict__ exc_entries,
    const int* __restrict__ row_offsets,
    void* __restrict__ W_q_raw,
    unsigned char* __restrict__ W_sf,
    int row, int N, int K, int tx,
    float* __restrict__ s_row) {
  __nv_fp8_e4m3* __restrict__ W_q = reinterpret_cast<__nv_fp8_e4m3*>(W_q_raw);
  const int row_bytes = K + (K >> 1);
  if (row >= N) {
    for (int i = tx; i < K; i += 128) W_q[(long long)row * K + i] = __nv_fp8_e4m3(0.0f);
    for (int i = tx; i < (K >> 5); i += 128) W_sf[(long long)row * (K >> 5) + i] = 127;
    return;
  }
  const unsigned char* src = W_packed + (long long)row * row_bytes;
  const int num_groups = K >> 7;
  for (int g = 0; g < num_groups; ++g) {
    if (tx < 64) {
      const int col_a = g * 128 + tx;
      const int col_b = col_a + 64;
      const unsigned char code = src[K + g * 64 + tx];
      s_row[col_a] = vllm_drafter_decode_12b<BASE_MINUS_ONE>(src[col_a], code & 0xF);
      s_row[col_b] = vllm_drafter_decode_12b<BASE_MINUS_ONE>(src[col_b], (code >> 4) & 0xF);
    }
  }
  __syncthreads();
  const int start = row_offsets[row];
  const int end = row_offsets[row + 1];
  for (int e = start + tx; e < end; e += 128) {
    const int entry = exc_entries[e];
    const int col = (entry >> 16) & 0xFFFF;
    const unsigned short bits = (unsigned short)(entry & 0xFFFF);
    __nv_bfloat16 bf;
    *reinterpret_cast<unsigned short*>(&bf) = bits;
    s_row[col] = __bfloat162float(bf);
  }
  __syncthreads();
  const int num_blocks = K >> 5;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  __nv_fp8_e4m3* q_out = W_q + (long long)row * K;
  unsigned char* sf_out = W_sf + (long long)row * num_blocks;
  for (int b = warp; b < num_blocks; b += 4) {
    const float v = s_row[b * 32 + lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    int exp_u8 = vllm_drafter_ue8m0_ceil(amax / 448.0f);
    float inv_scale = (exp_u8 == 0) ? 0.0f : __uint_as_float((unsigned int)(254 - exp_u8) << 23);
    q_out[b * 32 + lane] = __nv_fp8_e4m3(v * inv_scale);
    if (lane == 0) {
      sf_out[b] = (uint8_t)exp_u8;
    }
  }
}
"""

_DRAFTER_IN_CTA_CAST_HEADER = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

template <int BM, int K, int THREADS>
__device__ __forceinline__ void vllm_drafter_cast_bf16_to_mxfp8_lin(
    const void* __restrict__ A_gmem_raw,
    void* __restrict__ A_lin_raw,
    unsigned int* __restrict__ A_sf_sh,
    int row_start, int M, int tx) {
  const __nv_bfloat16* __restrict__ A_gmem = reinterpret_cast<const __nv_bfloat16*>(A_gmem_raw);
  __nv_fp8_e4m3* __restrict__ A_lin = reinterpret_cast<__nv_fp8_e4m3*>(A_lin_raw);
  constexpr int NB = K / 32;
  constexpr int TOTAL_BLOCKS = BM * NB;
  constexpr int WARPS = THREADS / 32;
  unsigned char* sf_bytes = reinterpret_cast<unsigned char*>(A_sf_sh);
  const int warp = tx >> 5;
  const int lane = tx & 31;
  for (int blk = warp; blk < TOTAL_BLOCKS; blk += WARPS) {
    const int r_loc = blk / NB;
    const int b = blk % NB;
    const int r_glb = row_start + r_loc;
    float v = 0.0f;
    if (r_glb < M) {
      v = __bfloat162float(A_gmem[(long long)r_glb * K + b * 32 + lane]);
    }
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float scale_f = amax / 448.0f;
    int exp_u8 = 0;
    if (scale_f > 0.0f) {
      unsigned int bits = __float_as_uint(scale_f);
      int e = (int)((bits >> 23) & 0xFF);
      if ((bits & 0x7FFFFFu) != 0u) e += 1;
      if (e < 1) e = 1;
      if (e > 254) e = 254;
      exp_u8 = e;
    }
    float inv_scale = (exp_u8 == 0) ? 0.0f : __uint_as_float((unsigned int)(254 - exp_u8) << 23);
    A_lin[r_loc * K + b * 32 + lane] = __nv_fp8_e4m3(v * inv_scale);
    if (lane == 0) {
      sf_bytes[r_loc * NB + b] = (unsigned char)exp_u8;
    }
  }
}
"""

_DRAFTER_DUAL_EXACT_RESCORE_HEADER = r"""
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

// Coherent L1/L2 global loads with memory clobber for dynamic activations read
// inside PDL-chained kernels (SM 12.0a / SM 12.1a ptxas may hoist __ldg /
// LDG.E.CONSTANT above GRIDDEPCONTROL.WAIT, reading stale producer outputs).
__device__ __forceinline__ int vllm_ld_ca_s32(const int* ptr) {
  int val;
  asm volatile("ld.global.ca.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ float vllm_ld_ca_f32(const float* ptr) {
  float val;
  asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ long long vllm_ld_ca_s64(const int64_t* ptr) {
  long long val;
  asm volatile("ld.global.ca.s64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ __nv_bfloat16 vllm_ld_ca_bf16(const __nv_bfloat16* ptr) {
  unsigned short bits;
  asm volatile("ld.global.ca.u16 %0, [%1];" : "=h"(bits) : "l"(ptr) : "memory");
  return *reinterpret_cast<const __nv_bfloat16*>(&bits);
}

__device__ __forceinline__ __nv_bfloat162 vllm_ld_ca_bf162(const __nv_bfloat16* ptr) {
  unsigned int bits;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(bits) : "l"(ptr) : "memory");
  return *reinterpret_cast<const __nv_bfloat162*>(&bits);
}

template <int BASE_MINUS_ONE>
__device__ __forceinline__ float vllm_drafter_dec12_rescore(unsigned char low, int code) {
  const int exp = (code != 0) ? (code + BASE_MINUS_ONE) : 0;
  const unsigned short bits =
      (unsigned short)(((low & 0x80) << 8) | (exp << 7) | (low & 0x7F));
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
}

template <int K, int BASE_MINUS_ONE>
__device__ __forceinline__ float vllm_drafter_warp_dot_12b(
    const __nv_bfloat16* __restrict__ vec,
    const unsigned char* __restrict__ W_packed,
    const int* __restrict__ exc_entries,
    const int* __restrict__ row_offsets,
    int col, int lane) {
  const long long row_bytes = (long long)K + (K >> 1);
  const unsigned char* w_ptr = W_packed + (long long)col * row_bytes;
  const unsigned char* c_ptr = w_ptr + K;
  float acc = 0.0f;
  const int num_groups = K >> 7;
  #pragma unroll 4
  for (int g = 0; g < num_groups; ++g) {
    const int base_a = g * 128 + lane * 2;
    const int base_b = base_a + 64;
    const int c_off = g * 64 + lane * 2;
    const uint16_t la = __ldg(reinterpret_cast<const uint16_t*>(w_ptr + base_a));
    const uint16_t lb = __ldg(reinterpret_cast<const uint16_t*>(w_ptr + base_b));
    const uint16_t cd = __ldg(reinterpret_cast<const uint16_t*>(c_ptr + c_off));
    const __nv_bfloat162 xa = vllm_ld_ca_bf162(vec + base_a);
    const __nv_bfloat162 xb = vllm_ld_ca_bf162(vec + base_b);
    const float2 xaf = __bfloat1622float2(xa);
    const float2 xbf = __bfloat1622float2(xb);
    const unsigned char cd0 = (unsigned char)(cd & 0xFF);
    const unsigned char cd1 = (unsigned char)((cd >> 8) & 0xFF);
    acc += vllm_drafter_dec12_rescore<BASE_MINUS_ONE>((unsigned char)(la & 0xFF), cd0 & 0xF) * xaf.x;
    acc += vllm_drafter_dec12_rescore<BASE_MINUS_ONE>((unsigned char)((la >> 8) & 0xFF), cd1 & 0xF) * xaf.y;
    acc += vllm_drafter_dec12_rescore<BASE_MINUS_ONE>((unsigned char)(lb & 0xFF), (cd0 >> 4) & 0xF) * xbf.x;
    acc += vllm_drafter_dec12_rescore<BASE_MINUS_ONE>((unsigned char)((lb >> 8) & 0xFF), (cd1 >> 4) & 0xF) * xbf.y;
  }
  const int start = __ldg(row_offsets + col);
  const int end = __ldg(row_offsets + col + 1);
  for (int e = start + lane; e < end; e += 32) {
    const int entry = __ldg(exc_entries + e);
    const int ecol = (entry >> 16) & 0xFFFF;
    const unsigned short bits = (unsigned short)(entry & 0xFFFF);
    acc += __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits))
         * __bfloat162float(vllm_ld_ca_bf16(vec + ecol));
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  return acc;
}

template <int TOPK>
__device__ __forceinline__ void vllm_drafter_select_top16(
    const float* __restrict__ part_val,
    const int* __restrict__ part_idx,
    int* __restrict__ cand_idx_out,
    int row, int S, int tx,
    float* __restrict__ s_pool_v,
    int* __restrict__ s_pool_i) {
  constexpr int WARPS = TOPK;
  constexpr int THREADS = WARPS * 32;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const long long p_off = (long long)row * S;
  if (S <= 2 * WARPS) {
    if (tx < 2 * WARPS) {
      const int ci = (tx < S) ? part_idx[p_off + tx] : -1;
      const bool valid = (ci >= 0 && ci < 2147483647);
      s_pool_v[tx] = valid ? part_val[p_off + tx] : -INFINITY;
      s_pool_i[tx] = valid ? ci : -1;
    }
  } else {
    float v1 = -INFINITY, v2 = -INFINITY;
    int i1 = -1, i2 = -1;
    for (int idx = warp + lane * WARPS; idx < S; idx += THREADS) {
      const float v = vllm_ld_ca_f32(part_val + p_off + idx);
      const int ci = vllm_ld_ca_s32(part_idx + p_off + idx);
      if (ci >= 0 && ci < 2147483647) {
        if (v > v1 || (v == v1 && (i1 < 0 || ci < i1))) {
          v2 = v1; i2 = i1; v1 = v; i1 = ci;
        } else if (v > v2 || (v == v2 && (i2 < 0 || ci < i2))) {
          v2 = v; i2 = ci;
        }
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      float ov1 = __shfl_down_sync(0xffffffffu, v1, off);
      int   oi1 = __shfl_down_sync(0xffffffffu, i1, off);
      float ov2 = __shfl_down_sync(0xffffffffu, v2, off);
      int   oi2 = __shfl_down_sync(0xffffffffu, i2, off);
      if (oi1 >= 0) {
        if (ov1 > v1 || (ov1 == v1 && (i1 < 0 || oi1 < i1))) {
          v2 = v1; i2 = i1; v1 = ov1; i1 = oi1;
        } else if (ov1 > v2 || (ov1 == v2 && (i2 < 0 || oi1 < i2))) {
          v2 = ov1; i2 = oi1;
        }
      }
      if (oi2 >= 0) {
        if (ov2 > v2 || (ov2 == v2 && (i2 < 0 || oi2 < i2))) {
          v2 = ov2; i2 = oi2;
        }
      }
    }
    if (lane == 0) {
      s_pool_v[warp * 2] = v1;
      s_pool_i[warp * 2] = i1;
      s_pool_v[warp * 2 + 1] = v2;
      s_pool_i[warp * 2 + 1] = i2;
    }
  }
  __syncthreads();
  if (warp == 0) {
    constexpr int POOL = 2 * WARPS;
    float my_v = (lane < POOL) ? s_pool_v[lane] : -INFINITY;
    int   my_i = (lane < POOL) ? s_pool_i[lane] : -1;
    for (int k = 0; k < TOPK; ++k) {
      float bv = my_v; int bi = my_i; int bl = lane;
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
        int   ol = __shfl_xor_sync(0xffffffffu, bl, off);
        if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
          bv = ov; bi = oi; bl = ol;
        }
      }
      if (lane == bl) { my_v = -INFINITY; my_i = -1; }
      if (lane == 0) cand_idx_out[(long long)row * TOPK + k] = bi;
    }
  }
}

template <int K_LM, int K_MW, int TOPK, int BASE_LM_M1, int BASE_MW_M1, bool ROUND_BF16>
__device__ __forceinline__ void vllm_drafter_rescore_1cand(
    const void* __restrict__ X_step_raw, long long x_stride,
    const void* __restrict__ M_emb_raw,
    const unsigned char* __restrict__ W_lm,
    const int* __restrict__ exc_lm,
    const int* __restrict__ off_lm,
    const unsigned char* __restrict__ W_mw,
    const int* __restrict__ exc_mw,
    const int* __restrict__ off_mw,
    const int* __restrict__ cand_idx_buf,
    float* __restrict__ exact_score_buf,
    const int* __restrict__ idx_map, int64_t idx_stride,
    const int64_t* __restrict__ sample_pos, int64_t pos_stride,
    const float* __restrict__ temperature,
    const int64_t* __restrict__ seeds,
    int vocab_start,
    int row, int k, int lane) {
  const int col = vllm_ld_ca_s32(cand_idx_buf + (long long)row * TOPK + k);
  float total = -INFINITY;
  if (col >= 0) {
    const __nv_bfloat16* x_ptr =
        reinterpret_cast<const __nv_bfloat16*>(X_step_raw) + (long long)row * x_stride;
    const __nv_bfloat16* m_ptr =
        reinterpret_cast<const __nv_bfloat16*>(M_emb_raw) + (long long)row * K_MW;
    float s_lm = vllm_drafter_warp_dot_12b<K_LM, BASE_LM_M1>(x_ptr, W_lm, exc_lm, off_lm, col, lane);
    float s_mw = vllm_drafter_warp_dot_12b<K_MW, BASE_MW_M1>(m_ptr, W_mw, exc_mw, off_mw, col, lane);
    if (lane == 0) {
      if (ROUND_BF16) {
        s_lm = __bfloat162float(__float2bfloat16(s_lm));
        s_mw = __bfloat162float(__float2bfloat16(s_mw));
        total = __bfloat162float(__float2bfloat16(s_lm + s_mw));
      } else {
        total = s_lm + s_mw;
      }
      const int st = vllm_ld_ca_s32(idx_map + (long long)row * idx_stride);
      if (st >= 0) {
        const float t_val = vllm_ld_ca_f32(temperature + st);
        if (t_val != 0.0f) {
          const long long sd = vllm_ld_ca_s64(seeds + st);
          const long long p = vllm_ld_ca_s64(sample_pos + (long long)row * pos_stride) - 1LL;
          const unsigned int wseed = vllm_randint64(sd, p);
          total = vllm_drafter_apply_gumbel(total, t_val, wseed, vocab_start + col);
        }
      }
    }
  }
  if (lane == 0) exact_score_buf[(long long)row * TOPK + k] = total;
}

template <int TOPK>
__device__ __forceinline__ void vllm_drafter_pick_top2(
    const int* __restrict__ cand_idx_buf,
    const float* __restrict__ exact_score_buf,
    float* __restrict__ pairs,
    int row, int vocab_start, long long pair_stride, int write_top2, int lane) {
  const long long base = (long long)row * TOPK;
  const int ci = (lane < TOPK) ? vllm_ld_ca_s32(cand_idx_buf + base + lane) : -1;
  float v = (lane < TOPK && ci >= 0) ? vllm_ld_ca_f32(exact_score_buf + base + lane) : -INFINITY;
  int   i = (lane < TOPK && ci >= 0) ? ci : -1;
  float b1v = v; int b1i = i; int b1l = lane;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, b1v, off);
    int   oi = __shfl_xor_sync(0xffffffffu, b1i, off);
    int   ol = __shfl_xor_sync(0xffffffffu, b1l, off);
    if (ov > b1v || (ov == b1v && oi >= 0 && (b1i < 0 || oi < b1i))) {
      b1v = ov; b1i = oi; b1l = ol;
    }
  }
  if (lane == b1l) { v = -INFINITY; i = -1; }
  float b2v = v; int b2i = i;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, b2v, off);
    int   oi = __shfl_xor_sync(0xffffffffu, b2i, off);
    if (ov > b2v || (ov == b2v && oi >= 0 && (b2i < 0 || oi < b2i))) {
      b2v = ov; b2i = oi;
    }
  }
  if (lane == 0) {
    float* out_row = pairs + (long long)row * pair_stride;
    out_row[0] = b1v;
    out_row[1] = (b1i >= 0) ? (float)(vocab_start + b1i) : (float)(1 << 30);
    if (write_top2 != 0) {
      out_row[2] = b2v;
      out_row[3] = (b2i >= 0) ? (float)(vocab_start + b2i) : (float)(1 << 30);
    }
  }
}

__device__ __forceinline__ bool vllm_drafter_better_cand(float v, int id, float bv, int bid) {
  return (v > bv) || (v == bv && id >= 0 && (bid < 0 || id < bid));
}

__device__ __forceinline__ void vllm_drafter_insert_top32_warp(
    float& tv, int& ti, float cand_v, int cand_i, bool active, int lane) {
  const float min_v = __shfl_sync(0xffffffffu, tv, 31);
  const int min_i = __shfl_sync(0xffffffffu, ti, 31);
  unsigned int mask = __ballot_sync(
      0xffffffffu, active && cand_i >= 0 && vllm_drafter_better_cand(cand_v, cand_i, min_v, min_i));
  while (mask != 0u) {
    const int src = __ffs(mask) - 1;
    mask &= (mask - 1u);
    const float cv = __shfl_sync(0xffffffffu, cand_v, src);
    const int ci = __shfl_sync(0xffffffffu, cand_i, src);
    const float cur_min_v = __shfl_sync(0xffffffffu, tv, 31);
    const int cur_min_i = __shfl_sync(0xffffffffu, ti, 31);
    if (!vllm_drafter_better_cand(cv, ci, cur_min_v, cur_min_i)) continue;
    const unsigned int ge_mask = __ballot_sync(
        0xffffffffu, vllm_drafter_better_cand(cv, ci, tv, ti));
    const int ins = __ffs(ge_mask) - 1;
    const float prev_v = __shfl_up_sync(0xffffffffu, tv, 1);
    const int prev_i = __shfl_up_sync(0xffffffffu, ti, 1);
    if (lane == ins) {
      tv = cv;
      ti = ci;
    } else if (lane > ins) {
      tv = prev_v;
      ti = prev_i;
    }
  }
}

// 100% exact global Top-32 selection from S partition winners using 8 warps (256 threads).
// Each warp builds an exact sorted Top-32 over its stripe, then warp 0 merges all 8 x 32 = 256
// candidates into the exact global Top-32. All dynamic reads use coherent ld.global.ca.
__device__ __forceinline__ void vllm_drafter_select_top32(
    const float* __restrict__ part_val,
    const int* __restrict__ part_idx,
    int* __restrict__ cand_idx_out,
    int row, int S, int tx,
    float* __restrict__ s_pool_v,
    int* __restrict__ s_pool_i) {
  constexpr int WARPS = 8;
  constexpr int THREADS = WARPS * 32;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const long long p_off = (long long)row * S;
  float tv = -INFINITY;
  int ti = -1;
  const int steps = (S + THREADS - 1) / THREADS;
  for (int s = 0; s < steps; ++s) {
    const int idx = s * THREADS + tx;
    bool act = false;
    float cv = -INFINITY;
    int ci = -1;
    if (idx < S) {
      ci = vllm_ld_ca_s32(part_idx + p_off + idx);
      if (ci >= 0 && ci < 2147483647) {
        cv = vllm_ld_ca_f32(part_val + p_off + idx);
        act = true;
      }
    }
    vllm_drafter_insert_top32_warp(tv, ti, cv, ci, act, lane);
  }
  s_pool_v[warp * 32 + lane] = tv;
  s_pool_i[warp * 32 + lane] = ti;
  __syncthreads();
  if (warp == 0) {
    float fv = s_pool_v[lane];
    int fi = s_pool_i[lane];
    for (int w = 1; w < WARPS; ++w) {
      const float cv = s_pool_v[w * 32 + lane];
      const int ci = s_pool_i[w * 32 + lane];
      vllm_drafter_insert_top32_warp(fv, fi, cv, ci, ci >= 0, lane);
    }
    cand_idx_out[(long long)row * 32 + lane] = fi;
  }
}
"""

_DRAFTER_Q2_LLOYD_HEADER = r"""
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ __nv_bfloat162 vllm_q2_ld_ca_bf162(const __nv_bfloat16* ptr) {
  unsigned int bits;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(bits) : "l"(ptr) : "memory");
  return *reinterpret_cast<const __nv_bfloat162*>(&bits);
}

__device__ __forceinline__ uint4 vllm_q2_ld_cs_u4(const uint4* ptr) {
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

__device__ __forceinline__ uint16_t vllm_q2_ld_cs_u16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint16_t val;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(val) : "l"(ptr));
  return val;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ float vllm_q2_warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ uint32_t vllm_q2_quant_elem(float v, float scale) {
  if (!(scale > 0.0f) || !isfinite(v)) return 1u;
  float qf = rintf(v / scale + 1.5f);
  qf = fminf(3.0f, fmaxf(0.0f, qf));
  return (uint32_t)qf;
}

template <int BASE_MINUS_ONE>
__device__ __forceinline__ float vllm_q2_decode_12b(unsigned char low, int code) {
  const int exp = (code == 0) ? 0 : (code + BASE_MINUS_ONE);
  const unsigned short bits =
      (unsigned short)(((low & 0x80) << 8) | (exp << 7) | (low & 0x7F));
  __nv_bfloat16 bf;
  *reinterpret_cast<unsigned short*>(&bf) = bits;
  return __bfloat162float(bf);
}

// Convert one 12-bit packed BF16 row into 2-bit Lloyd-Max G64 codes [N_pad, K/16] + BF16 scales [N_pad, K/64].
template <int BASE_MINUS_ONE>
__device__ __forceinline__ void vllm_drafter_packed_bf16_to_q2_row(
    const unsigned char* __restrict__ W_packed,
    const int* __restrict__ exc_entries,
    const int* __restrict__ row_offsets,
    uint32_t* __restrict__ W_q2,
    uint16_t* __restrict__ S_q2,
    int row, int N, int K, int tx,
    float* __restrict__ s_row) {
  const int words_per_row = K >> 4;
  const int groups_per_row = K >> 6;
  if (row >= N) {
    for (int i = tx; i < words_per_row; i += 128) W_q2[(long long)row * words_per_row + i] = 0u;
    for (int i = tx; i < groups_per_row; i += 128) S_q2[(long long)row * groups_per_row + i] = 0u;
    return;
  }
  const int row_bytes = K + (K >> 1);
  const unsigned char* src = W_packed + (long long)row * row_bytes;
  const int num_groups128 = K >> 7;
  for (int g = 0; g < num_groups128; ++g) {
    if (tx < 64) {
      const int col_a = g * 128 + tx;
      const int col_b = col_a + 64;
      const unsigned char code = src[K + g * 64 + tx];
      s_row[col_a] = vllm_q2_decode_12b<BASE_MINUS_ONE>(src[col_a], code & 0xF);
      s_row[col_b] = vllm_q2_decode_12b<BASE_MINUS_ONE>(src[col_b], (code >> 4) & 0xF);
    }
  }
  __syncthreads();
  const int start = row_offsets[row];
  const int end = row_offsets[row + 1];
  for (int e = start + tx; e < end; e += 128) {
    const int entry = exc_entries[e];
    const int col = (entry >> 16) & 0xFFFF;
    const unsigned short bits = (unsigned short)(entry & 0xFFFF);
    __nv_bfloat16 bf;
    *reinterpret_cast<unsigned short*>(&bf) = bits;
    s_row[col] = __bfloat162float(bf);
  }
  __syncthreads();
  const int warp = tx >> 5;
  const int lane = tx & 31;
  uint32_t* q_out = W_q2 + (long long)row * words_per_row;
  uint16_t* s_out = S_q2 + (long long)row * groups_per_row;
  for (int g = warp; g < groups_per_row; g += 4) {
    const float x = s_row[g * 64 + lane * 2];
    const float y = s_row[g * 64 + lane * 2 + 1];
    const float xf = isfinite(x) ? x : 0.0f;
    const float yf = isfinite(y) ? y : 0.0f;
    float ww = vllm_q2_warp_sum(xf * xf + yf * yf);
    float s = sqrtf(ww * (1.0f / 64.0f)) * 0.9957f;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const float cx = (float)vllm_q2_quant_elem(xf, s) - 1.5f;
      const float cy = (float)vllm_q2_quant_elem(yf, s) - 1.5f;
      const float xy = vllm_q2_warp_sum(cx * xf + cy * yf);
      const float xx = vllm_q2_warp_sum(cx * cx + cy * cy);
      s = (xx > 0.0f && xy > 0.0f) ? (xy / xx) : 0.0f;
    }
    const uint16_t sbits = (s >= 1e-30f && isfinite(s))
        ? __bfloat16_as_ushort(__float2bfloat16_rn(s))
        : (uint16_t)0u;
    const float sc = __bfloat162float(__ushort_as_bfloat16(sbits));
    const uint32_t qx = vllm_q2_quant_elem(xf, sc);
    const uint32_t qy = vllm_q2_quant_elem(yf, sc);
    const int sub = lane & 7;
    const int word_in_group = lane >> 3;
    uint32_t packed = (qx << (2 * sub)) | (qy << (16 + 2 * sub));
    packed |= __shfl_xor_sync(0xffffffffu, packed, 1);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 2);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 4);
    if (sub == 0) {
      q_out[g * 4 + word_in_group] = packed;
    }
    if (lane == 0) {
      s_out[g] = sbits;
    }
  }
}

__device__ __forceinline__ void vllm_q2_dot16_bf16(
    uint32_t word,
    const __nv_bfloat16* x_ptr,
    float& qx_acc,
    float& xsum_acc) {
  #pragma unroll
  for (int sub = 0; sub < 8; ++sub) {
    const __nv_bfloat162 xv = vllm_q2_ld_ca_bf162(x_ptr + sub * 2);
    const float2 xf = __bfloat1622float2(xv);
    const uint32_t shift = (uint32_t)(sub * 2);
    const float qe = (float)((word >> shift) & 3u);
    const float qo = (float)((word >> (16u + shift)) & 3u);
    qx_acc = fmaf(qe, xf.x, fmaf(qo, xf.y, qx_acc));
    xsum_acc += xf.x + xf.y;
  }
}

// Streaming 2-bit Lloyd-Max G64 screen GEMM reusing each Q2 weight load across up to TILE_M=8 rows.
template <int K, int ROWS_PER_CTA, int TILE_M>
__device__ __forceinline__ void vllm_drafter_q2_screen_tile(
    const void* __restrict__ X_raw,
    const uint32_t* __restrict__ W_q2,
    const uint16_t* __restrict__ S_q2,
    void* __restrict__ C_raw,
    int bx, int by, int M, int N_out, int tx) {
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int vocab_row = bx * ROWS_PER_CTA + warp;
  const int m_base = by * TILE_M;
  if (vocab_row >= N_out || m_base >= M) return;
  const int tile_m = (M - m_base) < TILE_M ? (M - m_base) : TILE_M;
  const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(X_raw);
  __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(C_raw);
  constexpr int GROUPS = K / 64;
  const uint4* row_codes_u4 = reinterpret_cast<const uint4*>(
      W_q2 + (long long)vocab_row * (K / 16));
  const uint16_t* row_scales = S_q2 + (long long)vocab_row * GROUPS;

  float acc[TILE_M];
  #pragma unroll
  for (int r = 0; r < TILE_M; ++r) acc[r] = 0.0f;

  for (int g = lane; g < GROUPS; g += 32) {
    const uint16_t sbits = vllm_q2_ld_cs_u16(row_scales + g);
    const float sc = __bfloat162float(__ushort_as_bfloat16(sbits));
    const uint4 cw = vllm_q2_ld_cs_u4(row_codes_u4 + g);
    if (sc != 0.0f) {
      for (int r = 0; r < tile_m; ++r) {
        const __nv_bfloat16* xg = X + (long long)(m_base + r) * K + g * 64;
        float qx = 0.0f;
        float xsum = 0.0f;
        vllm_q2_dot16_bf16(cw.x, xg + 0,  qx, xsum);
        vllm_q2_dot16_bf16(cw.y, xg + 16, qx, xsum);
        vllm_q2_dot16_bf16(cw.z, xg + 32, qx, xsum);
        vllm_q2_dot16_bf16(cw.w, xg + 48, qx, xsum);
        acc[r] = fmaf(fmaf(-1.5f, xsum, qx), sc, acc[r]);
      }
    }
  }

  for (int r = 0; r < tile_m; ++r) {
    float v = acc[r];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      C[(long long)(m_base + r) * N_out + vocab_row] = __float2bfloat16_rn(v);
    }
  }
}
"""

@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def packed_bf16_to_q2_lloyd_kernel(N: int, N_pad: int, K: int, exponent_base: int):
    """Pack 12-bit packed BF16 ``lm_head`` rows into drafter-only 2-bit Lloyd-Max G64
    codes ``[N_pad, K // 16]`` (uint32) + BF16 scales ``[N_pad, K // 64]`` (uint16)."""
    assert K % DRAFTER_Q2_GROUP == 0
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_bf16_to_q2_lloyd(
        W_packed: T.Tensor((N, row_bytes), T.uint8),
        exc_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        W_q2: T.Tensor((N_pad, K // 16), T.uint32),
        S_q2: T.Tensor((N_pad, K // DRAFTER_Q2_GROUP), T.uint16),
    ):
        with T.Kernel(N_pad, threads=128) as row:
            T.import_source(_DRAFTER_Q2_LLOYD_HEADER)
            s_row = T.alloc_shared((K,), T.float32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_drafter_packed_bf16_to_q2_row<{base_minus_one}>",
                T.address_of(W_packed[0, 0]),
                T.address_of(exc_entries[0]),
                T.address_of(row_offsets[0]),
                T.address_of(W_q2[0, 0]),
                T.address_of(S_q2[0, 0]),
                row, N, K, tx,
                T.address_of(s_row[0]),
            )

    return vocab_packed_bf16_to_q2_lloyd


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    }
)
def drafter_q2_lloyd_lm_head_kernel(
    N_pad: int,
    K: int,
    tile_m: int = 8,
    rows_per_cta: int = 4,
):
    """Drafter-only streaming 2-bit Lloyd-Max G64 vocabulary screen GEMM with
    ``tile_m=8`` weight reuse and coherent ``ld.global.ca`` activation loads."""
    assert K % DRAFTER_Q2_GROUP == 0 and N_pad % rows_per_cta == 0
    threads = rows_per_cta * 32
    M = T.dynamic("M")
    N_out = T.dynamic("N_out")

    @T.prim_func
    def vocab_drafter_q2_lloyd_lm_head(
        X: T.Tensor((M, K), T.bfloat16),
        W_q2: T.Tensor((N_pad, K // 16), T.uint32),
        S_q2: T.Tensor((N_pad, K // DRAFTER_Q2_GROUP), T.uint16),
        C: T.Tensor((M, N_out), T.bfloat16),
    ):
        with T.Kernel(
            T.ceildiv(N_out, rows_per_cta), T.ceildiv(M, tile_m), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(_DRAFTER_Q2_LLOYD_HEADER)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_drafter_q2_screen_tile<{K}, {rows_per_cta}, {tile_m}>",
                T.address_of(X[0, 0]),
                T.address_of(W_q2[0, 0]),
                T.address_of(S_q2[0, 0]),
                T.address_of(C[0, 0]),
                bx, by, M, N_out, tx,
            )

    return vocab_drafter_q2_lloyd_lm_head



@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def packed_bf16_to_mxfp8_kernel(N: int, N_pad: int, K: int, exponent_base: int):
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_bf16_to_mxfp8(
        W_packed: T.Tensor((N, row_bytes), T.uint8),
        exc_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        W_q: T.Tensor((N_pad, K), T.float8_e4m3fn),
        W_sf: T.Tensor((N_pad, K // _DRAFTER_SF_BLOCK), T.uint8),
    ):
        with T.Kernel(N_pad, threads=128) as row:
            T.import_source(_DRAFTER_PACKED_TO_MX_HEADER)
            s_row = T.alloc_shared((K,), T.float32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_drafter_packed_bf16_to_mxfp8_row<{base_minus_one}>",
                T.address_of(W_packed[0, 0]),
                T.address_of(exc_entries[0]),
                T.address_of(row_offsets[0]),
                T.address_of(W_q[0, 0]),
                T.address_of(W_sf[0, 0]),
                row, N, K, tx,
                T.address_of(s_row[0]),
            )

    return vocab_packed_bf16_to_mxfp8

def _drafter_gumbel_header() -> str:
    """Shared Philox + exact PTX Gumbel-Max noise helper matching target verification."""
    from vllm.v1.worker.gpu.sample.tilelang_sampling import _HEADER as _SAMPLING_HEADER

    return (
        _SAMPLING_HEADER
        + r"""
__device__ __forceinline__ float vllm_drafter_apply_gumbel(
    float logit, float temp, unsigned int word_seed, int global_col) {
  if (temp == 0.0f) return logit;
  if (temp != 1.0f) logit = vllm_div_full(logit, temp);
  const unsigned int w = vllm_randint32(word_seed, global_col);
  return vllm_gumbel_score(logit, w);
}
"""
    )


def _drafter_default_gumbel_inputs(
    markov_w2: nn.Module,
    rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inert sampling tensors (idx_map=-1 -> temp=0) when callers omit Gumbel state."""
    bufs = getattr(markov_w2, "_drafter_default_gumbel_bufs", None)
    if bufs is None or bufs[0].device != device or bufs[0].shape[0] < rows:
        cap = max(rows, 256)
        bufs = (
            torch.full((cap,), -1, dtype=torch.int32, device=device),
            torch.zeros((cap,), dtype=torch.int64, device=device),
            torch.zeros((1,), dtype=torch.float32, device=device),
            torch.zeros((1,), dtype=torch.int64, device=device),
        )
        markov_w2._drafter_default_gumbel_bufs = bufs
    retain_cuda_graph_capture_resource(bufs)
    return bufs[0][:rows], bufs[1][:rows], bufs[2], bufs[3]


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    }
)
def drafter_mxfp8_markov_partials_kernel(
    N_pad: int,
    K: int = 256,
    block_M: int = 16,
    block_N: int = 64,
    block_K: int = 128,
    threads: int = 128,
    tiles_per_cta: int = 4,
):
    """Fused in-CTA BF16->MXFP8 cast + MXFP8 Markov W2 GEMM + approx-base add +
    optional coupled keyed Gumbel-Max noise + register tile-argmax partials."""
    assert K == 256 and block_K == 128 and N_pad % block_N == 0
    sf_words = K // 128
    num_tiles = N_pad // block_N
    tpc = min(tiles_per_cta, num_tiles)
    grid_x = (num_tiles + tpc - 1) // tpc
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    N_base = T.dynamic("N_base")
    temp_len, seed_len = T.dynamic("temp_len, seed_len")
    base_stride = T.dynamic("base_stride", "int64")
    idx_stride, pos_stride = T.dynamic("idx_stride, pos_stride", "int64")
    gumbel_header = _drafter_gumbel_header()

    @T.prim_func
    def vocab_drafter_mxfp8_markov_partials(
        A_bf16: T.Tensor((M, K), T.bfloat16),
        B: T.Tensor((N_pad, K), T.float8_e4m3fn),
        SFB: T.Tensor((num_tiles, sf_words, block_N), T.uint32),
        Base: T.StridedTensor((M, N_base), (base_stride, 1), T.bfloat16),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        idx_map: T.StridedTensor((M,), (idx_stride,), T.int32),
        sample_pos: T.StridedTensor((M,), (pos_stride,), T.int64),
        temperature: T.Tensor((temp_len,), T.float32),
        seeds: T.Tensor((seed_len,), T.int64),
        vocab: T.int32,
        vocab_start: T.int32,
        reverse: T.int32,
    ):
        with T.Kernel(grid_x, T.ceildiv(M, block_M), threads=threads) as (gx_raw, by):
            pdl.chain()
            gx = T.if_then_else(reverse != 0, grid_x - 1 - gx_raw, gx_raw)
            T.import_source(
                gumbel_header + "\n" + _GREEDY_HEADER + "\n" + _DRAFTER_IN_CTA_CAST_HEADER
            )
            A_lin = T.alloc_shared((block_M, K), T.float8_e4m3fn)
            SFA_all = T.alloc_shared((block_M, sf_words), T.uint32)
            A0_shared = T.alloc_shared((block_M, block_K), T.float8_e4m3fn)
            A1_shared = T.alloc_shared((block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared((block_N, block_K), T.float8_e4m3fn)
            SFA0_shared = T.alloc_shared((block_M, 1), T.uint32)
            SFA1_shared = T.alloc_shared((block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((block_N, 1), T.uint32)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            s_temp = T.alloc_shared((block_M,), T.float32)
            s_wseed = T.alloc_shared((block_M,), T.uint32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            tx = T.get_thread_binding()

            if tx < block_M:
                r_row = T.min(by * block_M + tx, M - 1)
                st = idx_map[r_row]
                st_safe = T.max(st, 0)
                s_temp[tx] = T.if_then_else(st >= 0, temperature[st_safe], T.float32(0))
                sd = T.if_then_else(st >= 0, seeds[st_safe], T.int64(0))
                p_val = sample_pos[r_row] - T.int64(1)
                s_wseed[tx] = T.call_extern("uint32", "vllm_randint64", sd, p_val)

            T.call_extern(
                "handle",
                f"vllm_drafter_cast_bf16_to_mxfp8_lin<{block_M}, {K}, {threads}>",
                T.address_of(A_bf16[0, 0]),
                T.address_of(A_lin[0, 0]),
                T.address_of(SFA_all[0, 0]),
                by * block_M, M, tx,
            )
            T.sync_threads()
            T.copy(A_lin[:, 0:block_K], A0_shared)
            T.copy(A_lin[:, block_K : 2 * block_K], A1_shared)
            for i in T.Parallel(block_M):
                SFA0_shared[i, 0] = SFA_all[i, 0]
                SFA1_shared[i, 0] = SFA_all[i, 1]
            T.sync_threads()

            for t in T.serial(tpc):
                bx_raw = gx * tpc + t
                if bx_raw < num_tiles:
                    bx = T.if_then_else(reverse != 0, num_tiles - 1 - bx_raw, bx_raw)
                    T.clear(C_local)
                    T.copy(B[bx * block_N, 0], B_shared)
                    for j in T.Parallel(block_N):
                        SFB_shared[j, 0] = SFB[bx, 0, j]
                    T.mma_gemm_blockscaled(
                        A0_shared, B_shared, C_local, SFA0_shared, SFB_shared,
                        transpose_B=True, k_start=0,
                        sf_a_granularity_k=_DRAFTER_SF_BLOCK,
                        sf_b_granularity_k=_DRAFTER_SF_BLOCK,
                    )
                    T.copy(B[bx * block_N, block_K], B_shared)
                    for j in T.Parallel(block_N):
                        SFB_shared[j, 0] = SFB[bx, 1, j]
                    T.mma_gemm_blockscaled(
                        A1_shared, B_shared, C_local, SFA1_shared, SFB_shared,
                        transpose_B=True, k_start=0,
                        sf_a_granularity_k=_DRAFTER_SF_BLOCK,
                        sf_b_granularity_k=_DRAFTER_SF_BLOCK,
                    )
                    for i, j in T.Parallel(block_M, block_N):
                        row = T.min(by * block_M + i, M - 1)
                        col = T.min(bx * block_N + j, N_base - 1)
                        val = T.Cast(T.float32, Base[row, col]) + C_local[i, j]
                        C_local[i, j] = T.call_extern(
                            "float32",
                            "vllm_drafter_apply_gumbel",
                            val,
                            s_temp[i],
                            s_wseed[i],
                            vocab_start + col,
                        )
                    T.call_extern(
                        "handle",
                        "vllm_vocab_tile_argmax_clocal",
                        block_M, block_N, threads,
                        T.address_of(smem_v[0]), T.address_of(smem_i[0]),
                        T.address_of(partial_vals[0, 0]), T.address_of(partial_idxs[0, 0]),
                        by, bx, M, vocab, num_tiles, tx,
                    )

    return vocab_drafter_mxfp8_markov_partials



@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def drafter_dual_exact_select_top32_kernel(S: int, topk: int = 32):
    """Select exact global top-32 candidate columns per request from tile-argmax partials."""
    assert topk == 32
    M = T.dynamic("M")
    threads = 256  # 8 warps x 32 lanes

    @T.prim_func
    def vocab_drafter_select_top32(
        part_val: T.Tensor((M, S), T.float32),
        part_idx: T.Tensor((M, S), T.int32),
        cand_idx: T.Tensor((M, topk), T.int32),
    ):
        with T.Kernel(M, threads=threads) as row:
            pdl.chain()
            T.import_source(_DRAFTER_DUAL_EXACT_RESCORE_HEADER)
            s_pool_v = T.alloc_shared((256,), T.float32)
            s_pool_i = T.alloc_shared((256,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                "vllm_drafter_select_top32",
                T.address_of(part_val[0, 0]),
                T.address_of(part_idx[0, 0]),
                T.address_of(cand_idx[0, 0]),
                row, S, tx,
                T.address_of(s_pool_v[0]),
                T.address_of(s_pool_i[0]),
            )

    return vocab_drafter_select_top32


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def drafter_dual_exact_rescore_cand_kernel(
    N: int,
    K_lm: int,
    K_mw: int,
    base_lm: int,
    base_mw: int,
    topk: int = 16,
    round_bf16: bool = True,
):
    """Rescore each of the top-K (16 or 32) candidate columns in its own 1-warp CTA
    against exact 12-bit packed BF16 ``lm_head`` and ``markov_w2`` weights."""
    assert topk in (16, 32)
    M = T.dynamic("M")
    E_lm = T.dynamic("E_lm")
    E_mw = T.dynamic("E_mw")
    temp_len, seed_len = T.dynamic("temp_len, seed_len")
    x_stride = T.dynamic("x_stride", "int64")
    idx_stride, pos_stride = T.dynamic("idx_stride, pos_stride", "int64")
    lm_bytes = K_lm + K_lm // 2
    mw_bytes = K_mw + K_mw // 2
    rescore_header = _drafter_gumbel_header() + "\n" + _DRAFTER_DUAL_EXACT_RESCORE_HEADER

    @T.prim_func
    def vocab_drafter_rescore_cand(
        X_step: T.StridedTensor((M, K_lm), (x_stride, 1), T.bfloat16),
        M_emb: T.Tensor((M, K_mw), T.bfloat16),
        W_lm: T.Tensor((N, lm_bytes), T.uint8),
        exc_lm: T.Tensor((E_lm,), T.int32),
        off_lm: T.Tensor((N + 1,), T.int32),
        W_mw: T.Tensor((N, mw_bytes), T.uint8),
        exc_mw: T.Tensor((E_mw,), T.int32),
        off_mw: T.Tensor((N + 1,), T.int32),
        cand_idx: T.Tensor((M, topk), T.int32),
        exact_score: T.Tensor((M, topk), T.float32),
        idx_map: T.StridedTensor((M,), (idx_stride,), T.int32),
        sample_pos: T.StridedTensor((M,), (pos_stride,), T.int64),
        temperature: T.Tensor((temp_len,), T.float32),
        seeds: T.Tensor((seed_len,), T.int64),
        vocab_start: T.int32,
    ):
        with T.Kernel(topk, M, threads=32) as (k, row):
            pdl.chain()
            T.import_source(rescore_header)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_drafter_rescore_1cand<{K_lm}, {K_mw}, {topk}, {base_lm - 1}, {base_mw - 1}, {'true' if round_bf16 else 'false'}>",
                T.address_of(X_step[0, 0]), x_stride,
                T.address_of(M_emb[0, 0]),
                T.address_of(W_lm[0, 0]), T.address_of(exc_lm[0]), T.address_of(off_lm[0]),
                T.address_of(W_mw[0, 0]), T.address_of(exc_mw[0]), T.address_of(off_mw[0]),
                T.address_of(cand_idx[0, 0]),
                T.address_of(exact_score[0, 0]),
                T.address_of(idx_map[0]), idx_stride,
                T.address_of(sample_pos[0]), pos_stride,
                T.address_of(temperature[0]),
                T.address_of(seeds[0]),
                vocab_start,
                row, k, tx,
            )

    return vocab_drafter_rescore_cand


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def drafter_dual_exact_pick_top2_kernel(topk: int = 16):
    """Pick exact top-1 / top-2 candidate per row into ``pairs`` (supports topk in {16, 32})."""
    assert topk in (16, 32)
    M = T.dynamic("M")
    pair_width = T.dynamic("pair_width")
    pair_stride = T.dynamic("pair_stride", "int64")

    @T.prim_func
    def vocab_drafter_pick_top2(
        cand_idx: T.Tensor((M, topk), T.int32),
        exact_score: T.Tensor((M, topk), T.float32),
        pairs: T.StridedTensor((M, pair_width), (pair_stride, 1), T.float32),
        vocab_start: T.int32,
        write_top2: T.int32,
    ):
        with T.Kernel(M, threads=32) as row:
            pdl.chain()
            T.import_source(_DRAFTER_DUAL_EXACT_RESCORE_HEADER)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_drafter_pick_top2<{topk}>",
                T.address_of(cand_idx[0, 0]),
                T.address_of(exact_score[0, 0]),
                T.address_of(pairs[0, 0]),
                row, vocab_start, pair_stride, write_top2, tx,
            )

    return vocab_drafter_pick_top2


def _drafter_rescore_buffers(
    markov_w2: nn.Module,
    rows: int,
    device: torch.device,
    topk: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-graph-safe high-water scratch buffers for split top-K (16 or 32) exact rescore."""
    bufs = getattr(markov_w2, "_drafter_rescore_scratch", None)
    if (
        bufs is None
        or bufs[0].device != device
        or bufs[0].shape[0] < rows
        or bufs[0].shape[1] != topk
    ):
        cap = max(rows, 256)
        bufs = (
            torch.empty((cap, topk), dtype=torch.int32, device=device),
            torch.empty((cap, topk), dtype=torch.float32, device=device),
        )
        markov_w2._drafter_rescore_scratch = bufs
    retain_cuda_graph_capture_resource(bufs)
    return bufs[0][:rows], bufs[1][:rows]


def _nonempty_exc_entries(layer: nn.Module) -> torch.Tensor:
    entries = layer.weight_exception_entries
    if entries.numel() > 0:
        return entries
    dummy = getattr(layer, "_tilelang_empty_exc_i32", None)
    if dummy is None or dummy.device != layer.weight.device:
        dummy = torch.zeros(1, dtype=torch.int32, device=layer.weight.device)
        layer._tilelang_empty_exc_i32 = dummy
    return dummy




_Q2_VOCAB_LIB_PATHS = (
    Path("/opt/spark-ds41f/native/strands/libds41_q2_vocab.so"),
    Path(__file__).resolve().parent / "libds41_q2_vocab.so",
)
_Q2_VOCAB_LIB = None
_Q2_VOCAB_LIB_CHECKED = False


def _load_q2_vocab_lib():
    """Load precompiled SM 12.1a 0-spill libds41_q2_vocab.so via ctypes (cached)."""
    global _Q2_VOCAB_LIB, _Q2_VOCAB_LIB_CHECKED
    if _Q2_VOCAB_LIB_CHECKED:
        return _Q2_VOCAB_LIB
    _Q2_VOCAB_LIB_CHECKED = True
    env_path = os.environ.get("SPARK_DS41_Q2_VOCAB_SO", "").strip()
    candidates = ([Path(env_path)] if env_path else []) + list(_Q2_VOCAB_LIB_PATHS)
    for path in candidates:
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            lib.ds41_q2_draft_screen_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.ds41_q2_draft_screen_bf16.restype = ctypes.c_int
            lib.ds41_q2_pack_from_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.ds41_q2_pack_from_bf16.restype = ctypes.c_int
            _Q2_VOCAB_LIB = lib
            break
        except OSError:
            continue
    return _Q2_VOCAB_LIB


def _alloc_drafter_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Allocate a drafter-only buffer, preferring display carve-out when available."""
    try:
        from vllm.v1.worker import display_carveout

        tensor = display_carveout.allocate(shape, dtype, device)
        if tensor is not None:
            return tensor
    except Exception:
        pass
    return torch.empty(shape, dtype=dtype, device=device)


def prepare_drafter_accelerated_heads(
    lm_head: nn.Module,
    markov_w2: nn.Module,
) -> bool:
    """Prepare drafter-only 2-bit Lloyd-Max G64 Q2 ``lm_head`` screen + MXFP8
    ``markov_w2`` + Dual-Exact Top-32 native packed-BF16 rescore kernels.

    Default ON (Wave 2): 2.25 bits/elem Q2 screen (5.33x smaller than 12-bit packed
    BF16) + exact Top-32 native packed-BF16 rescore. Opt-out
    ``SPARK_DS41_DRAFTER_Q2_SCREEN=0`` returns False so 1107 runs stock packed BF16.

    Target ``lm_head`` weights and kernels are never mutated (100% native 0-ULP);
    all drafter-only screening weights and compiled kernels live on ``markov_w2``.
    """
    if not is_drafter_q2_screen_enabled():
        return False
    if hasattr(markov_w2, "tilelang_drafter_q2_lm"):
        return True
    lm_dtype = getattr(lm_head, "tilelang_vocab_dtype", torch.bfloat16)
    mw_dtype = getattr(markov_w2, "tilelang_vocab_dtype", torch.bfloat16)
    if not (
        hasattr(lm_head, "packed_bf16_exponent_base")
        and hasattr(markov_w2, "packed_bf16_exponent_base")
        and lm_head.weight.is_cuda
        and markov_w2.weight.is_cuda
        and lm_dtype == mw_dtype
        and lm_dtype in (torch.bfloat16, torch.float32)
    ):
        return False
    n = int(lm_head.weight.shape[0])
    k_lm = int(lm_head.packed_bf16_in_features)
    k_mw = int(markov_w2.packed_bf16_in_features)
    if (
        int(markov_w2.weight.shape[0]) != n
        or n < 64
        or k_lm < 256
        or k_lm % 128 != 0
        or k_mw != 256
    ):
        return False
    n_pad = ((n + 63) // 64) * 64
    num_tiles = n_pad // 64
    base_lm = int(lm_head.packed_bf16_exponent_base)
    base_mw = int(markov_w2.packed_bf16_exponent_base)
    rescore_topk = DRAFTER_Q2_RESCORE_TOPK

    conv_lm_call = prepare.call(packed_bf16_to_q2_lloyd_kernel, n, n_pad, k_lm, base_lm)
    q2_lm_call = prepare.call(
        drafter_q2_lloyd_lm_head_kernel, n_pad, k_lm, tile_m=8, rows_per_cta=4
    )
    conv_mw_call = prepare.call(packed_bf16_to_mxfp8_kernel, n, n_pad, k_mw, base_mw)
    mw_calls = {
        16: prepare.call(
            drafter_mxfp8_markov_partials_kernel,
            n_pad,
            k_mw,
            block_M=16,
            block_N=64,
            block_K=128,
            threads=128,
            tiles_per_cta=4,
        ),
        32: prepare.call(
            drafter_mxfp8_markov_partials_kernel,
            n_pad,
            k_mw,
            block_M=32,
            block_N=64,
            block_K=128,
            threads=128,
            tiles_per_cta=4,
        ),
    }
    select_call = prepare.call(
        drafter_dual_exact_select_top32_kernel, num_tiles, topk=rescore_topk
    )
    rescore_cand_call = prepare.call(
        drafter_dual_exact_rescore_cand_kernel,
        n,
        k_lm,
        k_mw,
        base_lm,
        base_mw,
        topk=rescore_topk,
        round_bf16=(lm_dtype == torch.bfloat16),
    )
    pick_call = prepare.call(drafter_dual_exact_pick_top2_kernel, topk=rescore_topk)

    def bind() -> None:
        device = lm_head.weight.device
        conv_lm = conv_lm_call[0](*conv_lm_call[1], **conv_lm_call[2])
        conv_mw = conv_mw_call[0](*conv_mw_call[1], **conv_mw_call[2])

        w_q2_codes = _alloc_drafter_tensor((n_pad, k_lm // 16), torch.uint32, device)
        w_q2_scales = _alloc_drafter_tensor(
            (n_pad, k_lm // DRAFTER_Q2_GROUP), torch.uint16, device
        )
        conv_lm(
            lm_head.weight,
            _nonempty_exc_entries(lm_head),
            lm_head.weight_row_offsets,
            w_q2_codes,
            w_q2_scales,
        )
        markov_w2._drafter_q2_lm_weights = (w_q2_codes, w_q2_scales, n, k_lm)
        compiled_q2 = q2_lm_call[0](*q2_lm_call[1], **q2_lm_call[2])
        markov_w2.tilelang_drafter_q2_lm = compiled_q2

        w_mw_q = _alloc_drafter_tensor((n_pad, k_mw), torch.float8_e4m3fn, device)
        w_mw_sf_u8 = torch.empty(
            (n_pad, k_mw // _DRAFTER_SF_BLOCK), dtype=torch.uint8, device=device
        )
        conv_mw(
            markov_w2.weight,
            _nonempty_exc_entries(markov_w2),
            markov_w2.weight_row_offsets,
            w_mw_q,
            w_mw_sf_u8,
        )
        w_mw_sf = (
            w_mw_sf_u8.view(torch.uint32)
            .view(num_tiles, 64, k_mw // 128)
            .permute(0, 2, 1)
            .contiguous()
        )
        del w_mw_sf_u8

        markov_w2._drafter_mxfp8_mw_weights = (w_mw_q, w_mw_sf, num_tiles)
        markov_w2._drafter_rescore_topk = rescore_topk
        markov_w2.tilelang_drafter_mxfp8_mw = {
            bm: fn(*a, **kw) for bm, (fn, a, kw) in mw_calls.items()
        }
        compiled_select = select_call[0](*select_call[1], **select_call[2])
        markov_w2.tilelang_drafter_select_topk = compiled_select
        markov_w2.tilelang_drafter_select_top16 = compiled_select
        markov_w2.tilelang_drafter_rescore_cand = rescore_cand_call[0](
            *rescore_cand_call[1], **rescore_cand_call[2]
        )
        markov_w2.tilelang_drafter_pick_top2 = pick_call[0](
            *pick_call[1], **pick_call[2]
        )
        _drafter_rescore_buffers(markov_w2, 1, device, topk=rescore_topk)
        # Pre-load the SM 12.1a 0-spill native Q2 library before CUDA graph capture.
        _load_q2_vocab_lib()

    lm_head._tilelang_drafter_accel_declared = True
    markov_w2._tilelang_drafter_accel_declared = True
    all_calls = [
        conv_lm_call,
        q2_lm_call,
        conv_mw_call,
        select_call,
        rescore_cand_call,
        pick_call,
        *mw_calls.values(),
    ]
    prepare.declare(lambda: all_calls, bind=bind)
    return True


def drafter_q2_project_base(
    markov_w2: nn.Module,
    x_normed: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drafter-only approximate base logits via 2-bit Lloyd-Max G64 Q2 screen.

    Uses the precompiled SM 12.1a 0-spill ``libds41_q2_vocab.so`` kernel on the
    current CUDA stream (CUDA-graph safe) with automatic TileLang fallback.
    """
    if not x_normed.is_contiguous():
        x_normed = x_normed.contiguous()
    w_q2_codes, w_q2_scales, n, k_lm = markov_w2._drafter_q2_lm_weights
    rows = int(x_normed.shape[0])
    if out is None:
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=x_normed.device)
    lib = _load_q2_vocab_lib()
    if (
        lib is not None
        and x_normed.is_cuda
        and x_normed.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
    ):
        stream_ptr = torch.cuda.current_stream(x_normed.device).cuda_stream
        rc = lib.ds41_q2_draft_screen_bf16(
            ctypes.c_void_p(x_normed.data_ptr()),
            ctypes.c_void_p(w_q2_codes.data_ptr()),
            ctypes.c_void_p(w_q2_scales.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(rows),
            ctypes.c_int(n),
            ctypes.c_int(k_lm),
            ctypes.c_void_p(stream_ptr),
        )
        if rc == 0:
            return out
    markov_w2.tilelang_drafter_q2_lm(x_normed, w_q2_codes, w_q2_scales, out)
    return out

def drafter_mxfp8_markov_rescore_greedy_pairs(
    lm_head: nn.Module,
    markov_w2: nn.Module,
    markov_embed: torch.Tensor,
    x_step: torch.Tensor,
    approx_base_step: torch.Tensor,
    *,
    vocab: int,
    vocab_start: int,
    out: torch.Tensor | None = None,
    top2: bool = False,
    reverse: bool = False,
    idx_map: torch.Tensor | None = None,
    sample_pos: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drafter-only MXFP8 Markov screening + Dual-Exact Top-K (32 for Q2 Lloyd-Max,
    16 for MXFP4) packed-BF16 rescore into ``pairs`` ``(top1_val, global_top1_idx[,
    top2_val, global_top2_idx])``.

    When ``idx_map`` / ``sample_pos`` / ``temperature`` / ``seeds`` are passed,
    nonzero-temperature requests add keyed Gumbel-Max noise matching target
    verification (greedy ``temp == 0`` stays bit-exact).
    """
    if not markov_embed.is_contiguous():
        markov_embed = markov_embed.contiguous()
    if x_step.stride(-1) != 1:
        x_step = x_step.contiguous()
    if approx_base_step.stride(-1) != 1:
        approx_base_step = approx_base_step.contiguous()
    w_mw_q, w_mw_sf, num_tiles = markov_w2._drafter_mxfp8_mw_weights
    rows = markov_embed.shape[0]
    if (
        idx_map is None
        or sample_pos is None
        or temperature is None
        or seeds is None
    ):
        idx_map, sample_pos, temperature, seeds = _drafter_default_gumbel_inputs(
            markov_w2, rows, markov_embed.device
        )
    pair_width = 4 if top2 else 2
    partial_vals, partial_idxs, pairs = _vocab_greedy_buffers(
        markov_w2,
        rows,
        num_tiles,
        pair_width,
        markov_embed.device,
        out=out,
    )
    bm_mw = 16 if rows <= 16 else 32
    markov_w2.tilelang_drafter_mxfp8_mw[bm_mw](
        markov_embed,
        w_mw_q,
        w_mw_sf,
        approx_base_step,
        partial_vals,
        partial_idxs,
        idx_map,
        sample_pos,
        temperature,
        seeds,
        int(vocab),
        int(vocab_start),
        1 if reverse else 0,
    )
    rescore_topk = int(getattr(markov_w2, "_drafter_rescore_topk", 16))
    cand_idx, exact_score = _drafter_rescore_buffers(
        markov_w2, rows, markov_embed.device, topk=rescore_topk
    )
    select_fn = getattr(
        markov_w2, "tilelang_drafter_select_topk", markov_w2.tilelang_drafter_select_top16
    )
    select_fn(
        partial_vals,
        partial_idxs,
        cand_idx,
    )
    markov_w2.tilelang_drafter_rescore_cand(
        x_step,
        markov_embed,
        lm_head.weight,
        _nonempty_exc_entries(lm_head),
        lm_head.weight_row_offsets,
        markov_w2.weight,
        _nonempty_exc_entries(markov_w2),
        markov_w2.weight_row_offsets,
        cand_idx,
        exact_score,
        idx_map,
        sample_pos,
        temperature,
        seeds,
        int(vocab_start),
    )
    markov_w2.tilelang_drafter_pick_top2(
        cand_idx,
        exact_score,
        pairs,
        int(vocab_start),
        1 if top2 else 0,
    )
    return pairs


