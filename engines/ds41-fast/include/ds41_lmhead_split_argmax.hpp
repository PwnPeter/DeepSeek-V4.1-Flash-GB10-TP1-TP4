#pragma once
// Split-vocab multi-CTA local LM-head argmax policy & partition math.
//
// Harvested from sgl-project/sglang (Apache-2.0, PR #63602 / commit e165db6b3f):
// when M_chunk is small (e.g. M=1..24 in prompt/verify/slot_state/grammar-masked
// redraws) and V_local is wide (32,320..129,280 across TP4..TP1), launching only
// M_chunk CTAs leaves 50-98% of GB10's 48 SMs idle while streaming FP32 logits
// and evaluating Philox4x32 Gumbel-Max. Partitioning [0, V_local) into power-of-two
// 4-float-aligned splits (up to 16 CTAs/row, <= 48 CTAs total) followed by a single
// 1-warp (32-thread) deterministic merge preserves 0-ULP bit-exact greedy, sampled,
// tie-breaking, grammar-mask, and NaN/Inf/all-zero fault-quarantine semantics.

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#define DS41_SPLIT_ARGMAX_HD __host__ __device__ __forceinline__
#else
#define DS41_SPLIT_ARGMAX_HD inline
#endif

namespace ds41::lmhead_split {

inline constexpr int kSplitArgmaxMaxSplits        = 16;   // Fits inside a single 32-lane warp merge
inline constexpr int kSplitArgmaxMinVocabPerSplit = 4000; // >= 4000 logits/CTA (TP4/TP2 -> 4040/CTA)
inline constexpr int kSplitArgmaxMaxRows          = 24;   // M*2 <= 48 SMs; covers kMaxMaskedRows=8 & M<=24
inline constexpr int kSplitArgmaxTargetCtas       = 48;   // GB10 SM count
inline constexpr int kSplitArgmaxScratchElems     = kSplitArgmaxMaxRows * kSplitArgmaxMaxSplits; // 384 (4.5 KiB)

// Default ON (1). Set DS41_LMHEAD_SPLIT_ARGMAX=0 only for A/B diagnostics.
inline bool env_enabled() noexcept {
    const char* v = std::getenv("DS41_LMHEAD_SPLIT_ARGMAX");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Select power-of-two vocab split factor S in {1, 2, 4, 8, 16} for (M_chunk, V_local).
// Returns 1 when M_chunk > kSplitArgmaxMaxRows or V_local < 2 * kSplitArgmaxMinVocabPerSplit
// so high-M callers take the original single-kernel launch with zero merge overhead.
DS41_SPLIT_ARGMAX_HD int choose_local_argmax_splits(
    int M_chunk,
    int V_local,
    int max_splits = kSplitArgmaxMaxSplits,
    int target_ctas = kSplitArgmaxTargetCtas
) noexcept {
    if (M_chunk <= 0 || M_chunk > kSplitArgmaxMaxRows || V_local < 2 * kSplitArgmaxMinVocabPerSplit) {
        return 1;
    }
    int cap = max_splits;
    if (cap > kSplitArgmaxMaxSplits) cap = kSplitArgmaxMaxSplits;
    if (cap > 32) cap = 32;
    if (cap < 2) return 1;

    int splits = 1;
    while (splits * 2 <= cap) {
        const int next = splits * 2;
        if (M_chunk * next > target_ctas) break;
        if ((V_local / next) < kSplitArgmaxMinVocabPerSplit) break;
        splits = next;
    }
    return splits;
}

DS41_SPLIT_ARGMAX_HD int split_vocab_boundary(int V_local, int split_idx, int num_splits) noexcept {
    if (split_idx <= 0) return 0;
    if (split_idx >= num_splits) return V_local;
    const int raw = static_cast<int>(
        (static_cast<int64_t>(split_idx) * static_cast<int64_t>(V_local)) / static_cast<int64_t>(num_splits));
    return raw & ~3;
}

// Disjoint, 4-element-aligned partition of [0, V_local) across split_idx in [0, num_splits).
// Preserves 16-byte alignment for ld.global.cs.v4.f32 whenever the base row pointer is 16B aligned
// and guarantees union_{s=0..num_splits-1} [v_begin, v_end) == [0, V_local) for every V_local >= 0.
DS41_SPLIT_ARGMAX_HD void split_vocab_range(
    int V_local,
    int split_idx,
    int num_splits,
    int& v_begin,
    int& v_end
) noexcept {
    if (V_local <= 0 || num_splits <= 1) {
        v_begin = 0;
        v_end = (V_local > 0) ? V_local : 0;
        return;
    }
    v_begin = split_vocab_boundary(V_local, split_idx, num_splits);
    v_end   = split_vocab_boundary(V_local, split_idx + 1, num_splits);
}

// Exact canonical (score, -token_id) argmax merge predicate matching rt_lm_head_local_argmax_kernel.
DS41_SPLIT_ARGMAX_HD void merge_argmax_pair(
    double& best_s,
    int32_t& best_id,
    double cand_s,
    int32_t cand_id
) noexcept {
    if (cand_s > best_s || (cand_s == best_s && cand_id < best_id)) {
        best_s = cand_s;
        best_id = cand_id;
    }
}

} // namespace ds41::lmhead_split
