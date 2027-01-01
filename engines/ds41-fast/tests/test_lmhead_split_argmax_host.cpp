// tests/test_lmhead_split_argmax_host.cpp — Host unit tests for split-vocab multi-CTA local argmax:
//   1. Policy table verification across TP4 (32,320), TP3 (43,104 / 43,072), TP2 (64,640), TP1 (129,280)
//      and M = 1..96 (power-of-two splits, <= 48 CTAs, >= 4000 vocab/CTA, M > 24 -> 1).
//   2. Exact disjoint 4-float-aligned full coverage of split_vocab_range across odd/even/prime V_local.
//   3. Exact 0-ULP bit-for-bit parity (S=1 vs S=2, 4, 8, 16) across:
//        - Greedy T=0 (including exact ties across split boundaries -> smallest global ID wins)
//        - Sampled Philox4x32 Gumbel-Max (T=0.7, T=1.0, arbitrary seeds/positions, exact fma FP64)
//        - Grammar bitmasks (partial masks, single allowed token in last split, all-masked shard -1e300)
//        - Numerical quarantine (NaN, +Inf, -Inf in any split, all-zero hidden row -> fault_score())
//   4. Default-ON env contract (`DS41_LMHEAD_SPLIT_ARGMAX` default=true, `0` disables) & source wiring check.
#include "ds41_config.h"
#include "ds41_lmhead_split_argmax.hpp"
#include "ds41_numeric_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

#define CHECK(...)                                                                                     \
    do {                                                                                               \
        if (!(__VA_ARGS__)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__);                \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

double host_philox_gumbel(uint64_t seed, uint64_t pos, uint32_t token_id) {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = token_id;
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(pos >> 32);
    uint32_t c3 = 0x44533431u;
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits52 = ((static_cast<uint64_t>(c0) << 20) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52) - 1ULL);
    constexpr double kInv2p52 = 1.0 / 4503599627370496.0;
    const double u = (static_cast<double>(bits52) + 0.5) * kInv2p52;
    return -std::log(-std::log(u));
}

struct Winner {
    double score;
    int32_t id;
    bool reported_head_fault;
};

Winner sim_split_argmax(
    const float* row,
    int V_local,
    int vocab_offset,
    int num_splits,
    float temp,
    uint64_t seed,
    uint64_t pos,
    bool hidden_all_zero,
    bool has_grammar_mask,
    const uint32_t* row_mask,
    uint32_t mask_words
) {
    const bool greedy = (!std::isfinite(temp) || temp <= 0.0f);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));

    std::vector<double> part_scores(static_cast<size_t>(num_splits), -std::numeric_limits<double>::infinity());
    std::vector<int32_t> part_ids(static_cast<size_t>(num_splits), vocab_offset);
    std::vector<uint8_t> visited(static_cast<size_t>(std::max(0, V_local)), 0u);

    for (int s = 0; s < num_splits; ++s) {
        int vb = 0, ve = 0;
        ds41::lmhead_split::split_vocab_range(V_local, s, num_splits, vb, ve);
        CHECK((vb & 3) == 0);
        double best_s = -1e300;
        int32_t best_id = vocab_offset;
        bool bad = (s == 0 && hidden_all_zero);

        for (int v = vb; v < ve; ++v) {
            visited[static_cast<size_t>(v)] += 1u;
            const float lv = row[v];
            const int32_t gid = vocab_offset + v;
            bad |= !std::isfinite(lv);
            if (has_grammar_mask && row_mask != nullptr) {
                const uint32_t u = static_cast<uint32_t>(gid);
                const uint32_t w = u >> 5;
                if (gid < 0 || w >= mask_words || (((row_mask[w] >> (u & 31u)) & 1u) == 0u)) {
                    continue;
                }
            }
            const double l = std::isfinite(lv) ? static_cast<double>(lv) : -1e300;
            const double sc = greedy ? l : std::fma(l, inv_t, host_philox_gumbel(seed, pos, static_cast<uint32_t>(gid)));
            ds41::lmhead_split::merge_argmax_pair(best_s, best_id, sc, gid);
        }
        if (bad) best_s = ds41::numeric_guard::fault_score();
        part_scores[static_cast<size_t>(s)] = best_s;
        part_ids[static_cast<size_t>(s)] = best_id;
    }

    for (int v = 0; v < V_local; ++v) CHECK(visited[static_cast<size_t>(v)] == 1u);

    // Exact 32-lane warp-shuffle merge simulation.
    double ws[32];
    int32_t wid[32];
    for (int lane = 0; lane < 32; ++lane) {
        if (lane < num_splits) {
            ws[lane] = part_scores[static_cast<size_t>(lane)];
            wid[lane] = part_ids[static_cast<size_t>(lane)];
        } else {
            ws[lane] = -std::numeric_limits<double>::infinity();
            wid[lane] = vocab_offset;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        double ns[32];
        int32_t nid[32];
        for (int lane = 0; lane < 32; ++lane) {
            double s = ws[lane];
            int32_t id = wid[lane];
            const int peer = lane ^ off;
            ds41::lmhead_split::merge_argmax_pair(s, id, ws[peer], wid[peer]);
            ns[lane] = s;
            nid[lane] = id;
        }
        std::memcpy(ws, ns, sizeof(ws));
        std::memcpy(wid, nid, sizeof(wid));
    }

    const bool reported_head_fault = has_grammar_mask && row_mask != nullptr
        ? (ws[0] >= 1e300 || std::isnan(ws[0]))
        : ds41::numeric_guard::score_faulted(ws[0]);
    return {ws[0], wid[0], reported_head_fault};
}

void test_split_policy() {
    using namespace ds41::lmhead_split;

    // TP1..TP4 full shards at M=1:
    CHECK(choose_local_argmax_splits(1, ds41::kVocabRows1) == 16); // 129280 / 16 = 8080
    CHECK(choose_local_argmax_splits(1, ds41::kVocabRows2) == 16); // 64640 / 16 = 4040
    CHECK(choose_local_argmax_splits(1, 43104) == 8);              // TP3 rank 0/1: 43104 / 8 = 5388
    CHECK(choose_local_argmax_splits(1, 43072) == 8);              // TP3 rank 2:   43072 / 8 = 5384
    CHECK(choose_local_argmax_splits(1, ds41::kVocabRows4) == 8);  // 32320 / 8 = 4040

    // Scaling across M_chunk on GB10 (48 SMs):
    CHECK(choose_local_argmax_splits(3, ds41::kVocabRows1) == 16); // 3 * 16 = 48
    CHECK(choose_local_argmax_splits(4, ds41::kVocabRows1) == 8);  // 4 * 8 = 32 <= 48
    CHECK(choose_local_argmax_splits(6, ds41::kVocabRows4) == 8);  // 6 * 8 = 48
    CHECK(choose_local_argmax_splits(8, ds41::kVocabRows4) == 4);  // masked redraw M=8 -> 32 CTAs
    CHECK(choose_local_argmax_splits(12, ds41::kVocabRows4) == 4); // 12 * 4 = 48
    CHECK(choose_local_argmax_splits(13, ds41::kVocabRows4) == 2); // 13 * 2 = 26
    CHECK(choose_local_argmax_splits(24, ds41::kVocabRows4) == 2); // 24 * 2 = 48
    CHECK(choose_local_argmax_splits(25, ds41::kVocabRows4) == 1); // high-M stays single-kernel
    CHECK(choose_local_argmax_splits(64, ds41::kVocabRows1) == 1);

    // Narrow strips or degenerate inputs stay single-kernel:
    CHECK(choose_local_argmax_splits(0, ds41::kVocabRows4) == 1);
    CHECK(choose_local_argmax_splits(-1, ds41::kVocabRows4) == 1);
    CHECK(choose_local_argmax_splits(1, 0) == 1);
    CHECK(choose_local_argmax_splits(1, 7999) == 1);
    CHECK(choose_local_argmax_splits(1, 8000) == 2);

    // Invariant across all M in [1..96] and all TP shard sizes:
    const int vocabs[] = {ds41::kVocabRows4, 43072, 43104, ds41::kVocabRows2, ds41::kVocabRows1};
    for (int V : vocabs) {
        for (int M = 1; M <= 96; ++M) {
            const int S = choose_local_argmax_splits(M, V);
            CHECK(S >= 1 && S <= kSplitArgmaxMaxSplits);
            CHECK((S & (S - 1)) == 0); // power of two
            if (S > 1) {
                CHECK(M <= kSplitArgmaxMaxRows);
                CHECK(M * S <= kSplitArgmaxTargetCtas);
                CHECK(M * S <= kSplitArgmaxScratchElems);
                CHECK((V / S) >= kSplitArgmaxMinVocabPerSplit);
            }
        }
    }
}

void test_split_ranges_exhaustive() {
    const int sizes[] = {0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 1021, 8000, 8003, 32320, 43072, 43104, 64640, 129280};
    const int splits_list[] = {1, 2, 4, 8, 16};
    for (int V : sizes) {
        for (int S : splits_list) {
            int prev_end = 0;
            for (int s = 0; s < S; ++s) {
                int vb = -1, ve = -1;
                ds41::lmhead_split::split_vocab_range(V, s, S, vb, ve);
                CHECK(vb == prev_end);
                CHECK(vb <= ve);
                CHECK(ve <= V);
                CHECK((vb & 3) == 0);
                prev_end = ve;
            }
            CHECK(prev_end == V);
        }
    }
}

void test_zero_ulp_parity() {
    std::mt19937_64 rng(0x5A17A901ULL);
    std::normal_distribution<float> gauss(0.0f, 3.5f);

    const int vocabs[] = {8003, 32320, 43072};
    const int splits_list[] = {2, 4, 8, 16};

    for (int V : vocabs) {
        std::vector<float> logits(static_cast<size_t>(V));
        for (int v = 0; v < V; ++v) logits[static_cast<size_t>(v)] = gauss(rng);
        const int vocab_offset = (V == 43072) ? 86208 : 32320;

        // 1. Greedy with cross-split exact ties (smallest global ID must win).
        logits[100] = 17.25f;
        logits[V / 2] = 17.25f;
        logits[V - 1] = 17.25f;
        const Winner ref_g = sim_split_argmax(logits.data(), V, vocab_offset, 1, 0.0f, 0ULL, 0ULL, false, false, nullptr, 0u);
        CHECK(ref_g.id == vocab_offset + 100);
        for (int S : splits_list) {
            const Winner got = sim_split_argmax(logits.data(), V, vocab_offset, S, 0.0f, 0ULL, 0ULL, false, false, nullptr, 0u);
            CHECK(got.id == ref_g.id);
            CHECK(std::memcmp(&got.score, &ref_g.score, sizeof(double)) == 0);
            CHECK(got.reported_head_fault == ref_g.reported_head_fault);
        }

        // 2. Sampled Philox4x32 Gumbel-Max (T=0.7 and T=1.0).
        for (float T : {0.7f, 1.0f}) {
            const uint64_t seed = 0xDEADBEEFCAFEBABEULL ^ static_cast<uint64_t>(V);
            const uint64_t pos = 1337ULL;
            const Winner ref_s = sim_split_argmax(logits.data(), V, vocab_offset, 1, T, seed, pos, false, false, nullptr, 0u);
            for (int S : splits_list) {
                const Winner got = sim_split_argmax(logits.data(), V, vocab_offset, S, T, seed, pos, false, false, nullptr, 0u);
                CHECK(got.id == ref_s.id);
                CHECK(std::memcmp(&got.score, &ref_s.score, sizeof(double)) == 0);
                CHECK(!got.reported_head_fault);
            }
        }

        // 3. Grammar bitmask: (a) only one allowed token in final split, (b) all-masked local shard (-1e300, no false fault).
        const uint32_t words = static_cast<uint32_t>((vocab_offset + V + 31) / 32);
        std::vector<uint32_t> mask(words, 0u);
        const int32_t only_gid = vocab_offset + V - 3;
        mask[static_cast<size_t>(only_gid >> 5)] |= (1u << (only_gid & 31));
        for (float T : {0.0f, 0.8f}) {
            const Winner ref_m = sim_split_argmax(logits.data(), V, vocab_offset, 1, T, 42ULL, 99ULL, false, true, mask.data(), words);
            CHECK(ref_m.id == only_gid && !ref_m.reported_head_fault);
            for (int S : splits_list) {
                const Winner got = sim_split_argmax(logits.data(), V, vocab_offset, S, T, 42ULL, 99ULL, false, true, mask.data(), words);
                CHECK(got.id == ref_m.id);
                CHECK(std::memcmp(&got.score, &ref_m.score, sizeof(double)) == 0);
                CHECK(!got.reported_head_fault);
            }
        }
        std::fill(mask.begin(), mask.end(), 0u);
        const Winner ref_empty = sim_split_argmax(logits.data(), V, vocab_offset, 1, 0.8f, 42ULL, 99ULL, false, true, mask.data(), words);
        CHECK(ref_empty.score == -1e300 && ref_empty.id == vocab_offset && !ref_empty.reported_head_fault);
        for (int S : splits_list) {
            const Winner got = sim_split_argmax(logits.data(), V, vocab_offset, S, 0.8f, 42ULL, 99ULL, false, true, mask.data(), words);
            CHECK(got.id == ref_empty.id);
            CHECK(std::memcmp(&got.score, &ref_empty.score, sizeof(double)) == 0);
            CHECK(!got.reported_head_fault);
        }

        // 4. All-zero hidden row fault quarantine (detected on split 0, wins merge).
        for (int S : splits_list) {
            const Winner got = sim_split_argmax(logits.data(), V, vocab_offset, S, 0.0f, 0ULL, 0ULL, true, false, nullptr, 0u);
            CHECK(ds41::numeric_guard::score_faulted(got.score));
            CHECK(got.score == ds41::numeric_guard::fault_score());
            CHECK(got.reported_head_fault);
        }

        // 5. NaN / +Inf / -Inf logit in first, middle, or final split wins merge and reports head fault (even under grammar mask!).
        const int fault_positions[] = {0, V / 2, V - 1};
        const float fault_vals[] = {std::nanf(""), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        for (int fp : fault_positions) {
            const float saved = logits[static_cast<size_t>(fp)];
            for (float fv : fault_vals) {
                logits[static_cast<size_t>(fp)] = fv;
                for (int S : splits_list) {
                    const Winner g0 = sim_split_argmax(logits.data(), V, vocab_offset, S, 0.0f, 0ULL, 0ULL, false, false, nullptr, 0u);
                    const Winner g1 = sim_split_argmax(logits.data(), V, vocab_offset, S, 0.7f, 7ULL, 9ULL, false, true, mask.data(), words);
                    CHECK(g0.score == ds41::numeric_guard::fault_score() && g0.reported_head_fault);
                    CHECK(g1.score == ds41::numeric_guard::fault_score() && g1.reported_head_fault);
                }
            }
            logits[static_cast<size_t>(fp)] = saved;
        }
    }
}

void test_env_default_and_wiring() {
    unsetenv("DS41_LMHEAD_SPLIT_ARGMAX");
    CHECK(ds41::lmhead_split::env_enabled());
    setenv("DS41_LMHEAD_SPLIT_ARGMAX", "1", 1);
    CHECK(ds41::lmhead_split::env_enabled());
    setenv("DS41_LMHEAD_SPLIT_ARGMAX", "0", 1);
    CHECK(!ds41::lmhead_split::env_enabled());
    unsetenv("DS41_LMHEAD_SPLIT_ARGMAX");

    auto read_text = [](const char* path) {
        std::ifstream ifs(path);
        CHECK(ifs.good());
        std::ostringstream ss;
        ss << ifs.rdbuf();
        return ss.str();
    };
    const std::string ptx91_bad = std::string("cvt.rn.") + "bf16x2.e4m3x2";

    const std::string lm = read_text("src/runtime/16_lm_head.cuh");
    CHECK(lm.find("rt_lm_head_local_argmax_split_part_kernel") != std::string::npos);
    CHECK(lm.find("rt_lm_head_local_argmax_split_merge_kernel") != std::string::npos);
    CHECK(lm.find("launch_rt_lm_head_local_argmax") != std::string::npos);
    CHECK(lm.find(ptx91_bad) == std::string::npos);

    const std::string init = read_text("src/runtime/22_init_lifecycle.cuh");
    CHECK(init.find("d_argmax_split_scores_") != std::string::npos);
    CHECK(init.find("d_argmax_split_ids_") != std::string::npos);
    CHECK(init.find("lmhead_split_argmax_enabled_") != std::string::npos);

    const std::string dec = read_text("src/runtime/29_decode_forward.cuh");
    CHECK(dec.find("launch_rt_lm_head_local_argmax<false>") != std::string::npos);

    const std::string ver = read_text("src/runtime/33_verify.cuh");
    CHECK(ver.find("launch_rt_lm_head_local_argmax<false>") != std::string::npos);

    const std::string slot = read_text("src/runtime/35_slot_state.cuh");
    CHECK(slot.find("launch_rt_lm_head_local_argmax<false>") != std::string::npos);
    CHECK(slot.find("launch_rt_lm_head_local_argmax<true>") != std::string::npos);
}

} // namespace

int main() {
    test_split_policy();
    test_split_ranges_exhaustive();
    test_zero_ulp_parity();
    test_env_default_and_wiring();
    std::puts("test_lmhead_split_argmax_host: PASS (policy + ranges + 0-ULP greedy/Philox/mask/fault + wiring)");
    return 0;
}
