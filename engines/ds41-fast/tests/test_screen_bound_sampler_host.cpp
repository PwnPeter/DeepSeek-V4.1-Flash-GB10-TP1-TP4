// tests/test_screen_bound_sampler_host.cpp — Exhaustive 0-ULP + 0-alloc verification of
// ScreenBound-inspired exact top_p / top_k / min_p fast paths in include/ds41_sampler.hpp.
#include "ds41_sampler.hpp"
#include "ds41_config.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <vector>

static thread_local bool g_count_allocs = false;
static thread_local long g_alloc_count  = 0;

void* operator new(size_t n) {
    if (g_count_allocs) ++g_alloc_count;
    if (void* p = std::malloc(n ? n : 1u)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace {
using namespace ds41;

#define CHECK(...)                                                                                     \
    do {                                                                                               \
        if (!(__VA_ARGS__)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__);                \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

// Naive, unoptimized full-sort reference implementation of TokenFilter + draw_filtered.
FilteredDraw ref_draw_filtered(
    const float* logits, int32_t V, const uint32_t* allowed,
    const TokenRace& race, const TokenFilter& f, const FilteredDraw& unfiltered,
    std::vector<int32_t>& out_ids
) {
    out_ids.clear();
    if (unfiltered.bad) return unfiltered;
    if (V <= 0) return {};

    std::vector<RankedToken> toks;
    toks.reserve(static_cast<size_t>(V));
    for (int32_t v = 0; v < V; ++v) {
        if (!std::isfinite(logits[v])) return {-1, -1e300, true};
        if (allowed == nullptr || ((allowed[v >> 5] >> (v & 31)) & 1u) != 0u) {
            toks.push_back({logits[v], v, 0u});
        }
    }
    if (toks.empty()) return {};
    std::sort(toks.begin(), toks.end(), ranks_ahead);
    if (f.top_k > 0 && static_cast<size_t>(f.top_k) < toks.size()) {
        toks.resize(static_cast<size_t>(f.top_k));
    }
    if (f.min_p > 0.0f || f.top_p < 1.0f) {
        const float best = toks[0].logit;
        const double floor = f.floor();
        uint64_t total = 0u;
        size_t n = 0u;
        for (const RankedToken& t : toks) {
            const double ln_r = race.ln_ratio(t.logit, best);
            if (ln_r < floor) continue;
            const uint64_t m = token_mass(ln_r);
            toks[n++] = {t.logit, t.id, m};
            total += m;
        }
        toks.resize(n);
        if (f.top_p < 1.0f) {
            const uint64_t border = f.border(total);
            uint64_t ahead = 0u;
            size_t kept_n = 0u;
            for (; kept_n < toks.size() && ahead < border; ++kept_n) ahead += toks[kept_n].mass;
            toks.resize(kept_n);
        }
    }
    for (const RankedToken& t : toks) out_ids.push_back(t.id);
    std::sort(out_ids.begin(), out_ids.end());
    const bool stays =
        std::any_of(toks.begin(), toks.end(), [&](const RankedToken& t) { return t.id == unfiltered.token; });
    return stays ? unfiltered : race.winner(toks);
}

bool same_draw(const FilteredDraw& a, const FilteredDraw& b) {
    return a.token == b.token && a.bad == b.bad && std::memcmp(&a.score, &b.score, sizeof(double)) == 0;
}

void test_order_bits_bijection() {
    const float specials[] = {
        std::numeric_limits<float>::lowest(),
        -1e30f, -1.0f, -std::numeric_limits<float>::min(),
        -std::numeric_limits<float>::denorm_min(), -0.0f, +0.0f,
        std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::min(),
        1.0f, 1e30f, std::numeric_limits<float>::max(),
    };
    for (size_t i = 0; i < std::size(specials); ++i) {
        const float z = specials[i];
        const int32_t o = float_order_bits(z);
        const float rt = order_bits_to_float(o);
        CHECK(std::memcmp(&z, &rt, sizeof(float)) == 0);
        if (i > 0) CHECK(float_order_bits(specials[i - 1]) < o);
    }
    // Verify non-finite values lie strictly outside [least, most].
    const int32_t least = float_order_bits(std::numeric_limits<float>::lowest());
    const int32_t most  = float_order_bits(std::numeric_limits<float>::max());
    const float bads[] = {
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::nanf(""),
        -std::nanf(""),
    };
    for (float b : bads) {
        const int32_t o = float_order_bits(b);
        CHECK(o < least || o > most);
    }
}

void test_zero_mass_boundary_and_ties() {
    std::vector<RankedToken> kept;
    std::vector<int32_t> ref_ids, got_ids;

    // Stress the exact ln_ratio == -31.8848 (exp * 2^45 == 0.5) and -32.5 cutoffs!
    constexpr int32_t V = 512;
    std::vector<float> logits(V, -100.0f);
    logits[0] = 0.0f;
    logits[1] = 0.0f;
    for (int i = 2; i < 200; ++i) {
        logits[i] = -31.5f - 0.01f * static_cast<float>(i); // crosses -31.8848 and -32.5
    }
    const TokenRace race{42u, 7u, 1.0};
    for (float tp : {0.5f, 0.500001f, 0.999999f, 0.99999994f, 1e-30f}) {
        for (int32_t tk : {0, 1, 2, 3, 64, 256, 300}) {
            for (float mp : {0.0f, 1e-14f, 0.05f, 1.0f}) {
                const TokenFilter f{tp, tk, mp};
                const FilteredDraw ref = ref_draw_filtered(logits.data(), V, nullptr, race, f, {}, ref_ids);
                const FilteredDraw got = draw_filtered(logits.data(), V, nullptr, race, f, {}, kept);
                CHECK(same_draw(ref, got));
                got_ids.clear();
                for (const auto& t : kept) got_ids.push_back(t.id);
                std::sort(got_ids.begin(), got_ids.end());
                CHECK(got_ids == ref_ids);
                int settled = 0;
                const FilteredDraw quick = draw_filtered_short(logits.data(), V, nullptr, race, f, {}, kept, settled);
                CHECK(same_draw(ref, quick));
            }
        }
    }

    // Stress -0.0f vs +0.0f across 64-float block boundaries with top_k heap & min_p=1.0.
    std::vector<float> zeros(320, -1.0f);
    for (int i = 0; i < 320; i += 7) zeros[i] = (i & 1) ? -0.0f : +0.0f;
    for (int32_t tk : {0, 1, 5, 16, 45, 46, 47, 256}) {
        for (float mp : {0.0f, 1.0f}) {
            for (float tp : {1.0f, 0.5f, 0.99999994f}) {
                const TokenFilter f{tp, tk, mp};
                const FilteredDraw ref = ref_draw_filtered(zeros.data(), 320, nullptr, race, f, {}, ref_ids);
                const FilteredDraw got = draw_filtered(zeros.data(), 320, nullptr, race, f, {}, kept);
                CHECK(same_draw(ref, got));
                got_ids.clear();
                for (const auto& t : kept) got_ids.push_back(t.id);
                std::sort(got_ids.begin(), got_ids.end());
                CHECK(got_ids == ref_ids);
            }
        }
    }
}

void test_randomized_exhaustive(int num_cases) {
    std::mt19937_64 rng(20261231ULL);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<RankedToken> kept;
    std::vector<int32_t> ref_ids, got_ids;

    const int32_t sizes[] = {1, 2, 7, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 400, 600};
    const float temps[] = {0x1p-20f, 1e-4f, 0.3f, 0.6f, 1.0f, 1.7f, 1e7f, 3e38f};
    const float top_ps[] = {1.0f, 0.99999994f, 0.999999f, 0.95f, 0.9f, 0.5f, 0.05f, 1e-30f};
    const int32_t top_ks[] = {0, 0, 0, 1, 2, 7, 8, 9, 40, 64, 128, 255, 256, 257, 350, 100000};
    const float min_ps[] = {0.0f, 0.0f, 1e-20f, 0.05f, 0.5f, 1.0f};

    for (int c = 0; c < num_cases; ++c) {
        const int32_t V = sizes[rng() % std::size(sizes)];
        std::vector<float> logits(static_cast<size_t>(V));
        const int kind = static_cast<int>(rng() % 9u);
        const float spread = (kind == 0) ? 0.0f : (kind == 1 ? 0.25f : (kind == 2 ? 3.5f : 15.0f));
        for (int32_t v = 0; v < V; ++v) {
            float z = gauss(rng) * spread;
            if (kind == 3) z = std::round(z);
            else if (kind == 4) z = (rng() & 1u) ? -0.0f : +0.0f;
            else if (kind == 5) z = 9.0f + 0x1p-20f * static_cast<float>(rng() % 32u);
            else if (kind == 6) z = -std::log(1.0f + static_cast<float>(rng() % 2000u));
            else if (kind == 7) {
                const float ex[] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest(),
                                    -0.0f, +0.0f, std::numeric_limits<float>::denorm_min(),
                                    -std::numeric_limits<float>::denorm_min(), 1.0f, -1.0f};
                z = ex[rng() % std::size(ex)];
            } else if (kind == 8) {
                z = (v % 64 == 0 || v % 64 == 63) ? (20.0f + static_cast<float>(rng() % 3u)) : (gauss(rng) * 2.0f);
            }
            logits[static_cast<size_t>(v)] = z;
        }

        std::vector<uint32_t> mask;
        const int gmode = static_cast<int>(rng() % 5u);
        if (gmode > 1) {
            mask.assign(static_cast<size_t>((V + 31) / 32), 0u);
            if (gmode == 2) {
                for (int32_t v = 0; v < V; ++v) if (rng() & 1u) mask[v >> 5] |= 1u << (v & 31);
            } else if (gmode == 3) {
                const int cnt = 1 + static_cast<int>(rng() % 16u);
                for (int i = 0; i < cnt; ++i) {
                    const int32_t v = static_cast<int32_t>(rng() % static_cast<uint64_t>(V));
                    mask[v >> 5] |= 1u << (v & 31);
                }
            } // gmode == 4: all-zero mask (no allowed token)
        }
        const uint32_t* allowed = mask.empty() ? nullptr : mask.data();
        const float temp = temps[rng() % std::size(temps)];
        const TokenRace race{rng(), rng() % 100000u, 1.0 / static_cast<double>(temp)};
        const TokenFilter f{top_ps[rng() % std::size(top_ps)],
                            top_ks[rng() % std::size(top_ks)],
                            min_ps[rng() % std::size(min_ps)]};

        // Inject occasional non-finite in any (possibly masked-out!) slot.
        const bool inject_bad = (c % 25 == 0);
        if (inject_bad) {
            const float bads[] = {std::nanf(""), -std::nanf(""),
                                  std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity()};
            logits[rng() % static_cast<size_t>(V)] = bads[rng() % std::size(bads)];
        }

        const FilteredDraw ref = ref_draw_filtered(logits.data(), V, allowed, race, f, {}, ref_ids);
        const FilteredDraw got = draw_filtered(logits.data(), V, allowed, race, f, {}, kept);
        CHECK(same_draw(ref, got));
        if (!ref.bad) {
            got_ids.clear();
            for (const auto& t : kept) got_ids.push_back(t.id);
            std::sort(got_ids.begin(), got_ids.end());
            CHECK(got_ids == ref_ids);
            // Also verify with the real unfiltered winner supplied (both when kept and when refused).
            FilteredDraw unf{};
            for (int32_t v = 0; v < V; ++v) {
                const double s = race.score(logits[static_cast<size_t>(v)], v);
                if (unf.token < 0 || s > unf.score || (s == unf.score && v < unf.token)) unf = {v, s, false};
            }
            if (allowed != nullptr && ((allowed[unf.token >> 5] >> (unf.token & 31)) & 1u) == 0u) unf = {};
            const FilteredDraw got2 = draw_filtered(logits.data(), V, allowed, race, f, unf, kept);
            CHECK(same_draw(ref, got2));
        }
        int settled = 0;
        const FilteredDraw quick = draw_filtered_short(logits.data(), V, allowed, race, f, {}, kept, settled);
        CHECK(same_draw(ref, quick));
    }
}

void test_zero_heap_allocations_full_vocab() {
    std::mt19937_64 rng(777u);
    std::normal_distribution<float> gauss(0.0f, 2.5f);
    std::vector<float> logits(kVocabSize);
    for (float& z : logits) z = gauss(rng);
    for (int k = 0; k < 200; ++k) logits[rng() % kVocabSize] = 20.0f - 2.0f * std::log(1.0f + static_cast<float>(k));
    std::vector<uint32_t> mask((kVocabSize + 31) / 32, 0xAAAAAAAAu);

    std::vector<RankedToken> kept;
    kept.reserve(kVocabSize);
    const TokenRace race{12345u, 99u, 1.0};
    const TokenFilter cases[] = {
        {0.95f, 0, 0.0f},
        {0.999999f, 0, 0.0f},
        {1.0f, 40, 0.0f},
        {0.95f, 40, 0.0f},
        {1.0f, 256, 0.0f},
        {1.0f, 0, 0.05f},
        {0.9f, 0, 0.05f},
        {1.0f, 50000, 0.0f},
        {0.95f, 50000, 0.0f},
    };

    const uint32_t* masks[] = {nullptr, mask.data()};
    for (const uint32_t* allowed : masks) {
        for (const TokenFilter& f : cases) {
            g_alloc_count = 0;
            g_count_allocs = true;
            const FilteredDraw d = draw_filtered(logits.data(), kVocabSize, allowed, race, f, {}, kept);
            int settled = 0;
            const FilteredDraw ds = draw_filtered_short(logits.data(), kVocabSize, allowed, race, f, {}, kept, settled);
            g_count_allocs = false;
            CHECK(g_alloc_count == 0);
            CHECK(!d.bad && d.token >= 0);
            CHECK(same_draw(d, ds));
        }
    }
}

} // namespace

int main() {
    test_order_bits_bijection();
    test_zero_mass_boundary_and_ties();
    test_randomized_exhaustive(12000);
    test_zero_heap_allocations_full_vocab();
    std::puts("test_screen_bound_sampler_host: PASS (12000+ cases, 0-ULP, 0 heap allocs)");
    return 0;
}
