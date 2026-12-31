#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_engram_hash_exact.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace {
using namespace ds41;

void check_stage_c1_forks() {
    using namespace engram_dpf;
    constexpr int64_t hist[]{109, 108, kEngramPadTokenId};
    constexpr int root = 110;
    DsparkStreamMailbox mb{};
    mb.arm_host(1, 1, 5);
    for (int d = 0; d < 5; ++d) {
        mb.tokens[d]      = 111 + d;
        mb.alt_tokens[d]  = 211 + d;
        mb.alt2_tokens[d] = 311 + d;
    }
    std::vector<int64_t> primary(4 * 5), deferred;
    for (int j = 0; j < 5; ++j)
        build_incremental_toks4(hist, root, mb.tokens, 1, 0, j, primary.data() + 4 * j);
    stage_c1_forks(mb, 0, 5, primary, deferred, false);
    assert(primary.size() == 20 && deferred.size() == 16);
    for (int j = 0; j < 2; ++j) {
        for (int rank = 1; rank <= 2; ++rank) {
            int32_t seq[5]{};
            for (int a = 0; a <= j; ++a) seq[a] = 111 + a;
            seq[j] += 100 * rank;
            int64_t ref[4];
            build_incremental_toks4(hist, root, seq, 1, 0, j, ref);
            assert(std::equal(ref, ref + 4, deferred.begin() + 4 * (2 * j + rank - 1)));
        }
    }
    std::vector<int64_t> rows{111, root, 109, 108, 112, 111, root, 109}, out;
    mb.alt_tokens[0] = -1;
    mb.alt2_tokens[0] = 111;
    mb.alt_tokens[1] = mb.alt2_tokens[1] = 212;
    stage_c1_forks(mb, 0, 2, rows, out, false);
    assert(rows.size() == 8 && out.size() == 4 && out[0] == 212 && out[1] == 111);
    mb.alt_tokens[0] = kVocabSize;
    stage_c1_forks(mb, 0, 1, rows, out, true);
    assert(rows.size() == 8 && out.size() == 4);
}

uint64_t check_hash(const std::string& path, const char* vectors) {
    engram::ExactHash hash;
    std::string error;
    const std::string missing = path + ".missing";
    const char* env = "DS41_ENGRAM_LEGACY_HASH";
    unsetenv(env);
    assert(!hash.load(missing, error) && !error.empty() && !hash.legacy());
    setenv(env, "0", 1);
    assert(!hash.load(missing, error));
    setenv(env, "1", 1);
    assert(hash.load(missing, error) && hash.legacy() && !hash.exact());
    const uint64_t legacy_digest = hash.digest_u64();
    assert(hash.load(path, error) && hash.exact() && !hash.legacy() && error.empty());
    check_stage_c1_forks();
    const uint64_t digest = hash.digest_u64();
    assert(digest != 0 && legacy_digest != 0 && legacy_digest != digest);

    // Every case is a raw snapshot followed by the two layers' teacher IDs.
    std::ifstream in(vectors, std::ios::binary);
    int64_t tokens[4]{};
    uint64_t rows[24]{};
    for (int i = 0; i < 40; ++i) {
        assert(in.read(reinterpret_cast<char*>(tokens), sizeof(tokens)));
        for (int li : {0, 1}) {
            uint32_t expected[24];
            assert(in.read(reinterpret_cast<char*>(expected), sizeof(expected)));
            assert(hash.row_ids(li, tokens, rows));
            for (int h = 0; h < 24; ++h) {
                assert(rows[h] == expected[h]);
                assert(rows[h] < uint64_t(li ? kEngramTableSizeL14 : kEngramTableSizeL1));
            }
        }
    }
    assert(in.peek() == EOF);
    assert(!hash.row_ids(2, tokens, rows));
    tokens[3] = -1;
    assert(!hash.row_ids(0, tokens, rows));
    tokens[3] = kVocabSize;
    assert(!hash.row_ids(1, tokens, rows));

    // Valid footer alone must not authorize wrong geometry or a different RNG.
    std::ifstream file(path, std::ios::binary);
    const std::vector<uint8_t> good(std::istreambuf_iterator<char>(file), {});
    assert(good.size() == 517632);
    assert(!std::memcmp(&digest, good.data() + good.size() - 32, sizeof(digest)));
    const std::string bad = path + ".bad";
    auto reject = [&](const std::vector<uint8_t>& bytes) {
        std::ofstream out(bad, std::ios::binary);
        assert(out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
        out.close();
        assert(!hash.load(bad, error) && !error.empty());
        assert(!hash.legacy() && !hash.exact() && hash.digest_u64() == 0);
    };
    auto bytes = good;
    bytes.pop_back();
    reject(bytes);
    bytes = good;
    bytes.push_back(0);
    reject(bytes);
    bytes = good;
    bytes.back() ^= 1;
    reject(bytes);
    for (size_t pos : {0, 8, 12, 16, 20, 24, 28, 32, 96, 288, 480}) {
        bytes = good;
        bytes[pos] ^= 1;
        const auto sha = engram_pw::detail::sha256_bytes(bytes.data(), bytes.size() - 32);
        std::memcpy(bytes.data() + bytes.size() - 32, sha.data(), sha.size());
        reject(bytes);
    }
    unsetenv(env);
    return digest;
}

void check_startup(uint64_t digest) {
    static_assert(embed_replicated(kVocabSize, kHiddenSize));
    static_assert(!embed_replicated(kVocabSize / 4, kHiddenSize));
    static_assert(!embed_replicated(kVocabSize, kHiddenSize / 4));
    StartupAgreement base{};
    base.abi_version = 1;
    base.world_size = 4;
    base.max_slots = 64;
    base.max_graph_m = 96;
    base.max_model_len = kMaxCtx;
    base.kv_pool_tokens = 32u << 20;
    base.flags = STARTUP_FLAG_EMBED_REPLICATED;
    base.engram_meta_digest = digest;
    std::array<StartupAgreement, 4> ranks;
    ranks.fill(base);
    std::string error;
    assert(verify_cluster_agreement(ranks.data(), 4, &error));
    auto reject = [&](StartupAgreement changed, const char* field, bool invalid = true) {
        assert(startup_agreement_digest_u64(changed) != startup_agreement_digest_u64(base));
        ranks.fill(base);
        ranks[3] = changed;
        assert(!verify_cluster_agreement(ranks.data(), 4, &error));
        assert(error.find(field) != std::string::npos);
        ranks.fill(changed);
        assert(verify_cluster_agreement(ranks.data(), 4, &error) == !invalid);
    };
    auto changed = base;
    changed.engram_meta_digest ^= 1;
    reject(changed, "engram_meta_digest", false);
    changed.engram_meta_digest = 0;
    reject(changed, "engram_meta_digest");
    changed = base;
    changed.max_model_len /= 2;
    reject(changed, "max_model_len", false);
    changed.max_model_len = 0;
    reject(changed, "max_model_len");
    changed.max_model_len = kMaxCtx + 1;
    reject(changed, "max_model_len");
    changed = base;
    changed.flags = 0;
    reject(changed, "embed_replicated");
    changed.flags = base.flags | STARTUP_FLAG_SHARDED_EMBED;
    reject(changed, "sharded_embed");
    changed = base;
    changed.kv_pool_tokens = UINT32_MAX;
    reject(changed, "kv_pool_tokens");
}

void check_kv() {
    using namespace kv_layout;
    KvPoolLayout layout{};
    for (uint64_t tokens : {16u << 20, 32u << 20}) {
        for (int slots = 1; slots <= kMaxSlots; ++slots) {
            for (bool packed : {false, true}) {
                assert(kv_pool_layout_checked(slots, tokens, kNumLayers, kMaxCtx, packed, layout));
                const uint64_t entries = tokens * 5 / 2 + slots * 4 * 64;
                assert(layout.pages == int(entries / 64) && layout.pages_per_slot == 16384);
                const int last = ((layout.pages - 1) << 6) | 63;
                assert(uint64_t(last) == entries - 1);
                assert(layout.comp_fp4 == entries * 288 && layout.idx_packed == entries * 68);
                assert(layout.comp == (packed ? 0 : entries * 1024));
                assert(layout.idx == (packed ? 0 : entries * 256));
                assert(layout.tables == size_t(slots) * 4 * 16384 * sizeof(int32_t));
                if (tokens == (32u << 20) && slots == 64) assert(last == 83902463);
            }
        }
    }
    constexpr uint64_t pages = uint64_t{1} << 25;
    static_assert(kv_physical_rows_fit(pages) && !kv_physical_rows_fit(pages + 1));
    static_assert(!kv_physical_rows_fit(0) && !kv_physical_rows_fit(UINT64_MAX));
    constexpr uint64_t limit = (pages - 64 * 4) * 64 * 2 / 5;
    assert(kv_pool_layout_checked(64, limit, 40, kMaxCtx, false, layout));
    assert(layout.pages == int(pages) && layout.bytes() > UINT32_MAX);
    assert(!kv_pool_layout_checked(64, limit + 1, 40, kMaxCtx, true, layout));
    assert(!layout.pages && !layout.bytes());
    assert(!kv_valid_capacity(0, 1, 1) && kv_valid_capacity(65, 1, 1) &&
           kv_valid_capacity(128, 1, 1) && !kv_valid_capacity(129, 1, 1));
    assert(!kv_valid_capacity(1, 0, 1) && !kv_valid_capacity(1, UINT64_MAX, 1));
    assert(!kv_valid_capacity(1, 1, 0) && !kv_valid_capacity(1, 1, kMaxCtx + 1));
    assert(!kv_pool_layout_checked(1, 1, UINT64_MAX, 1, true, layout));
    assert(kv_pool_layout_checked(1, 513, 40, 65, true, layout));
    assert(layout.pages == 25 && layout.pages_per_slot == 2);
}
} // namespace

int main(int argc, char** argv) {
    assert(argc == 3);
    check_startup(check_hash(argv[1], argv[2]));
    check_kv();
    std::puts("PASS: P40A Engram 40 x 48 teacher rows, metadata integrity, startup and KV bounds");
}
