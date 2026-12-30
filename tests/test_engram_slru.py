# SPDX-License-Identifier: Apache-2.0
"""Offline C99 (ASAN/UBSAN) & source tests for 8-way scan-resistant SLRU Disk-Engram cache."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGRAM_DIR = ROOT / "overlay" / "engram_rows"
ROW_PLAN_H = ENGRAM_DIR / "_row_plan.h"
READER_C = ENGRAM_DIR / "_reader.c"

_C_TEST_HARNESS = r"""
#define _DARWIN_C_SOURCE
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PY_SSIZE_T_MAX
#define PY_SSIZE_T_MAX ((ssize_t)(SIZE_MAX >> 1))
#endif

typedef struct {
    char message[512];
} failure_t;

static void system_error(failure_t *failure, const char *operation) {
    snprintf(failure->message, sizeof(failure->message), "%s: %s", operation, strerror(errno));
}

#include "_row_plan.h"

static void make_row_data(int64_t id, char w[256], char s[8]) {
    for (unsigned i = 0; i < 256u; i++) {
        w[i] = (char)((id * 31 + (int64_t)i * 7) & 0xFF);
    }
    for (unsigned i = 0; i < 8u; i++) {
        s[i] = (char)((id * 13 + (int64_t)i * 3 + 1) & 0xFF);
    }
}

static void find_colliding_ids(size_t mask, int64_t *out, size_t n) {
    size_t found = 0;
    for (int64_t id = 1; found < n; id++) {
        if (ple_cache_set_index(id, mask) == 0u) {
            out[found++] = id;
        }
    }
}

static void test_slru_constants(void) {
    assert(PLE_CACHE_WAYS == 8u);
    assert(PLE_CACHE_PROBATION_WAYS == 2u);
    assert(PLE_STEP_DEDUP_SLOTS == 1024u);
    assert(PLE_META_WARM_STRIDE == (4u * 1024u * 1024u));
}

static void test_prefill_never_evicts_decode_rows(void) {
    ple_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    int rc = ple_plan_init(&plan, 1000000, 1000000, 0, 1000000, PLE_ALL_COLUMNS,
                           256, 8, 24 * 64, 8);
    assert(rc == 0);
    assert(plan.cache_sets == 1u);

    int64_t ids[80];
    find_colliding_ids(plan.cache_set_mask, ids, 80);

    plan.step_gen = 1u;
    for (unsigned i = 0; i < 2u; i++) {
        char w[256], s[8];
        make_row_data(ids[i], w, s);
        ple_cache_insert(&plan, ids[i], w, s, false);
    }
    assert(plan.cache_populated == 2u);

    for (unsigned p = 0; p < 64u; p++) {
        plan.step_gen = 2u + p;
        char w[256], s[8];
        make_row_data(ids[10u + p], w, s);
        ple_cache_insert(&plan, ids[10u + p], w, s, true);
    }
    assert(plan.cache_prefill_evictions_blocked == 64u);

    int64_t lookup_ids[24];
    for (unsigned i = 0; i < 24u; i++) lookup_ids[i] = -1;
    lookup_ids[0] = ids[0];
    lookup_ids[1] = ids[1];
    char out_w[24 * 256];
    char out_s[24 * 8];
    memset(out_w, 0, sizeof(out_w));
    memset(out_s, 0, sizeof(out_s));

    bool ok = ple_plan(&plan, (const char *)lookup_ids, 24u, false, out_w, out_s, true);
    assert(ok);
    assert(plan.job_count == 0u);
    assert(plan.cache_hits == 2u);
    assert(plan.cache_probation_hits == 2u);
    assert(plan.cache_promotions == 2u);

    for (unsigned i = 0; i < 2u; i++) {
        char exp_w[256], exp_s[8];
        make_row_data(ids[i], exp_w, exp_s);
        assert(memcmp(out_w + i * 256u, exp_w, 256u) == 0);
        assert(memcmp(out_s + i * 8u, exp_s, 8u) == 0);
    }

    ok = ple_plan(&plan, (const char *)lookup_ids, 24u, false, out_w, out_s, true);
    assert(ok);
    assert(plan.cache_protected_hits == 2u);

    ple_plan_release(&plan);
}

static void test_full_8way_cold_decode_capacity_and_same_step_no_promote(void) {
    ple_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    int rc = ple_plan_init(&plan, 1000000, 1000000, 0, 1000000, PLE_ALL_COLUMNS,
                           256, 8, 24 * 64, 8);
    assert(rc == 0);

    int64_t ids[16];
    find_colliding_ids(plan.cache_set_mask, ids, 16);

    plan.step_gen = 1u;
    for (unsigned i = 0; i < 8u; i++) {
        char w[256], s[8];
        make_row_data(ids[i], w, s);
        ple_cache_insert(&plan, ids[i], w, s, false);
    }
    assert(plan.cache_populated == 8u);

    ple_plan_t p2;
    memset(&p2, 0, sizeof(p2));
    assert(ple_plan_init(&p2, 1000000, 1000000, 0, 1000000, PLE_ALL_COLUMNS,
                         256, 8, 24 * 64, 8) == 0);
    p2.step_gen = 5u;
    char w0[256], s0[8];
    make_row_data(ids[0], w0, s0);
    ple_cache_insert(&p2, ids[0], w0, s0, true);
    ple_cache_insert(&p2, ids[0], w0, s0, true);
    assert(p2.cache_promotions == 0u);
    assert(p2.cache_tags[0][0] == ids[0] || p2.cache_tags[0][1] == ids[0]);

    int64_t lookup_ids[24];
    for (unsigned i = 0; i < 24u; i++) lookup_ids[i] = (i < 8u) ? ids[i] : -1;
    char out_w[24 * 256];
    char out_s[24 * 8];
    assert(ple_plan(&plan, (const char *)lookup_ids, 24u, false, out_w, out_s, true));
    assert(plan.cache_hits == 8u);
    assert(plan.cache_misses == 0u);

    ple_plan_release(&plan);
    ple_plan_release(&p2);
}

static void test_metadata_warm_on_source_registration(const char *path) {
    ple_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    int rc = ple_plan_init(&plan, 32768, 32768, 0, 32768, PLE_ALL_COLUMNS,
                           256, 8, 24 * 4, 64);
    assert(rc == 0);
    rc = ple_add_source(&plan, 0, path, 0, false, NULL, NULL);
    assert(rc == 0);
    assert(plan.metadata_warm_reads == 2u);
    assert(plan.metadata_warm_seconds >= 0.0);
    ple_plan_release(&plan);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    test_slru_constants();
    test_prefill_never_evicts_decode_rows();
    test_full_8way_cold_decode_capacity_and_same_step_no_promote();
    test_metadata_warm_on_source_registration(argv[1]);
    printf("OK: _row_plan.h C99 SLRU + metadata warm tests passed\n");
    return 0;
}
"""


class EngramSLRUTest(unittest.TestCase):
    def test_c99_row_plan_slru_scan_resistance_and_metadata_warm(self) -> None:
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        self.assertIsNotNone(cc, "C compiler is required to compile _row_plan.h tests")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness = tmp_path / "test_row_plan.c"
            binary = tmp_path / "test_row_plan"
            data_file = tmp_path / "engram_8mib.bin"
            harness.write_text(_C_TEST_HARNESS, encoding="utf-8")
            with open(data_file, "wb") as fh:
                fh.truncate(8 * 1024 * 1024)

            comp = subprocess.run(
                [
                    cc,
                    "-O2",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsanitize=address,undefined",
                    f"-I{ENGRAM_DIR}",
                    str(harness),
                    "-o",
                    str(binary),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, f"_row_plan.h C99 compile failed:\n{comp.stderr}")
            run = subprocess.run([str(binary), str(data_file)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"C99 SLRU test failed:\n{run.stderr}\n{run.stdout}")
            self.assertIn("OK: _row_plan.h C99 SLRU + metadata warm tests passed", run.stdout)

    def test_reader_c_coalesced_fadvise_eager_helpers_and_slru_telemetry(self) -> None:
        src = READER_C.read_text(encoding="utf-8")
        self.assertIn("#define PLE_PAR_MIN_JOBS 32u", src)
        self.assertIn("if (reader->plan.job_count <= 16)", src)
        self.assertIn("ple_par.ready_helpers", src)
        self.assertIn("ple_par.helpers_ok", src)
        for key in (
            '"cache_protected_hits"',
            '"cache_probation_hits"',
            '"cache_promotions"',
            '"cache_prefill_evictions_blocked"',
            '"metadata_warm_reads"',
            '"metadata_warm_seconds"',
        ):
            self.assertIn(key, src)


if __name__ == "__main__":
    unittest.main()
