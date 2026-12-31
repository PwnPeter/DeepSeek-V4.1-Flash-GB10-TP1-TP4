# SPDX-License-Identifier: Apache-2.0
"""Offline C99 (ASAN/UBSAN) & source tests for 2-bit Lloyd-Max Q2 Draft Vocab Screen + Top-32 Rescore."""

from __future__ import annotations

import ast
import importlib.util
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_pdl_sass

STRANDS_DIR = ROOT / "csrc" / "strands"
VOCAB_PY = ROOT / "overlay" / "tilelang" / "vocab.py"
DSPARK_MODEL_PY = ROOT / "overlay" / "nvidia" / "dspark.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_vocab_pure_helpers() -> dict:
    src = VOCAB_PY.read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted = {
        "DRAFTER_Q2_GROUP",
        "DRAFTER_Q2_RESCORE_TOPK",
        "is_drafter_q2_screen_enabled",
        "q2_draft_screen_bytes",
    }
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(n in wanted for n in names):
                body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            body.append(node)
    ns: dict = {"os": os}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(VOCAB_PY), "exec"), ns)
    return ns


_Q2_CODEC_C_TEST = r"""
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "_q2_vocab_codec.h"

static uint32_t g_rng = 0x12345678u;
static uint32_t next_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static float next_uniform(void) {
    return ((float)(next_u32() >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

static float next_gauss(void) {
    float u1 = next_uniform();
    float u2 = next_uniform();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

int main(void) {
    float g64[64];
    float unpacked[64];
    uint32_t words[4];
    uint16_t sbits = 0u;
    for (unsigned i = 0; i < 64u; i++) g64[i] = next_gauss() * 0.04f;
    ds41_q2_pack_group64(g64, words, &sbits);
    assert(sbits != 0u);
    ds41_q2_unpack_group64(words, sbits, unpacked);

    float lloyd_mse = 0.0f;
    float wmin = g64[0], wmax = g64[0];
    for (unsigned i = 0; i < 64u; i++) {
        float d = g64[i] - unpacked[i];
        lloyd_mse += d * d;
        if (g64[i] < wmin) wmin = g64[i];
        if (g64[i] > wmax) wmax = g64[i];
    }
    float u_step = (wmax - wmin) / 3.0f;
    float uniform_mse = 0.0f;
    for (unsigned i = 0; i < 64u; i++) {
        float q = rintf((g64[i] - wmin) / u_step);
        if (q < 0.0f) q = 0.0f;
        if (q > 3.0f) q = 3.0f;
        float recon = wmin + q * u_step;
        float d = g64[i] - recon;
        uniform_mse += d * d;
    }
    assert(lloyd_mse < uniform_mse);

    float z64[64];
    memset(z64, 0, sizeof(z64));
    z64[3] = NAN;
    z64[17] = INFINITY;
    z64[42] = -INFINITY;
    ds41_q2_pack_group64(z64, words, &sbits);
    assert(sbits == 0u);
    ds41_q2_unpack_group64(words, sbits, unpacked);
    for (unsigned i = 0; i < 64u; i++) assert(unpacked[i] == 0.0f);

    const size_t V = 1024u;
    const size_t K = 256u;
    float *W = malloc(V * K * sizeof(float));
    float *x = malloc(K * sizeof(float));
    uint32_t *codes = calloc(V * (K / 16u), sizeof(uint32_t));
    uint16_t *scales = calloc(V * (K / 64u), sizeof(uint16_t));
    assert(W && x && codes && scales);
    for (size_t i = 0; i < V * K; i++) W[i] = next_gauss() * 0.03f;
    assert(ds41_q2_pack_matrix_f32(W, V, K, codes, scales) == 0);

    for (size_t c = 0; c < K; c++) x[c] = next_gauss();
    for (size_t r = 0; r < 16u; r++) {
        float row_u[256];
        for (size_t g = 0; g < K / 64u; g++) {
            ds41_q2_unpack_group64(
                codes + r * (K / 16u) + g * 4u,
                scales[r * (K / 64u) + g],
                row_u + g * 64u
            );
        }
        float ref_dot = 0.0f;
        for (size_t c = 0; c < K; c++) ref_dot += row_u[c] * x[c];
        float fast_dot = ds41_q2_dot_row_f32(
            x, codes + r * (K / 16u), scales + r * (K / 64u), K
        );
        assert(fabsf(ref_dot - fast_dot) < 1e-4f);
    }

    unsigned exact_hits = 0u;
    for (unsigned q = 0; q < 64u; q++) {
        size_t target_tok = (size_t)(next_u32() % V);
        for (size_t c = 0; c < K; c++) {
            x[c] = 1.35f * W[target_tok * K + c] + next_gauss() * 0.015f;
        }
        float exact_t1 = -INFINITY, exact_t2 = -INFINITY;
        int32_t exact_i1 = -1, exact_i2 = -1;
        for (size_t r = 0; r < V; r++) {
            float dot = 0.0f;
            for (size_t c = 0; c < K; c++) dot += W[r * K + c] * x[c];
            if (ds41_q2_better_cand(dot, (int32_t)r, exact_t1, exact_i1)) {
                exact_t2 = exact_t1; exact_i2 = exact_i1;
                exact_t1 = dot; exact_i1 = (int32_t)r;
            } else if (ds41_q2_better_cand(dot, (int32_t)r, exact_t2, exact_i2)) {
                exact_t2 = dot; exact_i2 = (int32_t)r;
            }
        }
        int32_t q2_i1 = -1, q2_i2 = -1;
        float q2_t1 = -INFINITY, q2_t2 = -INFINITY;
        ds41_q2_screen_and_rescore_host(
            x, codes, scales, W, V, K, 32u, &q2_i1, &q2_t1, &q2_i2, &q2_t2
        );
        if (q2_i1 == exact_i1) {
            exact_hits++;
            assert(memcmp(&q2_t1, &exact_t1, sizeof(float)) == 0);
        }
    }
    assert(exact_hits == 64u);

    int32_t ar_tokens[512];
    int32_t spec_tokens[512];
    int32_t state = 7;
    for (unsigned step = 0; step < 512u; step++) {
        size_t pivot = (size_t)((state * 131 + (int)step * 17) % (int)V);
        for (size_t c = 0; c < K; c++) {
            x[c] = W[pivot * K + c] + 0.005f * sinf((float)(step * 3 + c));
        }
        float best_v = -INFINITY;
        int32_t best_i = -1;
        for (size_t r = 0; r < V; r++) {
            float dot = 0.0f;
            for (size_t c = 0; c < K; c++) dot += W[r * K + c] * x[c];
            if (ds41_q2_better_cand(dot, (int32_t)r, best_v, best_i)) {
                best_v = dot; best_i = (int32_t)r;
            }
        }
        ar_tokens[step] = best_i;
        state = best_i;
    }

    state = 7;
    unsigned pos = 0u;
    while (pos < 512u) {
        int32_t drafts[5];
        int32_t d_state = state;
        for (unsigned k = 0; k < 5u && pos + k < 512u; k++) {
            size_t pivot = (size_t)((d_state * 131 + (int)(pos + k) * 17) % (int)V);
            for (size_t c = 0; c < K; c++) {
                float noise = ((pos + k) % 19u == 0u) ? 0.08f * cosf((float)c) : 0.005f * sinf((float)((pos + k) * 3 + c));
                x[c] = W[pivot * K + c] + noise;
            }
            int32_t d_tok = -1;
            ds41_q2_screen_and_rescore_host(x, codes, scales, W, V, K, 32u, &d_tok, NULL, NULL, NULL);
            drafts[k] = d_tok;
            d_state = d_tok;
        }
        int32_t v_state = state;
        for (unsigned k = 0; k < 5u && pos < 512u; k++) {
            size_t pivot = (size_t)((v_state * 131 + (int)pos * 17) % (int)V);
            for (size_t c = 0; c < K; c++) {
                x[c] = W[pivot * K + c] + 0.005f * sinf((float)(pos * 3 + c));
            }
            float best_v = -INFINITY;
            int32_t t_tok = -1;
            for (size_t r = 0; r < V; r++) {
                float dot = 0.0f;
                for (size_t c = 0; c < K; c++) dot += W[r * K + c] * x[c];
                if (ds41_q2_better_cand(dot, (int32_t)r, best_v, t_tok)) {
                    best_v = dot; t_tok = (int32_t)r;
                }
            }
            spec_tokens[pos++] = t_tok;
            v_state = t_tok;
            if (t_tok != drafts[k]) break;
        }
        state = v_state;
    }
    assert(memcmp(ar_tokens, spec_tokens, sizeof(ar_tokens)) == 0);

    free(W);
    free(x);
    free(codes);
    free(scales);
    printf("OK: _q2_vocab_codec.h C99 Lloyd-Max Q2 + Top-32 rescore + EXACT_512 passed (hits=%u/64)\n",
           exact_hits);
    return 0;
}
"""

_TOP32_MERGE_C_TEST = r"""
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int better_cand(float v, int id, float bv, int bid) {
    return (v > bv) || (v == bv && id >= 0 && (bid < 0 || id < bid));
}

static void insert_sorted_top32(float tv[32], int ti[32], float cv, int ci) {
    if (ci < 0 || !better_cand(cv, ci, tv[31], ti[31])) return;
    int pos = 31;
    while (pos > 0 && better_cand(cv, ci, tv[pos - 1], ti[pos - 1])) {
        tv[pos] = tv[pos - 1];
        ti[pos] = ti[pos - 1];
        pos--;
    }
    tv[pos] = cv;
    ti[pos] = ci;
}

static void host_select_top32_8warp(const float *part_val, const int *part_idx, int S, int out[32]) {
    float pool_v[8][32];
    int pool_i[8][32];
    for (int w = 0; w < 8; w++) {
        for (int l = 0; l < 32; l++) {
            pool_v[w][l] = -INFINITY;
            pool_i[w][l] = -1;
        }
    }
    for (int idx = 0; idx < S; idx++) {
        int w = (idx / 32) % 8;
        int ci = part_idx[idx];
        if (ci >= 0 && ci < 2147483647) {
            insert_sorted_top32(pool_v[w], pool_i[w], part_val[idx], ci);
        }
    }
    float fv[32];
    int fi[32];
    for (int l = 0; l < 32; l++) {
        fv[l] = pool_v[0][l];
        fi[l] = pool_i[0][l];
    }
    for (int w = 1; w < 8; w++) {
        for (int l = 0; l < 32; l++) {
            insert_sorted_top32(fv, fi, pool_v[w][l], pool_i[w][l]);
        }
    }
    for (int l = 0; l < 32; l++) out[l] = fi[l];
}

int main(void) {
    const int sizes[] = {1, 17, 32, 64, 505, 674, 2020};
    uint32_t rng = 0xCAFEBABEu;
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        int S = sizes[si];
        float *vals = malloc((size_t)S * sizeof(float));
        int *idxs = malloc((size_t)S * sizeof(int));
        assert(vals && idxs);
        for (int i = 0; i < S; i++) {
            rng = rng * 1664525u + 1013904223u;
            if (i < 40) {
                vals[i] = 10.0f + (float)((i % 7) * 0.5f);
            } else {
                vals[i] = -5.0f + (float)(rng & 0x3FFu) * 0.01f;
            }
            idxs[i] = i * 64 + (int)(rng & 63u);
        }
        int got[32];
        host_select_top32_8warp(vals, idxs, S, got);

        float ref_v[32];
        int ref_i[32];
        for (int k = 0; k < 32; k++) { ref_v[k] = -INFINITY; ref_i[k] = -1; }
        for (int i = 0; i < S; i++) insert_sorted_top32(ref_v, ref_i, vals[i], idxs[i]);
        for (int k = 0; k < 32; k++) assert(got[k] == ref_i[k]);

        free(vals);
        free(idxs);
    }
    printf("OK: 8-warp exact Top-32 merge verified across 7 partition sizes\n");
    return 0;
}
"""


class Q2VocabScreenTest(unittest.TestCase):
    def _compile_and_run_c99(self, code: str, name: str) -> str:
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        self.assertIsNotNone(cc)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / f"{name}.c"
            exe = Path(tmp) / name
            src.write_text(code, encoding="utf-8")
            comp = subprocess.run(
                [
                    cc,
                    "-O2",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsanitize=address,undefined",
                    f"-I{STRANDS_DIR}",
                    str(src),
                    "-lm",
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            return run.stdout

    def test_c99_q2_lloyd_max_codec_top32_rescore_and_exact_512(self) -> None:
        out = self._compile_and_run_c99(_Q2_CODEC_C_TEST, "test_q2_vocab")
        self.assertIn("EXACT_512 passed", out)

    def test_c99_exact_8warp_top32_merge_no_clustered_misses(self) -> None:
        out = self._compile_and_run_c99(_TOP32_MERGE_C_TEST, "test_top32_merge")
        self.assertIn("8-warp exact Top-32 merge verified", out)

    def test_q2_uma_footprint_bandwidth_cut_and_opt_in_toggle(self) -> None:
        helpers = _load_vocab_pure_helpers()
        self.assertEqual(helpers["DRAFTER_Q2_GROUP"], 64)
        self.assertEqual(helpers["DRAFTER_Q2_RESCORE_TOPK"], 32)

        prev = os.environ.pop("SPARK_DS41_DRAFTER_Q2_SCREEN", None)
        try:
            self.assertFalse(helpers["is_drafter_q2_screen_enabled"]())
            os.environ["SPARK_DS41_DRAFTER_Q2_SCREEN"] = "1"
            self.assertTrue(helpers["is_drafter_q2_screen_enabled"]())
            os.environ["SPARK_DS41_DRAFTER_Q2_SCREEN"] = "0"
            self.assertFalse(helpers["is_drafter_q2_screen_enabled"]())
        finally:
            if prev is None:
                os.environ.pop("SPARK_DS41_DRAFTER_Q2_SCREEN", None)
            else:
                os.environ["SPARK_DS41_DRAFTER_Q2_SCREEN"] = prev

        ds41 = helpers["q2_draft_screen_bytes"](129_280, 5_120)
        self.assertGreater(ds41["packed12_total_bytes"] / ds41["q2_total_bytes"], 5.0)
        self.assertGreater(ds41["bf16_total_bytes"] / ds41["q2_total_bytes"], 7.0)
        self.assertGreater(ds41["saved_vs_mxfp4_bytes"], 150 * (1 << 20))

        ref = helpers["q2_draft_screen_bytes"](262_144, 3_072)
        self.assertGreater(ref["saved_vs_mxfp4_bytes"], 201_000_000)

        strands_mod = _load_module("ds41_q2_strands_mod", STRANDS_DIR / "__init__.py")
        self.assertEqual(strands_mod.q2_vocab_footprint_bytes(129_280, 5_120), ds41)
        cmd = strands_mod.q2_vocab_nvcc_build_command(Path("/tmp/libds41_q2_vocab.so"))
        self.assertIn("-gencode=arch=compute_121a,code=sm_121a", cmd)
        self.assertIn("-Xptxas=-v", cmd)
        self.assertEqual(len(strands_mod.q2_vocab_source_digest()), 24)

    def test_pdl_source_audit_and_native_target_invariants(self) -> None:
        problems = audit_pdl_sass.audit_source_paths([ROOT / "overlay" / "tilelang", STRANDS_DIR])
        self.assertEqual(problems, [])

        vocab_src = VOCAB_PY.read_text(encoding="utf-8")
        self.assertIn("def packed_bf16_to_q2_lloyd_kernel(", vocab_src)
        self.assertIn("def drafter_q2_lloyd_lm_head_kernel(", vocab_src)
        self.assertIn("def drafter_dual_exact_select_top32_kernel(", vocab_src)
        self.assertIn("def drafter_q2_project_base(", vocab_src)
        self.assertIn("vllm_q2_ld_ca_bf162", vocab_src)
        self.assertIn("vllm_drafter_select_top32", vocab_src)

        dspark_src = DSPARK_MODEL_PY.read_text(encoding="utf-8")
        self.assertIn("tilelang_drafter_q2_lm", dspark_src)

        py_compile.compile(str(VOCAB_PY), doraise=True)
        py_compile.compile(str(DSPARK_MODEL_PY), doraise=True)
        py_compile.compile(str(STRANDS_DIR / "__init__.py"), doraise=True)


if __name__ == "__main__":
    unittest.main()
