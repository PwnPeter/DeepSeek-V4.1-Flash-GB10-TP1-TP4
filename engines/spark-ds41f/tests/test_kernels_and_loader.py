# SPDX-License-Identifier: Apache-2.0
"""Offline tests for SM 12.1a Strands codec, PDL/spill auditor, ragged depth & O_DIRECT loader."""

from __future__ import annotations

import ast
import importlib.util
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
DIRECT_IO_DIR = ROOT / "overlay" / "direct_io"
TILELANG_DIR = ROOT / "overlay" / "tilelang"
ADAPTIVE_PY = ROOT / "overlay" / "spec_decode" / "adaptive_verification.py"
DRAFT_DEPTH_PY = ROOT / "overlay" / "spec_decode" / "draft_depth.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_STRANDS_C_TEST = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "_strands_codec.h"

static uint8_t make_e4m3(uint8_t sign, uint8_t exp, uint8_t mant) {
    return (uint8_t)(((sign & 1u) << 7) | ((exp & 0xFu) << 3) | (mant & 0x7u));
}

static void verify_tile_roundtrip(const uint8_t src[256], uint8_t expected_mode) {
    uint8_t packed[256];
    uint8_t restored[256];
    ds41_strand_tile_meta_t meta;
    memset(&meta, 0, sizeof(meta));
    uint32_t nbytes = ds41_strand_pack_tile(src, packed, &meta);
    assert(meta.mode == expected_mode);
    assert(nbytes == ds41_strand_mode_bytes(expected_mode));
    assert((nbytes & 15u) == 0u);
    ds41_strand_unpack_tile(packed, &meta, restored);
    assert(memcmp(src, restored, 256u) == 0);
}

int main(void) {
    uint8_t all256[256];
    for (unsigned i = 0; i < 256u; i++) all256[i] = (uint8_t)i;
    verify_tile_roundtrip(all256, DS41_STRAND_RAW);

    uint8_t t2[256];
    for (unsigned i = 0; i < 256u; i++) {
        uint8_t sign = (uint8_t)(i & 1u);
        uint8_t exps[4] = {0u, 6u, 7u, 8u};
        uint8_t exp = exps[(i >> 1) & 3u];
        uint8_t mant = (uint8_t)((i >> 3) & 7u);
        t2[i] = make_e4m3(sign, exp, mant);
    }
    verify_tile_roundtrip(t2, DS41_STRAND_2B);

    uint8_t t3[256];
    for (unsigned i = 0; i < 256u; i++) {
        uint8_t sign = (uint8_t)((i >> 2) & 1u);
        uint8_t exp = (i % 8u == 0u) ? 0u : (uint8_t)(4u + (i % 7u));
        uint8_t mant = (uint8_t)(i & 7u);
        t3[i] = make_e4m3(sign, exp, mant);
    }
    verify_tile_roundtrip(t3, DS41_STRAND_3B);

    const size_t rows = 4, cols = 512;
    uint8_t *mat = malloc(rows * cols);
    uint8_t *payload = malloc(rows * cols);
    uint8_t *out = malloc(rows * cols);
    ds41_strand_tile_meta_t *meta = calloc(rows * (cols / 256u), sizeof(*meta));
    assert(mat && payload && out && meta);
    for (size_t t = 0; t < rows * (cols / 256u); t++) {
        const uint8_t *src = (t % 3 == 0) ? t2 : ((t % 3 == 1) ? t3 : all256);
        memcpy(mat + t * 256u, src, 256u);
    }
    size_t packed_bytes = ds41_strand_pack_matrix(mat, rows, cols, payload, meta);
    assert(packed_bytes < rows * cols);
    assert((packed_bytes & 15u) == 0u);
    ds41_strand_unpack_matrix(payload, meta, rows, cols, out);
    assert(memcmp(mat, out, rows * cols) == 0);

    free(mat);
    free(payload);
    free(out);
    free(meta);
    printf("OK: _strands_codec.h C99 lossless FP8 round-trip passed (%zu / %zu B)\n",
           packed_bytes, rows * cols);
    return 0;
}
"""


class KernelsAndLoaderTest(unittest.TestCase):
    def test_pdl_source_audit_clean_across_tilelang_and_strands(self) -> None:
        problems = audit_pdl_sass.audit_source_paths([TILELANG_DIR, STRANDS_DIR])
        self.assertEqual(problems, [])

    def test_pdl_and_ptxas_auditor_catches_real_hazards(self) -> None:
        bad_src = "pdl.chain()\nconst float v = __ldg(part_val + idx);\n"
        probs = audit_pdl_sass.audit_source_text(bad_src, "synthetic.py")
        self.assertEqual(len(probs), 1)
        self.assertIn("part_val", probs[0])

        safe_src = "pdl.chain()\nconst int s = __ldg(row_offsets + col);\n"
        self.assertEqual(audit_pdl_sass.audit_source_text(safe_src, "safe.py"), [])

        bad_sass = (
            "Function : my_pdl_kernel\n"
            "/*0010*/ LDG.E.CONSTANT R4, [R2.64] ;\n"
            "/*0020*/ GRIDDEPCONTROL.WAIT ;\n"
        )
        self.assertEqual(len(audit_pdl_sass.audit_sass_text(bad_sass)), 1)

        good_sass = (
            "Function : my_pdl_kernel\n"
            "/*0010*/ GRIDDEPCONTROL.WAIT ;\n"
            "/*0020*/ LDG.E.CONSTANT R4, [R2.64] ;\n"
        )
        self.assertEqual(audit_pdl_sass.audit_sass_text(good_sass), [])

        ptxas_log = (
            "ptxas info : Compiling entry function 'ds41_strands_gemv'\n"
            "ptxas info : 0 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
            "ptxas info : Compiling entry function 'ncclDevKernel_AllReduce'\n"
            "ptxas info : 0 bytes stack frame, 64 bytes spill stores, 64 bytes spill loads\n"
        )
        spill_probs = audit_pdl_sass.audit_ptxas_log(ptxas_log)
        self.assertEqual(len(spill_probs), 1)
        self.assertIn("ds41_strands_gemv", spill_probs[0])

    def test_c99_strands_codec_bit_exact_roundtrip_and_calibration_gate(self) -> None:
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        self.assertIsNotNone(cc)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "test_strands.c"
            exe = Path(tmp) / "test_strands"
            src.write_text(_STRANDS_C_TEST, encoding="utf-8")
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
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertIn("OK: _strands_codec.h C99 lossless FP8 round-trip passed", run.stdout)

        strands_mod = _load_module("ds41_strands_mod", STRANDS_DIR / "__init__.py")
        cmd = strands_mod.nvcc_build_command(Path("/tmp/libds41_strands.so"))
        self.assertIn("-gencode=arch=compute_121a,code=sm_121a", cmd)
        self.assertIn("-Xptxas=-v", cmd)

        ok = strands_mod.evaluate_calibration(
            (5120, 2048),
            4,
            [100.0, 100.5, 99.8, 100.2, 100.1],
            [92.0, 92.2, 91.9, 92.1, 92.3],
            compression_ratio=0.81,
            max_ulp_diff=0,
            distinct_weight_bytes=64 * (1 << 20),
        )
        self.assertTrue(ok.enabled)
        self.assertFalse(
            strands_mod.evaluate_calibration(
                (5120, 2048), 32, [100.0] * 5, [80.0] * 5,
                compression_ratio=0.8, max_ulp_diff=0, distinct_weight_bytes=64 << 20
            ).enabled
        )
        self.assertFalse(
            strands_mod.evaluate_calibration(
                (5120, 2048), 4, [100.0] * 5, [80.0] * 5,
                compression_ratio=0.8, max_ulp_diff=1, distinct_weight_bytes=64 << 20
            ).enabled
        )
        self.assertFalse(
            strands_mod.evaluate_calibration(
                (5120, 2048), 4, [100.0] * 5, [80.0] * 5,
                compression_ratio=0.8, max_ulp_diff=0, distinct_weight_bytes=16 << 20
            ).enabled
        )

    def test_ragged_draft_depth_respects_decode_rows_budget(self) -> None:
        dd_mod = _load_module("ds41_draft_depth", DRAFT_DEPTH_PY)
        dd = dd_mod.DraftDepth(most=7)
        dd.observe("code", 5)
        dd.observe("code", 5)
        dd.observe("prose", 2)

        d2 = dd.choose_per_request(["code", "prose"])
        self.assertEqual(d2, {"code": 7, "prose": 5})
        self.assertLessEqual(sum(1 + v for v in d2.values()), dd_mod.decode_rows(2, 7))

        d4 = dd.choose_per_request(
            ["code", "p1", "p2", "p3"],
            min_depth_by_req={"p1": 4, "p2": 4, "p3": 4},
        )
        self.assertEqual(d4["code"], 7)
        self.assertEqual((d4["p1"], d4["p2"], d4["p3"]), (4, 4, 4))
        self.assertLessEqual(sum(1 + v for v in d4.values()), dd_mod.decode_rows(4, 7))

    def test_online_step_cost_model_uniform_concurrency_and_ssd_penalty(self) -> None:
        src = ADAPTIVE_PY.read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "OnlineStepCostModel"
        )
        ns = {
            "_ONLINE_COST_DECAY": 0.90,
            "_ONLINE_COST_MIN_RC": 0.01,
            "_ONLINE_COST_MAX_RC": 0.60,
        }
        exec(compile(ast.Module(body=[cls_node], type_ignores=[]), str(ADAPTIVE_PY), "exec"), ns)
        OnlineStepCostModel = ns["OnlineStepCostModel"]

        model = OnlineStepCostModel(0.05)
        t = 10.0
        for step_rows in (16, 24, 16, 24, 16, 24):
            model.observe(now_s=t, num_reqs=4, rows=step_rows, pure_decode=True)
            t += 0.10 + 0.005 * step_rows
        rc_c4_clean = model.row_cost(4)

        model.observe(now_s=t + 0.90, num_reqs=1, rows=6, pure_decode=True)
        self.assertAlmostEqual(model.row_cost(4), rc_c4_clean, places=9)

        t2 = 50.0
        for step_rows in (6, 8, 6, 8, 6, 8):
            model.observe(
                now_s=t2,
                num_reqs=2,
                rows=step_rows,
                pure_decode=True,
                ssd_miss_cost_per_row=0.12,
            )
            t2 += 0.10 + 0.005 * step_rows
        self.assertGreater(model.row_cost(2), rc_c4_clean + 0.03)
        model.reset_bucket(2)
        self.assertAlmostEqual(model.row_cost(2), 0.05, places=9)

    def test_direct_io_bounce_ring_and_overlay_python_syntax(self) -> None:
        bounce = (DIRECT_IO_DIR / "_bounce.c").read_text(encoding="utf-8")
        batch = (DIRECT_IO_DIR / "_batch.c").read_text(encoding="utf-8")
        ckpt = (DIRECT_IO_DIR / "_checkpoint.py").read_text(encoding="utf-8")
        loader = (DIRECT_IO_DIR / "direct_loader.py").read_text(encoding="utf-8")

        self.assertIn("#define BOUNCE_SLOTS 32", bounce)
        self.assertIn("IORING_SETUP_SINGLE_ISSUER", bounce)
        self.assertIn("io_uring_for_each_cqe", bounce)
        self.assertIn("io_uring_cq_advance", bounce)
        self.assertIn("workers > BOUNCE_SLOTS", batch)
        self.assertIn("def __init__(self, device=0, io_threads=16):", ckpt)
        self.assertIn("probe_bytes = min(size, 65536)", ckpt)
        self.assertIn('options.pop("io_threads", 16)', loader)

        for py_file in sorted((ROOT / "overlay").rglob("*.py")):
            py_compile.compile(str(py_file), doraise=True)
        for py_file in (
            ROOT / "csrc" / "strands" / "__init__.py",
            ROOT / "scripts" / "audit_pdl_sass.py",
            ROOT / "scripts" / "bench.py",
        ):
            py_compile.compile(str(py_file), doraise=True)


if __name__ == "__main__":
    unittest.main()
