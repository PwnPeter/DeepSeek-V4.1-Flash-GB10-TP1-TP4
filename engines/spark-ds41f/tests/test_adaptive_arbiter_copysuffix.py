# SPDX-License-Identifier: Apache-2.0
"""Offline tests for CopySuffix verbatim matcher, ThinkBoundaryTracker & 3-signal TP-lockstep arbiter."""

from __future__ import annotations

import ast
import importlib.util
import os
import py_compile
import sys
import time
import unittest
from collections.abc import Callable, Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DRAFT_DEPTH_PY = ROOT / "overlay" / "spec_decode" / "draft_depth.py"
ADAPTIVE_PY = ROOT / "overlay" / "spec_decode" / "adaptive_verification.py"


def _load_draft_depth():
    spec = importlib.util.spec_from_file_location("ds41_draft_depth_arb", DRAFT_DEPTH_PY)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ds41_draft_depth_arb"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_verification_arbiter_cls(dd_mod):
    src = ADAPTIVE_PY.read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ZeroTaxVerificationArbiter"
    )
    ns = {
        "Callable": Callable,
        "Iterable": Iterable,
        "ArbiterConfig": dd_mod.ArbiterConfig,
        "CopySuffixMatcher": dd_mod.CopySuffixMatcher,
        "ThinkBoundaryTracker": dd_mod.ThinkBoundaryTracker,
    }
    exec(compile(ast.Module(body=[cls_node], type_ignores=[]), str(ADAPTIVE_PY), "exec"), ns)
    return ns["ZeroTaxVerificationArbiter"]


class AdaptiveArbiterCopySuffixTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dd = _load_draft_depth()
        self.VerifArbiter = _load_verification_arbiter_cls(self.dd)

    def test_flag_defaults_and_env_overrides(self) -> None:
        p1 = os.environ.pop("SPARK_DS41_ZERO_TAX_ARBITER", None)
        p2 = os.environ.pop("SPARK_DS41_COPY_SUFFIX", None)
        try:
            # CopySuffix is default ON; ZeroTaxArbiter is opt-in (default OFF) in v1.0.0.
            self.assertFalse(self.dd.is_zero_tax_arbiter_enabled())
            self.assertTrue(self.dd.is_copy_suffix_enabled())

            os.environ["SPARK_DS41_ZERO_TAX_ARBITER"] = "1"
            os.environ["SPARK_DS41_COPY_SUFFIX"] = "off"
            self.assertTrue(self.dd.is_zero_tax_arbiter_enabled())
            self.assertFalse(self.dd.is_copy_suffix_enabled())
        finally:
            if p1 is None:
                os.environ.pop("SPARK_DS41_ZERO_TAX_ARBITER", None)
            else:
                os.environ["SPARK_DS41_ZERO_TAX_ARBITER"] = p1
            if p2 is None:
                os.environ.pop("SPARK_DS41_COPY_SUFFIX", None)
            else:
                os.environ["SPARK_DS41_COPY_SUFFIX"] = p2

    def test_think_boundary_tracker_single_alt_and_multitoken(self) -> None:
        spec = self.dd.ThinkTagSpec(open_seq=(10, 20, 30), close_seq=(40, 50))
        tr = self.dd.ThinkBoundaryTracker(spec)
        self.assertFalse(tr.in_think)

        self.assertTrue(tr.observe([1, 2, self.dd.DEFAULT_THINK_OPEN_ID, 3]))
        self.assertTrue(tr.in_think)
        self.assertTrue(tr.observe([4, self.dd.DEFAULT_THINK_CLOSE_ID]))
        self.assertFalse(tr.in_think)

        self.assertTrue(tr.seed_from_prompt([9, self.dd.DEFAULT_ALT_THINK_OPEN_ID, 11]))
        self.assertTrue(tr.in_think)
        self.assertTrue(tr.observe([self.dd.DEFAULT_ALT_THINK_CLOSE_ID]))
        self.assertFalse(tr.in_think)

        self.assertFalse(tr.observe([10, 20]))
        self.assertTrue(tr.observe([30, 99]))
        self.assertTrue(tr.in_think)
        self.assertTrue(tr.observe([40, 50]))
        self.assertFalse(tr.in_think)

    def test_copy_suffix_matcher_o1_longest_match_isolation_and_exact_512(self) -> None:
        m = self.dd.CopySuffixMatcher(min_match=8, max_draft=7, max_window=4096)

        pat8 = [100, 101, 102, 103, 104, 105, 106, 107]
        long_prefix = [50, 51, 52, 53] + pat8
        history = (
            [1, 2, 3]
            + pat8
            + [900, 901, 902, 903, 904, 905, 906]
            + [7, 8, 9]
            + long_prefix
            + [800, 801, 802, 803, 804, 805, 806]
            + [11, 12]
            + long_prefix
        )
        m.append("req-a", history)
        self.assertEqual(m.lookup("req-a"), [800, 801, 802, 803, 804, 805, 806])

        self.assertEqual(m.lookup("req-b"), [])
        m.forget("req-a")
        self.assertEqual(m.lookup("req-a"), [])

        long_hist = [(i * 37) % 10000 for i in range(4000)] + pat8 + [77, 78, 79, 80, 81] + pat8
        m.append("perf", long_hist)
        t0 = time.perf_counter()
        for _ in range(500):
            hit = m.lookup("perf")
        elapsed_us = (time.perf_counter() - t0) * 1e6 / 500.0
        self.assertEqual(hit, [77, 78, 79, 80, 81, 100, 101])
        self.assertEqual(m.lookup("perf", max_draft=5), [77, 78, 79, 80, 81])
        self.assertLess(elapsed_us, 200.0)

        prompt = [1000 + (i % 24) for i in range(128)]
        target_seq = [(prompt[i % 128] if (i % 31 != 0) else 5000 + i) for i in range(512)]
        m2 = self.dd.CopySuffixMatcher(min_match=8, max_draft=7, max_window=4096)
        m2.append("exact512", prompt)
        emitted: list[int] = []
        copy_hits = 0
        pos = 0
        while pos < 512:
            drafts = m2.lookup("exact512", max_draft=min(7, 512 - pos))
            if drafts:
                copy_hits += 1
            else:
                drafts = [-999]
            step_emitted: list[int] = []
            for d in drafts:
                t = target_seq[pos]
                step_emitted.append(t)
                pos += 1
                if d != t or pos >= 512:
                    break
            else:
                if pos < 512:
                    step_emitted.append(target_seq[pos])
                    pos += 1
            emitted.extend(step_emitted)
            m2.append("exact512", step_emitted)
        self.assertEqual(emitted, target_seq)
        self.assertGreater(copy_hits, 20)

    def test_three_signal_arbiter_think_concurrency_ewma_and_copysuffix(self) -> None:
        prev = os.environ.get("SPARK_DS41_ZERO_TAX_ARBITER")
        os.environ["SPARK_DS41_ZERO_TAX_ARBITER"] = "1"
        try:
            dd = self.dd.DraftDepth(most=7)

            motif = [400, 401, 402, 403, 404, 405, 406, 407]
            dd.seed_request("copy_req", motif + [500, 501, 502, 503, 504] + motif)
            plan0 = dd.plan_step(["copy_req"])
            self.assertEqual(plan0["copy_req"].regime, self.dd.DrafterRegime.COPY_SUFFIX)
            self.assertTrue(plan0["copy_req"].skip_gpu_draft)
            self.assertEqual(
                plan0["copy_req"].copy_draft_tokens, (500, 501, 502, 503, 504, 400, 401)
            )
            self.assertEqual(plan0["copy_req"].depth, 7)

            dd.seed_request("think_req", [1, 2, 3])
            dd.observe("think_req", 5)
            dd.observe("think_req", 5)
            self.assertEqual(dd.choose(["think_req"]), 7)
            dd.observe("think_req", 5, emitted_tokens=[10, self.dd.DEFAULT_THINK_OPEN_ID, 11])
            self.assertEqual(dd.choose(["think_req"]), 5)
            plan_think = dd.plan_step(["think_req"])
            self.assertEqual(plan_think["think_req"].regime, self.dd.DrafterRegime.MTP_THINK)
            self.assertEqual(plan_think["think_req"].depth, 3)
            dd.observe("think_req", 5, emitted_tokens=[12, self.dd.DEFAULT_THINK_CLOSE_ID])
            plan_after = dd.plan_step(["think_req"])
            self.assertEqual(plan_after["think_req"].regime, self.dd.DrafterRegime.DSPARK_LONG)
            self.assertEqual(plan_after["think_req"].depth, 7)

            c4_ids = [f"c4_{i}" for i in range(4)]
            plan_c4 = dd.plan_step(c4_ids)
            self.assertTrue(all(d.regime == self.dd.DrafterRegime.CONCURRENT_SCALED for d in plan_c4.values()))
            self.assertTrue(all(d.depth == 4 for d in plan_c4.values()))
            self.assertLessEqual(sum(1 + d.depth for d in plan_c4.values()), self.dd.decode_rows(4, 7))

            c8_ids = [f"c8_{i}" for i in range(8)]
            plan_c8 = dd.plan_step(c8_ids)
            self.assertTrue(all(d.depth == 3 for d in plan_c8.values()))
            self.assertLessEqual(sum(1 + d.depth for d in plan_c8.values()), self.dd.decode_rows(8, 7))

            plan_longctx = dd.plan_step(["lc0", "lc1"], max_ctx_by_req={"lc0": 65536, "lc1": 1024})
            self.assertTrue(all(d.regime == self.dd.DrafterRegime.CONCURRENT_SCALED for d in plan_longctx.values()))
            self.assertTrue(all(d.depth == 3 for d in plan_longctx.values()))

            arb = self.dd.ZeroTaxDrafterArbiter(most=7)
            for _ in range(10):
                arb.observe_round(
                    "prose", accepted=0, offered=5, dt_ms=40.0, used_regime=self.dd.DrafterRegime.DSPARK_SHORT
                )
            d_low = arb.choose_for_request("prose", active_reqs=1, base_depth=5)
            self.assertEqual(d_low.regime, self.dd.DrafterRegime.LOW_YIELD_GUARD)
            self.assertEqual(d_low.depth, 3)

            for _ in range(32):
                arb.observe_round(
                    "prose", accepted=1, offered=3, dt_ms=20.0, used_regime=self.dd.DrafterRegime.LOW_YIELD_GUARD
                )
            d_probe = arb.choose_for_request("prose", active_reqs=1, base_depth=5)
            self.assertEqual(d_probe.regime, self.dd.DrafterRegime.PROBE)
            for _ in range(2):
                arb.observe_round(
                    "prose", accepted=1, offered=5, dt_ms=45.0, used_regime=self.dd.DrafterRegime.PROBE
                )
            self.assertEqual(arb._states["prose"].probe_int, 64)
            self.assertEqual(arb.stats["probe_rollbacks"], 1)

            arb.observe_round("prose", accepted=3, offered=3, dt_ms=20.0, used_regime=self.dd.DrafterRegime.LOW_YIELD_GUARD)
            arb.observe_round("prose", accepted=3, offered=3, dt_ms=20.0, used_regime=self.dd.DrafterRegime.LOW_YIELD_GUARD)
            d_escaped = arb.choose_for_request("prose", active_reqs=1, base_depth=5)
            self.assertEqual(d_escaped.regime, self.dd.DrafterRegime.DSPARK_SHORT)
            self.assertEqual(arb.stats["fast_escapes"], 1)
        finally:
            if prev is None:
                os.environ.pop("SPARK_DS41_ZERO_TAX_ARBITER", None)
            else:
                os.environ["SPARK_DS41_ZERO_TAX_ARBITER"] = prev

    def test_verification_arbiter_tp3_tp4_lockstep_and_zero_tax_c1(self) -> None:
        prev = os.environ.get("SPARK_DS41_ZERO_TAX_ARBITER")
        os.environ["SPARK_DS41_ZERO_TAX_ARBITER"] = "1"
        try:
            for tp_size in (3, 4):
                shared_box = [1.0]

                def make_sync(rank: int):
                    def _sync(val: float) -> float:
                        if rank == 0:
                            shared_box[0] = val
                        return shared_box[0]
                    return _sync

                ranks = [
                    self.VerifArbiter(7, tp_size=tp_size, sync_fn=make_sync(r))
                    for r in range(tp_size)
                ]

                scales_c1 = [
                    a.effective_row_cost_scale(["r0"], num_reqs=1, max_ctx_len=2048)
                    for a in ranks
                ]
                self.assertEqual(scales_c1, [1.0] * tp_size)

                for a in ranks:
                    a.observe_tokens("r0", [self.dd.DEFAULT_THINK_OPEN_ID, 42])
                scales_think = [
                    a.effective_row_cost_scale(["r0"], num_reqs=1, max_ctx_len=2048)
                    for a in ranks
                ]
                self.assertEqual(scales_think, [self.VerifArbiter.THINK_COST_SCALE] * tp_size)

                for a in ranks:
                    a.observe_tokens("r0", [self.dd.DEFAULT_THINK_CLOSE_ID])
                scales_c4 = [
                    a.effective_row_cost_scale(["r0", "r1", "r2", "r3"], num_reqs=4)
                    for a in ranks
                ]
                self.assertEqual(scales_c4, [self.VerifArbiter.CONCURRENT_C4_SCALE] * tp_size)

                for _ in range(10):
                    ranks[0].observe_step(num_reqs=2, emitted_tokens=3, dt_s=0.050, used_tight=False)
                    ranks[0].observe_step(num_reqs=2, emitted_tokens=3, dt_s=0.030, used_tight=True)
                    for r in range(1, tp_size):
                        ranks[r].observe_step(num_reqs=2, emitted_tokens=3, dt_s=0.025, used_tight=False)
                        ranks[r].observe_step(num_reqs=2, emitted_tokens=3, dt_s=0.060, used_tight=True)
                scales_jitter = [
                    a.effective_row_cost_scale(["r0", "r1"], num_reqs=2) for a in ranks
                ]
                self.assertEqual(len(set(scales_jitter)), 1, scales_jitter)

                no_sync_ranks = [self.VerifArbiter(7, tp_size=tp_size, sync_fn=None) for _ in range(tp_size)]
                for r, a in enumerate(no_sync_ranks):
                    a.observe_step(num_reqs=2, emitted_tokens=3, dt_s=0.02 + 0.01 * r, used_tight=True, reproducible=True)
                repro_scales = [
                    a.effective_row_cost_scale(["r0", "r1"], num_reqs=2, reproducible=True)
                    for a in no_sync_ranks
                ]
                self.assertEqual(repro_scales, [1.0] * tp_size)
        finally:
            if prev is None:
                os.environ.pop("SPARK_DS41_ZERO_TAX_ARBITER", None)
            else:
                os.environ["SPARK_DS41_ZERO_TAX_ARBITER"] = prev

        py_compile.compile(str(DRAFT_DEPTH_PY), doraise=True)
        py_compile.compile(str(ADAPTIVE_PY), doraise=True)


if __name__ == "__main__":
    unittest.main()
