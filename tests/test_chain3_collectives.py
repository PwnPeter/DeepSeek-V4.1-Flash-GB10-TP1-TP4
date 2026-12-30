# SPDX-License-Identifier: Apache-2.0
"""Offline tests for TP3 2-cable open-chain hub-relay collectives & packed MXFP8 wire codec."""

from __future__ import annotations

import ast
import os
import py_compile
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STRANDS_DIR = ROOT / "csrc" / "strands"
COLLECTIVES_PY = ROOT / "overlay" / "tilelang" / "collectives.py"
SP_PREFILL_PY = ROOT / "overlay" / "sp_prefill.py"
ENGRAM_PY = ROOT / "overlay" / "common" / "engram.py"
PYNCCL_PY = ROOT / "overlay" / "distributed" / "pynccl_wrapper.py"
CUDA_COMM_PY = ROOT / "overlay" / "distributed" / "cuda_communicator.py"

_CHAIN3_WIRE_C_TEST = r"""
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "_chain3_mxfp8_wire.h"

int main(void) {
    const size_t K = 5120u;
    assert(ds41_chain3_bf16_row_bytes(K) == 10240u);
    assert(ds41_chain3_wire_row_bytes(K) == 5280u);
    assert((ds41_chain3_wire_row_bytes(K) & 15u) == 0u);
    double pct = ds41_chain3_wire_savings_pct(K);
    assert(pct > 48.4 && pct < 48.5);

    const size_t rows = 17u;
    const size_t sf_cols = K / 32u;
    const size_t wire_stride = ds41_chain3_wire_row_bytes(K);
    uint8_t *vals = malloc(rows * K);
    uint8_t *sfs  = malloc(rows * sf_cols);
    uint8_t *wire = malloc(rows * wire_stride);
    uint8_t *vals_out = calloc(rows * K, 1u);
    uint8_t *sfs_out  = calloc(rows * sf_cols, 1u);
    assert(vals && sfs && wire && vals_out && sfs_out);
    for (size_t i = 0; i < rows * K; i++) vals[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
    for (size_t i = 0; i < rows * sf_cols; i++) sfs[i] = (uint8_t)((i * 31u + 7u) & 0xFEu);

    assert(ds41_chain3_pack_mxfp8_rows(vals, sfs, rows, K, wire) == 0);
    assert(ds41_chain3_unpack_mxfp8_rows(wire, rows, K, vals_out, sfs_out) == 0);
    assert(memcmp(vals, vals_out, rows * K) == 0);
    assert(memcmp(sfs, sfs_out, rows * sf_cols) == 0);

    const size_t K2 = 256u;
    const size_t R2 = 4u;
    uint16_t *bf_in  = malloc(R2 * K2 * sizeof(uint16_t));
    uint8_t  *w2     = malloc(R2 * ds41_chain3_wire_row_bytes(K2));
    uint16_t *bf_out = calloc(R2 * K2, sizeof(uint16_t));
    assert(bf_in && w2 && bf_out);

    for (size_t r = 0; r < R2; r++) {
        for (size_t c = 0; c < K2; c++) {
            float v = (r == 0) ? 0.0f : sinf((float)(r * 13 + c) * 0.17f) * 3.5f;
            bf_in[r * K2 + c] = ds41_chain3_f32_to_bf16_rn(v);
        }
    }
    bf_in[3] = 0x7FC0u;
    bf_in[7] = 0x7F80u;
    assert(ds41_chain3_bf16_to_wire_mxfp8(bf_in, R2, K2, w2) == 0);
    assert(ds41_chain3_wire_mxfp8_to_bf16(w2, R2, K2, bf_out) == 0);
    for (size_t c = 0; c < K2; c++) {
        float y = ds41_chain3_bf16_to_f32(bf_out[c]);
        assert(isfinite(y) && y == 0.0f);
    }
    double err_sq = 0.0, ref_sq = 0.0;
    for (size_t r = 1; r < R2; r++) {
        for (size_t c = 0; c < K2; c++) {
            float a = ds41_chain3_bf16_to_f32(bf_in[r * K2 + c]);
            float b = ds41_chain3_bf16_to_f32(bf_out[r * K2 + c]);
            assert(isfinite(b));
            double d = (double)(a - b);
            err_sq += d * d;
            ref_sq += (double)a * (double)a;
        }
    }
    double rel_rmse = sqrt(err_sq / ref_sq);
    assert(rel_rmse < 0.04);

    assert(ds41_chain3_ue8m0_to_f32(0u) == 5.8774717541114375e-39f);
    assert(ds41_chain3_ue8m0_to_f32(127u) == 1.0f);

    free(vals); free(sfs); free(wire); free(vals_out); free(sfs_out);
    free(bf_in); free(w2); free(bf_out);
    printf("OK: _chain3_mxfp8_wire.h C99 packed wire codec passed (-%.2f%% wire bytes, rel_rmse=%.4f)\n",
           pct, rel_rmse);
    return 0;
}
"""


class _FakeTensor:
    is_cuda = False

    def __init__(self, data: list[float]) -> None:
        self.data = list(data)

    def numel(self) -> int:
        return len(self.data)

    def copy_from(self, other: "_FakeTensor") -> None:
        assert len(self.data) == len(other.data)
        self.data[:] = other.data


class _FakeEvent:
    def __init__(self) -> None:
        self.recorded = False

    def record(self, _stream=None) -> None:
        self.recorded = True


class _Chain3FabricComm:
    def __init__(self, rank: int, pending_ops: list[tuple[str, int, int, _FakeTensor]]) -> None:
        self.rank = rank
        self._ops = pending_ops

    def group_start(self) -> None:
        self._ops.append(("group_start", self.rank, -1, _FakeTensor([])))

    def group_end(self) -> None:
        self._ops.append(("group_end", self.rank, -1, _FakeTensor([])))

    def send(self, tensor: _FakeTensor, peer: int) -> None:
        if abs(self.rank - peer) != 1:
            raise AssertionError(
                f"ILLEGAL direct non-neighbor send {self.rank} -> {peer} on 2-cable chain3!"
            )
        self._ops.append(("send", self.rank, peer, tensor))

    def recv(self, tensor: _FakeTensor, peer: int) -> None:
        if abs(self.rank - peer) != 1:
            raise AssertionError(
                f"ILLEGAL direct non-neighbor recv {self.rank} <- {peer} on 2-cable chain3!"
            )
        self._ops.append(("recv", self.rank, peer, tensor))


def _load_chain3_collective_helpers() -> dict[str, Any]:
    src = COLLECTIVES_PY.read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted = {
        "_CHAIN3_RELAY_CACHE",
        "chain3_relay",
        "chain3_packed_mxfp8_enabled",
        "_chain3_relay_buf",
        "exchange_many_into_chain3",
        "exchange_into_chain3",
        "_send",
        "_recv",
    }
    body = []
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted:
            body.append(node)
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets):
                body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            body.append(node)

    class _TorchStub:
        Tensor = _FakeTensor

        class cuda:
            Event = _FakeEvent
            Stream = object

        @staticmethod
        def empty_like(t: _FakeTensor) -> _FakeTensor:
            return _FakeTensor([0.0] * len(t.data))

    ns: dict[str, Any] = {"os": os, "torch": _TorchStub}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(COLLECTIVES_PY), "exec"), ns)
    return ns


def _load_sp_wire_stats_fn():
    src = SP_PREFILL_PY.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "chain3_packed_mxfp8_wire_stats"
    )
    ns: dict[str, Any] = {}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(SP_PREFILL_PY), "exec"), ns)
    return ns["chain3_packed_mxfp8_wire_stats"]


class Chain3CollectivesTest(unittest.TestCase):
    def test_c99_chain3_packed_mxfp8_wire_codec_asan_ubsan(self) -> None:
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        self.assertIsNotNone(cc)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "test_chain3_wire.c"
            exe = Path(tmp) / "test_chain3_wire"
            src.write_text(_CHAIN3_WIRE_C_TEST, encoding="utf-8")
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
            self.assertIn("-48.44% wire bytes", run.stdout)

        stats_fn = _load_sp_wire_stats_fn()
        st = stats_fn(1024, 5120)
        self.assertEqual(st["bf16_bytes"], 1024 * 10240)
        self.assertEqual(st["packed_mxfp8_bytes"], 1024 * 5280)
        self.assertAlmostEqual(st["savings_pct"], 48.4375, places=4)

    def test_chain3_2phase_hub_relay_zero_direct_0_2_and_exact_rank_order(self) -> None:
        helpers = _load_chain3_collective_helpers()

        prev_t = os.environ.pop("SPARK_DEPLOYMENT_TRANSPORT", None)
        prev_r = os.environ.pop("SPARK_DS41_CHAIN3_RELAY", None)
        prev_p = os.environ.pop("SPARK_DS41_CHAIN3_PACKED_MXFP8", None)
        try:
            os.environ["SPARK_DEPLOYMENT_TRANSPORT"] = "oneshot-ring4"
            self.assertFalse(helpers["chain3_relay"]())
            self.assertFalse(helpers["chain3_packed_mxfp8_enabled"]())

            os.environ["SPARK_DEPLOYMENT_TRANSPORT"] = "nccl-sircl-chain"
            self.assertTrue(helpers["chain3_relay"]())
            self.assertTrue(helpers["chain3_packed_mxfp8_enabled"]())

            os.environ["SPARK_DS41_CHAIN3_PACKED_MXFP8"] = "0"
            self.assertFalse(helpers["chain3_packed_mxfp8_enabled"]())

            os.environ["SPARK_DS41_CHAIN3_RELAY"] = "0"
            self.assertFalse(helpers["chain3_relay"]())
        finally:
            for k, v in (
                ("SPARK_DEPLOYMENT_TRANSPORT", prev_t),
                ("SPARK_DS41_CHAIN3_RELAY", prev_r),
                ("SPARK_DS41_CHAIN3_PACKED_MXFP8", prev_p),
            ):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        chunks_by_rank = [
            [_FakeTensor([float(r * 100 + dst * 10 + i) for i in range(4)]) for dst in range(3)]
            for r in range(3)
        ]
        parts_by_rank = [[_FakeTensor([0.0] * 4) for _ in range(3)] for _ in range(3)]
        ops_by_rank: list[list[tuple[str, int, int, _FakeTensor]]] = [[], [], []]
        events = [_FakeEvent() for _ in range(3)]

        for r in range(3):
            comm = _Chain3FabricComm(r, ops_by_rank[r])
            helpers["exchange_into_chain3"](
                comm, chunks_by_rank[r], parts_by_rank[r], r, 3, phase1_event=events[r]
            )
            self.assertTrue(events[r].recorded)

        def split_groups(ops):
            groups, cur = [], []
            for item in ops:
                if item[0] == "group_start":
                    cur = []
                elif item[0] == "group_end":
                    groups.append(cur)
                else:
                    cur.append(item)
            return groups

        per_rank_groups = [split_groups(ops) for ops in ops_by_rank]
        self.assertEqual([len(g) for g in per_rank_groups], [2, 2, 2])

        for phase in (0, 1):
            queues: dict[tuple[int, int], list[_FakeTensor]] = {}
            recvs: list[tuple[int, int, _FakeTensor]] = []
            for r in range(3):
                for kind, me, peer, tensor in per_rank_groups[r][phase]:
                    if kind == "send":
                        queues.setdefault((me, peer), []).append(tensor)
                    elif kind == "recv":
                        recvs.append((peer, me, tensor))
            for src, dst, dst_tensor in recvs:
                q = queues.get((src, dst), [])
                self.assertTrue(q, f"phase {phase}: unmatched recv {dst} <- {src}")
                dst_tensor.copy_from(q.pop(0))
            self.assertTrue(all(len(q) == 0 for q in queues.values()))
            if phase == 0:
                self.assertEqual(parts_by_rank[1][0].data, chunks_by_rank[0][1].data)
                self.assertEqual(parts_by_rank[1][2].data, chunks_by_rank[2][1].data)
                self.assertEqual(parts_by_rank[0][1].data, chunks_by_rank[1][0].data)
                self.assertEqual(parts_by_rank[2][1].data, chunks_by_rank[1][2].data)

        for r in range(3):
            for src in range(3):
                if src == r:
                    continue
                self.assertEqual(
                    parts_by_rank[r][src].data,
                    chunks_by_rank[src][r].data,
                    f"rank {r} missing chunk from {src}",
                )

    def test_net_sircl_overlay_hooks_and_syntax(self) -> None:
        self.assertIn("ncclUint32", PYNCCL_PY.read_text(encoding="utf-8"))
        self.assertIn("ncclUint64", PYNCCL_PY.read_text(encoding="utf-8"))
        self.assertIn("SPARKNET_DISABLE_ONESHOT", CUDA_COMM_PY.read_text(encoding="utf-8"))
        self.assertIn("_safe_tp_all_gather", ENGRAM_PY.read_text(encoding="utf-8"))
        self.assertIn("_pack_mxfp8_wire_slab", SP_PREFILL_PY.read_text(encoding="utf-8"))

        for path in (COLLECTIVES_PY, SP_PREFILL_PY, ENGRAM_PY, PYNCCL_PY, CUDA_COMM_PY):
            py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    unittest.main()
