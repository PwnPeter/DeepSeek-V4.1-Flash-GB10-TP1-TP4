"""Offline CPU-only unit tests for CUDA 13.5 / sparknet 0.9.4 / net-sircl compatibility shims."""

from __future__ import annotations

import ast
import os
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PATCH_DIR = ROOT / "patches" / "spark-ds41f-cu135"
VLLM_PATCH = PATCH_DIR / "0002-vllm-pynccl-uint32-uint64-and-oneshot-disable.patch"
SPARKNET_PATCH = PATCH_DIR / "0001-sparknet-floor-direct-mesh-timeout.patch"
ENGRAM_PY = PATCH_DIR / "spark_ds41" / "model" / "engram.py"


class Cu135CompatibilityShimsTest(unittest.TestCase):
    def test_vllm_patch_adds_uint32_uint64_and_oneshot_disable(self) -> None:
        patch = VLLM_PATCH.read_text(encoding="utf-8")
        self.assertIn("+            torch.uint32: cls.ncclUint32,", patch)
        self.assertIn("+            torch.uint64: cls.ncclUint64,", patch)
        self.assertIn("+def _sparknet_oneshot_disabled() -> bool:", patch)
        self.assertIn("+    if _sparknet_oneshot_disabled():", patch)
        self.assertIn("+            and not _sparknet_oneshot_disabled()", patch)

        fn_lines = []
        capturing = False
        for line in patch.splitlines():
            if line.startswith("+def _sparknet_oneshot_disabled() -> bool:"):
                capturing = True
            if capturing:
                if line.startswith("+"):
                    body = line[1:]
                    if body.startswith("def _roce_only_requested"):
                        break
                    fn_lines.append(body)
                else:
                    break
        ns: dict = {"os": os}
        exec("\n".join(fn_lines), ns)
        fn = ns["_sparknet_oneshot_disabled"]
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(fn())
        for key in ("SPARKNET_DISABLE_ONESHOT", "EXP_DISABLE_SPARKNET_ONESHOT"):
            for truthy in ("1", "true", "TRUE", "yes", "on", " On "):
                with mock.patch.dict(os.environ, {key: truthy}, clear=True):
                    self.assertTrue(fn(), f"{key}={truthy!r} must disable oneshot")
            for falsy in ("0", "false", "no", "off", ""):
                with mock.patch.dict(os.environ, {key: falsy}, clear=True):
                    self.assertFalse(fn(), f"{key}={falsy!r} must keep oneshot enabled")

    def test_sparknet_patch_floors_direct_mesh_timeout(self) -> None:
        patch = SPARKNET_PATCH.read_text(encoding="utf-8")
        self.assertIn("+DEFAULT_MESH_TIMEOUT_FLOOR_MS = 120_000", patch)
        self.assertIn(" def _resolve_mesh_timeout_ms(timeout_ms: int | None) -> int:", patch)
        self.assertIn("+    return max(_checked_timeout_ms(timeout_ms), env_floor)", patch)

        def _checked_timeout_ms(value: int) -> int:
            value = int(value)
            if not 1 <= value <= (2**31 - 1) // 1000:
                raise ValueError(f"invalid timeout {value}")
            return value

        def _env_int(*names: str, default: int) -> int:
            for name in names:
                raw = os.environ.get(name, "").strip()
                if raw:
                    return int(raw)
            return default

        fn_lines = []
        capturing = False
        for line in patch.splitlines():
            if line.startswith("+DEFAULT_MESH_TIMEOUT_FLOOR_MS ="):
                capturing = True
            if capturing:
                if line.startswith(" class DirectMesh:"):
                    break
                if line.startswith("-"):
                    continue
                if line.startswith(("+", " ")):
                    fn_lines.append(line[1:])
                else:
                    break
        ns: dict = {
            "ENV_TIMEOUT_MS": ("SPARKNET_ROCE_TIMEOUT_MS",),
            "_checked_timeout_ms": _checked_timeout_ms,
            "_env_int": _env_int,
        }
        exec("\n".join(fn_lines), ns)
        resolve = ns["_resolve_mesh_timeout_ms"]

        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve(None), 120_000)
            self.assertEqual(resolve(10_000), 120_000)
            self.assertEqual(resolve(180_000), 180_000)
        with mock.patch.dict(os.environ, {"SPARKNET_ROCE_TIMEOUT_MS": "60000"}, clear=True):
            self.assertEqual(resolve(None), 60_000)
            self.assertEqual(resolve(15_000), 60_000)
            self.assertEqual(resolve(90_000), 90_000)
        with mock.patch.dict(os.environ, {"SPARKNET_ROCE_TIMEOUT_MS": "1000"}, clear=True):
            self.assertEqual(resolve(1000), 1000)
        with self.assertRaises(ValueError):
            resolve(0)

    def test_engram_safe_tp_all_gather_shim_preserves_uint32_and_uint64_bits(self) -> None:
        src = ENGRAM_PY.read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn_node = next(
            (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_safe_tp_all_gather"),
            None,
        )
        self.assertIsNotNone(fn_node, "_safe_tp_all_gather missing from spark_ds41/model/engram.py")
        self.assertIn("all_w = _safe_tp_all_gather(w_me.unsqueeze(0), dim=0)", src)
        self.assertIn("all_sf = _safe_tp_all_gather(sf_me.unsqueeze(0), dim=0)", src)

        class _FakeTorch:
            uint32 = "uint32"
            int32 = "int32"
            uint64 = "uint64"
            int64 = "int64"
            bfloat16 = "bfloat16"

            class Tensor:
                def __init__(self, data, dtype):
                    self.data = data
                    self.dtype = dtype

                def view(self, dtype):
                    return _FakeTorch.Tensor(self.data, dtype)

        seen_dtypes: list[str] = []

        def fake_all_gather(tensor, dim=-1):
            seen_dtypes.append(tensor.dtype)
            self.assertNotIn(tensor.dtype, (_FakeTorch.uint32, _FakeTorch.uint64))
            return _FakeTorch.Tensor((tensor.data, dim), tensor.dtype)

        ns: dict = {
            "torch": _FakeTorch,
            "tensor_model_parallel_all_gather": fake_all_gather,
        }
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(ENGRAM_PY), "exec"), ns)
        safe_ag = ns["_safe_tp_all_gather"]

        out_u32 = safe_ag(_FakeTorch.Tensor([0xDEADBEEF], _FakeTorch.uint32), dim=0)
        self.assertEqual(out_u32.dtype, _FakeTorch.uint32)
        self.assertEqual(out_u32.data, ([0xDEADBEEF], 0))

        out_u64 = safe_ag(_FakeTorch.Tensor([0xCAFEBABEDEADBEEF], _FakeTorch.uint64), dim=0)
        self.assertEqual(out_u64.dtype, _FakeTorch.uint64)
        self.assertEqual(out_u64.data, ([0xCAFEBABEDEADBEEF], 0))

        out_bf16 = safe_ag(_FakeTorch.Tensor([1.5], _FakeTorch.bfloat16), dim=-1)
        self.assertEqual(out_bf16.dtype, _FakeTorch.bfloat16)
        self.assertEqual(seen_dtypes, ["int32", "int64", "bfloat16"])


if __name__ == "__main__":
    unittest.main()
