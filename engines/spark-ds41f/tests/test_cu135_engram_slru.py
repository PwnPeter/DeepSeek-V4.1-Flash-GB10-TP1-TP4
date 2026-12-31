"""Verify the CUDA 13.5 spark_ds41 engram_rows patch retains 8-way SLRU defaults and telemetry."""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGRAM_DIR = ROOT / "patches" / "spark-ds41f-cu135" / "spark_ds41" / "engram_rows"


class Cu135EngramSLRUTest(unittest.TestCase):
    def test_cu135_engram_rows_defines_8way_slru_and_telemetry(self) -> None:
        hdr = (ENGRAM_DIR / "_row_plan.h").read_text(encoding="utf-8")
        rows = (ENGRAM_DIR / "rows.py").read_text(encoding="utf-8")
        reader = (ENGRAM_DIR / "_reader.c").read_text(encoding="utf-8")
        self.assertIn("#define PLE_CACHE_WAYS 8u", hdr)
        self.assertIn("#define PLE_CACHE_PROBATION_WAYS 2u", hdr)
        self.assertIn("DEFAULT_CACHE_ROWS = 65536", rows)
        self.assertIn("cache_protected_hits", reader)
        self.assertIn("cache_prefill_evictions_blocked", reader)
        self.assertIn("metadata_warm_reads", reader)


if __name__ == "__main__":
    unittest.main()
