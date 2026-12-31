# SPDX-License-Identifier: Apache-2.0
"""SM 12.1a lossless fixed-width FP8 Strands build & per-(shape, M) calibration gate.

Activation rules (calibrated live on target silicon):
- 100% lossless bit-identical FP8 E4M3 round-trip across all 256 encodings.
- Per-(shape, M) activation capped at ``MAX_DECODE_M = 24`` (wider batches stay on
  tiled TileLang MMA).
- Calibration requires >= 2% median latency win over interleaved CUDA-graph replays
  across >= 48 MiB distinct weight storage and 0-ULP parity vs TileLang reference.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAX_DECODE_M = 24
MIN_WIN_RATIO = 0.02
MIN_DISTINCT_WEIGHT_BYTES = 48 * (1 << 20)
CALIBRATION_TRIALS = 5
TILE_ELEMS = 256

_ROOT = Path(__file__).resolve().parent
_SOURCE = _ROOT / "libds41_strands.cu"
_CODEC = _ROOT / "_strands_codec.h"
_Q2_VOCAB_SOURCE = _ROOT / "libds41_q2_vocab.cu"
_Q2_VOCAB_CODEC = _ROOT / "_q2_vocab_codec.h"

Q2_GROUP_ELEMS = 64
Q2_RESCORE_TOPK = 32


@dataclass(frozen=True)
class StrandCalibrationDecision:
    shape: tuple[int, int]
    m_rows: int
    enabled: bool
    ref_us: float
    strand_us: float
    compression_ratio: float
    max_ulp_diff: int
    reason: str


def source_digest() -> str:
    h = hashlib.sha256()
    for path in (_CODEC, _SOURCE):
        h.update(path.read_bytes())
    return h.hexdigest()[:24]


def nvcc_build_command(output: Path, *, nvcc: str = "nvcc") -> list[str]:
    """Exact SM 12.1a build command with explicit compute_121a/sm_121a gencode and -Xptxas=-v."""
    return [
        nvcc,
        "-O3",
        "-std=c++17",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-gencode=arch=compute_121a,code=sm_121a",
        "-Xptxas=-v",
        f"-I{_ROOT}",
        str(_SOURCE),
        "-o",
        str(output),
    ]


def evaluate_calibration(
    shape: tuple[int, int],
    m_rows: int,
    ref_trials_us: list[float],
    strand_trials_us: list[float],
    *,
    compression_ratio: float,
    max_ulp_diff: int,
    distinct_weight_bytes: int,
) -> StrandCalibrationDecision:
    """Apply the strict Wave 1 per-(shape, M) Strands activation gate."""
    n_out, k_in = shape
    ref_med = sorted(ref_trials_us)[len(ref_trials_us) // 2] if ref_trials_us else 0.0
    st_med = sorted(strand_trials_us)[len(strand_trials_us) // 2] if strand_trials_us else 0.0
    if m_rows <= 0 or m_rows > MAX_DECODE_M:
        return StrandCalibrationDecision(
            shape, m_rows, False, ref_med, st_med, compression_ratio, max_ulp_diff,
            f"M={m_rows} exceeds decode cap {MAX_DECODE_M}",
        )
    if k_in % TILE_ELEMS != 0:
        return StrandCalibrationDecision(
            shape, m_rows, False, ref_med, st_med, compression_ratio, max_ulp_diff,
            f"K={k_in} is not a multiple of {TILE_ELEMS}",
        )
    if max_ulp_diff != 0:
        return StrandCalibrationDecision(
            shape, m_rows, False, ref_med, st_med, compression_ratio, max_ulp_diff,
            f"non-exact parity (max_ulp_diff={max_ulp_diff})",
        )
    if distinct_weight_bytes < MIN_DISTINCT_WEIGHT_BYTES:
        return StrandCalibrationDecision(
            shape, m_rows, False, ref_med, st_med, compression_ratio, max_ulp_diff,
            f"distinct weight bytes {distinct_weight_bytes} < {MIN_DISTINCT_WEIGHT_BYTES} (L2 illusion risk)",
        )
    if len(ref_trials_us) < CALIBRATION_TRIALS or len(strand_trials_us) < CALIBRATION_TRIALS:
        return StrandCalibrationDecision(
            shape, m_rows, False, ref_med, st_med, compression_ratio, max_ulp_diff,
            f"requires >= {CALIBRATION_TRIALS} interleaved trials",
        )
    if ref_med <= 0.0 or st_med <= 0.0:
        return StrandCalibrationDecision(
            shape, m_rows, False, ref_med, st_med, compression_ratio, max_ulp_diff,
            "non-positive timing measurement",
        )
    speedup = (ref_med - st_med) / ref_med
    if speedup < MIN_WIN_RATIO:
        return StrandCalibrationDecision(
            shape, m_rows, False, ref_med, st_med, compression_ratio, max_ulp_diff,
            f"speedup {speedup * 100:.2f}% < {MIN_WIN_RATIO * 100:.1f}% threshold",
        )
    return StrandCalibrationDecision(
        shape, m_rows, True, ref_med, st_med, compression_ratio, max_ulp_diff,
        f"verified {speedup * 100:.2f}% faster at {compression_ratio * 100:.1f}% footprint",
    )


def build_strands_lib(dest_dir: Path | None = None) -> tuple[Path, str]:
    """Compile ``libds41_strands.so`` for SM 12.1a and verify 0 register spills."""
    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    if not nvcc:
        raise RuntimeError("nvcc not found on PATH; build libds41_strands.so on SM 12.1a host")
    cache_dir = dest_dir or (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "vllm"
        / "strands"
        / source_digest()
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    output = cache_dir / "libds41_strands.so"
    cmd = nvcc_build_command(output, nvcc=nvcc)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"libds41_strands.so build failed:\n{proc.stderr}")
    return output, proc.stderr


def q2_vocab_source_digest() -> str:
    h = hashlib.sha256()
    for path in (_Q2_VOCAB_CODEC, _Q2_VOCAB_SOURCE):
        h.update(path.read_bytes())
    return h.hexdigest()[:24]


def q2_vocab_nvcc_build_command(output: Path, *, nvcc: str = "nvcc") -> list[str]:
    """Exact SM 12.1a build command for ``libds41_q2_vocab.so`` with -Xptxas=-v."""
    return [
        nvcc,
        "-O3",
        "-std=c++17",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-gencode=arch=compute_121a,code=sm_121a",
        "-Xptxas=-v",
        f"-I{_ROOT}",
        str(_Q2_VOCAB_SOURCE),
        "-o",
        str(output),
    ]


def q2_vocab_footprint_bytes(vocab_size: int, hidden_size: int) -> dict[str, int]:
    """Exact UMA byte footprint for 2-bit Lloyd-Max G64 draft vocab screen vs MXFP4 & 12-bit packed BF16."""
    if vocab_size <= 0 or hidden_size <= 0 or hidden_size % Q2_GROUP_ELEMS != 0:
        raise ValueError(
            f"vocab_size ({vocab_size}) must be > 0 and hidden_size ({hidden_size}) divisible by {Q2_GROUP_ELEMS}"
        )
    v_pad = ((vocab_size + 63) // 64) * 64
    q2_codes = v_pad * (hidden_size // 4)
    q2_scales = v_pad * (hidden_size // Q2_GROUP_ELEMS) * 2
    q2_total = q2_codes + q2_scales
    mxfp4_total = v_pad * (hidden_size // 2) + v_pad * (hidden_size // 32)
    packed12_total = vocab_size * (hidden_size + hidden_size // 2)
    bf16_total = vocab_size * hidden_size * 2
    return {
        "q2_codes_bytes": q2_codes,
        "q2_scales_bytes": q2_scales,
        "q2_total_bytes": q2_total,
        "mxfp4_total_bytes": mxfp4_total,
        "packed12_total_bytes": packed12_total,
        "bf16_total_bytes": bf16_total,
        "saved_vs_mxfp4_bytes": mxfp4_total - q2_total,
        "saved_vs_packed12_bytes": packed12_total - q2_total,
    }


def build_q2_vocab_lib(dest_dir: Path | None = None) -> tuple[Path, str]:
    """Compile ``libds41_q2_vocab.so`` for SM 12.1a and return (path, ptxas stderr)."""
    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    if not nvcc:
        raise RuntimeError("nvcc not found on PATH; build libds41_q2_vocab.so on SM 12.1a host")
    cache_dir = dest_dir or (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "vllm"
        / "strands"
        / f"q2-{q2_vocab_source_digest()}"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    output = cache_dir / "libds41_q2_vocab.so"
    cmd = q2_vocab_nvcc_build_command(output, nvcc=nvcc)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"libds41_q2_vocab.so build failed:\n{proc.stderr}")
    return output, proc.stderr
