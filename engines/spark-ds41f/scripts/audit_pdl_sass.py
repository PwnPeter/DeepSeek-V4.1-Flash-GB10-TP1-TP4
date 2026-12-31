#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM 12.0a / SM 12.1a PDL load-hoisting & custom-kernel spill auditor.

Supports three modes:
1. ``--check-source`` (offline, no GPU required): scans CUDA/TileLang source files
   for ``__ldg(...)`` calls targeting dynamic activation / intermediate pointers
   inside PDL-chained kernels (``pdl.chain()`` / ``pdl.wait()`` /
   ``griddepcontrol.wait``). Static weight/index tables remain allowed.
2. ``--sass-file <path>`` or ``--cubin <path>``: parses ``cuobjdump --dump-sass``
   output per kernel function and fails if any ``LDG.E.CONSTANT`` instruction
   appears before ``GRIDDEPCONTROL.WAIT`` inside a PDL-chained kernel.
3. ``--ptxas-log <path>``: parses ``nvcc -Xptxas=-v`` output and fails if any
   custom kernel reports nonzero ``spill stores`` or ``spill loads`` (upstream
   NCCL kernels are excluded via ``--ignore-prefix``).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Identifiers representing immutable static weight / CSR exception tables where
# read-only cache (__ldg) is safe across PDL boundaries.
SAFE_STATIC_WEIGHT_TOKENS = (
    "row_offsets",
    "exception_entries",
    "exc_entries",
    "w_ptr",
    "c_ptr",
    "W_lm",
    "W_mw",
    "exc_lm",
    "exc_mw",
    "off_lm",
    "off_mw",
)

# Identifiers representing dynamic per-step activations or intermediate scratch
# buffers written by the preceding PDL producer kernel.
DYNAMIC_ACTIVATION_RE = re.compile(
    r"\b(vec|part_val|part_idx|cand_idx_buf|exact_score_buf|idx_map|"
    r"temperature|seeds|sample_pos|hidden|act|x_ptr|m_ptr|input|out_buf)\b"
)

_LDG_CALL_RE = re.compile(r"__ldg\s*\(([^;\n]+)\)")
_PDL_MARKER_RE = re.compile(
    r"\b(pdl\.chain|pdl\.wait|griddepcontrol\.wait|GRIDDEPCONTROL\.WAIT)\b"
)

_SASS_FUNC_RE = re.compile(r"Function\s*:\s*(\S+)")
_SASS_INST_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+([A-Z0-9_.@!]+)")
_PTXAS_FUNC_RE = re.compile(r"Compiling entry function '([^']+)'")
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)


def audit_source_text(text: str, rel_path: str) -> list[str]:
    """Flag dynamic-activation ``__ldg(...)`` calls inside files with PDL chains."""
    if not _PDL_MARKER_RE.search(text):
        return []
    problems: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for match in _LDG_CALL_RE.finditer(line):
            arg = match.group(1)
            if any(tok in arg for tok in SAFE_STATIC_WEIGHT_TOKENS):
                continue
            dyn = DYNAMIC_ACTIVATION_RE.search(arg)
            if dyn:
                problems.append(
                    f"{rel_path}:{lineno}: dynamic activation '{dyn.group(1)}' "
                    f"loaded via __ldg() in PDL-enabled file ({match.group(0).strip()})"
                )
    return problems


def audit_source_paths(paths: list[Path]) -> list[str]:
    problems: list[str] = []
    for path in paths:
        if path.is_dir():
            files = sorted(
                p for p in path.rglob("*") if p.suffix in (".py", ".cu", ".cuh", ".h")
            )
        else:
            files = [path]
        for file_path in files:
            try:
                rel = file_path.relative_to(ROOT).as_posix()
            except ValueError:
                rel = str(file_path)
            problems.extend(
                audit_source_text(file_path.read_text(encoding="utf-8", errors="ignore"), rel)
            )
    return problems


def audit_sass_text(sass: str) -> list[str]:
    """Inspect disassembled SASS and flag ``LDG.E.CONSTANT`` before ``GRIDDEPCONTROL.WAIT``."""
    problems: list[str] = []
    current_fn = "<unknown>"
    pre_wait_ldg: list[tuple[int, str]] = []
    saw_wait = False

    def flush() -> None:
        if saw_wait and pre_wait_ldg:
            for lineno, inst in pre_wait_ldg:
                problems.append(
                    f"{current_fn}: line {lineno}: {inst} hoisted before GRIDDEPCONTROL.WAIT"
                )

    for lineno, raw in enumerate(sass.splitlines(), start=1):
        fn_match = _SASS_FUNC_RE.search(raw)
        if fn_match:
            flush()
            current_fn = fn_match.group(1)
            pre_wait_ldg = []
            saw_wait = False
            continue
        inst_match = _SASS_INST_RE.search(raw)
        if not inst_match:
            continue
        inst = inst_match.group(1)
        if "GRIDDEPCONTROL.WAIT" in raw:
            saw_wait = True
        elif not saw_wait and "LDG.E.CONSTANT" in raw:
            pre_wait_ldg.append((lineno, inst))
    flush()
    return problems


def audit_ptxas_log(
    log_text: str, *, ignore_prefixes: tuple[str, ...] = ("nccl", "_Z10nccl")
) -> list[str]:
    """Verify 0 bytes spill stores / 0 bytes spill loads for custom kernels."""
    problems: list[str] = []
    current_fn = "<unknown>"
    for lineno, line in enumerate(log_text.splitlines(), start=1):
        fn_match = _PTXAS_FUNC_RE.search(line)
        if fn_match:
            current_fn = fn_match.group(1)
            continue
        spill_match = _PTXAS_SPILL_RE.search(line)
        if spill_match:
            stores, loads = int(spill_match.group(1)), int(spill_match.group(2))
            if (stores > 0 or loads > 0) and not any(
                current_fn.startswith(prefix) for prefix in ignore_prefixes
            ):
                problems.append(
                    f"{current_fn} (line {lineno}): nonzero spills "
                    f"({stores} bytes spill stores, {loads} bytes spill loads)"
                )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-source",
        action="store_true",
        help="Audit TileLang & custom CUDA source files for PDL __ldg hazards.",
    )
    parser.add_argument(
        "--source-path",
        action="append",
        default=[],
        help="Source directory or file to scan (defaults to spark_ds41 tilelang + strands).",
    )
    parser.add_argument("--sass-file", type=Path, help="Disassembled SASS text file to audit.")
    parser.add_argument("--cubin", type=Path, help="ELF/cubin/so binary to dump via cuobjdump --dump-sass.")
    parser.add_argument("--ptxas-log", type=Path, help="nvcc -Xptxas=-v build log to check for 0 spills.")
    args = parser.parse_args(argv)

    problems: list[str] = []
    if args.check_source or (not args.sass_file and not args.cubin and not args.ptxas_log):
        targets = (
            [Path(p) for p in args.source_path]
            if args.source_path
            else [
                ROOT / "packages" / "spark_ds41" / "spark_ds41" / "tilelang",
                ROOT / "packages" / "spark_ds41" / "spark_ds41" / "strands",
            ]
        )
        existing = [p for p in targets if p.exists()]
        problems.extend(audit_source_paths(existing))

    if args.sass_file:
        problems.extend(audit_sass_text(args.sass_file.read_text(encoding="utf-8")))

    if args.cubin:
        sass = subprocess.check_output(
            ["cuobjdump", "--dump-sass", str(args.cubin)], text=True
        )
        problems.extend(audit_sass_text(sass))

    if args.ptxas_log:
        problems.extend(audit_ptxas_log(args.ptxas_log.read_text(encoding="utf-8")))

    if problems:
        for item in problems:
            print(f"ERROR: {item}", file=sys.stderr)
        return 1
    print("OK: 0 Blackwell PDL load-hoisting hazards and 0 custom-kernel spills detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
