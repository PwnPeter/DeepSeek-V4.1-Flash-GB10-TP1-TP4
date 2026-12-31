#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build all native C/CUDA extensions for the spark-ds41f:1107 bind-mount overlay
# on an NVIDIA DGX Spark GB10 (SM 12.1a), verify 0 register spills and 0 PDL
# load-hoisting hazards, and render overlay/mounts.txt for this host.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-spark-ds41f:1107}"
OVERLAY_DIR="${OVERLAY_DIR:-$REPO_DIR/overlay}"
CSRC_DIR="${CSRC_DIR:-$REPO_DIR/csrc}"
NATIVE_DIR="${OVERLAY_DIR}/native"

mkdir -p "${NATIVE_DIR}/strands" "${NATIVE_DIR}/engram_rows" "${NATIVE_DIR}/direct_io"

echo "[build_overlay] Building native C/CUDA artifacts inside ${IMAGE}..."
docker run --rm --gpus=all \
  -v "${REPO_DIR}:/work_repo:rw" \
  -v "${OVERLAY_DIR}/engram_rows/_row_plan.h:/opt/spark-ds41f/candidate/vllm/vllm/models/deepseek_v4_1/engram_rows/_row_plan.h:ro" \
  -v "${OVERLAY_DIR}/engram_rows/_reader.c:/opt/spark-ds41f/candidate/vllm/vllm/models/deepseek_v4_1/engram_rows/_reader.c:ro" \
  -v "${OVERLAY_DIR}/engram_rows/rows.py:/opt/spark-ds41f/candidate/vllm/vllm/models/deepseek_v4_1/engram_rows/rows.py:ro" \
  -v "${OVERLAY_DIR}/direct_io/_bounce.c:/opt/spark-ds41f/candidate/vllm/vllm/model_executor/model_loader/direct_io/_bounce.c:ro" \
  -v "${OVERLAY_DIR}/direct_io/_batch.c:/opt/spark-ds41f/candidate/vllm/vllm/model_executor/model_loader/direct_io/_batch.c:ro" \
  --entrypoint bash "${IMAGE}" -lc '
set -euo pipefail

echo "  1/4 Compiling SM 12.1a CUDA kernels (libds41_q2_vocab.so, libds41_strands.so)..."
nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC \
  -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v \
  -I/work_repo/csrc/strands /work_repo/csrc/strands/libds41_q2_vocab.cu \
  -o /work_repo/overlay/native/strands/libds41_q2_vocab.so 2> /tmp/q2_vocab_ptxas.log

nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC \
  -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v \
  -I/work_repo/csrc/strands /work_repo/csrc/strands/libds41_strands.cu \
  -o /work_repo/overlay/native/strands/libds41_strands.so 2> /tmp/strands_ptxas.log

echo "  2/4 Auditing SM 12.1a PDL hazards and 0-spill invariant..."
python3 /work_repo/scripts/audit_pdl_sass.py --check-source \
  --cubin /work_repo/overlay/native/strands/libds41_q2_vocab.so \
  --ptxas-log /tmp/q2_vocab_ptxas.log
python3 /work_repo/scripts/audit_pdl_sass.py --check-source \
  --cubin /work_repo/overlay/native/strands/libds41_strands.so \
  --ptxas-log /tmp/strands_ptxas.log

echo "  3/4 Building Disk-Engram 8-way SLRU C extension (_engram_rows_reader)..."
python3 - << "PY"
import pathlib, shutil
from vllm.models.deepseek_v4_1.engram_rows import _native as en
from vllm.model_executor.model_loader.direct_io import _native as dio

en_so = pathlib.Path(en.prebuild("/work_repo/overlay/native/engram_rows"))
dio_so = pathlib.Path(dio.prebuild("/work_repo/overlay/native/direct_io"))
print(f"    engram_rows: {en_so}")
print(f"    direct_io:   {dio_so}")
PY
'

ENGRAM_SO_REL="$(cd "${OVERLAY_DIR}" && find native/engram_rows -name '_engram_rows_reader*.so' | head -n 1)"
DIRECT_SO_REL="$(cd "${OVERLAY_DIR}" && find native/direct_io -name '_direct_io_storage*.so' | head -n 1)"
if [ -z "${ENGRAM_SO_REL}" ] || [ -z "${DIRECT_SO_REL}" ]; then
  echo "[build_overlay] ERROR: failed to locate built native extensions under ${NATIVE_DIR}" >&2
  exit 1
fi

echo "  4/4 Rendering ${OVERLAY_DIR}/mounts.txt..."
python3 - "${OVERLAY_DIR}" "${ENGRAM_SO_REL}" "${DIRECT_SO_REL}" << 'PY'
import pathlib, re, sys

ov_dir = pathlib.Path(sys.argv[1]).resolve()
en_rel, dio_rel = sys.argv[2], sys.argv[3]
tpl = (ov_dir / "mounts.txt.template").read_text(encoding="utf-8")
lines = []
for raw in tpl.splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    line = re.sub(
        r"/path/to/overlay/native/engram_rows/[^:]+:/opt/spark-ds41f/native/engram_rows/[^:]+",
        f"{ov_dir}/{en_rel}:/opt/spark-ds41f/{en_rel}",
        line,
    )
    line = re.sub(
        r"/path/to/overlay/native/direct_io/[^:]+:/opt/spark-ds41f/native/direct_io/[^:]+",
        f"{ov_dir}/{dio_rel}:/opt/spark-ds41f/{dio_rel}",
        line,
    )
    line = line.replace("/path/to/overlay", str(ov_dir))
    lines.append(line)
(ov_dir / "mounts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[build_overlay] Wrote {len(lines)} bind mounts to {ov_dir / 'mounts.txt'}")
PY

echo "[build_overlay] Done. Sync ${OVERLAY_DIR} to identical paths on every cluster node before launch."
