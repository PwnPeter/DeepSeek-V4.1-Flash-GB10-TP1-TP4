#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch DeepSeek V4.1 Flash (100% Native FP8/MXFP4/BF16, Vision Active, 512K Context)
# across 3x NVIDIA DGX Spark GB10 on a switchless 2-cable open chain (End0 <-> Mid <-> End1)
# using FujitsuPolycom/net-sircl ConnectX-7 hardware relay — zero switch, zero triangle,
# stock 4 KiB Linux kernel supported.
#
# Configure your 3-node open chain (in physical cable order: End0 Mid End1):
#   SPARK_HOSTS="spark-0 spark-1 spark-2"
#   MASTER_ADDR="198.51.100.1"
#   MGMT_IFACE="eth0"
#   MODEL_HUB_DIR="/path/to/huggingface/hub"
#   CACHE_DIR="/path/to/cache/deepseek41-tp3"
#   NET_SIRCL_DIR="/opt/net-sircl"
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-spark-ds41f:1107}"
CONTAINER_NAME="${CONTAINER_NAME:-ds41f-tp3-chain}"
MODEL_HUB_DIR="${MODEL_HUB_DIR:-/path/to/huggingface/hub}"
MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe}"
CACHE_DIR="${CACHE_DIR:-/path/to/cache/deepseek41-tp3}"
OVERLAY_DIR="${OVERLAY_DIR:-${REPO_DIR}/overlay}"
MOUNTS_FILE="${MOUNTS_FILE:-${OVERLAY_DIR}/mounts.txt}"
NET_SIRCL_DIR="${NET_SIRCL_DIR:-/opt/net-sircl}"

read -r -a HOSTS <<< "${SPARK_HOSTS:-spark-0 spark-1 spark-2}"
MASTER_ADDR="${MASTER_ADDR:-198.51.100.1}"
MASTER_PORT="${MASTER_PORT:-29999}"
PORT="${PORT:-8000}"
MGMT_IFACE="${MGMT_IFACE:-eth0}"
CPUSET_CPUS="${CPUSET_CPUS:-5-9,15-19}"
MEMORY_LIMIT="${MEMORY_LIMIT:-112g}"

TOPO="/tmp/ds41f-tp3-chain.topology"
FACTS="/tmp/ds41f-tp3-chain.facts.json"

# Opt-in experimental switches (default 0 matches verified v1.0.0 real-silicon baseline)
SPARK_DS41_CHAIN3_RELAY="${SPARK_DS41_CHAIN3_RELAY:-0}"
SPARK_DS41_CHAIN3_PACKED_MXFP8="${SPARK_DS41_CHAIN3_PACKED_MXFP8:-0}"
SPARK_DS41_DRAFTER_Q2_SCREEN="${SPARK_DS41_DRAFTER_Q2_SCREEN:-0}"
SPARK_DS41_ZERO_TAX_ARBITER="${SPARK_DS41_ZERO_TAX_ARBITER:-0}"

if [ "${#HOSTS[@]}" -ne 3 ]; then
  echo "ERROR: SPARK_HOSTS must specify 3 nodes in physical open-chain order (End0 Mid End1)." >&2
  exit 1
fi
if [ ! -f "${MOUNTS_FILE}" ]; then
  echo "ERROR: ${MOUNTS_FILE} not found. Run scripts/build_overlay.sh first." >&2
  exit 1
fi

OVERLAY_ARGS=""
while IFS= read -r line; do
  [ -n "${line}" ] && [[ "${line}" != \#* ]] && OVERLAY_ARGS="${OVERLAY_ARGS} -v ${line}"
done < "${MOUNTS_FILE}"

stop_all() {
  for h in "${HOSTS[@]}"; do
    ssh -o BatchMode=yes "${h}" "docker rm -f ${CONTAINER_NAME} >/dev/null 2>&1 || true" &
  done
  wait
  for h in "${HOSTS[@]}"; do
    ssh -o BatchMode=yes "${h}" \
      "if [ -x '${NET_SIRCL_DIR}/bin/fabric-tool' ] && [ -f '${TOPO}' ] && [ -f '${FACTS}' ]; then sudo -n '${NET_SIRCL_DIR}/bin/fabric-tool' remove --topology '${TOPO}' --host '${h}' --facts '${FACTS}' --execute >/dev/null 2>&1 || true; fi; rm -f '${TOPO}' '${FACTS}'" &
  done
  wait
}

if [ "${1:-}" = "stop" ]; then
  stop_all
  echo "[launch_tp3_chain] Stopped ${CONTAINER_NAME} and cleaned net-sircl routes."
  exit 0
fi

stop_all

echo "[launch_tp3_chain] Configuring 2-cable open-chain net-sircl fabric (${HOSTS[0]} <-> ${HOSTS[1]} [relay] <-> ${HOSTS[2]})..."
cat > "${TOPO}" << EOF
# 2-cable open-chain topology (${HOSTS[0]} <-> ${HOSTS[1]} [CX-7 relay] <-> ${HOSTS[2]})
hosts ${HOSTS[0]} ${HOSTS[1]} ${HOSTS[2]}
cabling path
EOF

FACTS_TMP="$(mktemp -d)"
trap 'rm -rf "${FACTS_TMP}"' EXIT
for h in "${HOSTS[@]}"; do
  scp -q "${TOPO}" "${h}:${TOPO}"
  ssh -o BatchMode=yes "${h}" \
    "sudo -n '${NET_SIRCL_DIR}/bin/fabric-tool' facts --topology '${TOPO}' --host '${h}'" > "${FACTS_TMP}/${h}.json"
done

python3 - "${FACTS_TMP}" "${FACTS}" "${HOSTS[@]}" << 'PY'
import json, pathlib, sys
d, out_p, hosts = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3:]
merged = []
for pos, h in enumerate(hosts):
    doc = json.loads((d / f"{h}.json").read_text(encoding="utf-8"))
    entries = doc.get("hosts") or []
    match = next((e for e in entries if e.get("name") == h), entries[0])
    e = dict(match)
    e["name"] = h
    e["position"] = pos
    merged.append(e)
out_p.write_text(json.dumps({"schema": "fabric-tool-facts/v1", "hosts": merged}, indent=2) + "\n", encoding="utf-8")
PY

for h in "${HOSTS[@]}"; do
  scp -q "${FACTS}" "${h}:${FACTS}"
  ssh -o BatchMode=yes "${h}" \
    "mkdir -p '${CACHE_DIR}' && sudo -n '${NET_SIRCL_DIR}/bin/fabric-tool' apply --topology '${TOPO}' --host '${h}' --facts '${FACTS}' --execute && sudo -n '${NET_SIRCL_DIR}/bin/fabric-tool' verify --topology '${TOPO}' --host '${h}' --facts '${FACTS}'"
done

t0="$(date +%s)"
for idx in 0 1 2; do
  h="${HOSTS[$idx]}"
  headless=""
  [ "${idx}" != "0" ] && headless="--headless"

  ssh -o BatchMode=yes "${h}" "docker run -d --name '${CONTAINER_NAME}' \
    --network=host --ipc=host --gpus=all \
    --device=/dev/infiniband:/dev/infiniband:rwm \
    --cap-drop=ALL --cap-add=IPC_LOCK --security-opt=no-new-privileges \
    --ulimit=memlock=-1:-1 --ulimit=stack=67108864:67108864 --ulimit=core=0 \
    --security-opt=seccomp=unconfined --security-opt=label=disable \
    --shm-size=16g --memory='${MEMORY_LIMIT}' --memory-swap='${MEMORY_LIMIT}' \
    --cpuset-cpus='${CPUSET_CPUS}' \
    -v '${MODEL_HUB_DIR}:/hub:ro' \
    -v '${CACHE_DIR}:/cache:rw' \
    -v '${NET_SIRCL_DIR}:/opt/net-sircl:ro' \
    -v '${TOPO}:/etc/net-sircl.topology:ro' \
    ${OVERLAY_ARGS} \
    -e EXP_DISABLE_SPARKNET_ONESHOT=1 -e SPARKNET_DISABLE_ONESHOT=1 \
    -e SPARK_DS41_CHAIN3_RELAY='${SPARK_DS41_CHAIN3_RELAY}' \
    -e SPARK_DS41_CHAIN3_PACKED_MXFP8='${SPARK_DS41_CHAIN3_PACKED_MXFP8}' \
    -e SPARK_DS41_DRAFTER_Q2_SCREEN='${SPARK_DS41_DRAFTER_Q2_SCREEN}' \
    -e SPARK_DS41_ZERO_TAX_ARBITER='${SPARK_DS41_ZERO_TAX_ARBITER}' \
    -e NCCL_NET_PLUGIN=/opt/net-sircl/lib/libnccl-net-sircl.so -e NCCL_NET=sircl \
    -e NET_SIRCL_TOPOLOGY=/etc/net-sircl.topology -e NET_SIRCL_POSITION='${idx}' \
    -e NCCL_ALGO=Ring -e NCCL_MAX_NCHANNELS=8 \
    -e NCCL_SOCKET_IFNAME='${MGMT_IFACE}' -e GLOO_SOCKET_IFNAME='${MGMT_IFACE}' -e TP_SOCKET_IFNAME='${MGMT_IFACE}' \
    -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 \
    -e NCCL_NVLS_ENABLE=0 -e NCCL_COLLNET_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 \
    -e NCCL_DEBUG=WARN -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    -e CUDA_CACHE_MAXSIZE=4294967296 -e CUDA_CACHE_PATH=/cache/spark-ds41f/jit/nv-compute \
    -e CUDA_DEVICE_MAX_CONNECTIONS=32 -e DO_NOT_TRACK=1 -e HF_HOME=/cache/huggingface \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e MALLOC_ARENA_MAX=2 \
    -e MALLOC_MMAP_THRESHOLD_=1048576 -e MAX_JOBS=2 -e OMP_NUM_THREADS=8 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6 \
    -e SAFETENSORS_FAST_GPU=1 -e SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1 \
    -e SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.2 -e SPARK_DS41F_DSPARK_MAIN_PROJ_TP=1 \
    -e SPARK_DS41F_DSPARK_VOCAB_PARALLEL=1 -e TILELANG_CACHE_DIR=/cache/spark-ds41f/jit/tilelang \
    -e TRITON_CACHE_DIR=/cache/spark-ds41f/jit/triton -e VLLM_CACHE_DIR=/cache/spark-ds41f/jit/vllm \
    -e VLLM_CACHE_ROOT=/cache/spark-ds41f/jit/vllm -e XDG_CACHE_HOME=/cache/spark-ds41f/jit \
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_DISABLE_PYNCCL=0 \
    -e VLLM_DS41_HEAD_DTYPE=float32 -e VLLM_DS41_PACKED_BF16_LM_HEAD=1 \
    -e VLLM_ENABLE_PCIE_ALLREDUCE=0 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
    -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=900 -e VLLM_L2_PREFETCH_GRID=2 \
    -e VLLM_L2_PREFETCH_KERNELS=tilelang -e VLLM_LATE_ADMISSION_LAYER=30 \
    -e VLLM_MAX_IMAGE_PIXELS=16777216 -e VLLM_NO_USAGE_STATS=1 -e VLLM_PLUGINS= \
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 -e VLLM_USE_V2_MODEL_RUNNER=1 \
    '${IMAGE}' '${MODEL_SNAPSHOT}' \
    --served-model-name deepseek-v4.1-flash --host 0.0.0.0 --port '${PORT}' \
    --tokenizer-mode deepseek_v41 --dtype bfloat16 --tensor-parallel-size 3 \
    --load-format direct --block-size 256 --enable-prefix-caching --enable-prompt-tokens-details \
    --enable-chunked-prefill --max-model-len 524288 --max-num-seqs 6 --max-parallel-prefills 1 \
    --gpu-memory-utilization 0.82 --max-num-batched-tokens 4096 \
    --kv-cache-memory-bytes 2362232012 --max-cudagraph-capture-size 48 \
    --generation-config vllm --override-generation-config '{\"temperature\":1.0,\"top_p\":1.0}' \
    --engram-config '{\"table_memory\":\"disk\",\"disk_resident_scales\":false,\"projection_tp\":true}' \
    --attention-backend TILELANG --linear-backend tilelang --moe-backend tilelang \
    --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_tensor_parallel_size\":3,\"attention_backend\":\"TILELANG\",\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":true,\"adaptive_verification_row_cost\":0.035}' \
    --jit-monitor-mode off \
    --compilation-config '{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"custom_ops\":[\"all\"],\"cudagraph_capture_sizes\":[1,2,3,4,6,8,12,16,20,24,28,32,40,48]}' \
    --prefix-cache-retention-interval 512 --long-prefill-token-threshold 4048 \
    --async-scheduling --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice --distributed-executor-backend mp --nnodes 3 \
    --no-scheduler-reserve-full-isl --no-enable-flashinfer-autotune \
    --mm-processor-cache-gb 0 --prefill-yield short --prefill-yield-limit-s 10 \
    --scheduling-policy priority --enable-scale-out \
    --node-rank '${idx}' --master-addr '${MASTER_ADDR}' --master-port '${MASTER_PORT}' ${headless}" &
done
wait

echo "[launch_tp3_chain] Waiting for DeepSeek V4.1 Flash TP3 2-cable health endpoint on http://${HOSTS[0]}:${PORT}/health..."
for i in $(seq 1 360); do
  if ssh -o BatchMode=yes "${HOSTS[0]}" "curl -fsS http://127.0.0.1:${PORT}/health >/dev/null 2>&1"; then
    echo "[launch_tp3_chain] Ready in $(( $(date +%s) - t0 )) s."
    exit 0
  fi
  sleep 2
done
echo "[launch_tp3_chain] ERROR: timed out waiting for /health" >&2
exit 1
