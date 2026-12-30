#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch DeepSeek V4.1 Flash (100% Native FP8/MXFP4/BF16, Vision Active, 1M Context)
# across 4x NVIDIA DGX Spark GB10 in a switchless 200 GbE RoCEv2 ring (TP=4).
#
# Configure your cluster via environment variables before launching:
#   SPARK_HOSTS="spark-0 spark-1 spark-2 spark-3"
#   SPARK_IPS="198.51.100.1 198.51.100.2 198.51.100.3 198.51.100.4"
#   MODEL_HUB_DIR="/path/to/huggingface/hub"
#   MODEL_SNAPSHOT="/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe"
#   CACHE_DIR="/path/to/cache/deepseek41"
#   OVERLAY_DIR="/path/to/DeepSeek-V4.1-Flash-GB10-TP3-TP4/overlay"
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-spark-ds41f:1107}"
CONTAINER_NAME="${CONTAINER_NAME:-ds41f-tp4}"
MODEL_HUB_DIR="${MODEL_HUB_DIR:-/path/to/huggingface/hub}"
MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe}"
CACHE_DIR="${CACHE_DIR:-/path/to/cache/deepseek41}"
OVERLAY_DIR="${OVERLAY_DIR:-${REPO_DIR}/overlay}"
MOUNTS_FILE="${MOUNTS_FILE:-${OVERLAY_DIR}/mounts.txt}"

read -r -a HOSTS <<< "${SPARK_HOSTS:-spark-0 spark-1 spark-2 spark-3}"
read -r -a IPS   <<< "${SPARK_IPS:-198.51.100.1 198.51.100.2 198.51.100.3 198.51.100.4}"
MASTER_ADDR="${MASTER_ADDR:-${IPS[0]}}"
MASTER_PORT="${MASTER_PORT:-9999}"
PORT="${PORT:-8000}"
NET_IFACE="${NET_IFACE:-enp1s0f0np0}"
CPUSET_CPUS="${CPUSET_CPUS:-5-9,15-19}"
MEMORY_LIMIT="${MEMORY_LIMIT:-112g}"

# Opt-in experimental switches (default 0 matches verified v1.0.0 real-silicon baseline)
SPARK_DS41_DRAFTER_Q2_SCREEN="${SPARK_DS41_DRAFTER_Q2_SCREEN:-0}"
SPARK_DS41_ZERO_TAX_ARBITER="${SPARK_DS41_ZERO_TAX_ARBITER:-0}"

# Default ring4 ConnectX-7 HCA peer map per rank (adjust if your cabling differs)
PEER_HCAS=(
  '{"3":["rocep1s0f1","roceP2p1s0f1"],"1":["rocep1s0f0","roceP2p1s0f0"]}'
  '{"0":["rocep1s0f1","roceP2p1s0f1"],"2":["rocep1s0f0","roceP2p1s0f0"]}'
  '{"1":["rocep1s0f1","roceP2p1s0f1"],"3":["rocep1s0f0","roceP2p1s0f0"]}'
  '{"2":["rocep1s0f1","roceP2p1s0f1"],"0":["rocep1s0f0","roceP2p1s0f0"]}'
)

if [ "${#HOSTS[@]}" -ne 4 ] || [ "${#IPS[@]}" -ne 4 ]; then
  echo "ERROR: SPARK_HOSTS and SPARK_IPS must each specify 4 nodes." >&2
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
}

if [ "${1:-}" = "stop" ]; then
  stop_all
  echo "[launch_tp4] Stopped ${CONTAINER_NAME} on all 4 nodes."
  exit 0
fi

stop_all

echo "[launch_tp4] Verifying image digests and GPU state on all 4 nodes..."
for h in "${HOSTS[@]}"; do
  ssh -o BatchMode=yes "${h}" \
    "echo -n '${h}: '; docker inspect --format '{{.Id}}' '${IMAGE}'; nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader"
done

launch_rank() {
  local host="$1" rank="$2" ip="$3" hcas="$4"
  local headless=""
  [ "${rank}" != "0" ] && headless="--headless"

  ssh -o BatchMode=yes "${host}" "mkdir -p '${CACHE_DIR}' && docker run -d --name '${CONTAINER_NAME}' \
    --network=host --ipc=host --gpus=all \
    --device=/dev/infiniband:/dev/infiniband:rwm \
    --cap-drop=ALL --cap-add=IPC_LOCK --security-opt=no-new-privileges \
    --ulimit=memlock=-1:-1 --ulimit=stack=67108864:67108864 --ulimit=core=0 \
    --security-opt=seccomp=unconfined --security-opt=label=disable \
    --shm-size=16g --memory='${MEMORY_LIMIT}' --memory-swap='${MEMORY_LIMIT}' \
    --cpuset-cpus='${CPUSET_CPUS}' \
    -v '${MODEL_HUB_DIR}:/hub:ro' \
    -v '${CACHE_DIR}:/cache:rw' \
    ${OVERLAY_ARGS} \
    -e CUDA_CACHE_MAXSIZE=4294967296 -e CUDA_CACHE_PATH=/cache/spark-ds41f/jit/nv-compute \
    -e CUDA_DEVICE_MAX_CONNECTIONS=32 -e DO_NOT_TRACK=1 -e GLOO_SOCKET_IFNAME='${NET_IFACE}' \
    -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e MALLOC_ARENA_MAX=2 -e MALLOC_MMAP_THRESHOLD_=1048576 -e MAX_JOBS=2 -e OMP_NUM_THREADS=8 \
    -e NCCL_ALGO=Ring -e NCCL_BUFFSIZE=4194304 -e NCCL_COLLNET_ENABLE=0 -e NCCL_CROSS_NIC=1 \
    -e NCCL_CUMEM_ENABLE=1 -e NCCL_CUMEM_HOST_ENABLE=0 -e NCCL_DEBUG=WARN -e NCCL_DEBUG_SUBSYS=INIT \
    -e NCCL_GIN_ENABLE=0 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_DISABLE=0 -e NCCL_IB_GID_INDEX=3 \
    -e NCCL_IB_HCA==roceP2p1s0f0,roceP2p1s0f1,rocep1s0f0,rocep1s0f1 \
    -e NCCL_IB_MERGE_NICS=1 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 \
    -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_LL128_BUFFSIZE=262144 \
    -e NCCL_MAX_NCHANNELS=4 -e NCCL_MIN_NCHANNELS=4 -e NCCL_MIN_TRAFFIC_PER_CHANNEL=512 \
    -e NCCL_MNNVL_ENABLE=0 -e NCCL_NET=IB -e NCCL_NET_PLUGIN=none -e NCCL_NVLS_ENABLE=0 \
    -e NCCL_P2P_DISABLE=1 -e NCCL_PAT_ENABLE=0 -e NCCL_PROTO=^LL128 -e NCCL_RMA_DISABLE=1 \
    -e NCCL_RUNTIME_CONNECT=1 -e NCCL_SHM_DISABLE=1 -e NCCL_SOCKET_IFNAME='${NET_IFACE}' \
    -e NCCL_SWITCHLESS_BIDIRECTIONAL=2 -e 'NCCL_THREAD_THRESHOLDS=-2 -2 -2 1 1 1' \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6 \
    -e SAFETENSORS_FAST_GPU=1 -e SPARKNET_ROCE_ALLGATHER_MAX_BYTES=2097152 \
    -e SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=2097152 -e SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=2097152 \
    -e SPARKNET_ROCE_GID_INDEX=3 -e SPARKNET_ROCE_PEER_HCAS='${hcas}' \
    -e SPARKNET_ROCE_PROXY_CPU=big -e SPARKNET_ROCE_TIMEOUT_MS=10000 -e SPARKNET_ROCE_TOPOLOGY=ring4 \
    -e SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=0 -e SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.2 \
    -e SPARK_DS41F_DSPARK_MAIN_PROJ_TP=1 -e SPARK_DS41F_DSPARK_VOCAB_PARALLEL=1 \
    -e SPARK_DS41_DRAFTER_Q2_SCREEN='${SPARK_DS41_DRAFTER_Q2_SCREEN}' \
    -e SPARK_DS41_ZERO_TAX_ARBITER='${SPARK_DS41_ZERO_TAX_ARBITER}' \
    -e TILELANG_CACHE_DIR=/cache/spark-ds41f/jit/tilelang -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    -e TP_SOCKET_IFNAME='${NET_IFACE}' -e TRITON_CACHE_DIR=/cache/spark-ds41f/jit/triton \
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_CACHE_DIR=/cache/spark-ds41f/jit/vllm \
    -e VLLM_CACHE_ROOT=/cache/spark-ds41f/jit/vllm -e VLLM_DISABLE_PYNCCL=0 \
    -e VLLM_DS41_HEAD_DTYPE=float32 -e VLLM_DS41_PACKED_BF16_LM_HEAD=1 \
    -e VLLM_ENABLE_PCIE_ALLREDUCE=0 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
    -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=900 -e VLLM_HOST_IP='${ip}' \
    -e VLLM_L2_PREFETCH_GRID=2 -e VLLM_L2_PREFETCH_KERNELS=tilelang -e VLLM_LATE_ADMISSION_LAYER=30 \
    -e VLLM_MAX_IMAGE_PIXELS=16777216 -e VLLM_NO_USAGE_STATS=1 -e VLLM_PLUGINS= \
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 -e VLLM_USE_V2_MODEL_RUNNER=1 -e XDG_CACHE_HOME=/cache/spark-ds41f/jit \
    '${IMAGE}' '${MODEL_SNAPSHOT}' \
    --served-model-name deepseek-v4.1-flash --host 0.0.0.0 --port '${PORT}' \
    --tokenizer-mode deepseek_v41 --dtype bfloat16 --tensor-parallel-size 4 \
    --load-format direct --block-size 256 --enable-prefix-caching --enable-prompt-tokens-details \
    --enable-chunked-prefill --max-model-len 1048576 --max-num-seqs 8 --max-parallel-prefills 1 \
    --gpu-memory-utilization 0.82 --max-num-batched-tokens 16384 \
    --kv-cache-memory-bytes 23622320128 --max-cudagraph-capture-size 48 \
    --generation-config vllm --override-generation-config '{\"temperature\":1.0,\"top_p\":1.0}' \
    --engram-config '{\"table_memory\":\"disk\",\"disk_resident_scales\":false,\"projection_tp\":true}' \
    --attention-backend TILELANG --linear-backend tilelang --moe-backend tilelang \
    --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_tensor_parallel_size\":4,\"attention_backend\":\"TILELANG\",\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":true,\"adaptive_verification_row_cost\":0.035}' \
    --jit-monitor-mode off \
    --compilation-config '{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"custom_ops\":[\"all\"],\"cudagraph_capture_sizes\":[1,2,3,4,6,8,12,16,20,24,28,32,40,48]}' \
    --prefix-cache-retention-interval 8192 --long-prefill-token-threshold 16336 \
    --async-scheduling --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice --distributed-executor-backend mp --nnodes 4 \
    --no-scheduler-reserve-full-isl --no-enable-flashinfer-autotune \
    --mm-processor-cache-gb 0 --prefill-yield short --prefill-yield-limit-s 10 \
    --scheduling-policy priority --enable-scale-out \
    --node-rank '${rank}' --master-addr '${MASTER_ADDR}' --master-port '${MASTER_PORT}' ${headless}"
}

t0="$(date +%s)"
for i in 0 1 2 3; do
  launch_rank "${HOSTS[$i]}" "${i}" "${IPS[$i]}" "${PEER_HCAS[$i]}" &
done
wait

echo "[launch_tp4] Waiting for DeepSeek V4.1 Flash TP4 health endpoint on http://${HOSTS[0]}:${PORT}/health..."
for i in $(seq 1 360); do
  if ssh -o BatchMode=yes "${HOSTS[0]}" "curl -fsS http://127.0.0.1:${PORT}/health >/dev/null 2>&1"; then
    echo "[launch_tp4] Ready in $(( $(date +%s) - t0 )) s."
    exit 0
  fi
  sleep 2
done
echo "[launch_tp4] ERROR: timed out waiting for /health" >&2
exit 1
