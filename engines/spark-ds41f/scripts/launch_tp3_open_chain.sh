#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch DeepSeek V4.1 Flash (100% Native FP8/MXFP4/BF16, Vision Active, 512K Context)
# across 3x NVIDIA DGX Spark GB10 on a switchless 2-cable open chain (End0 <-> Mid <-> End1)
# using FujitsuPolycom/net-sircl ConnectX-7 hardware relay — zero switch, zero triangle,
# stock 4 KiB Linux kernel supported.
#
# Stack: CUDA 13.5 + TileLang v0.1.16 + 8-way SLRU Disk-Engram (4M rows) + DSpark-7 +
#        CopyDrafts + PyNCCL uint32/uint64 & SPARKNET_DISABLE_ONESHOT shims.
#
# Configure your 3-node open chain (in physical cable order: End0 Mid End1):
#   SPARK_HOSTS="spark-0 spark-1 spark-2"
#   MASTER_ADDR="198.51.100.1"
#   MGMT_IFACE="eth0"
#   MODEL_HUB_DIR="/path/to/huggingface/hub"
#   CACHE_DIR="/path/to/cache/deepseek41-tp3"
#   NET_SIRCL_DIR="/opt/net-sircl"
set -euo pipefail

IMAGE="${IMAGE:-spark-ds41f:cu135-slru}"
CONTAINER_NAME="${CONTAINER_NAME:-ds41f-tp3-chain}"
MODEL_HUB_DIR="${MODEL_HUB_DIR:-/path/to/huggingface/hub}"
MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe}"
CACHE_DIR="${CACHE_DIR:-/path/to/cache/deepseek41-tp3}"
NET_SIRCL_DIR="${NET_SIRCL_DIR:-/opt/net-sircl}"

read -r -a HOSTS <<< "${SPARK_HOSTS:-spark-0 spark-1 spark-2}"
MASTER_ADDR="${MASTER_ADDR:-198.51.100.1}"
MASTER_PORT="${MASTER_PORT:-29999}"
PORT="${PORT:-8000}"
MGMT_IFACE="${MGMT_IFACE:-eth0}"
# Reserve cores 0-4 for ConnectX-7 net-sircl hardware relay / softirqs
CPUSET_CPUS="${CPUSET_CPUS:-5-9,15-19}"
MEMORY_LIMIT="${MEMORY_LIMIT:-112g}"
ENGRAM_CACHE_ROWS="${SPARK_DS41F_ENGRAM_CACHE_ROWS:-4194304}"

TOPO="/tmp/ds41f-tp3-chain.topology"
FACTS="/tmp/ds41f-tp3-chain.facts.json"

if [ "${#HOSTS[@]}" -ne 3 ]; then
  echo "ERROR: SPARK_HOSTS must specify 3 nodes in physical open-chain order (End0 Mid End1)." >&2
  exit 1
fi

stop_all() {
  for h in "${HOSTS[@]}"; do
    ssh -n -o BatchMode=yes "${h}" "docker rm -f ${CONTAINER_NAME} >/dev/null 2>&1 || true" &
  done
  wait
}
stop_all

cat > "${TOPO}" <<EOF
# Switchless 2-cable open-chain topology (End0 <-> Mid [CX-7 relay] <-> End1)
hosts ${HOSTS[0]} ${HOSTS[1]} ${HOSTS[2]}
cabling path
EOF

FACTS_TMP="$(mktemp -d)"
trap 'rm -rf "${FACTS_TMP}"' EXIT
for h in "${HOSTS[@]}"; do
  scp -q "${TOPO}" "${h}:${TOPO}"
  ssh -n -o BatchMode=yes "${h}" "sudo -n ${NET_SIRCL_DIR}/bin/fabric-tool facts --topology ${TOPO} --host ${h}" > "${FACTS_TMP}/${h}.json"
done
python3 - "${FACTS_TMP}" "${FACTS}" "${HOSTS[@]}" <<'PY'
import json, pathlib, sys
d, out_p, hosts = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3:]
merged = []
for pos, h in enumerate(hosts):
    doc = json.loads((d / f"{h}.json").read_text())
    entries = doc.get("hosts") or []
    match = next((e for e in entries if e.get("name") == h), entries[0])
    e = dict(match)
    e["name"] = h
    e["position"] = pos
    merged.append(e)
out_p.write_text(json.dumps({"schema": "fabric-tool-facts/v1", "hosts": merged}, indent=2) + "\n")
PY

for h in "${HOSTS[@]}"; do
  scp -q "${FACTS}" "${h}:${FACTS}"
  # Redirect stdin/stdout/stderr so background fabric-tool-marker never holds SSH open
  ssh -n -o BatchMode=yes "${h}" "mkdir -p ${CACHE_DIR} && chmod 777 ${CACHE_DIR} && sudo -n ${NET_SIRCL_DIR}/bin/fabric-tool apply --topology ${TOPO} --host ${h} --facts ${FACTS} --execute </dev/null >/tmp/ft-apply.log 2>&1"
  ssh -n -o BatchMode=yes "${h}" "sudo -n ${NET_SIRCL_DIR}/bin/fabric-tool verify --topology ${TOPO} --host ${h} --facts ${FACTS}"
done

for idx in 0 1 2; do
  h="${HOSTS[$idx]}"
  headless=""
  [ "${idx}" != "0" ] && headless="--headless"
  ssh -n -o BatchMode=yes "${h}" "docker run -d --name ${CONTAINER_NAME} \
    --network=host --ipc=host --gpus=all \
    --device=/dev/infiniband:/dev/infiniband:rwm \
    --cap-add=IPC_LOCK \
    --ulimit=memlock=-1:-1 --ulimit=stack=67108864:67108864 --ulimit=core=0 \
    --security-opt=seccomp=unconfined --security-opt=label=disable \
    --shm-size=16g --memory=${MEMORY_LIMIT} --memory-swap=${MEMORY_LIMIT} \
    --mount=type=bind,source=/dev/dri/by-path/pci-000f:01:00.0-card,target=/dev/dri/card0 \
    --device-cgroup-rule=\"c 226:* rw\" --cpuset-cpus=${CPUSET_CPUS} \
    -v ${MODEL_HUB_DIR}:/hub:ro \
    -v ${CACHE_DIR}:/cache:rw \
    -v ${NET_SIRCL_DIR}:/opt/net-sircl:ro \
    -v ${TOPO}:/etc/net-sircl.topology:ro \
    -e SPARKNET_DISABLE_ONESHOT=1 -e EXP_DISABLE_SPARKNET_ONESHOT=1 \
    -e SPARK_DS41F_ENGRAM_CACHE_ROWS=${ENGRAM_CACHE_ROWS} \
    -e NCCL_NET_PLUGIN=/opt/net-sircl/lib/libnccl-net-sircl.so -e NCCL_NET=sircl \
    -e NET_SIRCL_TOPOLOGY=/etc/net-sircl.topology -e NET_SIRCL_POSITION=${idx} \
    -e NCCL_ALGO=Ring -e NCCL_MAX_NCHANNELS=8 \
    -e NCCL_SOCKET_IFNAME=${MGMT_IFACE} -e GLOO_SOCKET_IFNAME=${MGMT_IFACE} -e TP_SOCKET_IFNAME=${MGMT_IFACE} \
    -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 \
    -e NCCL_NVLS_ENABLE=0 -e NCCL_COLLNET_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 \
    -e NCCL_DEBUG=WARN -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    -e CUDA_CACHE_MAXSIZE=4294967296 -e CUDA_CACHE_PATH=/cache/spark-ds41f/jit/nv-compute \
    -e CUDA_DEVICE_MAX_CONNECTIONS=32 -e DO_NOT_TRACK=1 -e HF_HOME=/cache/huggingface \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e MALLOC_ARENA_MAX=2 \
    -e MALLOC_MMAP_THRESHOLD_=1048576 -e MAX_JOBS=2 -e OMP_NUM_THREADS=8 \
    -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6 \
    -e SAFETENSORS_FAST_GPU=1 -e TILELANG_CACHE_DIR=/cache/spark-ds41f/jit/tilelang \
    -e TRITON_CACHE_DIR=/cache/spark-ds41f/jit/triton -e VLLM_CACHE_DIR=/cache/spark-ds41f/jit/vllm \
    -e VLLM_CACHE_ROOT=/cache/spark-ds41f/jit/vllm -e XDG_CACHE_HOME=/cache/spark-ds41f/jit \
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_DISABLE_PYNCCL=0 -e VLLM_SHARE_PYNCCL_COMMS=1 \
    -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=900 \
    -e VLLM_MAX_IMAGE_PIXELS=16777216 -e VLLM_NO_USAGE_STATS=1 -e VLLM_PLUGINS= \
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
    ${IMAGE} ${MODEL_SNAPSHOT} \
    --served-model-name deepseek-v4.1-flash --host 0.0.0.0 --port ${PORT} \
    --tokenizer-mode deepseek_v41 --dtype bfloat16 --tensor-parallel-size 3 \
    --load-format direct --block-size 256 --enable-prefix-caching --enable-prompt-tokens-details \
    --enable-per-request-metrics --enable-chunked-prefill --max-model-len 524288 \
    --max-num-seqs 8 --max-parallel-prefills 1 --gpu-memory-utilization 0.82 \
    --max-num-batched-tokens 15456 --kv-cache-memory-bytes 2362232012 \
    --max-cudagraph-capture-size 64 \
    --generation-config vllm --override-generation-config '{\"temperature\":1.0,\"top_p\":1.0}' \
    --engram-config '{\"table_memory\":\"disk\",\"disk_resident_scales\":false,\"projection_tp\":true}' \
    --attention-backend TILELANG --linear-backend tilelang --moe-backend tilelang \
    --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":7,\"draft_tensor_parallel_size\":3,\"attention_backend\":\"TILELANG\",\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":true,\"adaptive_verification_row_cost\":0.035,\"copy_drafts_max_drafts\":30,\"adaptive_verification_c1_concave\":true}' \
    --jit-monitor-mode off \
    --compilation-config '{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"custom_ops\":[\"all\"],\"cudagraph_capture_sizes\":[1,2,3,4,6,8,12,16,20,24,28,32,40,48,56,64]}' \
    --prefix-cache-retention-interval 512 --long-prefill-token-threshold 15360 \
    --async-scheduling --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice --distributed-executor-backend mp --nnodes 3 \
    --no-scheduler-reserve-full-isl --no-enable-flashinfer-autotune \
    --limit-mm-per-prompt '{\"image\":67}' --mm-processor-cache-gb 0 \
    --prefill-yield short --prefill-yield-limit-s 10 --renderer-num-workers 4 \
    --additional-config '{\"ced\":{\"prefix_extend\":true,\"replay_window\":128},\"dead_rows_tau\":0.2,\"display_carveout_weights\":true,\"draft_quantization\":true,\"l2_prefetch\":{\"enabled\":true,\"ffn_mb\":15,\"grid\":4,\"next_mb\":15,\"wo_bands\":\"17-32=12\",\"wo_mb\":15},\"scheduler\":{\"idle_burst_coalesce_ms\":20,\"idle_burst_quiet_ms\":0.4,\"late_admission_layer\":30,\"prefill_layer_segments\":{\"boundaries\":[2,5,8,11,14,17,20],\"enabled\":true,\"max_interleave_steps\":1,\"min_tokens\":4096}},\"sink\":{\"bos_cos_threshold\":0.7,\"enabled\":true,\"low_threshold\":40000.0,\"threshold\":70000.0}}' \
    --node-rank ${idx} --master-addr ${MASTER_ADDR} --master-port ${MASTER_PORT} ${headless}" &
done
wait

echo "Waiting for DeepSeek V4.1 Flash TP3 2-cable on http://127.0.0.1:${PORT}/health ..."
for i in $(seq 1 450); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "READY (TP3 2-cable open chain)!"
    exit 0
  fi
  sleep 2
done
echo "ERROR: TP3 timed out waiting for /health" >&2
exit 1
