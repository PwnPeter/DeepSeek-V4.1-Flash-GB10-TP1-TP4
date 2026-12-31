#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch DeepSeek V4.1 Flash (100% Native FP8/MXFP4/BF16, Vision Active, 1M Context)
# across 4x NVIDIA DGX Spark GB10 in a switchless 200 GbE RoCEv2 ring (TP=4).
#
# Stack: CUDA 13.5 + TileLang v0.1.16 + sparknet 0.9.4 DirectMesh RoCE-only +
#        8-way SLRU Disk-Engram + DSpark-7 + CopyDrafts (stock 4 KiB kernel supported).
#
# Configure your cluster via environment variables before launching:
#   SPARK_HOSTS="spark-0 spark-1 spark-2 spark-3"
#   SPARK_IPS="198.51.100.1 198.51.100.2 198.51.100.3 198.51.100.4"
#   MODEL_HUB_DIR="/path/to/huggingface/hub"
#   CACHE_DIR="/path/to/cache/deepseek41"
set -euo pipefail

IMAGE="${IMAGE:-spark-ds41f:cu135-slru}"
CONTAINER_NAME="${CONTAINER_NAME:-ds41f-tp4}"
MODEL_HUB_DIR="${MODEL_HUB_DIR:-/path/to/huggingface/hub}"
MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe}"
CACHE_DIR="${CACHE_DIR:-/path/to/cache/deepseek41}"

read -r -a HOSTS <<< "${SPARK_HOSTS:-spark-0 spark-1 spark-2 spark-3}"
read -r -a IPS   <<< "${SPARK_IPS:-198.51.100.1 198.51.100.2 198.51.100.3 198.51.100.4}"
MASTER_ADDR="${MASTER_ADDR:-${IPS[0]}}"
MASTER_PORT="${MASTER_PORT:-9999}"
PORT="${PORT:-8000}"
NET_IFACE="${NET_IFACE:-enp1s0f0np0}"
CPUSET_CPUS="${CPUSET_CPUS:-0-9,15-19}"
MEMORY_LIMIT="${MEMORY_LIMIT:-112g}"

# Default ring4 ConnectX-7 HCA peer & subnet maps per rank (adjust to your cabling)
# Note: Do NOT pass SPARKNET_ROCE_GID_INDEX (removed in sparknet 0.9.4); use SPARKNET_ROCE_SUBNETS.
PEER_HCAS=(
  '{"3":["rocep1s0f1","roceP2p1s0f1"],"1":["rocep1s0f0","roceP2p1s0f0"]}'
  '{"0":["rocep1s0f1","roceP2p1s0f1"],"2":["rocep1s0f0","roceP2p1s0f0"]}'
  '{"1":["rocep1s0f1","roceP2p1s0f1"],"3":["rocep1s0f0","roceP2p1s0f0"]}'
  '{"2":["rocep1s0f1","roceP2p1s0f1"],"0":["rocep1s0f0","roceP2p1s0f0"]}'
)
ROCE_SUBNETS=(
  '{"rocep1s0f0":"198.51.100.0/24","roceP2p1s0f0":"198.51.101.0/24","rocep1s0f1":"198.51.106.0/24","roceP2p1s0f1":"198.51.107.0/24"}'
  '{"rocep1s0f0":"198.51.102.0/24","roceP2p1s0f0":"198.51.103.0/24","rocep1s0f1":"198.51.100.0/24","roceP2p1s0f1":"198.51.101.0/24"}'
  '{"rocep1s0f0":"198.51.104.0/24","roceP2p1s0f0":"198.51.105.0/24","rocep1s0f1":"198.51.102.0/24","roceP2p1s0f1":"198.51.103.0/24"}'
  '{"rocep1s0f0":"198.51.106.0/24","roceP2p1s0f0":"198.51.107.0/24","rocep1s0f1":"198.51.104.0/24","roceP2p1s0f1":"198.51.105.0/24"}'
)

if [ "${#HOSTS[@]}" -ne 4 ] || [ "${#IPS[@]}" -ne 4 ]; then
  echo "ERROR: SPARK_HOSTS and SPARK_IPS must each specify 4 nodes." >&2
  exit 1
fi

stop_all() {
  for h in "${HOSTS[@]}"; do
    ssh -n -o BatchMode=yes "${h}" "docker rm -f ${CONTAINER_NAME} >/dev/null 2>&1 || true" &
  done
  wait
}
stop_all

for rank in 0 1 2 3; do
  host="${HOSTS[$rank]}"
  ip="${IPS[$rank]}"
  hcas="${PEER_HCAS[$rank]}"
  subnets="${ROCE_SUBNETS[$rank]}"
  headless=""
  [ "${rank}" != "0" ] && headless="--headless"
  ssh -n -o BatchMode=yes "${host}" "mkdir -p ${CACHE_DIR} && chmod 777 ${CACHE_DIR} && docker run -d --name ${CONTAINER_NAME} \
    --network=host --ipc=host --gpus=all \
    --device=/dev/infiniband:/dev/infiniband:rwm \
    --cap-add=IPC_LOCK \
    --ulimit=memlock=-1:-1 --ulimit=stack=67108864:67108864 --ulimit=core=0 \
    --security-opt=seccomp=unconfined --security-opt=label=disable \
    --shm-size=16g --memory=${MEMORY_LIMIT} --memory-swap=${MEMORY_LIMIT} \
    --cpuset-cpus=${CPUSET_CPUS} \
    -v ${MODEL_HUB_DIR}:/hub:ro \
    -v ${CACHE_DIR}:/cache:rw \
    -e CUDA_CACHE_MAXSIZE=4294967296 -e CUDA_CACHE_PATH=/cache/spark-ds41f/jit/nv-compute \
    -e CUDA_DEVICE_MAX_CONNECTIONS=32 -e DO_NOT_TRACK=1 -e GLOO_SOCKET_IFNAME=${NET_IFACE} \
    -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE=1 -e MALLOC_ARENA_MAX=2 \
    -e MALLOC_MMAP_THRESHOLD_=1048576 -e MAX_JOBS=2 \
    -e NCCL_ALGO=Ring -e NCCL_BUFFSIZE=4194304 -e NCCL_COLLNET_ENABLE=0 -e NCCL_CROSS_NIC=1 \
    -e NCCL_CUMEM_ENABLE=1 -e NCCL_CUMEM_HOST_ENABLE=0 -e NCCL_DEBUG=WARN \
    -e NCCL_GIN_ENABLE=0 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_DISABLE=0 \
    -e NCCL_IB_HCA==roceP2p1s0f0,roceP2p1s0f1,rocep1s0f0,rocep1s0f1 \
    -e NCCL_IB_MERGE_NICS=1 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 \
    -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_IGNORE_CPU_AFFINITY=1 \
    -e NCCL_MAX_NCHANNELS=4 -e NCCL_MIN_NCHANNELS=4 -e NCCL_MIN_TRAFFIC_PER_CHANNEL=512 \
    -e NCCL_MNNVL_ENABLE=0 -e NCCL_NET=IB -e NCCL_NET_PLUGIN=none -e NCCL_NVLS_ENABLE=0 \
    -e NCCL_P2P_DISABLE=1 -e NCCL_PAT_ENABLE=0 -e NCCL_PROTO=^LL128 -e NCCL_PROXY_CPUSET=0-4 \
    -e NCCL_RMA_DISABLE=1 -e NCCL_RUNTIME_CONNECT=1 -e NCCL_SHM_DISABLE=1 \
    -e NCCL_SOCKET_IFNAME=${NET_IFACE} -e NCCL_SWITCHLESS_BIDIRECTIONAL=2 \
    -e \"NCCL_THREAD_THRESHOLDS=-2 -2 -2 1 1 1\" -e OMP_NUM_THREADS=8 \
    -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6 -e SAFETENSORS_FAST_GPU=1 \
    -e SPARKNET_ROCE_ALLGATHER_MAX_BYTES=4194304 \
    -e SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=4194304 \
    -e SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=4194304 \
    -e SPARKNET_ROCE_DIRECT_MESH_MB=544 \
    -e SPARKNET_ROCE_HOST_WAKE=1 -e SPARKNET_ROCE_IDLE_SPIN_MS=25 \
    -e SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=16777216 \
    -e SPARKNET_ROCE_PEER_HCAS='${hcas}' \
    -e SPARKNET_ROCE_PREFILL_POLL_BUSY=1 -e SPARKNET_ROCE_PROXY_CPU=big \
    -e SPARKNET_ROCE_SUBNETS='${subnets}' \
    -e SPARKNET_ROCE_TIMEOUT_MS=120000 -e SPARKNET_ROCE_TOPOLOGY=ring4 \
    -e TILELANG_CACHE_DIR=/cache/spark-ds41f/jit/tilelang -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    -e TP_SOCKET_IFNAME=${NET_IFACE} -e TRANSFORMERS_OFFLINE=1 \
    -e TRITON_CACHE_DIR=/cache/spark-ds41f/jit/triton \
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_CACHE_DIR=/cache/spark-ds41f/jit/vllm \
    -e VLLM_CACHE_ROOT=/cache/spark-ds41f/jit/vllm -e VLLM_DISABLE_PYNCCL=1 \
    -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=900 \
    -e VLLM_HOST_IP=${ip} -e VLLM_MAX_IMAGE_PIXELS=16777216 -e VLLM_NO_USAGE_STATS=1 \
    -e VLLM_PLUGINS= -e VLLM_SHARE_PYNCCL_COMMS=1 -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
    -e XDG_CACHE_HOME=/cache/spark-ds41f/jit \
    ${IMAGE} ${MODEL_SNAPSHOT} \
    --served-model-name deepseek-v4.1-flash --host 0.0.0.0 --port ${PORT} \
    --tokenizer-mode deepseek_v41 --dtype bfloat16 --tensor-parallel-size 4 \
    --load-format direct --block-size 256 --enable-prefix-caching --enable-prompt-tokens-details \
    --enable-per-request-metrics --enable-chunked-prefill --max-model-len 1048576 \
    --max-num-seqs 64 --max-parallel-prefills 1 --gpu-memory-utilization 0.82 \
    --max-num-batched-tokens 18816 --kv-cache-memory-bytes 17716740096 \
    --max-cudagraph-capture-size 384 \
    --generation-config vllm --override-generation-config '{\"temperature\":1.0,\"top_p\":1.0}' \
    --engram-config '{\"table_memory\":\"disk\",\"disk_resident_scales\":false,\"projection_tp\":true}' \
    --attention-backend TILELANG --linear-backend tilelang --moe-backend tilelang \
    --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":7,\"draft_tensor_parallel_size\":4,\"attention_backend\":\"TILELANG\",\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":true,\"adaptive_verification_row_cost\":0.035,\"copy_drafts_max_drafts\":30,\"adaptive_verification_c1_concave\":true}' \
    --jit-monitor-mode off \
    --compilation-config '{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"custom_ops\":[\"all\"],\"cudagraph_capture_sizes\":[1,2,3,4,6,8,12,16,20,24,28,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,208,224,240,256,272,288,304,320,336,352,368,384]}' \
    --prefix-cache-retention-interval 8192 --long-prefill-token-threshold 18432 \
    --async-scheduling --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice --distributed-executor-backend mp --nnodes 4 \
    --no-scheduler-reserve-full-isl --no-enable-flashinfer-autotune \
    --limit-mm-per-prompt '{\"image\":67}' --mm-processor-cache-gb 0 \
    --prefill-yield short --prefill-yield-limit-s 10 --renderer-num-workers 8 \
    --additional-config '{\"ced\":{\"prefix_extend\":true,\"replay_window\":128},\"dead_rows_tau\":0.2,\"display_carveout_weights\":false,\"draft_quantization\":true,\"l2_prefetch\":{\"enabled\":true,\"ffn_mb\":12,\"grid\":4,\"next_mb\":15,\"wo_bands\":\"17-32=10\",\"wo_mb\":15},\"scheduler\":{\"idle_burst_coalesce_ms\":20,\"idle_burst_quiet_ms\":0.4,\"late_admission_layer\":30,\"prefill_layer_segments\":{\"boundaries\":[2,5,8,11,14,17,20],\"enabled\":true,\"max_interleave_steps\":1,\"min_tokens\":4096}},\"sink\":{\"bos_cos_threshold\":0.7,\"enabled\":true,\"low_threshold\":40000.0,\"threshold\":70000.0}}' \
    --node-rank ${rank} --master-addr ${MASTER_ADDR} --master-port ${MASTER_PORT} ${headless}" &
done
wait

echo "Waiting for DeepSeek V4.1 Flash TP4 on http://127.0.0.1:${PORT}/health ..."
for i in $(seq 1 450); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "READY (TP4)!"
    exit 0
  fi
  sleep 2
done
echo "ERROR: TP4 timed out waiting for /health" >&2
exit 1
