# syntax=docker/dockerfile:1.7
# DeepSeek V4.1 Flash — Standalone Pure-MIT ds41-fast Engine for NVIDIA DGX Spark GB10 (SM 12.1a, arm64)
# Supports TP=4 (switchless ring), TP=3 (open 2-cable chain), TP=2 (NVMe offload), and TP=1 (NVMe offload)
# on a stock 4 KiB Linux kernel. Compatible with both Docker (--gpus all) and Podman (--device nvidia.com/gpu=all).

ARG RUST_IMAGE=rust:1.85-bookworm
ARG UBUNTU_IMAGE=ubuntu:24.04
ARG CUDA_SERIES=13-5
ARG CUDA_VERSION=13.5

# -----------------------------------------------------------------------------
# Stage 1: Zero-dependency Rust HTTP/OpenAI/Anthropic frontend (ds41-serve)
# -----------------------------------------------------------------------------
FROM ${RUST_IMAGE} AS rust-builder

WORKDIR /src/engines/ds41-fast/front
COPY engines/ds41-fast/front/ ./
RUN cargo build --release --locked 2>/dev/null || cargo build --release

# -----------------------------------------------------------------------------
# Stage 2: Native SM 12.1a CUDA 13.5 C++17 / libibverbs engine (libds41_fast.so)
# -----------------------------------------------------------------------------
FROM ${UBUNTU_IMAGE} AS cuda-builder

ARG DEBIAN_FRONTEND=noninteractive
ARG CUDA_SERIES
ARG CUDA_VERSION
ARG BUILD_JOBS=6

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      gnupg \
      build-essential \
      libibverbs-dev \
      librdmacm-dev \
      rdma-core \
      python3 \
    && curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb \
    && dpkg -i /tmp/cuda-keyring.deb \
    && rm -f /tmp/cuda-keyring.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
      cuda-nvcc-${CUDA_SERIES} \
      cuda-crt-${CUDA_SERIES} \
      libnvvm-${CUDA_SERIES} \
      libnvptxcompiler-${CUDA_SERIES} \
      cuda-cudart-${CUDA_SERIES} \
      cuda-cudart-dev-${CUDA_SERIES} \
      cuda-culibos-dev-${CUDA_SERIES} \
      cuda-driver-dev-${CUDA_SERIES} \
      cccl-${CUDA_SERIES} \
      cuda-nvtx-${CUDA_SERIES} \
      libcublas-${CUDA_SERIES} \
      libcublas-dev-${CUDA_SERIES} \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src/engines/ds41-fast
COPY engines/ds41-fast/ ./

RUN CUDA_ROOT="/usr/local/cuda-${CUDA_VERSION}" \
    && make -j"${BUILD_JOBS}" \
      BUILD=build-docker \
      NVCC="${CUDA_ROOT}/bin/nvcc" \
      NVCC_FLAGS="-std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude -isystem ${CUDA_ROOT}/targets/sbsa-linux/include -L${CUDA_ROOT}/targets/sbsa-linux/lib/stubs" \
      lib-cuda

# -----------------------------------------------------------------------------
# Stage 3: Minimal ARM64 runtime image (Docker + Podman CDI + RoCEv2 + io_uring)
# -----------------------------------------------------------------------------
FROM ${UBUNTU_IMAGE} AS runtime

ARG DEBIAN_FRONTEND=noninteractive
ARG CUDA_VERSION

LABEL org.opencontainers.image.title="DeepSeek V4.1 Flash — ds41-fast (NVIDIA DGX Spark GB10 SM 12.1a)" \
      org.opencontainers.image.description="Pure-MIT C++17/CUDA 13.5 sm_121a + Rust engine for 100% native DeepSeek V4.1 Flash across TP4, 2-cable TP3, TP2 SSD, and TP1 SSD" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      libibverbs1 \
      ibverbs-providers \
      ibverbs-utils \
      rdma-core \
      libnuma1 \
      python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/ds41

# Install engine binary, CUDA shared library, side-by-side cuBLASLt 13.5 runtime, and helper scripts
COPY --from=rust-builder /src/engines/ds41-fast/front/target/release/ds41-serve /usr/local/bin/ds41-serve
COPY --from=cuda-builder /src/engines/ds41-fast/build-docker/libds41_fast.so /opt/ds41/lib/libds41_fast.so
COPY --from=cuda-builder /usr/local/cuda-${CUDA_VERSION}/targets/sbsa-linux/lib/libcublas*.so* /opt/ds41/cuda135/lib/
COPY engines/ds41-fast/scripts/seccomp-io-uring.json /opt/ds41/scripts/seccomp-io-uring.json
COPY engines/ds41-fast/scripts/fleet-doctor.py /opt/ds41/scripts/fleet-doctor.py
COPY engines/ds41-fast/scripts/check_chain2.py /opt/ds41/scripts/check_chain2.py
COPY engines/ds41-fast/scripts/cluster*.conf.example /opt/ds41/scripts/
COPY scripts/bench.py /opt/ds41/scripts/bench.py

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    DS41_LIB=/opt/ds41/lib/libds41_fast.so \
    DS41_CUDA_LIB_DIR=/opt/ds41/cuda135/lib \
    MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=131072

EXPOSE 8199

ENTRYPOINT ["/usr/local/bin/ds41-serve", "--lib", "/opt/ds41/lib/libds41_fast.so"]
CMD ["--help"]
