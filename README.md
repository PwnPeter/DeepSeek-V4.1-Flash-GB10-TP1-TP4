<h1 align="center">DeepSeek V4.1 Flash on DGX Spark GB10 (<code>TP4 · TP3 · TP2 · TP1</code>)</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 (1x-4x) · DeepSeek V4.1 Flash · 100% Native · Vision Active · 0 ULP · MIT">
</p>

<p align="center">
  Pure-MIT standalone <strong>C++17 / CUDA 13.5 <code>sm_121a</code> / <code>libibverbs</code> / zero-dependency Rust</strong> engine (<code>engines/ds41-fast/</code>) running <strong>100% native FP8/MXFP4/BF16 DeepSeek V4.1 Flash</strong> on <strong>1× to 4× NVIDIA DGX Spark GB10</strong> — stock <code>4 KiB</code> Linux kernel, <strong>active Vision</strong>, <strong>zero-latency hybrid speculative decoding (Adaptive MTP + EditCopy)</strong>, and <strong>16/16 live <code>EXACT_512</code></strong> bit-exact parity (<code>0 ULP</code> across all four topologies). At a quiet 2,000 MHz cap, <code>v1.3.0</code> eliminates register spills across 13 hot <code>sm_121a</code> kernels (<code>39 → 26</code> spilling kernels, <code>-29.5%</code> spill stores) for <strong>15,824 tok/s</strong> (80K, <strong>+3.8%</strong>) / <strong>15,040 tok/s</strong> (138.7K, <strong>+5.5%</strong>) prefill and <strong>384.2 C4 / 561.9 C8</strong> on TP4, delivers full native <strong>2-cable open-chain TP3</strong> serving (<strong>12,254 PP · 265.0 C4 · 404.3 C8 · 0.52 s Vision RoCE · 0 packet_seq_err</strong>, <strong>+39%–45%</strong> over <code>v1.2.0</code>), and qualifies <strong>100% native NVMe SSD offload</strong> on <strong>TP2 (7,748 PP · 89.2 code · 209.1 C8)</strong> and <strong>TP1 (3,340 PP · 22.2 code · 42.2 C4)</strong>.
</p>

<p align="center">
  <a href="#four-topology-benchmarks">Benchmarks</a> ·
  <a href="#zero-latency-hybrid-speculative-decoding">Hybrid Speculation</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#docker--podman-quick-start">Docker &amp; Podman</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Prompt 80K: 15,824 tok/s (TP4) · Decode 1u: 87.3 prose / 169.7 code · Decode 8u: 561.9 tok/s · 100K Context: 83.9 tok/s" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="DeepSeek V4.1 Flash on NVIDIA DGX Spark GB10 (273 GB/s UMA/node) — 4 Topologies vs Community Stacks" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Every benchmark below was measured strictly below stock GPU boost frequency** on the same GB10 silicon:
> - **GPU clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) on all active GB10 nodes vs 3,003 MHz stock boost (**-33.4%**; live telemetry `1,989–1,995 MHz`). Community peers benchmark at **2,200 MHz** (`knapcio/ds41-fast`, `MiaAI-Lab`), **2,420 MHz** (`PenK1nG`), or a **3,003 MHz** clock lock (`tu95/sparking`); uncapped clusters achieve proportionally higher prefill and GEMM throughput.
> - **Platform & fidelity:** 1×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 2×200 GbE ConnectX-7 RoCEv2, stock `4 KiB` Linux kernel), **100% native FP8/MXFP4/BF16 target weights** (zero requantization), **active Vision** across all four topologies (`0.39 s` TP4 · `0.52 s` TP3 RoCE · `2.47 s` TP2 SSD · `9.48 s` TP1 SSD), Math / Tools / Reasoning `PASS`, and **16/16 live `EXACT_512` (`4/4` per topology, `0 ULP`)** verified against each topology's own live `DS41_SPEC_K=0` autoregressive witness.

---

## Four-Topology Benchmarks

### Live Measurements Across 4× / 3× / 2× / 1× GB10 (Quiet 2,000 MHz Cap · Stock 4 KiB Kernel · 100% Native)

| Workload | TP4 (4× Ring) | TP3 (3× 2-Cable) | TP2 (2× SSD) | TP1 (1× SSD) |
| :--- | ---: | ---: | ---: | ---: |
| Prompt 80K | **15,824 tok/s** | **12,254 tok/s** | **7,748 tok/s** | **3,150 tok/s** |
| Prompt 138.7K | **15,040 tok/s** | **12,167 tok/s** | **7,210 tok/s** | **3,340 tok/s** |
| Prose (1 user) | **87.3 tok/s** | **61.7 tok/s** | **45.1 tok/s** | **14.9 tok/s** |
| Code (1 user) | **169.7 tok/s** | **123.8 tok/s** | **89.2 tok/s** | **22.2 tok/s** |
| Code Greedy (1 user) | **179.7 tok/s** | **128.3 tok/s** | **68.0 tok/s** | **20.7 tok/s** |
| Decode (4 users) | **384.2 tok/s** | **265.0 tok/s** | **175.3 tok/s** | **42.2 tok/s** |
| Decode (8 users) | **561.9 tok/s** | **404.3 tok/s** | **209.1 tok/s** | **30.7 tok/s** |
| 100K Context (1 user) | **83.9 tok/s** | **62.1 tok/s** | **37.7 tok/s** | **10.5 tok/s** |
| 4× 100K Context (4/4) | **270.5 tok/s** | **212.3 tok/s** | **166.4 tok/s** | **35.1 tok/s** |
| Vision Smoke | **0.39 s** | **0.52 s** | **2.47 s** | **9.48 s** |
| Cold Boot | **98 s** | **93 s** | **57 s** | **62 s** |
| Live AR `EXACT_512` | **4/4 (0 ULP)** | **4/4 (0 ULP)** | **4/4 (0 ULP)** | **4/4 (0 ULP)** |

<sub>*Measured 2026-12-31 with identical deterministic prompts (`scripts/bench.py`, `2,000 MHz` cap, CUDA 13.5.79 build, `ds41-serve` SHA-256 `2e75b1f4`, `libds41_fast.so` SHA-256 `12b05382`). TP4 vs `v1.2.0` warm apples-to-apples (`63 °C` vs `62 °C`): +3.8% 80K PP (`15,242 → 15,824`, peak `15,965`), +5.5% 138.7K PP (`14,250 → 15,040`), +1.1% C4 (`380.1 → 384.2`), -3.2% 4×100K wall (`60.2 s → 58.2 s`). Native 2-cable open-chain TP3 (`DS41_TP3_CHAIN2=1`, `0 0 0 0` `packet_seq_err`, `vision_bcast="roce"`) jumps +39.0% 80K PP, +39.8% 138.7K PP, +45.0% C4, and -48% boot vs `v1.2.0`'s `spark-ds41f` TP3 failover. TP2 holds `269/384` experts in RAM and TP1 holds `132/384` experts in RAM (`1,968 MiB` GB10 display carve-out active) with `O_DIRECT` `io_uring` NVMe offload. All four topologies passed `4/4` 100K needles and `4/4` live AR `EXACT_512` parity.*</sub>

---

## Zero-Latency Hybrid Speculative Decoding

DeepSeek V4.1 Flash does not currently have public DFlash-2 draft weights. Instead of waiting or trading away exactness, `v1.3.0` runs a **zero-latency lossless hybrid speculative pipeline** by default with **0% switching overhead** and **0-ULP bit-exact verification**:

| Component | Default Role | Live Speculative Gain vs AR (`DS41_SPEC_K=0`) |
| :--- | :--- | :--- |
| **Adaptive DSpark MTP (`adapt_blk`)** | Fast 4-step block warmup + certified `int8` (`0-ULP`) LM-head screening for prose, math, and reasoning | **TP4:** `58.6 → 179.7 tok/s` (**3.07×**) · **TP3:** `43.2 → 128.3 tok/s` (**2.97×**) |
| **Multi-User EditCopy (`CHATS=8`)** | Zero-GPU-cost suffix & edit-copy drafting across up to 8 concurrent chats for code and structured JSON | **TP2:** `28.5 → 89.2 tok/s` (**3.13×**) · **TP1:** `12.0 → 22.2 tok/s` (**1.85×**) |
| **Shared-Gumbel Lossless Verifier** | Strictly batch-invariant (`0 ULP`) exact acceptance across `TP4`, `TP3`, `TP2`, and `TP1` | **16/16 `EXACT_512` bit-exact** against live AR on all four topologies |

---

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Setup | Weights | Prompt ~128K | Prose (1u) |
| :--- | :--- | :--- | ---: | ---: |
| **This Engine v1.3.0 (TP4)** | **4× Ring · 2.0 GHz cap** | **Native** | **15,040 tok/s** | **87.3 tok/s** |
| **This Engine v1.3.0 (TP3)** | **3× 2-Cable · 2.0 GHz cap** | **Native** | **12,167 tok/s** | **61.7 tok/s** |
| **This Engine v1.3.0 (TP2)** | **2× Direct SSD · 2.0 GHz cap** | **Native** | **7,210 tok/s** | **45.1 tok/s** |
| **This Engine v1.3.0 (TP1)** | **1× Local SSD · 2.0 GHz cap** | **Native** | **3,340 tok/s** | **14.9 tok/s** |
| [tu95/sparking v0.4.1](https://github.com/tu95/sparking) | 4× Ring · 3.0 GHz lock | Native | 19,546 tok/s | 99.0 tok/s |
| [Upstream ds41-fast v0.21.0](https://github.com/knapcio/ds41-fast) | 4× Ring · 2.2 GHz cap | Native | 18,441 tok/s | 96.6 tok/s |
| [Upstream ds41-fast v0.21.0](https://github.com/knapcio/ds41-fast) | 3× Triangle · 2.2 GHz cap | Native | 14,782 tok/s | 73.7 tok/s |
| [MiaAI-Lab v1.10](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) | 4× Switch · 2.2 GHz cap | Native | 14,810 tok/s | 100.2 tok/s |
| [PenK1nG v0.8.0](https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark) | 2× Direct · 2.42 GHz | 3.04 bpw | 7,368 tok/s | 86.3 tok/s |
| [MiaAI-Lab v1.5.2](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) | 2× Direct · 2.2 GHz | EXL3 2.9 | 2,656 tok/s | 66.2 tok/s |

<sub>*Verified 2026-12-31 directly from each public repository on identical GB10 silicon (273 GB/s UMA/node). At a quiet `2.0 GHz` cap, `v1.3.0` TP4 beats `2.2 GHz` `MiaAI-Lab v1.10` (`15,040` vs `14,810`) and upstream `ds41-fast v0.21.0` on the same harness (`561.9` vs `506.3` C8, `+11.0%`; `384.2` vs `343.2` C4, `+12.0%`), while **1× GB10 100% Native TP1 SSD (`3,340 tok/s`)** outperforms **2× GB10 quantized `EXL3 2.9 bpw` (`2,656 tok/s`)** on 138.7K prefill. Vanilla `vLLM`, `SGLang`, `llama.cpp`, `TensorRT-LLM`, and `Strata` have no verified public GB10 DeepSeek-V4.1-Flash benchmarks as of 2026-12-31.*</sub>

---

## Key Optimizations

- **0-ULP `sm_121a` Register-Spill Elimination (`engines/ds41-fast/include/`):** Audited with `nvcc 13.5.79 -Xptxas=-v`, reducing spilling kernels across `libds41_fast.so` from **`39 → 26`** (`-29.5%` spill stores, `-24.9%` spill loads) — eliminating spills to `0B/0B` in `dspark_int8_head_mma` (`144B/168B → 0B/0B`), all 6 `dspark_int8_head_gemv` kernels, both `wormhole_p15o` kernels, both `z2b_rides_idx_wqb_plus_iw` kernels, and `prefill_wob_canon4<3>` (`<4>` halved `16B/24B → 8B/8B`), verified with `check-lib-sass` (`670` overlapped copies, `0` early reads).
- **Full Native 2-Cable Open-Chain TP3 Serving (`DS41_TP3_CHAIN2=1`):** Rank-1 ConnectX-7 hub relay with `CU_MEM_HOST_NUMA` RoCE buffers, per-destination Engram receive bounds, canonical `(r0+r1)+r2` 0-ULP reductions, active 2/4/2 rail & TCP pre-flight (`scripts/check_chain2.py`), and RoCE Vision forwarding (`ds41_tp3_chain2_info{vision_bcast="roce"} 1`, `0 0 0 0` `packet_seq_err`).
- **Adaptive Block-Verify Warmup & Multi-User EditCopy (`DS41_EDIT_COPY_CHATS=8`):** Faster `adapt_blk` warmup alongside promoted lossless defaults (`DS41_DECODE_EVICT_FIRST=3`, `DS41_ROUTER_PDL=7`, `DS41_DSPARK_WAIT_L2PF=1`, `DS41_MULTISLOT_SYNC_OPT=1`, `DS41_KV_SOLO_PREP=1`) — while keeping previously rejected switches safely opt-in.
- **Native NVMe SSD Offload (`TP2` & `TP1`):** Compact frequency-sorted `rank<r>.experts.bin` (`O_DIRECT` `io_uring`), `corouted-next` eviction, next-layer router read-ahead, and automatic `1,968 MiB` GB10 display carve-out — running all 552B native weights on 1 or 2 Sparks.
- **Comprehensive Verification (`602+` Automated Tests):** `313/313` Rust frontend tests, `289/289` Linux ARM64 C++ host tests, `84/84` Python cluster/fleet/pack tests, `0` skipped, plus `16/16` live AR `EXACT_512` parity.

---

## Docker & Podman Quick Start

A self-contained multi-stage [`Dockerfile`](Dockerfile) builds the CUDA `13.5` `sm_121a` engine + Rust frontend (`~1.63 GB` compressed runtime image, `arm64`, with side-by-side `libcublasLt 13.11.0.59` and `rdma-core` / `ibverbs`). Official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) weights are downloaded and packed separately (not included).

```bash
# 1. Build the ARM64 SM 12.1a image (Docker or Podman)
docker build -t ds41-fast-sm121a:v1.3.0 .
# Podman equivalent:
# podman build -t ds41-fast-sm121a:v1.3.0 .

# 2. Verify GPU + ConnectX-7 RDMA inside the container
docker run --rm --gpus all --device /dev/infiniband --ulimit memlock=-1 ds41-fast-sm121a:v1.3.0 --version
# Podman (CDI):
# podman run --rm --device nvidia.com/gpu=all --device /dev/infiniband --ulimit memlock=-1 ds41-fast-sm121a:v1.3.0 --version

# 3a. TP=1 Single-Spark SSD Offload (Docker; for Podman replace --gpus all with --device nvidia.com/gpu=all)
docker run --rm -it --gpus all --network host --ulimit memlock=-1 \
  --security-opt seccomp=unconfined \
  -v "$HOME/models/ds41-pack-tp1:/models:ro" \
  -e DS41_PACK_DIR=/models -e DS41_TP2_AVG_CAP=auto -e DS41_TP2_CUDA_GRAPH=1 \
  ds41-fast-sm121a:v1.3.0 \
  --rank 0 --world-size 1 --pack /models/rank0.ds41 \
  --tokenizer /models/tokenizer.json --bind 127.0.0.1:8199 --max-slots 16 --vision

# 3b. TP=2 SSD / TP=3 Open 2-Cable Chain / TP=4 Switchless Ring
# Run one container per rank with --network host --device /dev/infiniband --ulimit memlock=-1
# (add -e DS41_TP3_CHAIN2=1 -e DS41_ENABLE_TP3=1 for 2-cable TP3; pass --worker on ranks > 0),
# or launch natively across SSH hosts with scripts/cluster_start.sh:
cd engines/ds41-fast
cp -n scripts/cluster3.conf.example cluster.conf   # cluster.conf (TP4), cluster2 (TP2), cluster1 (TP1)
scripts/cluster_start.sh --config cluster.conf
python3 ../../scripts/bench.py --base-url http://127.0.0.1:8199 --label tp4 --out results/tp4.json
```

---

## License & Attribution

- **Primary Engine (`engines/ds41-fast/`):** **MIT License** ([`engines/ds41-fast/LICENSE`](engines/ds41-fast/LICENSE) · [`engines/ds41-fast/CREDITS.md`](engines/ds41-fast/CREDITS.md)), built upon [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT), with RoCE hardening and prefix-encoding inspiration from [`tu95/sparking`](https://github.com/tu95/sparking) (MIT) and `Aldrise/aldrise-dsv41-spark` (Apache-2.0).
- **Secondary Runtime & Root Materials (`Dockerfile`, `engines/spark-ds41f/`, `scripts/`, `assets/`):** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)), built upon [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`FujitsuPolycom/net-sircl`](https://github.com/FujitsuPolycom/net-sircl), [`vllm-project/vllm`](https://github.com/vllm-project/vllm), `TileLang`, and `local-inference-lab/b12x` (all Apache-2.0).
- **Mandatory Attribution:** All redistribution or derivative works must retain the applicable `LICENSE` and [`NOTICE`](NOTICE) crediting **PwnPeter** and upstream projects. Official model weights are not included and remain under DeepSeek AI's license.
