<h1 align="center">DeepSeek V4.1 Flash on DGX Spark GB10 (<code>TP4 · TP3 · TP2 · TP1</code>)</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 (1x-4x) · DeepSeek V4.1 Flash · 100% Native · Vision Active · 0 ULP · MIT">
</p>

<p align="center">
  Pure-MIT standalone <strong>C++17 / CUDA 13.5 <code>sm_121a</code> / <code>libibverbs</code> / zero-dependency Rust</strong> engine (<code>engines/ds41-fast/</code>) running <strong>100% native FP8/MXFP4/BF16 DeepSeek V4.1 Flash</strong> on <strong>1× to 4× NVIDIA DGX Spark GB10</strong> — stock <code>4 KiB</code> Linux kernel, <strong>active Vision</strong>, <strong>zero-latency hybrid speculative decoding (Adaptive MTP + Multi-User EditCopy + ScreenBound <code>0-ULP</code> Sampler)</strong>, and <strong>24/24 live AR bit-exact parity</strong> (<code>16/16 EXACT_512</code> across all four topologies + <code>8/8</code> sampled <code>top_p/top_k/min_p</code>). At a quiet 2,000 MHz cap, <code>v1.4.0</code> harmonizes upstream <code>ds41-fast v0.22.1</code>, promotes hardware bus-bounded post-arrival L2 prefetch (<code>DS41_L2PF_POST_BOUNDED=1</code>), eliminates TP2/TP3 RAM &amp; PCIe AER hazards, and reaches <strong>16,280 tok/s</strong> (80K, <strong>+2.9%</strong>) / <strong>15,553 tok/s</strong> (138.7K, <strong>+3.4%</strong>) / <strong>577.7 C8</strong> (<strong>+14.1%</strong> vs upstream) on TP4, <strong>12,452 tok/s</strong> (138.7K, <strong>+2.3%</strong>) &amp; <strong>90 s</strong> boot on 2-cable TP3, <strong>225.5 C8</strong> (<strong>+7.9%</strong>) on TP2 SSD, and <strong>3,667 tok/s</strong> (138.7K, <strong>+9.8%</strong>) / <strong>47.0 C4</strong> (<strong>+11.2%</strong>) on single-Spark TP1 SSD.
</p>

<p align="center">
  <a href="#four-topology-benchmarks">Benchmarks</a> ·
  <a href="#zero-latency-hybrid-speculative-decoding">Hybrid Speculation</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#docker--podman-quick-start">Docker &amp; Podman</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Prompt 80K: 16,280 tok/s (TP4) · Decode 1u: 87.6 prose / 178.8 greedy / 166.6 sampled · Decode 8u: 577.7 tok/s · 100K Context: 86.0 tok/s" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="DeepSeek V4.1 Flash on NVIDIA DGX Spark GB10 (273 GB/s UMA/node) — 4 Topologies vs Community Stacks" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Every benchmark below was measured strictly below stock GPU boost frequency** on the same GB10 silicon:
> - **GPU clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) on all active GB10 nodes vs 3,003 MHz stock boost (**-33.4%**; live telemetry `1,989–1,995 MHz`). Community peers benchmark at **2,200 MHz** (`knapcio/ds41-fast`, `MiaAI-Lab`), **2,420 MHz** (`PenK1nG`), or a **3,003 MHz** clock lock (`tu95/sparking`); uncapped clusters achieve proportionally higher prefill and GEMM throughput.
> - **Platform & fidelity:** 1×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 2×200 GbE ConnectX-7 RoCEv2, stock `4 KiB` Linux kernel), **100% native FP8/MXFP4/BF16 target weights** (zero requantization), **active Vision** across all four topologies (`0.39 s` TP4 · `0.51 s` TP3 RoCE · `2.34 s` TP2 SSD · `9.28 s` TP1 SSD), Math / Tools / Reasoning / Anthropic `/v1/messages` / OpenAI `/v1/responses` `PASS`, and **24/24 live AR parity** (`16/16 EXACT_512` across all four topologies + `8/8` sampled `top_p/top_k/min_p` on TP4, `0 ULP`) verified against live `DS41_SPEC_K=0` autoregressive witnesses.

---

## Four-Topology Benchmarks

### Live Measurements Across 4× / 3× / 2× / 1× GB10 (Quiet 2,000 MHz Cap · Stock 4 KiB Kernel · 100% Native)

| Workload | TP4 (4× Ring) | TP3 (3× 2-Cable) | TP2 (2× SSD) | TP1 (1× SSD) |
| :--- | ---: | ---: | ---: | ---: |
| Prompt 80K | **16,280 tok/s** | **12,418 tok/s** | **7,710 tok/s** | **3,664 tok/s** |
| Prompt 138.7K | **15,553 tok/s** | **12,452 tok/s** | **6,987 tok/s** | **3,667 tok/s** |
| Prose (1 user) | **87.6 tok/s** | **62.3 tok/s** | **45.3 tok/s** | **14.9 tok/s** |
| Code (1 user) | **165.0 tok/s** | **124.7 tok/s** | **88.3 tok/s** | **22.2 tok/s** |
| Code Greedy (1 user) | **178.8 tok/s** | **129.9 tok/s** | **68.3 tok/s** | **20.8 tok/s** |
| Sampled (`ScreenBound`, 1u) | **93.1 prose / 166.6 code** | — | — | — |
| Decode (4 users) | **380.7 tok/s** | **263.8 tok/s** | **180.9 tok/s** | **47.0 tok/s** |
| Decode (8 users) | **577.7 tok/s** | **397.1 tok/s** | **225.5 tok/s** | **32.9 tok/s** |
| 100K Context (1 user) | **86.0 tok/s** | **64.9 tok/s** | **40.0 tok/s** | **11.3 tok/s** |
| 4× 100K Context (4/4) | **278.9 tok/s** | **199.5 tok/s** | **152.1 tok/s** | **39.7 tok/s** |
| Vision Smoke | **0.39 s** | **0.51 s** | **2.34 s** | **9.28 s** |
| Cold Boot | **94 s** | **90 s** | **53 s** | **56 s** |
| Live AR `EXACT_512` | **4/4 (0 ULP)** | **4/4 (0 ULP)** | **4/4 (0 ULP)** | **4/4 (0 ULP)** |

<sub>*Measured 2027-01-01 with identical deterministic prompts (`scripts/bench.py`, `2,000 MHz` cap, CUDA 13.5.79 build, `ds41-serve` SHA-256 `ef69e1df`, `libds41_fast.so` SHA-256 `faa932dc` across TP4/TP2/TP1; TP3 measured on identical TP3-policy build `048001d5` prior to adding the TP1/TP2-only lazy-Vision KV-pressure unload hook). Gains vs `v1.3.0`: TP4 +2.9% 80K PP (`15,824 → 16,280`, peak `16,392`), +3.4% 138.7K PP (`15,040 → 15,553`), +2.8% C8 (`561.9 → 577.7`), +2.5% 100K C1 (`83.9 → 86.0`), +3.1% 4×100K (`270.5 → 278.9`), -4.1% boot (`98 s → 94 s`); TP3 +2.3% 138.7K PP (`12,167 → 12,452`), +4.5% 100K C1 (`62.1 → 64.9`), -3.2% boot (`93 s → 90 s`), `0` `packet_seq_err` &amp; `0` PCIe AER; TP2 +7.9% C8 (`209.1 → 225.5`), +3.2% C4 (`175.3 → 180.9`), +6.0% 100K C1 (`37.7 → 40.0`), -7.0% boot (`57 s → 53 s`), -5.3% Vision (`2.47 s → 2.34 s`); TP1 +16.3% 80K PP (`3,150 → 3,664`), +9.8% 138.7K PP (`3,340 → 3,667`), +11.2% C4 (`42.2 → 47.0`), +7.2% C8 (`30.7 → 32.9`), +8.2% 100K C1 (`10.5 → 11.3`), +13.3% 4×100K (`35.1 → 39.7`), -9.7% boot (`62 s → 56 s`). TP2 holds `269/384` experts in RAM and TP1 holds `131/384` experts in RAM (`1,968 MiB` GB10 display carve-out active). All four topologies passed `4/4` 100K needles and `4/4` live AR `EXACT_512` parity.*</sub>

---

## Zero-Latency Hybrid Speculative Decoding

DeepSeek V4.1 Flash does not currently have public DFlash-2 draft weights. Instead of trading away exactness, `v1.4.0` combines **zero-latency lossless hybrid speculation** with a **zero-allocation `ScreenBound` sampled fast path** — **0% switching overhead** and **0-ULP bit-exact verification** across greedy and sampled generation:

| Component | Default Role | Live Speculative Gain vs AR (`DS41_SPEC_K=0`) |
| :--- | :--- | :--- |
| **Adaptive DSpark MTP + Greedy Tree v2** | Joint depth + sibling tree search (`DS41_GREEDY_TREE_V2=1`), certified `int8` (`0-ULP`) LM-head screening, and compact draft vocabulary | **TP4:** `59.3 → 178.8 tok/s` (**3.02×**) · **TP3:** `43.1 → 129.9 tok/s` (**3.01×**) |
| **Multi-User EditCopy (`CHATS=8`) + Gutter/JSON** | Zero-GPU-cost suffix, tool-gutter, and JSON-escaped edit-copy drafting across up to 8 concurrent chats (plus wide verify up to `M=2048` on TP4) | **TP2:** `28.4 → 88.3 tok/s` (**3.11×**) · **TP1:** `12.1 → 22.2 tok/s` (**1.84×**) |
| **ScreenBound `0-ULP` Sampled Fast Path** | Exact `top_p=0.95 / top_k=40 / min_p=0.05` CPU screening with 0 heap allocations and Shared-Gumbel lossless verification | **TP4 Sampled (`temp=0.8, seed=42`):** Prose `58.9 → 93.1 tok/s` (**1.58×**) · Code `59.4 → 166.6 tok/s` (**2.80×**) · **8/8 `0-ULP` bit-exact** |

---

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Setup | Weights | Prompt ~128K | Prose (1u) |
| :--- | :--- | :--- | ---: | ---: |
| **This Engine v1.4.0 (TP4)** | **4× Ring · 2.0 GHz cap** | **Native** | **15,553 tok/s** | **87.6 tok/s** |
| **This Engine v1.4.0 (TP3)** | **3× 2-Cable · 2.0 GHz cap** | **Native** | **12,452 tok/s** | **62.3 tok/s** |
| **This Engine v1.4.0 (TP2)** | **2× Direct SSD · 2.0 GHz cap** | **Native** | **6,987 tok/s** | **45.3 tok/s** |
| **This Engine v1.4.0 (TP1)** | **1× Local SSD · 2.0 GHz cap** | **Native** | **3,667 tok/s** | **14.9 tok/s** |
| [tu95/sparking v0.4.2](https://github.com/tu95/sparking) | 4× Ring · 3.0 GHz lock | Native | 19,546 tok/s | 99.0 tok/s |
| [Upstream ds41-fast v0.22.1](https://github.com/knapcio/ds41-fast) | 4× Ring · 2.2 GHz cap | Native | 16,592 / 18,441 tok/s | 99.6 tok/s |
| [Upstream ds41-fast v0.22.1](https://github.com/knapcio/ds41-fast) | 3× Triangle · 2.2 GHz cap | Native | 14,782 tok/s | 73.7 tok/s |
| [MiaAI-Lab v1.10](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) | 4× Switch · 2.2 GHz cap | Native | 14,810 tok/s | 100.2 tok/s |
| [PenK1nG v0.8.0](https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark) | 2× Direct · 2.42 GHz | 3.04 bpw | 7,368 tok/s | 86.3 tok/s |
| [MiaAI-Lab v1.7.2](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) | 2× Direct · 2.2 GHz | EXL3 2.9 | 3,309 tok/s | 65.7 tok/s |

<sub>*Verified 2027-01-01 directly from each public repository on identical GB10 silicon (273 GB/s UMA/node). Upstream `ds41-fast v0.22.1` reports `16,592 tok/s` (`speedbench` 128K) / `18,441 tok/s` (`sparkDash` 128K) at `2.2 GHz`; `MiaAI-Lab v1.7.2` reports `3,309 tok/s` default (`4,403` with opt-in `PREFILL_FAST=1`). At a quiet `2.0 GHz` cap, `v1.4.0` TP4 beats `2.2 GHz` `MiaAI-Lab v1.10` (`15,553` vs `14,810`, `+5.0%`) and upstream `ds41-fast` on the same C8 harness (`577.7` vs `506.3`, `+14.1%`), while **1× GB10 100% Native TP1 SSD (`3,667 tok/s`)** beats **2× GB10 quantized `EXL3 2.9 bpw` (`3,309 tok/s`, `+10.8%`)** on 138.7K prefill. Vanilla `vLLM`, `SGLang`, `llama.cpp`, `TensorRT-LLM`, and `Strata` have no verified public GB10 DeepSeek-V4.1-Flash benchmarks as of 2027-01-01.*</sub>

---

## Key Optimizations

- **Hardware Bus-Bounded Post-Arrival L2 Prefetch (`DS41_L2PF_POST_BOUNDED=1`, Promoted Default):** Uses `ld.global.nc.L1::no_allocate.u32` tail acknowledgement per warp to cap outstanding bulk L2 prefetch traffic to 1 chunk/warp (28 KiB across 7 warps), eliminating DRAM queueing behind demand kernels and RoCE DMA (`0 B` RAM, `0 ULP`). Live A/B also tested `DS41_MHC_FIRST=1` and kept it strictly opt-in (`0`) after proving `-8%` to `-18%` LPDDR5X cache-thrashing regression on GB10.
- **Zero-Spill `sm_121a` Preservation (`26` Spilling Kernels · `0` Early SASS Reads):** Eliminated 4 new register spills introduced in TP2 `rt_moe_decode_lpt_fused_kernel<1152>` by removing hoisted 64-bit pointer temporaries and factoring rare non-inline fallback decoding into a `__noinline__` helper — holding the exact `26` unique spilling kernels (`776 B` stores / `1,088 B` loads) verified with `nvcc 13.5.79 -Xptxas=-v` and `check_early_reads.py` (`672` overlapped copies across 76 kernels, `0` early reads).
- **ScreenBound `0-ULP` Sampled Fast Path & 128-Bit Streaming Argmax:** Zero-allocation `top_p / top_k / min_p` screening (`1.58×` prose / `2.80×` code speedup vs AR, `8/8` bit-exact) paired with vectorized `ld.global.cs.v4.u32` streaming argmax/entropy reduction and production DSML `tool_call` recovery (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`).
- **Topology-Aware Memory & PCIe AER Hardening (`TP3`, `TP2`, `TP1`):**
  - **2-Cable TP3 (`DS41_TP3_CHAIN2=1`):** Keeps `DS41_RDMA_RELAXED_ORDERING=0` on `W=3` (eliminating ConnectX-7 PCIe AER timeouts on 2-cable chains; `0 0 0 0` `packet_seq_err`) and keeps `L20_CKPT`, `kept_end`, `DRAFT_VOCAB`, `WIDE_VERIFY`, `INLINE_W2_SCALES`, `FOLLOWUP_SHARED`, and `PACKED_SHORT_PREFILL` opt-in on `W=3`, reclaiming `+1.56 GiB/rank` so Engram RAM cache stays active (`1,549 MiB`) with `0` KV slab rejections.
  - **NVMe SSD Offload (`TP2` & `TP1`):** Preserves `9,728 MiB` auto-headroom on `TP2` when Vision is enabled, keeps `L20_CKPT` & `kept_end` strictly `W=4` default-on, and fixes Rank-1 lazy-Vision (`L5-Rebal`) idle + hard-KV-pressure unloading inside `kv_vmm_apply_sync_locked` — enabling `Vision → 100K C1 → 4×100K C4 (4/4 needles)` with zero `HTTP 503`s while boosting TP2 C8 by `+7.9%` and TP1 80K PP by `+16.3%`.
- **Production Hardening & Comprehensive Verification (`738+` Automated Tests):** Worker idle-housekeeping zero-spin guard, router 16-byte `X`/`W` alignment guards, pre-flight `DS41_EXPECT_BIN_SHA256` / `DS41_EXPECT_LIB_SHA256` binary pinning, `338/338` C++ host tests, `330/330` Rust frontend tests, `60/60` Python cluster/fleet/pack tests, `10/10` live `sm_121a` GPU kernel suites (`0` skipped), plus `24/24` live AR `0-ULP` parity.

---

## Docker & Podman Quick Start

A self-contained multi-stage [`Dockerfile`](Dockerfile) builds the CUDA `13.5` `sm_121a` engine + Rust frontend (`arm64`, with side-by-side `libcublasLt 13.11` and `rdma-core` / `ibverbs`). Official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) weights are downloaded and packed separately (not included).

```bash
# 1. Build the ARM64 SM 12.1a image (Docker or Podman)
docker build -t ds41-fast-sm121a:v1.4.0 .
# Podman equivalent:
# podman build -t ds41-fast-sm121a:v1.4.0 .

# 2. Verify GPU + ConnectX-7 RDMA inside the container
docker run --rm --gpus all --device /dev/infiniband --ulimit memlock=-1 ds41-fast-sm121a:v1.4.0 --version
# Podman (CDI):
# podman run --rm --device nvidia.com/gpu=all --device /dev/infiniband --ulimit memlock=-1 ds41-fast-sm121a:v1.4.0 --version

# 3a. TP=1 Single-Spark SSD Offload (Docker; for Podman replace --gpus all with --device nvidia.com/gpu=all)
docker run --rm -it --gpus all --network host --ulimit memlock=-1 \
  --security-opt seccomp=engines/ds41-fast/scripts/seccomp-io-uring.json \
  -v "$HOME/models/ds41-pack-tp1:/models:ro" \
  -e DS41_PACK_DIR=/models -e DS41_TP2_AVG_CAP=auto -e DS41_TP2_CUDA_GRAPH=1 \
  ds41-fast-sm121a:v1.4.0 \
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

- **Primary Engine (`engines/ds41-fast/`):** **MIT License** ([`engines/ds41-fast/LICENSE`](engines/ds41-fast/LICENSE) · [`engines/ds41-fast/CREDITS.md`](engines/ds41-fast/CREDITS.md)), built upon [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT, harmonized through `v0.22.1` + PR `#148`), with clean-room hardening and prefetch/recovery inspiration from [`tu95/sparking`](https://github.com/tu95/sparking) (MIT), [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (Apache-2.0), [`PlusTen-AI/Mistral-5-Flash-TP2`](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2) (Apache-2.0), and `Aldrise/aldrise-dsv41-spark` (Apache-2.0).
- **Secondary Runtime & Root Materials (`Dockerfile`, `engines/spark-ds41f/`, `scripts/`, `assets/`):** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)), built upon [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`FujitsuPolycom/net-sircl`](https://github.com/FujitsuPolycom/net-sircl), [`vllm-project/vllm`](https://github.com/vllm-project/vllm), `TileLang`, and `local-inference-lab/b12x` (all Apache-2.0).
- **Mandatory Attribution:** All redistribution or derivative works must retain the applicable `LICENSE` and [`NOTICE`](NOTICE) crediting **PwnPeter** and upstream projects. Official model weights are not included and remain under DeepSeek AI's license.
