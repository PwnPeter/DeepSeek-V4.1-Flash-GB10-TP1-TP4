<h1 align="center">DeepSeek V4.1 Flash on NVIDIA DGX Spark GB10 (<code>TP3/TP4</code>)</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 3x-4x · DeepSeek V4.1 Flash · 100% Native · Vision Active">
</p>

<p align="center">
  Drop-in bind-mount overlay, custom <code>SM 12.1a</code> C/CUDA kernels, and switchless <strong>2-cable open-chain TP3</strong> failover (<code>net-sircl</code>) for <strong>DeepSeek V4.1 Flash</strong> on <strong>3× and 4× NVIDIA DGX Spark GB10</strong> — keeping <strong>100% native FP8/MXFP4/BF16 weights</strong>, <strong>active vision</strong>, and <strong>4/4 EXACT_512</strong> bit-exact parity on a stock <code>4 KiB</code> Linux kernel. At a quiet 2,000 MHz cap, <code>v1.0.0</code> reaches <strong>8,118 tok/s</strong> (80K) / <strong>7,871 tok/s</strong> (138.7K) prompt, <strong>81.5 tok/s</strong> prose / <strong>141.9 tok/s</strong> code (1 user), <strong>420.1 tok/s</strong> (8 users), and <strong>194.3 tok/s</strong> across four concurrent 100K streams (<strong>+12.1%</strong> vs stock <code>spark-ds41f:1107</code>) — plus <strong>+9.4%</strong> 100K decode and <strong>-18%</strong> faster vision on 3× GB10 over just two cables.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#switchless-2-cable-tp3-failover">2-Cable TP3</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Prompt 100K: 7,871 tok/s · Decode 1 user: 81.5 tok/s · Decode 8 users: 420.1 tok/s · 100K Context: 194.3 tok/s" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Single-User Prose Decode on NVIDIA DGX Spark GB10 (273 GB/s UMA/node)" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Every benchmark below was measured strictly below stock GPU boost frequency** under a quiet thermal cap:
> - **GPU clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) on all 4 GB10 nodes vs 3,003 MHz stock boost (**-33.4%**). Uncapped GB10 clusters achieve higher prefill and GEMM throughput.
> - **Cluster & fidelity:** 3×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 2×200 GbE ConnectX-7 RoCEv2, stock `4 KiB` kernel `getconf PAGESIZE = 4096`), 0 compiler spills on custom kernels, **100% native FP8/MXFP4/BF16 target weights** (zero quantization), **vision active** (`0.39 s` TP4, `0.65 s` TP3), Math `391`, Tools `2/2`, and **4/4 EXACT_512** bit-for-bit identical greedy SHA-256 parity against stock `spark-ds41f:1107`.
> - **TP2 / TP1 note:** Upstream `spark-ds41f` TP2 and TP1 shapes require a **64 KiB Linux kernel** (`getconf PAGESIZE = 65536`) with `dgx-spark-memory-saver`. Because our test nodes run the stock `4 KiB` kernel, TP2 and TP1 are not claimed or benchmarked here.

---

## Switchless 2-Cable TP3 Failover

If one Spark in a switchless 4-node ring goes offline or is needed for another workload, the remaining three Sparks form an open 2-cable daisy-chain (`End0 ↔ Mid [CX-7 hardware relay] ↔ End1`) with **zero switch, zero recabling, and no 3-cable triangle required**. Using [`FujitsuPolycom/net-sircl`](https://github.com/FujitsuPolycom/net-sircl) and our overlay hooks (`overlay/distributed/`, `overlay/common/engram.py`), 3× GB10 keeps serving 512K context natively at **5,957 tok/s** prompt (40K), **53.1 tok/s** prose / **84.8 tok/s** code, **184.7 tok/s** (4 users), **56.4 tok/s** at 138.7K context (**+9.4%** vs stock), and **0.65 s** vision (**-18%** vs stock) with **133 s** boot and **4/4 EXACT_512** parity.

---

## Benchmarks

### Head-to-Head vs Stock `spark-ds41f:1107` (2,000 MHz Cap · 100% Native)

| Workload | TP4 (Ours) | TP4 (Stock) | TP3 2-Cable (Ours) | TP3 2-Cable (Stock) |
| :--- | ---: | ---: | ---: | ---: |
| Prompt 40K | 8,048 tok/s | 8,100 tok/s | 5,957 tok/s | 5,963 tok/s |
| Prompt 80K | **8,118 tok/s** | 8,112 tok/s | 5,929 tok/s | 5,954 tok/s |
| Prompt 138.7K | 7,871 tok/s | 7,920 tok/s | 5,772 tok/s | 5,782 tok/s |
| Prose (1 user) | 81.5 tok/s | 82.0 tok/s | **53.1 tok/s** | 52.8 tok/s |
| Code (1 user) | 141.9 tok/s | 148.4 tok/s | 84.8 tok/s | 86.5 tok/s |
| Decode (4 users) | **274.1 tok/s** | 269.8 tok/s | 184.7 tok/s | 196.7 tok/s |
| Decode (8 users) | **420.1 tok/s** | 414.4 tok/s | — | — |
| 100K (1 user) | 78.8 tok/s | 80.2 tok/s | **56.4 tok/s** | 51.5 tok/s |
| 100K (4 users) | **194.3 tok/s** | 173.3 tok/s | 156.9 tok/s | 179.0 tok/s |
| Vision Smoke | 0.39 s | 0.38 s | **0.65 s** | 0.79 s |
| EXACT_512 Parity | **4/4 PASS** | Reference | **4/4 PASS** | Reference |

<sub>*Measured 2026-12-30 on identical 4× / 3× NVIDIA DGX Spark GB10 nodes (`2,000 MHz` cap, stock `4 KiB` kernel, live `spark-ds41f:1107` container digests verified) using `scripts/bench.py`. TP4 gains: **+12.1%** on 4× 138.7K concurrent decode (194.3 vs 173.3 tok/s, 4/4 needles PASS), **+1.6%** on 4-user code decode (274.1 vs 269.8; E2E 266.0 vs 261.9), and **+1.4%** on 8-user code decode (420.1 vs 414.4; E2E 408.0 vs 402.7). TP3 2-cable gains: **+9.4%** on 138.7K C1 decode (56.4 vs 51.5 tok/s, needle PASS) and **-18%** faster vision (0.65 s vs 0.79 s), with 103.5 tok/s greedy 512 code (TP4: 152.7 tok/s) and 10K prompt at 7,281 tok/s (TP4) / 5,462 tok/s (TP3).*</sub>

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Setup | Weights | Prompt ~128K | Prose (1u) |
| :--- | :--- | :--- | ---: | ---: |
| **This Engine v1.0.0** | **4× Ring · 2 GHz** | **Native** | **7,871 tok/s** | **81.5 tok/s** |
| **This Engine v1.0.0** | **3× 2-Cable · 2 GHz** | **Native** | **5,772 tok/s** | **53.1 tok/s** |
| [ds41-fast v0.21](https://github.com/knapcio/ds41-fast) | 4× Ring · 2.2 GHz | Native | 18,441 tok/s | 96.6 tok/s |
| [ds41-fast v0.21](https://github.com/knapcio/ds41-fast) | 3× Tri · 2.2 GHz | Native | 14,782 tok/s | 73.7 tok/s |
| [MiaAI-Lab v1.9.1](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) | 4× Switch · 2.2 GHz | Native | 12,993 tok/s | 92.9 tok/s |
| [MiaAI-Lab v1.9.1](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) | 3× K3 · 2.2 GHz | Native | 12,199 tok/s | 66.2 tok/s |
| [spark-ds41f 1221](https://github.com/christopherowen/spark-ds41f) | 4× Ring · Uncapped | Native | 15,230 tok/s | 90.0 tok/s |
| [spark-ds41f 1209](https://github.com/christopherowen/spark-ds41f) | 3× Tri · Uncapped | Native | 7,720 tok/s | 71.5 tok/s |
| [PenK1nG v0.8.0](https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark) | 2× Direct · 2.42 GHz | 3.04 bpw | 7,368 tok/s | 86.3 tok/s |
| [MiaAI-Lab v1.5.2](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) | 2× Direct · 2.2 GHz | EXL3 2.9 | 2,656 tok/s | 66.2 tok/s |

<sub>*Verified 2026-12-30 directly from each public repository on identical NVIDIA DGX Spark GB10 silicon (273 GB/s UMA/node). Community stacks run at higher GPU clock caps (`2.2–2.42 GHz` or uncapped) and require either a 3-cable triangle or 200G switch for TP3 (`ds41-fast`, `MiaAI-Lab` K3, `spark-ds41f` `tp3-triangle`), whereas this repo adds a zero-rebuild bind-mount overlay and open 2-cable TP3 failover on a stock `4 KiB` kernel. Vanilla `vLLM`, `SGLang`, `llama.cpp`, `TensorRT-LLM`, and `Strata` have no verified public multi-node GB10 DeepSeek-V4.1-Flash benchmarks as of 2026-12-30.*</sub>

---

## Key Optimizations

- **8-Way Scan-Resistant SLRU Disk-Engram Cache (`overlay/engram_rows/`):** Replaces flat row caching with a 65,536-row (8,192 sets × 8 ways: 2 probationary + 6 protected) SLRU cache, 4 MiB metadata warming, coalesced `fadvise`, and eager helper threads — shielding hot decode rows from 100K+ prefill scans (**+12.1%** TP4 4× 100K decode, **+9.4%** TP3 100K decode, **-18%** TP3 vision latency).
- **32-Slot `io_uring` `O_DIRECT` Checkpoint Loader (`overlay/direct_io/`):** Expands the bounce ring to 32 slots (`IORING_SETUP_SINGLE_ISSUER`), 16 parallel I/O threads (up to 32), and a single-read 64 KiB safetensors header probe.
- **Switchless 2-Cable Open-Chain TP3 Runtime (`overlay/distributed/`, `overlay/common/engram.py`, `scripts/launch_tp3_open_chain.sh`):** Wires `uint32`/`uint64` PyNCCL types, safe Engram TP all-gather over `net-sircl`, and clean `SPARKNET_DISABLE_ONESHOT=1` isolation so 3× GB10 runs natively across 2 cables with no switch and a stock `4 KiB` kernel.
- **Per-Request Verbatim `CopySuffix` Matcher & Ragged Decode Sizing (`overlay/spec_decode/`):** Default-on O(1) per-request verbatim suffix drafting (`SPARK_DS41_COPY_SUFFIX=1`) with strict per-request isolation and ragged decode row budgeting, keeping **4/4 EXACT_512** bit-exact parity.
- **Custom SM 12.1a CUDA Kernels & Opt-In Experimental Switches (`csrc/strands/`, `scripts/audit_pdl_sass.py`):** Includes 0-spill, PDL-safe SM 12.1a kernels for lossless FP8 Strands GEMV (`libds41_strands.cu`), opt-in 2-bit Lloyd-Max G64 draft vocab screening with Top-32 exact native rescore (`SPARK_DS41_DRAFTER_Q2_SCREEN=1`), opt-in 3-signal TP-lockstep verification arbiter (`SPARK_DS41_ZERO_TAX_ARBITER=1`), and opt-in 2-phase hub-relay + `-48.4%` packed MXFP8 wire slab (`SPARK_DS41_CHAIN3_RELAY=1`).
- **Offline C99 (ASAN/UBSAN) & Python Verification Suite (`tests/`):** Every codec, SLRU eviction invariant, PDL/ptxas spill check, CopySuffix EXACT_512 loop, and 2-cable hub-relay simulator passes offline with **0 skipped tests**.

---

## Quick Start

Requires 3–4 NVIDIA DGX Spark GB10 nodes (`arm64`, Docker + NVIDIA Container Toolkit, ConnectX-7 200 GbE cables), base image `spark-ds41f:1107` (from [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)), official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) safetensors (not included), and [`FujitsuPolycom/net-sircl`](https://github.com/FujitsuPolycom/net-sircl) for 2-cable TP3.

```bash
# 1. Run offline C99 (ASAN/UBSAN) & Python unit tests
python3 -m unittest discover -s tests -v

# 2. Build native C/CUDA overlay extensions inside spark-ds41f:1107 and verify 0 spills
./scripts/build_overlay.sh
# Sync the repository directory to the exact same path on every cluster node

# 3. Launch 4x GB10 switchless ring (TP4, 1M context)
SPARK_HOSTS="spark-0 spark-1 spark-2 spark-3" \
SPARK_IPS="198.51.100.1 198.51.100.2 198.51.100.3 198.51.100.4" \
MODEL_HUB_DIR="/path/to/huggingface/hub" \
CACHE_DIR="/path/to/cache/deepseek41" \
  ./scripts/launch_tp4.sh

# Or launch 3x GB10 2-cable open-chain failover (TP3, 512K context, stock 4 KiB kernel)
SPARK_HOSTS="spark-0 spark-1 spark-2" \
MASTER_ADDR="198.51.100.1" MGMT_IFACE="eth0" \
MODEL_HUB_DIR="/path/to/huggingface/hub" \
CACHE_DIR="/path/to/cache/deepseek41-tp3" \
  ./scripts/launch_tp3_open_chain.sh

# 4. Run reproducible fixed-prompt benchmark & EXACT_512 / Vision / Needle suite
python3 scripts/bench.py --base-url http://127.0.0.1:8000 --label tp4 --out results/tp4.json
```

---

## License & Attribution

- **Upstream & Third-Party Projects:** Compatible with and built upon [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`vllm-project/vllm`](https://github.com/vllm-project/vllm), [`FujitsuPolycom/net-sircl`](https://github.com/FujitsuPolycom/net-sircl), [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking), `TileLang`, and `local-inference-lab/b12x` (all Apache-2.0). Full details in [`NOTICE`](NOTICE).
- **Model Weights (not included):** Download official weights separately from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and the upstream projects under Apache-2.0 Section 4(c)–(d).
