<h1 align="center">DeepSeek V4.1 Flash on NVIDIA DGX Spark GB10 (<code>TP3/TP4</code>)</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 3x-4x · DeepSeek V4.1 Flash · 100% Native · Vision Active">
</p>

<p align="center">
  <strong>CUDA 13.5 + TileLang v0.1.16 + sparknet 0.9.4</strong> runtime patches, <strong>8-way SLRU Disk-Engram</strong> caching, custom <code>SM 12.1a</code> kernels, and switchless <strong>2-cable open-chain TP3</strong> failover (<code>net-sircl</code>) for <strong>DeepSeek V4.1 Flash</strong> on <strong>3× and 4× NVIDIA DGX Spark GB10</strong> — keeping <strong>100% native FP8/MXFP4/BF16 weights</strong>, <strong>active vision</strong>, and <strong>4/4 EXACT_512</strong> bit-exact parity on a stock <code>4 KiB</code> Linux kernel. At a quiet 2,000 MHz cap, <code>v1.1.0</code> reaches <strong>14,879 tok/s</strong> (80K) / <strong>14,809 tok/s</strong> (138.7K) prompt (<strong>+88.2%</strong> vs <code>v1.0.0</code>), <strong>87.7 tok/s</strong> prose / <strong>153.4 tok/s</strong> code (1 user), <strong>469.5 tok/s</strong> (8 users, <strong>+11.8%</strong>), and <strong>-36.3%</strong> faster 4× 100K wall time — plus <strong>8,815 tok/s</strong> prompt (<strong>+48.7%</strong>), <strong>103.3 tok/s</strong> code (<strong>+21.8%</strong>), <strong>60.9 tok/s</strong> at 138.7K context (<strong>+8.1%</strong>), and <strong>0.56 s</strong> vision on 3× GB10 over just two cables.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#switchless-2-cable-tp3-failover">2-Cable TP3</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Prompt 100K: 14,809 tok/s · Decode 1 user: 87.7 tok/s · Decode 8 users: 469.5 tok/s · 100K Context: 82.4 tok/s" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Single-User Prose Decode on NVIDIA DGX Spark GB10 (273 GB/s UMA/node)" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Every benchmark below was measured strictly below stock GPU boost frequency** under a quiet thermal cap:
> - **GPU clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) on all 4 GB10 nodes vs 3,003 MHz stock boost (**-33.4%**; live telemetry verified `max <= 1,995 MHz` across 515 active samples). Uncapped GB10 clusters achieve higher prefill and GEMM throughput.
> - **Cluster & fidelity:** 3×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 2×200 GbE ConnectX-7 RoCEv2, stock `4 KiB` kernel `getconf PAGESIZE = 4096`), 0 compiler spills on custom kernels, **100% native FP8/MXFP4/BF16 target weights** (zero quantization), **vision active** (`0.41 s` TP4, `0.56 s` TP3), Math `391` (`0.13 s`), Tools `2/2`, Reasoning `66` (`0.50 s`), and **4/4 EXACT_512** bit-for-bit identical greedy SHA-256 parity on TP4 against a live `--no-spec` autoregressive witness on the exact same container image.
> - **TP2 / TP1 note:** Upstream `spark-ds41f` TP2 and TP1 shapes require a **64 KiB Linux kernel** (`getconf PAGESIZE = 65536`) with `dgx-spark-memory-saver`. Because our test nodes run the stock `4 KiB` kernel, TP2 and TP1 are not claimed or benchmarked here.

---

## Switchless 2-Cable TP3 Failover

If one Spark in a switchless 4-node ring goes offline or is allocated to another workload, the remaining three Sparks form an open 2-cable daisy-chain (`End0 ↔ Mid [CX-7 hardware relay] ↔ End1`) with **zero switch, zero recabling, and no 3-cable triangle required**. Using [`FujitsuPolycom/net-sircl`](https://github.com/FujitsuPolycom/net-sircl), our CUDA 13.5 compatibility shims (`patches/spark-ds41f-cu135/`), 4M-row 8-way SLRU Disk-Engram caching, and CX-7 core isolation (`5-9,15-19`), 3× GB10 serves 512K context natively at **8,815 tok/s** prompt (80K) / **8,703 tok/s** (138.7K, **+50.8%** vs `v1.0.0`), **54.8 tok/s** prose / **103.3 tok/s** code (**+21.8%**), **182.8 tok/s** (4 users), **60.9 tok/s** at 138.7K context (**+8.1%** vs `v1.0.0`, **+18.2%** vs stock), and **0.56 s** vision (**-13.8%** vs `v1.0.0`, **-29.1%** vs stock) on a stock `4 KiB` kernel.

---

## Benchmarks

### Head-to-Head: `v1.1.0` vs `v1.0.0` (2,000 MHz Cap · 100% Native · Stock 4 KiB Kernel)

| Workload | TP4 `v1.1.0` | TP4 `v1.0.0` | TP3 2-Cable `v1.1.0` | TP3 2-Cable `v1.0.0` |
| :--- | ---: | ---: | ---: | ---: |
| Prompt 40K | **14,273 tok/s** | 8,048 tok/s | **8,705 tok/s** | 5,957 tok/s |
| Prompt 80K | **14,879 tok/s** | 8,118 tok/s | **8,815 tok/s** | 5,929 tok/s |
| Prompt 138.7K | **14,809 tok/s** | 7,871 tok/s | **8,703 tok/s** | 5,772 tok/s |
| Prose (1 user) | **87.7 tok/s** | 81.5 tok/s | **54.8 tok/s** | 53.1 tok/s |
| Code (1 user) | **153.4 tok/s** | 141.9 tok/s | **103.3 tok/s** | 84.8 tok/s |
| Decode (4 users) | **303.8 tok/s** | 274.1 tok/s | 182.8 tok/s | 184.7 tok/s |
| Decode (8 users) | **469.5 tok/s** | 420.1 tok/s | — | — |
| 100K (1 user) | **82.4 tok/s** | 78.8 tok/s | **60.9 tok/s** | 56.4 tok/s |
| 100K (4 users wall) | **58.3 s** | 91.5 s | **91.9 s** | 135.8 s |
| Vision Smoke | 0.41 s | 0.39 s | **0.56 s** | 0.65 s |
| Warm-JIT Boot | **139 s** | 185 s | 172 s | 133 s |

<sub>*Measured 2026-12-31 on identical 4× / 3× NVIDIA DGX Spark GB10 nodes (`2,000 MHz` cap, stock `4 KiB` kernel, identical container image labels & digests verified on all nodes) with `scripts/bench.py`. TP4 gains vs `v1.0.0`: **+88.2%** prompt 138.7K, **+83.3%** prompt 80K, **+7.6%** prose, **+8.1%** code (greedy 512: `171.0` vs `152.7 tok/s`, **+12.0%**), **+10.8%** C4 (`303.8`; E2E `294.8`), **+11.8%** C8 (`469.5`; E2E `457.1`), **+4.6%** 100K C1, **-36.3%** 4× 100K end-to-end wall (`58.3 s` vs `91.5 s`, per-stream sum `+31.2%`, decode agg `193.2 tok/s`, `4/4` needles PASS), and **4/4 EXACT_512** bit-exact SHA-256 parity vs live `--no-spec` AR (`56.6 tok/s`, `3.06×` speedup on code). TP3 2-cable (`net-sircl` PyNCCL Ring): **+50.8%** prompt 138.7K, **+21.8%** code (greedy 512: `118.8 tok/s`), **+8.1%** 100K C1, **-32.3%** 4× 100K wall (`4/4` needles PASS), and **-13.8%** vision latency.*</sub>

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Setup | Weights | Prompt ~128K | Prose (1u) |
| :--- | :--- | :--- | ---: | ---: |
| **This Engine v1.1.0** | **4× Ring · 2 GHz** | **Native** | **14,809 tok/s** | **87.7 tok/s** |
| **This Engine v1.1.0** | **3× 2-Cable · 2 GHz** | **Native** | **8,703 tok/s** | **54.8 tok/s** |
| [tu95/sparking v0.4.1](https://github.com/tu95/sparking) | 4× Ring · Uncapped | Native | 19,546 tok/s | 99.0 tok/s |
| [ds41-fast v0.21.0](https://github.com/knapcio/ds41-fast) | 4× Ring · 2.2 GHz | Native | 18,441 tok/s | 96.6 tok/s |
| [ds41-fast v0.21.0](https://github.com/knapcio/ds41-fast) | 3× Tri · 2.2 GHz | Native | 14,782 tok/s | 73.7 tok/s |
| [MiaAI-Lab v1.9.1](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) | 4× Switch · 2.2 GHz | Native | 12,993 tok/s | 92.9 tok/s |
| [spark-ds41f 1221](https://github.com/christopherowen/spark-ds41f) | 4× Ring · Uncapped | Native | 15,230 tok/s | 90.0 tok/s |
| [spark-ds41f 1209](https://github.com/christopherowen/spark-ds41f) | 3× Tri · Uncapped | Native | 7,720 tok/s | 71.5 tok/s |
| [PenK1nG v0.8.0](https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark) | 2× Direct · 2.42 GHz | 3.04 bpw | 7,368 tok/s | 86.3 tok/s |
| [MiaAI-Lab v1.5.2](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) | 2× Direct · 2.2 GHz | EXL3 2.9 | 2,656 tok/s | 66.2 tok/s |

<sub>*Verified 2026-12-31 directly from each public repository on identical NVIDIA DGX Spark GB10 silicon (273 GB/s UMA/node). At a quiet `2.0 GHz` cap (`-33.4%` vs stock boost), `v1.1.0` leads on 8-user aggregate code decode (`469.5 tok/s` vs `ds41-fast v0.21.0` `230.0` and `sparking v0.4.1` `382.5`), beats `MiaAI-Lab v1.9.1` on 128K+ prefill (`14,809` vs `12,993`), and beats uncapped `spark-ds41f 1209` 3-cable triangle prefill (`8,703` vs `7,720`) using only 2 cables on a stock `4 KiB` kernel. Vanilla `vLLM`, `SGLang`, `llama.cpp`, `TensorRT-LLM`, and `Strata` have no verified public multi-node GB10 DeepSeek-V4.1-Flash benchmarks as of 2026-12-31.*</sub>

---

## Key Optimizations

- **CUDA 13.5 + TileLang v0.1.16 + `sparknet 0.9.4` DirectMesh RoCE-Only (`patches/spark-ds41f-cu135/`):** Replaces legacy PyNCCL TP4 collectives with fail-closed `544 MiB` DirectMesh RoCE-only all-reduce (canonical rank-order FP32 accumulation for **4/4 EXACT_512** batch invariance), `SPARKNET_ROCE_TIMEOUT_MS` 120 s DirectMesh floor, `DSpark-7` + `CopyDrafts` (`30`-token verbatim drafting), `CED`, L2 prefetch bands, and `prefill_layer_segments` — delivering **+88.2%** cold prefill and **+11.8%** C8 decode.
- **8-Way Scan-Resistant SLRU Disk-Engram Cache (`patches/spark-ds41f-cu135/spark_ds41/engram_rows/`, `overlay/engram_rows/`):** 8-way SLRU (2 probationary + 6 protected) with 4 MiB metadata warming, coalesced `fadvise`, and 4,194,304-row allocation (`SPARK_DS41F_ENGRAM_CACHE_ROWS=4194304`) — keeping hot decode rows resident across 138.7K prefill scans (**+35.1%** TP3 100K decode recovery vs 262K auto-sizing, **-36.3%** TP4 4× 100K wall time).
- **Switchless 2-Cable Open-Chain TP3 Runtime (`patches/spark-ds41f-cu135/`, `scripts/launch_tp3_open_chain.sh`):** Adds `torch.uint32`/`torch.uint64` PyNCCL dtype mappings, bit-preserving `_safe_tp_all_gather`, `_sparknet_oneshot_disabled()` toggle, CX-7 core isolation (`5-9,15-19`), and non-hanging `fabric-tool apply` redirection so 3× GB10 runs natively across 2 cables on a stock `4 KiB` kernel.
- **Legacy `spark-ds41f:1107` Zero-Rebuild Overlay & Custom SM 12.1a Kernels (`overlay/`, `csrc/strands/`, `scripts/launch_*_overlay_1107.sh`):** Retains full backward compatibility for `1107` deployments, 32-slot `io_uring` `O_DIRECT` loading, 0-spill PDL-safe Strands GEMV, and opt-in Q2 vocab screening / 3-signal arbiter / 2-phase chain3 codec.
- **Offline C99 (ASAN/UBSAN) & Python Verification Suite (`tests/`):** 24 offline unit tests covering SLRU scan-resistance, DirectMesh timeout floor, PyNCCL `uint32`/`uint64` + oneshot-disable shims, `_safe_tp_all_gather`, PDL/ptxas spill auditing, and 2-cable hub-relay codecs — **24/24 PASS, 0 skipped**.

---

## Quick Start

Requires 3–4 NVIDIA DGX Spark GB10 nodes (`arm64`, Docker + NVIDIA Container Toolkit, ConnectX-7 200 GbE cables), [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) CUDA 13.5 image built with `patches/spark-ds41f-cu135/` (or legacy `spark-ds41f:1107` with `./scripts/build_overlay.sh`), official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) safetensors (not included), and [`FujitsuPolycom/net-sircl`](https://github.com/FujitsuPolycom/net-sircl) for 2-cable TP3.

```bash
# 1. Run all 24 offline C99 (ASAN/UBSAN) & Python unit tests
python3 -m unittest discover -s tests -v

# 2. Launch 4x GB10 switchless ring (TP4, 1M context, DirectMesh RoCE-only)
IMAGE="spark-ds41f:cu135-slru" \
SPARK_HOSTS="spark-0 spark-1 spark-2 spark-3" \
SPARK_IPS="198.51.100.1 198.51.100.2 198.51.100.3 198.51.100.4" \
MODEL_HUB_DIR="/path/to/huggingface/hub" \
CACHE_DIR="/path/to/cache/deepseek41" \
  ./scripts/launch_tp4.sh

# Or launch 3x GB10 2-cable open-chain failover (TP3, 512K context, stock 4 KiB kernel)
IMAGE="spark-ds41f:cu135-slru" \
SPARK_HOSTS="spark-0 spark-1 spark-2" \
MASTER_ADDR="198.51.100.1" MGMT_IFACE="eth0" \
MODEL_HUB_DIR="/path/to/huggingface/hub" \
CACHE_DIR="/path/to/cache/deepseek41-tp3" \
  ./scripts/launch_tp3_open_chain.sh

# 3. Run reproducible fixed-prompt benchmark & EXACT_512 / Vision / Needle suite
python3 scripts/bench.py --base-url http://127.0.0.1:8000 --label tp4 --out results/tp4.json
```

---

## License & Attribution

- **Upstream & Third-Party Projects:** Built upon [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`vllm-project/vllm`](https://github.com/vllm-project/vllm), [`FujitsuPolycom/net-sircl`](https://github.com/FujitsuPolycom/net-sircl), [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking), `TileLang`, and `local-inference-lab/b12x` (all Apache-2.0). Full details in [`NOTICE`](NOTICE).
- **Model Weights (not included):** Download official weights separately from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and the upstream projects under Apache-2.0 Section 4(c)–(d).
