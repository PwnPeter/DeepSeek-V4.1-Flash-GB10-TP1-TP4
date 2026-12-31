<h1 align="center">DeepSeek V4.1 Flash on NVIDIA DGX Spark GB10 (<code>TP4 &amp; TP3</code>)</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 3x-4x · DeepSeek V4.1 Flash · 100% Native · Vision Active · MIT">
</p>

<p align="center">
  Pure-MIT standalone <strong>C++17 / CUDA <code>sm_121a</code> / <code>libibverbs</code> / zero-dependency Rust</strong> engine (<code>engines/ds41-fast/</code>) plus our verified <strong>2-cable open-chain TP3</strong> failover stack (<code>engines/spark-ds41f/</code>) for <strong>DeepSeek V4.1 Flash</strong> on <strong>3× and 4× NVIDIA DGX Spark GB10</strong> — keeping <strong>100% native FP8/MXFP4/BF16 weights</strong>, <strong>active vision</strong>, and <strong>4/4 EXACT_512</strong> bit-exact parity (<code>0 ULP</code>) on a stock <code>4 KiB</code> Linux kernel. At a quiet 2,000 MHz cap, <code>v1.2.0</code> reaches <strong>16,228 tok/s</strong> (80K) / <strong>15,770 tok/s</strong> (138.7K) prompt (<strong>+9.1%</strong> vs <code>v1.1.0</code>, <strong>+4.4%</strong> vs stock), <strong>87.4 tok/s</strong> prose / <strong>170.6 tok/s</strong> code (<strong>179.7</strong> greedy, <strong>+11.2%</strong> vs <code>v1.1.0</code>), <strong>380.1 tok/s</strong> (4 users, <strong>+25.1%</strong> vs <code>v1.1.0</code>, <strong>+10.8%</strong> vs stock), <strong>562.6 tok/s</strong> (8 users, <strong>+19.8%</strong> vs <code>v1.1.0</code>, <strong>+11.1%</strong> vs stock), <strong>84.4 tok/s</strong> at 100K (<strong>274.7</strong> agg across 4×100K, <code>4/4</code> needles), <strong>96 s</strong> cold boot, and <strong>0.39 s</strong> vision.
</p>

<p align="center">
  <a href="#tp4--tp3-benchmarks">Benchmarks</a> ·
  <a href="#switchless-2-cable-tp3-failover">2-Cable TP3</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Prompt 80K: 16,228 tok/s · Decode 1 user: 87.4 prose / 170.6 code · Decode 8 users: 562.6 tok/s · 100K Context: 84.4 tok/s" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="8-User Aggregate Decode on NVIDIA DGX Spark GB10 (273 GB/s UMA/node)" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Every benchmark below was measured strictly below stock GPU boost frequency** under a quiet thermal cap:
> - **GPU clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) on all GB10 nodes vs 3,003 MHz stock boost (**-33.4%**; live telemetry `1,989 MHz` active). Community peers benchmark at **2,200 MHz** (`knapcio/ds41-fast`, `MiaAI-Lab`) or a **3,003 MHz** clock lock (`tu95/sparking`); uncapped clusters achieve proportionally higher prefill and GEMM throughput.
> - **Cluster & fidelity:** 3×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 2×200 GbE ConnectX-7 RoCEv2, stock `4 KiB` kernel), **100% native FP8/MXFP4/BF16 target weights** (zero requantization), **vision active** (`0.39 s` TP4, `0.56 s` TP3), Math `391` (`0.11 s`), Tools `2/2`, Reasoning `66` (`0.37 s`), and **4/4 EXACT_512** bit-exact SHA-256 parity (`0 ULP`) verified against a live `--no-spec` autoregressive witness (`58.7 tok/s`, **3.06×** speculative speedup on code).

---

## TP4 & TP3 Benchmarks

### Head-to-Head on Identical 4× GB10 Cluster (Quiet 2,000 MHz Cap · 100% Native)

| Workload | This Engine v1.2.0 (MIT) | Stock ds41-fast v0.21.0 | This Engine v1.1.0 |
| :--- | ---: | ---: | ---: |
| Prompt 80K (cool / warm) | **16,228 / 15,242 tok/s** | 15,545 tok/s | 14,879 tok/s |
| Prompt 138.7K (cool / warm) | **15,770 / 14,250 tok/s** | 15,008 tok/s | 14,809 tok/s |
| Prose (1 user) | **87.4 tok/s** | 86.5 tok/s | 87.7 tok/s |
| Code (1 user / greedy) | **170.6 / 179.7 tok/s** | 165.6 / 179.8 tok/s | 153.4 / 171.0 tok/s |
| Decode (4 users) | **380.1 tok/s** | 343.2 tok/s | 303.8 tok/s |
| Decode (8 users) | **562.6 tok/s** | 506.3 tok/s | 469.5 tok/s |
| 100K Context (1 user) | **84.4 tok/s** | 84.0 tok/s | 82.4 tok/s |
| 4× 100K Context (4 users) | **274.7 tok/s** | 273.3 tok/s | 193.2 tok/s |
| Vision Smoke | **0.39 s** | 0.39 s | 0.41 s |
| Cold Boot | **96 s** | ~96 s | 139 s |

<sub>*Measured 2026-12-31 on the exact same 4× NVIDIA DGX Spark GB10 nodes (`2,000 MHz` cap, stock `4 KiB` kernel) with fixed deterministic prompts (`scripts/bench.py`). Prefill reports cool-start (`59 °C`, `16,228` @ 80K / `15,770` @ 138.7K) and back-to-back warm median (`62 °C`, `15,242` / `14,250`). Multi-user rows show decode aggregate (`380.1` C4 / `562.6` C8; end-to-end wall aggregate `366.3` C4 / `543.1` C8). All 4×100K runs passed `4/4` needles (`56.3 s` cool / `60.2 s` warm wall) and `4/4 EXACT_512` (`0 ULP`) against live AR.*</sub>

---

## Switchless 2-Cable TP3 Failover

When one Spark in a 4-node switchless ring goes offline or serves another workload, the remaining three Sparks form an open 2-cable daisy-chain (`End0 ↔ Mid [CX-7 relay] ↔ End1`) with **zero switch, zero recabling, and no 3-cable triangle**:

| Metric | 3× GB10 2-Cable Serving (`engines/spark-ds41f/` · `net-sircl`) | Native `ds41-fast` 2-Cable Chain (`DS41_TP3_CHAIN2=1`) |
| :--- | ---: | :--- |
| Prompt 80K / 138.7K | **8,815 / 8,703 tok/s** | Verified RoCE reduction: **11.3 µs** (`M=1`) · **24.9 µs** (`M=6`) |
| Prose / Code (1 user) | **54.8 / 103.3 tok/s** | Bit-exact `(r0+r1)+r2` **0-ULP** canonical order |
| Decode (4 users) | **182.8 tok/s** | Per-link `CU_MEM_HOST_NUMA` TX/RX staging + pinned fallback |
| 100K Context / Vision | **60.9 tok/s** · **0.56 s** vision | Full native TP3 serving integration landing in next release |

<sub>*Production 2-cable TP3 serving runs today via `engines/spark-ds41f/` (`net-sircl` hardware relay + 8-way SLRU Disk-Engram, live-verified on stock `4 KiB` kernel at `2,000 MHz` cap). Native `engines/ds41-fast/` physical 2-cable CX-7 RoCE chain reduction (`DS41_TP3_CHAIN2=1`) is live-verified on 3× GB10 silicon (`11.3 µs` M=1 / `24.9 µs` M=6, `0 ULP`); full end-to-end TP3 pack/serve integration is underway for the next release.*</sub>

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Setup | Weights | Prompt ~128K | Prose (1u) |
| :--- | :--- | :--- | ---: | ---: |
| **This Engine v1.2.0** | **4× Ring · 2.0 GHz cap** | **Native** | **15,770 tok/s** | **87.4 tok/s** |
| **This Engine (TP3)** | **3× 2-Cable · 2.0 GHz cap** | **Native** | **8,703 tok/s** | **54.8 tok/s** |
| [tu95/sparking v0.4.1](https://github.com/tu95/sparking) | 4× Ring · 3.0 GHz lock | Native | 19,546 tok/s | 99.0 tok/s |
| [ds41-fast v0.21.0](https://github.com/knapcio/ds41-fast) | 4× Ring · 2.2 GHz cap | Native | 18,441 tok/s | 96.6 tok/s |
| [ds41-fast v0.21.0](https://github.com/knapcio/ds41-fast) | 3× Tri · 2.2 GHz cap | Native | 14,782 tok/s | 73.7 tok/s |
| [MiaAI-Lab v1.10](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) | 4× Switch · 2.2 GHz cap | Native | 14,810 tok/s | 100.2 tok/s |
| [spark-ds41f 1221](https://github.com/christopherowen/spark-ds41f) | 4× Ring · Uncapped | Native | 15,230 tok/s | 90.0 tok/s |
| [PenK1nG v0.8.0](https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark) | 2× Direct · 2.42 GHz | 3.04 bpw | 7,368 tok/s | 86.3 tok/s |
| [MiaAI-Lab v1.5.2](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) | 2× Direct · 2.2 GHz | EXL3 2.9 | 2,656 tok/s | 66.2 tok/s |

<sub>*Verified 2026-12-31 directly from each public repository on identical GB10 silicon (273 GB/s UMA/node). Clock differences matter: `tu95/sparking` runs a `3.0 GHz` lock and upstream `ds41-fast` / `MiaAI-Lab` run `2.2 GHz` vs our quiet `2.0 GHz` thermal cap. Even at `2.0 GHz`, `v1.2.0` reaches `15,770 tok/s` @ 138.7K (beating `2.2 GHz` `MiaAI-Lab v1.10` `14,810`) and `562.6 tok/s` 8-user code decode (`+11.1%` over stock `ds41-fast v0.21.0` on the same cluster). Vanilla `vLLM`, `SGLang`, `llama.cpp`, `TensorRT-LLM`, and `Strata` have no verified public multi-node GB10 DeepSeek-V4.1-Flash benchmarks as of 2026-12-31.*</sub>

---

## Key Optimizations

- **Multi-User Edit-Copy Drafting Default ON (`engines/ds41-fast/include/ds41_edit_copy.hpp`):** Enables `DS41_EDIT_COPY_CHATS=8` by default on 4-node clusters while keeping staged-SWA long-copy (`DS41_EDIT_COPY_LONG`) opt-in to protect single-stream `code_py` latency — delivering **+10.8%** C4 (`380.1`) and **+11.1%** C8 (`562.6`) over stock `ds41-fast v0.21.0` (`+25.1%` C4 / `+19.8%` C8 over `v1.1.0`).
- **Promoted Lossless SM 12.1a Decode Defaults (`engines/ds41-fast/include/`):** Turns on `DS41_DECODE_EVICT_FIRST=3` (L2 evict-first streaming hints for attention & MoE cold weights), `DS41_ROUTER_PDL=7` (full PDL router chaining), `DS41_DSPARK_WAIT_L2PF=1` (2 MiB weight prefetch inside DSpark all-reduce wait windows on TP4), and `DS41_MULTISLOT_SYNC_OPT=1` + `DS41_KV_SOLO_PREP=1` — **100% 0-ULP bit-exact**.
- **`CU_MEM_HOST_NUMA` RoCE Buffers & Open 2-Cable TP3 Chain (`include/ds41_chain3.hpp`, `include/ds41_mesh3.hpp`, `src/gpu_direct_ring.cpp`):** NUMA-local RDMA TX/RX buffer allocation with automatic mapped-pinned fallback and 2-hop Rank-1 hub-relay reduction (`DS41_TP3_CHAIN2=1`), verified live at **11.3 µs** (`M=1`) / **24.9 µs** (`M=6`) with canonical `(r0+r1)+r2` 0-ULP order.
- **Stable Thinking Prefix Encoding (`engines/ds41-fast/front/src/encoding1214.rs`):** Opt-in `DS41_STABLE_THINKING_PREFIX=1` moves `Reasoning Effort` to a trailing `<｜latest_reminder｜>` block right before `<｜Assistant｜><think>`, preserving KV prefix reuse across reasoning-effort toggles (clean-room implementation inspired by Apache-2.0 `Aldrise/aldrise-dsv41-spark`).
- **Dual-Engine Continuity (`engines/ds41-fast/` MIT + `engines/spark-ds41f/` Apache-2.0):** Standalone C++/CUDA/Rust engine (`96 s` boot, `313+` Rust tests + host C++ tests) alongside the verified `v1.1.0` `spark-ds41f` + `net-sircl` 2-cable TP3 runtime (`24/24` offline tests).

---

## Quick Start

Requires 3–4 NVIDIA DGX Spark GB10 nodes (`arm64`, ConnectX-7 200 GbE direct cables), CUDA 13.5 (`sm_121a`), Rust toolchain, and official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) weights (downloaded separately; not included).

```bash
# 1. Build primary standalone MIT engine (4x GB10 switchless ring, TP4)
cd engines/ds41-fast
make -j all
cargo test --manifest-path front/Cargo.toml

# 2. Configure 4-node cluster and launch (defaults include all v1.2.0 wins)
cp -n scripts/cluster.conf.example cluster.conf
# Edit cluster.conf with your hosts, addresses, and ConnectX-7 RDMA devices
scripts/cluster_start.sh --config cluster.conf

# 3. Benchmark with reproducible fixed prompts & EXACT_512 / Vision / Needle suite
python3 ../../scripts/bench.py --base-url http://127.0.0.1:8199 --label tp4 --out results/tp4.json

# Or run verified 2-cable TP3 failover today (3x GB10, stock 4 KiB kernel, net-sircl)
cd ../spark-ds41f && python3 -m unittest discover -s tests -v
```

---

## License & Attribution

- **Primary Engine (`engines/ds41-fast/`):** **MIT License** ([`engines/ds41-fast/LICENSE`](engines/ds41-fast/LICENSE) · [`engines/ds41-fast/CREDITS.md`](engines/ds41-fast/CREDITS.md)), built upon [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT), with hardening/encoding patterns inspired by [`tu95/sparking`](https://github.com/tu95/sparking) (MIT) and `Aldrise/aldrise-dsv41-spark` (Apache-2.0).
- **Secondary TP3/TP4 Runtime & Root Materials (`engines/spark-ds41f/`, `scripts/`, `assets/`):** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)), built upon [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`FujitsuPolycom/net-sircl`](https://github.com/FujitsuPolycom/net-sircl), [`vllm-project/vllm`](https://github.com/vllm-project/vllm), `TileLang`, and `local-inference-lab/b12x` (all Apache-2.0).
- **Mandatory Attribution:** All redistribution or derivative works must retain the applicable `LICENSE` and [`NOTICE`](NOTICE) crediting **PwnPeter** and upstream projects. Official model weights are not included and remain under DeepSeek AI's license.
