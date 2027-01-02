<h1 align="center">DeepSeek V4.1 Flash on DGX Spark GB10 (<code>TP4 · TP3 · TP2 · TP1</code>)</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 (1x-4x) · DeepSeek V4.1 Flash · 100% Native · Vision Active · 0 ULP · MIT">
</p>

<p align="center">
  Pure-MIT standalone <strong>C++17 / CUDA 13.5 <code>sm_121a</code> / <code>libibverbs</code> / zero-dependency Rust</strong> engine (<code>engines/ds41-fast/</code>) running <strong>100% native FP8/MXFP4/BF16 DeepSeek V4.1 Flash</strong> on <strong>1× to 4× NVIDIA DGX Spark GB10</strong> — stock <code>4 KiB</code> Linux kernel, <strong>active Vision</strong>, <strong>zero-latency hybrid speculative decoding (Adaptive MTP + Multi-User EditCopy + ScreenBound <code>0-ULP</code> Sampler)</strong>, and <strong>24/24 live AR bit-exact parity</strong> (<code>16/16 EXACT_512</code> across all four topologies + <code>8/8</code> sampled <code>top_p/top_k/min_p</code>). At a quiet 2,000 MHz cap, <code>v1.5.0</code> adds <strong>split-vocab multi-CTA local argmax</strong> (<code>S=2..16</code>, <code>0 ULP</code>, 100% CUDA-Graph capturable), <strong>bounded 256 MiB Vision decode memory with batched <code>malloc_trim(0)</code></strong>, an <strong>always-on zero-overhead slow-NVMe Engram watch</strong>, and <strong>raw-host-pressure KV-VMM idle relief</strong> — reaching <strong>16,538 tok/s</strong> (80K, <strong>+1.6%</strong>) / <strong>16,160 tok/s</strong> (138.7K, <strong>+3.9%</strong>) / <strong>579.6 C8</strong> (<strong>+14.5%</strong> vs upstream) / <strong>230.5 EditCopy</strong> on TP4, <strong>285.3 C4</strong> (<strong>+8.2%</strong>) &amp; <strong>398.3 C8</strong> on 2-cable TP3, <strong>226.5 C8</strong> &amp; <strong>51 s</strong> boot on TP2 SSD, and <strong>48.9 C4</strong> (<strong>+4.1%</strong>) / <strong>42.9 4×100K</strong> (<strong>+8.0%</strong>) on single-Spark TP1 SSD.
</p>

<p align="center">
  <a href="#four-topology-benchmarks">Benchmarks</a> ·
  <a href="#zero-latency-hybrid-speculative-decoding">Hybrid Speculation</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#docker--podman-quick-start">Docker &amp; Podman</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Prompt 80K: 16,538 tok/s (TP4) · Decode 1u: 88.3 prose / 179.8 greedy / 230.5 EditCopy · Decode 8u: 579.6 tok/s · 100K Context: 86.5 tok/s" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="DeepSeek V4.1 Flash on NVIDIA DGX Spark GB10 (273 GB/s UMA/node) — 4 Topologies vs Community Stacks" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Every benchmark below was measured strictly below stock GPU boost frequency** on the same GB10 silicon:
> - **GPU clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) on all active GB10 nodes vs 3,003 MHz stock boost (**-33.4%**; live telemetry `1,989–1,995 MHz`). Community peers benchmark at **2,200 MHz** (`knapcio/ds41-fast`, `MiaAI-Lab`), **2,420 MHz** (`PenK1nG`), or a **3,003 MHz** clock lock (`tu95/sparking`); uncapped clusters achieve proportionally higher prefill and GEMM throughput.
> - **Platform & fidelity:** 1×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 2×200 GbE ConnectX-7 RoCEv2, stock `4 KiB` Linux kernel), **100% native FP8/MXFP4/BF16 target weights** (zero requantization), **active Vision** across all four topologies (`0.41 s` TP4 · `0.51 s` TP3 RoCE · `2.35 s` TP2 SSD · `9.30 s` TP1 SSD), Math / Tools / Reasoning / Anthropic `/v1/messages` / OpenAI `/v1/responses` `PASS`, `0` PCIe AER errors, `0` RoCE `packet_seq_err`, and **24/24 live AR parity** (`16/16 EXACT_512` across all four topologies + `8/8` sampled `top_p/top_k/min_p` on TP4, `0 ULP`) verified against live `DS41_SPEC_K=0` autoregressive witnesses.

---

## Four-Topology Benchmarks

### Live Measurements Across 4× / 3× / 2× / 1× GB10 (Quiet 2,000 MHz Cap · Stock 4 KiB Kernel · 100% Native)

| Workload | TP4 (4× Ring) | TP3 (3× 2-Cable) | TP2 (2× SSD) | TP1 (1× SSD) |
| :--- | ---: | ---: | ---: | ---: |
| Prompt 80K | **16,538 tok/s** | **11,964 tok/s** | **7,765 tok/s** | **3,614 tok/s** |
| Prompt 138.7K | **16,160 tok/s** | **11,723 tok/s** | **6,911 tok/s** | **3,531 tok/s** |
| Prose (1 user) | **88.3 tok/s** | **61.9 tok/s** | **45.3 tok/s** | **14.8 tok/s** |
| Code (1 user) | **166.1 tok/s** | **125.7 tok/s** | **88.2 tok/s** | **21.9 tok/s** |
| Code Greedy (1 user) | **179.8 tok/s** | **132.4 tok/s** | **68.6 tok/s** | **20.7 tok/s** |
| EditCopy Refactor (1u) | **230.5 tok/s** | **189.1 tok/s** | **122.4 tok/s** | **31.6 tok/s** |
| Sampled (`ScreenBound`, 1u) | **94.0 prose / 167.7 code** | — | — | — |
| Decode (4 users) | **380.7 tok/s** | **285.3 tok/s** | **181.7 tok/s** | **48.9 tok/s** |
| Decode (8 users) | **579.6 tok/s** | **398.3 tok/s** | **226.5 tok/s** | **30.4 tok/s** |
| 100K Context (1 user) | **86.5 tok/s** | **64.5 tok/s** | **39.9 tok/s** | **11.2 tok/s** |
| 4× 100K Context (4/4) | **278.8 tok/s** | **188.1 tok/s** | **143.8 tok/s** | **42.9 tok/s** |
| Vision Smoke | **0.41 s** | **0.51 s** | **2.35 s** | **9.30 s** |
| Cold Boot | **97 s** | **93 s** | **51 s** | **56 s** |
| Live AR `EXACT_512` | **4/4 (0 ULP)** | **4/4 (0 ULP)** | **4/4 (0 ULP)** | **4/4 (0 ULP)** |

<sub>*Measured 2027-01-02 with identical deterministic prompts (`scripts/bench.py`, quiet `2,000 MHz` cap, CUDA 13.5.79 `sm_121a` build, `ds41-serve` SHA-256 `a9bf427a`). Final `libds41_fast.so` (`f3900cf6`) adds the 10-line TP1/TP2 `raw_local_pressure` KV-VMM guard (preserving 100% identical SM 12.1a kernels and `0` new spills) and was qualified end-to-end on TP1 (`48.9 C4`, `42.9 4×100K`, `4/4` AR `0 ULP`) and re-verified bit-exact (`12/12`) on TP4; cool-start TP4 (`<=65 C`), TP3, and TP2 rows were measured on identical-kernel build `ff0bdbbf`. Highlights vs `v1.4.0`: TP4 +1.6% 80K PP (`16,280 → 16,538`), +3.9% 138.7K PP (`15,553 → 16,160`), +0.8% prose (`87.6 → 88.3`), +0.7% code (`165.0 → 166.1`), +0.6% greedy (`178.8 → 179.8`), +0.9% sampled prose (`93.1 → 94.0`), +0.3% C8 (`577.7 → 579.6`), +0.5% 100K C1 (`86.0 → 86.5`); TP3 +8.2% C4 (`263.8 → 285.3`), +1.9% greedy (`129.9 → 132.4`), +0.8% code (`124.7 → 125.7`), +0.3% C8 (`397.1 → 398.3`) — with local Rank-0 NVMe cutting TP3 boot to `75 s` and lifting 80K PP to `12,289 tok/s` (NFS-backed Rank-2 Engram gives `11.2K–12.5K` run-to-run PP variance across builds); TP2 (`DS41_TP2_EXTRA_HEADROOM_MIB=768`, `268/384` resident experts, `0` Vision `503`s right after `4×100K`) +0.7% 80K PP (`7,710 → 7,765`), +0.5% C4 (`180.9 → 181.7`), +0.4% C8 (`225.5 → 226.5`), -3.8% boot (`53 s → 51 s`); TP1 (`132/384` resident experts) +4.1% C4 (`47.0 → 48.9`) and +8.0% 4×100K (`39.7 → 42.9`). Concurrent `2× 3200×2400` (7.68 MP) Vision bursts passed `2/2` on TP4 (`2.37 s`, `-38.6 MiB` immediately reclaimed), TP3 (`2.46 s`, `-57.1 MiB` reclaimed), and TP2 right after `4×100K` (`-44.4 MiB` reclaimed). All four topologies passed `4/4` 100K needles and `4/4` live AR `EXACT_512` parity.*</sub>

---

## Zero-Latency Hybrid Speculative Decoding

DeepSeek V4.1 Flash does not currently have public DFlash-2 draft weights. Instead of trading away exactness, `v1.5.0` pairs **zero-latency lossless hybrid speculation** with a **split-vocab multi-CTA `0-ULP` argmax** and **zero-allocation `ScreenBound` sampled fast path** — **0% switching overhead** and **0-ULP bit-exact verification** across greedy and sampled generation:

| Component | Default Role | Live Speculative Gain vs AR (`DS41_SPEC_K=0`) |
| :--- | :--- | :--- |
| **Adaptive DSpark MTP + Greedy Tree v2** | Joint depth + sibling tree search (`DS41_GREEDY_TREE_V2=1`), certified `int8` (`0-ULP`) LM-head screening, and compact draft vocabulary | **TP4:** `59.3 → 179.8 tok/s` (**3.03×**) · **TP3:** `42.2 → 132.4 tok/s` (**3.14×**) |
| **Multi-User EditCopy (`CHATS=8`) + Gutter/JSON** | Zero-GPU-cost suffix, tool-gutter, and JSON-escaped edit-copy drafting across up to 8 concurrent chats (wide verify up to `M=2048` on TP4) | **TP4 EditCopy:** `230.5 tok/s` · **TP3:** `189.1` · **TP2:** `122.4` (`28.5 → 88.2` code, **3.10×**) · **TP1:** `31.6` |
| **ScreenBound `0-ULP` Sampled Fast Path** | Exact `top_p=0.95 / top_k=40 / min_p=0.05` CPU screening with 0 heap allocations and Shared-Gumbel lossless verification | **TP4 Sampled (`temp=0.8, seed=42`):** Prose `58.9 → 94.0 tok/s` (**1.60×**) · Code `59.4 → 167.7 tok/s` (**2.82×**) · **8/8 `0-ULP` bit-exact** |

---

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Setup | Weights | Prompt ~128K | Prose (1u) |
| :--- | :--- | :--- | ---: | ---: |
| **This Engine v1.5.0 (TP4)** | **4× Ring · 2.0 GHz cap** | **Native** | **16,160 tok/s** | **88.3 tok/s** |
| **This Engine v1.5.0 (TP3)** | **3× 2-Cable · 2.0 GHz cap** | **Native** | **11,723 tok/s** | **61.9 tok/s** |
| **This Engine v1.5.0 (TP2)** | **2× Direct SSD · 2.0 GHz cap** | **Native** | **6,911 tok/s** | **45.3 tok/s** |
| **This Engine v1.5.0 (TP1)** | **1× Local SSD · 2.0 GHz cap** | **Native** | **3,531 tok/s** | **14.8 tok/s** |
| [tu95/sparking v0.4.2](https://github.com/tu95/sparking) | 4× Ring · 3.0 GHz lock | Native | 19,546 tok/s | 99.0 tok/s |
| [Upstream ds41-fast v0.22.1](https://github.com/knapcio/ds41-fast) | 4× Ring · 2.2 GHz cap | Native | 16,592 / 18,441 tok/s | 99.6 tok/s |
| [Upstream ds41-fast v0.22.1](https://github.com/knapcio/ds41-fast) | 3× Triangle · 2.2 GHz cap | Native | 14,782 tok/s | 73.7 tok/s |
| [MiaAI-Lab v1.10](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) | 4× Switch · 2.2 GHz cap | Native | 14,810 tok/s | 100.2 tok/s |
| [PenK1nG v0.8.0](https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark) | 2× Direct · 2.42 GHz | 3.04 bpw | 7,368 tok/s | 86.3 tok/s |
| [MiaAI-Lab v1.7.2](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) | 2× Direct · 2.2 GHz | EXL3 2.9 | 3,309 tok/s | 65.7 tok/s |

<sub>*Verified 2027-01-02 directly from each public repository on identical GB10 silicon (273 GB/s UMA/node). Upstream `ds41-fast v0.22.1` reports `16,592 tok/s` (`speedbench` 128K) / `18,441 tok/s` (`sparkDash` 128K) at `2.2 GHz`; `MiaAI-Lab v1.7.2` reports `3,309 tok/s` default (`4,403` with opt-in `PREFILL_FAST=1`). At a quiet `2.0 GHz` cap, `v1.5.0` TP4 beats `2.2 GHz` `MiaAI-Lab v1.10` by **+9.1%** (`16,160` vs `14,810`) and upstream `ds41-fast` on the same C8 harness by **+14.5%** (`579.6` vs `506.3`), while **1× GB10 100% Native TP1 SSD (`3,531 tok/s`)** beats **2× GB10 quantized `EXL3 2.9 bpw` (`3,309 tok/s`, +6.7%)** on 138.7K prefill. Vanilla `vLLM`, `SGLang`, `llama.cpp`, `TensorRT-LLM`, and `Strata` have no verified public GB10 DeepSeek-V4.1-Flash benchmarks as of 2027-01-02.*</sub>

---

## Key Optimizations

- **Split-Vocab Multi-CTA Local Argmax (`DS41_LMHEAD_SPLIT_ARGMAX=1`, Promoted Default):** Splits wide low-`M` LM-head shards (`M <= 24`, `V_local >= 8,000`) across `S in {2, 4, 8, 16}` power-of-two CTAs per row (`<= 48` CTAs on GB10) with 4-float-aligned disjoint slices preserving 128-bit `ld.global.cs.v4.f32` streaming loads and a 4.5 KiB fixed-address scratch buffer (100% CUDA-Graph capturable, `0 B` stack/spills, `0 ULP` exact greedy, Philox4x32 Gumbel-Max, tie-breaking, grammar masks, and NaN/Inf quarantine; `DS41_LMHEAD_SPLIT_ARGMAX=0` escape hatch).
- **Bounded Concurrent Vision Decode Memory (`256 MiB`) & Batched `malloc_trim(0)`:** Adds a weighted global pixel-decode semaphore (`DECODED_IMAGE_MEM = 256 MiB`, acquired strictly after `DECODERS` to prevent deadlock) so concurrent high-resolution images serialize cleanly instead of doubling UMA peak RSS while honoring request deadlines and disconnects, paired with rate-limited batched `malloc_trim(0)` heap return (verified live reclaiming `18–57 MiB` immediately after `2× 3200×2400` bursts across TP4/TP3/TP2).
- **Raw-Host-Pressure KV-VMM Idle Relief & Always-On Slow-NVMe Watch:** Adds a lock-free zero-overhead `SlowReadWatch` emitting rate-limited `event=engram_reads_slow` warnings only on genuinely degraded NVMe reads (`0` false warnings across all 4 topologies), plus sustained-idle LRU parked-slot eviction and 5 s post-shrink refill pacing strictly gated on raw OS memory pressure (`MemAvailable < floor + margin`, excluding virtual lazy-Vision reserve) so TP1/TP2 `4×100K` bursts stay unthrottled (`+8.0%` on TP1 `4×100K`).
- **Bus-Bounded Post-Arrival L2 Prefetch & Zero-Spill `sm_121a` Codegen:** Keeps `DS41_L2PF_POST_BOUNDED=1` default-ON (`ld.global.nc.L1::no_allocate.u32` warp tail ack), `DS41_MHC_FIRST=0` opt-in, `DS41_RDMA_RELAXED_ORDERING=0` on `W=3` (`0` PCIe AER / `0` `packet_seq_err`), exact `23` spilling kernels (`748 B` stores / `1,084 B` loads, **`0` new spills** across `2,984` compiled kernels), and `0` early SASS reads across `672` overlapped copies (`76/76` audited kernels with `nvcc 13.5.79`).
- **Comprehensive Verification (`761+` Automated Tests · `0` Skipped):** `324/324` C++ host tests (including `test_lmhead_split_argmax_host`, `test_engram_stall_host`, `154,320` KV-VMM checks), `332/332` Rust frontend tests, `95/95` Python cluster/fleet/pack/tools tests, `10/10` live `sm_121a` GPU kernel suites, and `24/24` live AR `0-ULP` parity.

---

## Docker & Podman Quick Start

A self-contained multi-stage [`Dockerfile`](Dockerfile) builds the CUDA `13.5` `sm_121a` engine + Rust frontend (`arm64`, with side-by-side `libcublasLt 13.5` and `rdma-core` / `ibverbs`). Official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) weights are downloaded and packed separately (not included).

```bash
# 1. Build the ARM64 SM 12.1a image (Docker or Podman)
docker build -t ds41-fast-sm121a:v1.5.0 .
# Podman equivalent:
# podman build -t ds41-fast-sm121a:v1.5.0 .

# 2. Verify GPU + ConnectX-7 RDMA inside the container
docker run --rm --gpus all --device /dev/infiniband --ulimit memlock=-1 ds41-fast-sm121a:v1.5.0 --version
# Podman (CDI):
# podman run --rm --device nvidia.com/gpu=all --device /dev/infiniband --ulimit memlock=-1 ds41-fast-sm121a:v1.5.0 --version

# 3a. TP=1 Single-Spark SSD Offload (Docker; for Podman replace --gpus all with --device nvidia.com/gpu=all)
docker run --rm -it --gpus all --network host --ulimit memlock=-1 \
  --security-opt seccomp=engines/ds41-fast/scripts/seccomp-io-uring.json \
  -v "$HOME/models/ds41-pack-tp1:/models:ro" \
  -e DS41_PACK_DIR=/models -e DS41_TP2_AVG_CAP=auto -e DS41_TP2_CUDA_GRAPH=1 \
  ds41-fast-sm121a:v1.5.0 \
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

- **Primary Engine (`engines/ds41-fast/`):** **MIT License** ([`engines/ds41-fast/LICENSE`](engines/ds41-fast/LICENSE) · [`engines/ds41-fast/CREDITS.md`](engines/ds41-fast/CREDITS.md)), built upon [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT, harmonized through `v0.22.1` + PR `#148`), with clean-room hardening and kernel/runtime inspiration from [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (Apache-2.0), [`gufo-org/gufo`](https://github.com/gufo-org/gufo) (MIT), [`tu95/sparking`](https://github.com/tu95/sparking) (MIT), [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (Apache-2.0), [`PlusTen-AI/Mistral-5-Flash-TP2`](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2) (Apache-2.0), and `Aldrise/aldrise-dsv41-spark` (Apache-2.0).
- **Secondary Runtime & Root Materials (`Dockerfile`, `engines/spark-ds41f/`, `scripts/`, `assets/`):** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)), built upon [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`FujitsuPolycom/net-sircl`](https://github.com/FujitsuPolycom/net-sircl), [`vllm-project/vllm`](https://github.com/vllm-project/vllm), `TileLang`, and `local-inference-lab/b12x` (all Apache-2.0).
- **Mandatory Attribution:** All redistribution or derivative works must retain the applicable `LICENSE` and [`NOTICE`](NOTICE) crediting **PwnPeter** and upstream projects. Official model weights are not included and remain under DeepSeek AI's license.
