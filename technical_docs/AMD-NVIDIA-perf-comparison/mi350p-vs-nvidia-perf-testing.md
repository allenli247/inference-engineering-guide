# AMD Instinct MI350P vs. NVIDIA H100 & H200: Hardware Overview & Performance Testing Guide

An engineering blueprint for benchmarking Dell-loaned **AMD Instinct MI350P (PCIe)** accelerators side-by-side against our existing **Dell PowerEdge XE8640 (NVIDIA H100 SXM)** and **Dell PowerEdge XE9680 (NVIDIA H200 SXM)** infrastructure.

---

## 1. Fleet Context & Architectural Framing

We are receiving one or more **AMD Instinct MI350P** GPUs from Dell for evaluation against our current production GPU fleet:

* **Current H100 Fleet:** 4× **Dell PowerEdge XE8640** servers, each with 4× NVIDIA H100 GPUs (**16× H100 total**).
* **Current H200 Fleet:** 2× **Dell PowerEdge XE9680** servers, each with 8× NVIDIA H200 GPUs (**16× H200 total**).
* **Evaluation Hardware:** One or several **AMD Instinct MI350P** PCIe cards provided by Dell.

### The Core Architectural Distinction: PCIe vs. SXM/HGX

The single most important factor shaping a fair benchmark is **form factor and interconnect topology**:

* The **AMD Instinct MI350P** is a **PCIe Gen5 x16** add-in card (600W max, air-cooled). AMD positions the MI350P directly against the **NVIDIA H200 NVL** (the PCIe variant of the H200).
* Our **Dell XE8640 (H100)** and **Dell XE9680 (H200)** nodes are **HGX/SXM5** systems with high-speed **NVLink / NVSwitch** GPU-to-GPU interconnects and higher 700W thermal envelopes.

```
┌─────────────────────────────────────────┐   ┌─────────────────────────────────────────┐
│     AMD Evaluation Host (PCIe Topology) │   │   Dell XE9680 / XE8640 (SXM Topology)   │
│                                         │   │                                         │
│   ┌──────────┐           ┌──────────┐   │   │   ┌──────────┐           ┌──────────┐   │
│   │  MI350P  │           │  MI350P  │   │   │   │H200/H100 │           │H200/H100 │   │
│   │ (144 GB) │           │ (144 GB) │   │   │   │  (SXM5)  │           │  (SXM5)  │   │
│   └────┬─────┘           └────┬─────┘   │   │   └────┬─────┘           └────┬─────┘   │
│        │ PCIe Gen5 x16        │         │   │        │    NVLink Fabric     │         │
│        └──────────┬───────────┘         │   │        └──────────┬───────────┘         │
│                   ▼                     │   │                   ▼                     │
│      CPU Root Complex / PCIe Switch     │   │      NVSwitch / Full NVLink Mesh        │
│         (~128 GB/s bidirectional)       │   │         (900 GB/s bidirectional)        │
└─────────────────────────────────────────┘   └─────────────────────────────────────────┘
```

> [!IMPORTANT]
> **Interpreting Multi-GPU Results:** Because our SXM H200s have higher peak memory bandwidth (4.8 TB/s vs. 4.0 TB/s) and a dedicated 900 GB/s NVLink GPU-to-GPU fabric, **expect the SXM H200 to win on multi-GPU Tensor Parallel (`TP >= 2`) workloads**. That gap reflects a real architectural trade-off between PCIe servers and HGX nodes—it is a concrete finding for procurement decisions, not a flaw in the test.

Furthermore, **we do not need all 16 GPUs of either NVIDIA cluster** to run an authoritative evaluation. Isolating a single node (or a dedicated GPU subset) on the XE8640 and XE9680 is sufficient and avoids tying up production capacity.

---

## 2. Hardware Specifications Overview

The table below compares the AMD Instinct MI350P against our Dell XE9680 (H200 SXM) and Dell XE8640 (H100 SXM) configurations.

> [!NOTE]
> Verify the exact Dell BOM specifications on our XE9680 and XE8640 nodes (host Xeon CPU SKUs, DDR5 memory speeds, PSU caps, and cooling profiles) prior to test execution so host-level differences are documented alongside GPU telemetry.

| Specification | AMD Instinct MI350P | NVIDIA H200 (Dell XE9680) | NVIDIA H100 (Dell XE8640) |
| :--- | :--- | :--- | :--- |
| **Architecture** | AMD CDNA 4 (3nm / 6nm) | NVIDIA Hopper (GH100) | NVIDIA Hopper (GH100) |
| **Host Platform & Density** | Standard PCIe Enterprise Server | Dell XE9680 (6U, 8× GPUs/node) | Dell XE8640 (4U, 4× GPUs/node) |
| **Form Factor** | PCIe Gen5 x16 (FHFL Dual-Slot) | SXM5 (HGX 8-GPU Baseboard) | SXM5 (HGX 4-GPU Baseboard) |
| **VRAM Capacity & Type** | **144 GB HBM3e** | **141 GB HBM3e** | **80 GB HBM3** |
| **Peak Memory Bandwidth** | Up to **4.0 TB/s** | **4.8 TB/s** | **~3.35 TB/s** |
| **GPU-to-GPU Interconnect** | PCIe Gen5 x16 (~128 GB/s bidir.) | NVLink 4 / NVSwitch (900 GB/s bidir.) | NVLink 4 Mesh (900 GB/s bidir.) |
| **Power (TBP / TDP)** | **600W** (configurable down to **450W**) | **~700W** | **~700W** |
| **Dense FP16 / BF16 Compute** | ~1,150 TFLOPS (2.3 PFLOPS sparse) | 989 TFLOPS (1,979 TFLOPS sparse) | 989 TFLOPS (1,979 TFLOPS sparse) |
| **Dense FP8 Compute** | ~2,300 TFLOPS (4.6 PFLOPS sparse) | 1,979 TFLOPS (3,958 TFLOPS sparse) | 1,979 TFLOPS (3,958 TFLOPS sparse) |
| **Native Sub-8-Bit Precision** | **MXFP6 & MXFP4** (up to 4.6 PFLOPS) | None native (weight-only INT4/AWQ) | None native (weight-only INT4/AWQ) |
| **Hardware Partitioning** | Up to **4 compute partitions** (CPX) | Up to 7 MIG instances | Up to 7 MIG instances |

### Key Hardware Implications for LLM Inference

1. **Single-Card Memory Parity (MI350P vs. H200):** At **144 GB** vs. **141 GB**, the MI350P and H200 sit in the same memory tier. Both can comfortably host a 70B model in FP8 (~70 GB weights) on a **single GPU** with ~65–70 GB left over for large KV caches and high batch sizes. By contrast, the **80 GB H100** leaves almost no KV cache headroom for 70B FP8 on a single card, forcing smaller context limits or `TP=2`.
2. **Decode Bandwidth vs. Prefill Compute:** LLM token generation (decode) at low-to-moderate batch sizes is strictly **memory-bandwidth bound**, favoring the H200's 4.8 TB/s over the MI350P's 4.0 TB/s and the H100's 3.35 TB/s. Prompt processing (prefill) and high-concurrency batching shift toward **compute bound**, where CDNA 4's higher peak FP8 TFLOPS and native **MXFP6 / MXFP4** microscaling formats can shine.
3. **Power Flexibility:** The MI350P operates at a 600W ceiling (100W lower than SXM H100/H200) and supports soft-capping down to **450W** for power- or airflow-constrained racks. Evaluating tokens-per-watt at both 600W and 450W reveals how gracefully performance scales with power limits.
4. **Business Case (`TP=1` vs. `TP >= 2`):** On **multi-GPU workloads (`TP >= 2`)**, lowest-latency FP8 decode, or turnkey CUDA/NIM deployments, the **HGX H200 SXM** wins outright. The **MI350P** makes its strongest business case when most production traffic runs **`TP=1`** (models fitting on a single card, including larger models via native **MXFP4**)—where you avoid paying for an 8-GPU NVSwitch HGX chassis, scale in smaller 1/2/4-GPU PCIe increments, lower rack power/cooling OpEx, and gain multi-vendor procurement leverage on **cost per million tokens**.

---

## 3. Side-by-Side Benchmarking Strategy

### 3.1 Run Two Comparison Tracks

To separate silicon capabilities from vendor software stack maturity, split benchmarking into two tracks:

| Track | AMD Stack (MI350P) | NVIDIA Stack (H200 / H100) | Engineering Purpose |
| :--- | :--- | :--- | :--- |
| **Track 1: Same Engine** | `vLLM` (ROCm) | `vLLM` (CUDA) | **Isolates the hardware.** Uses the same engine architecture, model checkpoint, and precision across both vendors. |
| **Track 2: Best of Vendor** | **AMD AIM** (or ROCm-tuned `vLLM` / `SGLang`) | **NVIDIA NIM** (TensorRT-LLM / tuned engine) | **Reflects production reality.** Measures the fastest stable stack each vendor offers—this is the number that matters for procurement decisions. |

### 3.2 Compare Like with Like

* **Understanding Tensor Parallelism (`TP`):** `TP` splits a single model's layers across multiple GPUs so they collaborate on one request (`TP=1` = whole model on 1 GPU; `TP=2/4/8` = layers sliced across 2, 4, or 8 GPUs). Because the GPUs must synchronize partial results (`AllReduce`) twice per transformer layer for every generated token, `TP >= 2` is heavily sensitive to GPU-to-GPU interconnect speed (900 GB/s NVLink vs. ~128 GB/s PCIe Gen5 x16).
* **Single-GPU First (`TP=1`):** Benchmark `1× MI350P` vs. `1× H200` vs. `1× H100` on every model that fits inside a single card. Because PCIe vs. NVLink does not affect single-GPU execution (aside from initial host-to-device payload transfer), `TP=1` provides the cleanest core-to-core and HBM-to-HBM comparison. Note where the H100's 80 GB capacity forces smaller context limits or `TP=2`.
* **Multi-GPU Second (`TP=2`, `TP=4`):** Execute this phase **only if Dell provides multiple MI350P cards** in the test server. Measuring `TP=2` and `TP=4` directly quantifies the AllReduce latency penalty of PCIe Gen5 x16 compared to NVLink on the XE8640 and XE9680.
* **Select Models by Parameter Class:** Prioritize our **actual production models** (detailed in [Section 4](#4-target-production-models--vram-fit-matrix)) wherever possible, covering up to four structural classes:
  * **Small (~8B / Embeddings):** High-RPS, low-latency workloads and hardware partitioning tests.
  * **Mid (~30B):** Balanced dense reasoning / coding / agentic models.
  * **Large (~70B–120B):** Tests the 141 GB / 144 GB single-GPU value proposition (and MXFP4 on MI350P) directly against H100 `TP=2` or H200 `TP=2`.
  * **Mixture-of-Experts (MoE):** Include production MoE models to test high memory footprint paired with sparse active compute per token.
* **Match Precision Rigorously:**
  * Run **FP8 vs. FP8** (or BF16 vs. BF16) as the primary baseline.
  * Run MI350P's native **MXFP6** and **MXFP4** formats as a **separate, explicitly labeled benchmark track**, paired with mandatory output-quality validation (Section 6.2).
* **Normalize and Measure Power:** Test the MI350P at both **600W** and **450W** power caps, and log real-time board power draw across MI350P (`amd-smi`), H200 (`nvidia-smi`), and H100 (`nvidia-smi`) under load.

---

## 4. Target Production Models & VRAM Fit Matrix

Anchoring the benchmark on our actual production models serves two purposes: it determines which workloads run at `TP=1` versus forcing multi-GPU `TP >= 2`, and it surfaces ROCm/AIM vs. CUDA/NIM kernel or feature gaps early (MoE routing, quantization formats, embeddings, tool calling).

### 4.1 Rule-of-Thumb VRAM Capacity on 1× MI350P (144 GB)

Always reserve headroom beyond raw model weights for **KV cache, activations, and runtime overhead** (typically 20–50+ GB depending on context length and concurrency):

| Precision | Bytes / Param | Rough Weight Footprint Limit (with KV Headroom) | Key Note |
| :--- | :--- | :--- | :--- |
| **BF16 / FP16** | ~2.0 B | Up to **~50–55B** params | Comfortably leaves room for KV cache on 144 GB |
| **FP8** | ~1.0 B | Up to **~100–110B** params | Primary apples-to-apples baseline vs. H200/H100 |
| **MXFP4 / FP4** | ~0.5 B | Up to **~200B+** params | Native on MI350P; run as separate track with accuracy evals |

> [!NOTE]
> **MoE Memory Rule:** For Mixture-of-Experts (MoE) models, **all total parameters** must fit in VRAM simultaneously—not just the active parameters per token.

### 4.2 Current Fleet Model Lineup

| Model | Expected Fit on 1× MI350P (144 GB) | Expected Fit on 1× H200 / H100 | Recommended Test Role |
| :--- | :--- | :--- | :--- |
| **`nv-embedqa`** | **Fits easily** (very small footprint) | **Fits easily** on both | **Multi-tenancy / Partitioning test:** Benchmark under MI350P 4-way **CPX partitioning** or co-located with an LLM (vs. MPS / MIG on NVIDIA). |
| **`gemma 4`** | **Fits at `TP=1`** (verify exact size variant) | Fits at `TP=1` (depends on variant vs. 80 GB H100) | **Interactive / Short-chat baseline** for single-GPU TTFT, ITL, and tool calling. |
| **`qwen 3.8`** *(e.g., 27B)* | **Fits easily at `TP=1`** (~54 GB BF16 / ~27 GB FP8 / ~13.5 GB FP4) | Fits easily on both H200 & H100 | **Primary `TP=1` apples-to-apples benchmark:** Clean silicon comparison across MI350P, H200, and H100 with generous KV headroom. |
| **`gpt-oss-120b`** | **Precision-dependent:**<br>• BF16 (~240 GB): **No** (needs multi-GPU)<br>• FP8 (~120 GB): **Very tight** (~20 GB KV headroom; prefer `TP=2`)<br>• MXFP4 (~60 GB): **Fits easily at `TP=1`** | H200: Tight at FP8 / needs `TP=2` at BF16<br>H100: Requires `TP>=2` | **Flagship MXFP4 & TP test:** Compare MI350P native MXFP4 (`TP=1`) + quality eval against FP8 `TP=2` across PCIe vs. NVLink. |
| **`nemotron`** | **Variant-dependent** *(confirm total params & precision)* | Variant-dependent | Test `TP=1` if ≤ ~100B FP8; otherwise `TP=2/4` or MXFP4. |
| **`deepseek v4.1 flash`** | **Variant-dependent** *(confirm total vs. active MoE params)* | Variant-dependent | **MoE / High-bandwidth test:** Validates ROCm MoE routing kernels and memory-bandwidth scaling. |
| **`glm 5.3 flash`** | **Variant-dependent** *(confirm total vs. active MoE params)* | Variant-dependent | Validates multi-vendor engine parity, structured output, and long-context stability. |

> [!TIP]
> Fill in the exact checkpoint names, total parameter counts, and target context lengths for `nemotron`, `deepseek v4.1 flash`, `gemma 4`, and `glm 5.3 flash` before freezing the final test matrix (see [Section 9](#9-pre-test-scoping-checklist)).

---

## 5. Workload Shapes & Load Generation

Capture and replay **real production traffic distributions** (prompt length and output token histograms) if available. If replaying production logs is impractical, evaluate at least three distinct synthetic workload shapes:

| Workload Shape | Prompt Tokens (Input) | Generated Tokens (Output) | Primary Bottleneck Tested |
| :--- | :--- | :--- | :--- |
| **1. Short Chat / Interactive** | Small (~128–512) | Small (~128–256) | Scheduling overhead, single-stream ITL, burst RPS |
| **2. RAG / Document Analysis** | Long (**8k–32k**) | Short (~256–512) | Compute-bound **TTFT (Prefill)**, KV cache allocation & bandwidth |
| **3. Long Generation / Reasoning** | Small–Medium (~512–2k) | Long (**2k–4k+**) | Memory-bandwidth-bound **Decode**, sustained batch concurrency |

### Load Generator Discipline

* Use the **exact same client load generator** (e.g., `vllm bench serve`, `guidellm`, or `genai-perf`) from an unloaded client host on the same network segment.
* Feed the **exact same fixed prompt dataset** (disabling random prompt differences across runs; control prefix-caching behavior explicitly so either both platforms use warm caches or both use cold/unique prefixes).
* **Sweep concurrency** step-by-step (e.g., `1, 4, 8, 16, 32, 64, 128, 256+`) from single-stream latency up past the saturation knee.

---

## 6. Evaluation Metrics: Speed, Economics & Quality

### 6.1 Performance & Efficiency Metrics

1. **Latency Percentiles (`p50`, `p95`, `p99`):**
   * **TTFT (Time to First Token):** Crucial for interactive responsiveness and RAG prefill speed.
   * **ITL / TPOT (Inter-Token Latency):** Time per output token during streaming generation.
2. **Throughput & Goodput:**
   * **Raw Throughput per GPU:** Total generated output tokens/sec/GPU at peak saturation.
   * **Goodput (SLO-Constrained Throughput):** Maximum requests/sec (or concurrent users) per GPU while meeting strict latency SLOs (e.g., `p95 TTFT < 1.0s` and `p95 ITL < 40ms`). Goodput is far more actionable than unconstrained saturation throughput.
3. **Memory Capacity Limits:**
   * Maximum achievable context length (`max-model-len`) at `concurrency = 1`.
   * Maximum concurrent batch size at target context length before KV cache exhaustion / OOM.
4. **Power Efficiency & Unit Economics:**
   * **Tokens per Watt:** $\frac{\text{Sustained Output Tokens/sec}}{\text{Measured GPU Board Power (W)}}$ (evaluated at both 600W and 450W on MI350P vs. ~700W on H100/H200).
   * **Cost per Million Tokens:** Calculated using actual Dell server quotes (amortized CapEx over 3–4 years) plus data center power/cooling OpEx.

### 6.2 Output Quality & Numerical Accuracy

> [!WARNING]
> **Speed without accuracy is meaningless.** Lower-precision formats (FP8, MXFP6, MXFP4) and kernel differences between CUDA and ROCm can shift output distributions.

* Run a standardized, deterministic evaluation suite (`temperature = 0`) across every tested platform and precision tier—combining general benchmarks (e.g., `lm-evaluation-harness` on MMLU-Pro, GSM8K, HumanEval) with a **golden set of internal domain prompts**.
* Require **FP8**, **MXFP6**, and **MXFP4** runs on MI350P to stay within an agreed accuracy tolerance of the NVIDIA FP8/BF16 baseline before counting their throughput gains.

---

## 7. Operational & Day-2 Readiness Tests

Hardware benchmarks alone frequently miss operational blockers. Dedicate time to validate production readiness:

* **Drop-in Feature Compatibility on ROCm:** Verify that production models start and serve without custom code patches. Specifically test:
  * Dynamic **LoRA adapter** loading and hot-swapping
  * **Tool / function calling** parsers
  * **Structured output / guided decoding** (JSON schema enforcement via `outlines` / `xgrammar`)
  * **Long-context stability** (32k–128k+ context windows with FlashAttention / Triton kernels on ROCm)
* **24–72 Hour Soak Test:** Drive sustained mixed-concurrency traffic for 24 to 72 hours. Watch for kernel hangs, silent NaNs, GPU resets, host or VRAM memory leaks, and **thermal throttling** (especially important for dual-slot passive PCIe cards relying on chassis fan curves).
* **Setup & Provisioning Time:** Document end-to-end engineering hours required to install host drivers, align ROCm versions, pull prebuilt containers, and reach a healthy `/v1/completions` endpoint.
* **Kubernetes Scheduling & Telemetry:**
  * Test scheduling integration with **AMD GPU Operator / Resource Manager** or **Kueue**.
  * Compare Prometheus metrics exported by **AMD Device Metrics Exporter (`amd-smi`)** against our existing **NVIDIA DCGM** dashboards (utilization, HBM temperature, power draw, ECC errors, throttling flags).
* **Hardware Partitioning (Multi-Tenancy):** The MI350P supports **up to 4 isolated compute/memory partitions** (~36 GB HBM3e per partition in `CPX` mode). Benchmark 4× concurrent small (~8B) model instances across partitions on one MI350P and compare operational isolation and aggregate throughput against NVIDIA MIG on H100/H200.

---

## 8. Test Hygiene, Fairness Controls & Execution Schedule

### 8.1 Keeping the Comparison Fair

1. **Strict Node Isolation:** Run tests on a dedicated host or isolated project—ideally a dedicated **Run:ai project / cordoned node** on the XE8640 and XE9680—so noisy-neighbor production workloads do not contend for shared host CPUs, DDR5 channels, PCIe switches, or thermal headroom.
2. **Warmup & Statistical Repeatability:** Discard initial JIT/kernel-compilation warmup requests. Execute **at least 3 independent runs** per configuration and report both the **median/mean and min–max spread**.
3. **Full Environment Provenance:** Log the exact hardware and software bill of materials for every run:
   * GPU firmware/driver versions, **CUDA** version vs. **ROCm** version
   * Inference container image digest, `vLLM` / `SGLang` / `NIM` / `AIM` version flags
   * Model weight revision hash and quantization recipe
   * Host CPU model, NUMA affinity pinning (`numactl`), and PCIe switch topology (`nvidia-smi topo -m` and `amd-smi topo`)
4. **Pre-Agreed Pass/Fail Criteria:** Define decision thresholds *before* benchmarking begins. For example:
   * *"Achieve within X% of H200 per-GPU goodput—or deliver ≥ Y% lower cost per million tokens—across at least N of our top production models, with < 0.5% accuracy delta and zero unhandled crashes during a 48-hour soak."*

### 8.2 Recommended Four-Phase Schedule

```mermaid
flowchart LR
    P1["Phase 1: Smoke Test<br/>Drivers, ROCm/CUDA containers,<br/>1 model serving on all 3 cards"] --> P2["Phase 2: Single-GPU & Quality<br/>TP=1 sweeps (600W & 450W),<br/>FP8 vs MXFP6/4 + Eval suite"]
    P2 --> P3["Phase 3: Traffic Replay & Scale<br/>Production workload shapes,<br/>Track 1 vs Track 2, TP=2/4 (if multi-card)"]
    P3 --> P4["Phase 4: Soak & Operations<br/>24-72h stability soak, CPX partitioning,<br/>Kueue & Prometheus/DCGM parity"]
```

1. **Phase 1 — Smoke Test:** Provision the Dell MI350P host and reserve isolated capacity on one XE8640 and one XE9680 node. Bring up one reference model end-to-end on each platform and validate telemetry collection.
2. **Phase 2 — Single-GPU Benchmarks & Quality Checks:** Run `TP=1` concurrency sweeps across model classes at 600W and 450W, compare FP8 and MXFP6/MXFP4, and run the deterministic output-quality eval suite.
3. **Phase 3 — Production Replay & Multi-GPU Scaling:** Replay production prompt/output distributions across Track 1 (`vLLM`) and Track 2 (`NIM` vs. `AIM`/tuned ROCm). Run `TP=2` and `TP=4` scaling tests if Dell supplies multiple MI350P cards.
4. **Phase 4 — Soak Test & Operations Integration:** Execute the 24–72 hour soak test, evaluate 4-way MI350P compute partitioning, and verify Kubernetes scheduling and Prometheus telemetry parity.

---

## 9. Pre-Test Scoping Checklist

Before locking the final test matrix, confirm two critical inputs:

- [ ] **Loaned MI350P Card Count & Chassis:** How many MI350P cards is Dell providing (1 card vs. 2–4+ cards), and in which PowerEdge server chassis? *(Determines whether Phase 3 includes multi-GPU `TP=2`/`TP=4` PCIe scaling tests and verifies chassis airflow capacity for 600W FHFL cards.)*
- [ ] **Exact Model Checkpoints & Precisions:** Confirm exact parameter counts (total vs. active for MoE), target context lengths, LoRA adapters, and quantization formats for `nemotron`, `deepseek v4.1 flash`, `nv-embedqa`, `gemma 4`, `qwen 3.8`, `gpt-oss-120b`, and `glm 5.3 flash`. *(Locks the `TP=1` vs. `TP>=2` assignments, structured-output/tool-calling tests, and latency SLOs used for Goodput.)*
