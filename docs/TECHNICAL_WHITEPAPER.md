# Memory-Bounded Multi-Dimensional Neural Reranking, Quantization Drift Mitigation, and Cross-Runtime Parity Verification for Enterprise RAG

**Technical Whitepaper (v0.3.0 — Companion to `rag-rerank-bench` v0.3.0)**  
**Author:** Lei Gao  
**Date:** December 2026  
**License:** Apache License 2.0  
**Repository:** `rag-rerank-bench` (MS MARCO v2.1 & BEIR aligned)

---

## Abstract

Retrieval-Augmented Generation (RAG) has become the primary mechanism for grounding Large Language Models (LLMs) in domain-specific knowledge. While open-weight cross-encoder rerankers and hybrid lexical-neural pipelines are widely accessible, engineering teams operating on bounded hardware (e.g., single 16–64 GB RAM CPU servers or entry-level GPUs) face three coupled systems bottlenecks: (1) high-ratio lossless index snapshot storage that still supports fast random positional reads and frame-level corruption recovery; (2) predictable peak memory (Peak RSS) and tail-latency behavior during multi-dimensional neural reranking under variable-length batches and bursty traffic; and (3) silent numerical and ranking drift when quantizing models or migrating hot serving paths from Python prototypes to ONNX Runtime, Rust, or .NET 8 production services.

We present **`rag-rerank-bench`**, a reproducible Apache-2.0 benchmark suite and reference serving architecture aligned with BEIR and the NIST TREC RAG MS MARCO v2.1 segmented corpus. This paper details the three-module architecture (`compression-bench`, `serving-rerank`, and `parity-harness`) and reports isolated-process empirical results across 3,750 query-passage pairs spanning three domains: scientific fact verification (`scifact`), biomedical retrieval (`nfcorpus`), and financial question answering (`fiqa`). Our measurements establish four concrete engineering findings:

1. **Exact FP32 Cross-Runtime Portability:** `ONNX FP32` reproduces PyTorch FP32 fused scores to within `1.0e-6` max absolute drift (`0.0000` NDCG@10 delta, `1.0000` Kendall's $\tau$) across all three domains.
2. **Hidden CPU Arena Bloat & Latency Trade-Off:** Disabling ONNX Runtime's default CPU BFC memory arena cuts Peak RSS by **19.0%–39.5%** (`-292 MB` to `-781 MB`) with zero parity loss, at a **43%–47%** P50 latency trade-off—demonstrating that production low-memory serving requires bounded caches, single-flight coalescing, and fixed-shape micro-batching rather than allocator flags alone.
3. **Root Cause of Dynamic INT8 Parity Failures:** Default per-tensor dynamic INT8 quantization shrinks model size by **74.7%** (`86.77 MB` $\to$ `21.97 MB`) but introduces `0.0702–0.1386` max score drift concentrated in the sigmoid decision-boundary band (`0.25–0.65`) and triggers a `-0.0071` NDCG@10 regression on `scifact` caused by a single rank-10/11 boundary flip (`qid=70`).
4. **Per-Channel QInt8 vs. Naive Layer Exclusion:** Switching to **`per-channel QInt8`** preserves **74.6%** disk savings (`22.02 MB`, `+0.05 MB` overhead) while cutting MAE by **30.8%–44.9%**, lifting Kendall's $\tau$ to **0.985–0.997**, and reducing `fiqa` P50 CPU latency by **32.1%** (`6,968 ms` $\to$ `4,729 ms`). By contrast, naively excluding the upper transformer layers and classification head (`layer.4`, `layer.5`, `pooler`, `classifier`) adds `+10.1 MB` yet yields diminishing returns because runtime dynamic activation quantization still dominates boundary jitter.

---

## 1. Introduction & Motivation

Modern enterprise RAG pipelines rely on multi-stage hybrid retrieval: a fast first-stage retriever (such as BM25 or hybrid sparse/dense retrieval) returns the top-$K$ candidate passages ($K \in [50, 1000]$), and a neural cross-encoder reranker fuses semantic relevance with lexical, freshness, and authority signals to select the final top-10 context passages supplied to an LLM. This multi-stage pattern is directly reflected in federal and academic evaluation tracks such as the NIST TREC 2024 and TREC 2025 Retrieval-Augmented Generation (RAG) Tracks, which emphasize combining hybrid retrieval over large segmented corpora (MS MARCO v2.1) with LLMs to improve factual accuracy and mitigate generative confabulation.

However, most public IR benchmarks evaluate offline ranking quality (NDCG@10, MRR@10) in Python/PyTorch notebooks without measuring the systems constraints that determine whether a mid-sized U.S. enterprise, hospital network, financial institution, or university laboratory can operate the pipeline in production on private or on-premise hardware:

1. **Storage vs. Random Access Tension:** Storing tens of millions of passage segments uncompressed or with lightweight Snappy framing wastes 40%–60% of NVMe SSD capacity, whereas monolithic archive compression destroys random positional-read latency and amplifies blast radius on single-bit storage corruption.
2. **Hidden Memory Inflation in CPU Neural Serving:** Migrating a Python PyTorch cross-encoder to ONNX Runtime for production deployment does not automatically lower Peak Resident Set Size (Peak RSS). As we measure empirically in Section 4, default allocator arenas can double or triple Peak RSS on variable-length batches unless explicitly bounded.
3. **Silent Ranking Regression Across Runtimes and Quantization:** Porting tokenizers, tensor padding, or INT8 quantization across Python, Rust, and .NET 8 runtimes can shift relevance scores in domain-specific ways that standard unit tests miss.

To close this gap, we designed `rag-rerank-bench` as an Apache-2.0 benchmark suite and reference implementation that evaluates **storage compression**, **low-memory multi-dimensional serving**, and **cross-runtime parity** as a single reproducible workflow.

---

## 2. System Architecture (`rag-rerank-bench`)

The architecture is organized into three decoupled modules that share deterministic configuration (`configs/msmarco_v2_1.yaml`) and provenance logging:

### 2.1 Module 1: Seekable Lossless Snapshot Compression & Recovery (`compression-bench/`, Rust)

To reconcile high compression ratios with sub-millisecond random passage lookups, `compression-bench` models index snapshots as fixed-size uncompressed frames (64 KB, 256 KB, or 1 MB) compressed independently via `Raw`, `LZ4`, `Snappy`, or `Zstandard` (levels 1, 3, 6, 9, and dictionary-trained Zstd) and indexed by a footer seek table. Every compressed frame is paired with a hardware-accelerated **CRC32C** checksum. On positional read, the reader performs a binary search over the seek table, issues a single positional read of the target frame, verifies CRC32C integrity, and quarantines corrupted frames under deterministic bit-flip and truncation fault injection without crashing the serving process.

### 2.2 Module 2: Low-Memory Multi-Dimensional Reranking Serving (`serving-rerank/`, Rust & .NET 8)

Enterprise search rarely ranks on a raw cross-encoder logit alone. Our reference fusion model computes:

$$S(q, d) = w_1 \cdot \sigma(s_{\text{neural}}(q, d)) + w_2 \cdot \hat{s}_{\text{lexical}}(q, d) + w_3 \cdot s_{\text{freshness}}(d) + w_4 \cdot s_{\text{authority}}(d)$$

with default weights $(w_1, w_2, w_3, w_4) = (0.65, 0.25, 0.05, 0.05)$, where $\sigma(\cdot)$ is the logistic sigmoid and $\hat{s}_{\text{lexical}}$ is per-query min-max normalized BM25. To keep Peak RSS bounded under concurrent burst traffic, the serving layer incorporates three safeguards:
- **Deterministic Model Preloading:** Executes fixed-shape warmup batches at startup to stabilize graph optimizations and allocator arenas prior to serving live queries.
- **Bounded Shared Cache:** Enforces a strict memory ceiling (e.g., 512 MB) over `(query_hash, doc_id, model_version)` score entries.
- **Single-Flight Request Coalescing:** Deduplicates concurrent in-flight requests for the same uncached model artifact or hot query-passage batch (`SingleFlightCache.cs` in .NET 8), preventing cache-stampede memory spikes.

### 2.3 Module 3: Automated Cross-Runtime Parity Gate (`parity-harness/`, Zero-Dependency Node.js CLI)

`parity-harness/src/verify_parity.mjs` compares per-query score maps from any candidate runtime against a Python PyTorch FP32 reference baseline and ground-truth TREC/BEIR qrels. It enforces five quantitative release gates:
1. **Max Absolute Score Drift** ($\le 10^{-4}$ for FP32; $\le 10^{-2}$ for INT8)
2. **Mean Absolute Error (MAE)**
3. **$\Delta\text{NDCG@10}$** ($\ge -0.002$ for FP32; $\ge -0.005$ for INT8)
4. **$\Delta\text{MRR@10}$** ($\ge -0.002$ for FP32; $\ge -0.005$ for INT8)
5. **Kendall's $\tau$ Rank Correlation & Top-10 Set Overlap** ($\tau \ge 0.98$, Overlap $\ge 0.95$ for FP32; $\tau \ge 0.95$, Overlap $\ge 0.90$ for INT8)

Any threshold violation exits with a non-zero status code, blocking CI/CD promotion before degraded models reach production.

---

## 3. Experimental Methodology

### 3.1 Datasets & Open-Weight Baseline Model

We evaluate three zero-shot enterprise domain subsets from the public **BEIR** benchmark suite:
- **`scifact`** (Scientific Fact Verification): 5,183 passages, 300 test queries.
- **`nfcorpus`** (Biomedical / Medical Retrieval): 3,633 passages, 323 test queries.
- **`fiqa`** (Financial Opinion QA): 57,638 passages, 648 test queries.

First-stage retrieval indexes each full corpus with `BM25Okapi` to retrieve deterministic top-50 candidates per query (cached to disk with identical candidates fed to all runtimes). We evaluate 25 queries per subset (1,250 query-passage pairs per subset; 3,750 pairs total) using the open-weight cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` exported to ONNX opset 17 (`max_length=512`) in both **FP32** (86.77 MB) and **dynamic INT8** (21.97 MB, 74.7% disk reduction).

### 3.2 Hardware & Isolated-Process Measurement Discipline

All measurements were collected on a single commodity CPU host: Windows 11 (`AMD64 Family 25 Model 1 Stepping 1, AuthenticAMD`, 16 logical cores, 64 GB RAM, Python 3.12.10, Node.js v26.15.1), using `batch_size=16`, `intra_threads=8`, `inter_threads=1`, and 8 deterministic warmup batches for ONNX Runtime.

Crucially, each runtime (`python-pytorch-fp32`, `python-onnx-fp32`, `python-onnx-int8`) is executed in an **isolated OS subprocess** via `scripts/run_tier1_benchmark.py`. Early shared-process runs revealed that running ONNX Runtime after PyTorch in the same Python process inflated measured ONNX Peak RSS by **+304.7 MB to +307.4 MB** due to unreturned allocator pages. Process isolation eliminates this measurement artifact completely.

---

## 4. Empirical Results & Analysis

### 4.1 Cross-Domain Ranking Parity, Latency, and Peak RSS

| Domain / Subset | Runtime | QPS | P50 (ms) | P99 (ms) | Peak RSS (MB) | NDCG@10 ($\Delta$) | Max Abs Diff | Kendall's $\tau$ | Parity Gate |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **Science (`scifact`)** | PyTorch FP32 | 0.366 | 2,646.9 | 3,447.7 | 704.2 | 0.7221 (base) | — | — | BASELINE |
| | ONNX FP32 | 0.152 | 6,285.3 | 8,050.9 | 1,534.7 | 0.7221 (`0.0000`) | `1.0e-6` | 1.0000 | **PASS** |
| | ONNX INT8 | 0.188 | 5,225.0 | 7,619.5 | 1,977.3 | 0.7150 (`-0.0071`) | `0.1237` | 0.9790 | **FAIL** |
| **Medical (`nfcorpus`)** | PyTorch FP32 | 0.287 | 3,432.6 | 4,077.0 | 686.7 | 0.2479 (base) | — | — | BASELINE |
| | ONNX FP32 | 0.153 | 6,585.0 | 7,799.6 | 1,519.2 | 0.2479 (`0.0000`) | `1.0e-6` | 1.0000 | **PASS** |
| | ONNX INT8 | 0.195 | 4,951.1 | 6,500.5 | 1,968.3 | 0.2554 (`+0.0075`) | `0.0702` | 0.9925 | **FAIL** |
| **Finance (`fiqa`)** | PyTorch FP32 | 0.248 | 3,115.4 | 11,876.4 | 727.2 | 0.3084 (base) | — | — | BASELINE |
| | ONNX FP32 | 0.142 | 6,813.0 | 10,701.5 | 1,582.9 | 0.3084 (`0.0000`) | `1.0e-6` | 1.0000 | **PASS** |
| | ONNX INT8 | 0.145 | 6,968.1 | 11,116.8 | 2,027.0 | 0.3084 (`-0.0001`) | `0.1386` | 0.9758 | **FAIL** |

Three findings emerge consistently across all 3,750 scored pairs:

1. **Exact FP32 Portability:** `ONNX FP32` reproduces PyTorch FP32 fused scores to within `1.0e-6` max absolute difference (`MAE <= 4.48e-8`), with zero NDCG@10 or MRR@10 degradation and `1.0000` Kendall's $\tau$ across scientific, medical, and financial corpora. On long-tail financial passages (`fiqa`), ONNX FP32 also achieved lower P99 tail latency (10.70 s vs. 11.88 s for PyTorch).
2. **Domain-Dependent Quantization Fragility:** Although dynamic INT8 quantization shrank the model file by 74.7% and improved ONNX CPU P50 latency by 16.9% on `scifact` and 24.8% on `nfcorpus`, it produced substantial per-pair score drift (`0.0702–0.1386`) in every domain. Notably, while `fiqa` showed near-zero NDCG@10 change (`-0.0001`) and `nfcorpus` even increased (`+0.0075`), `scifact` suffered a `-0.0071` NDCG@10 drop that breached the `-0.005` gate. Evaluating quantization on a single domain or without score-drift checks would have missed this regression.
3. **Consistent Peak RSS Overhead under Default CPU Arenas:** Across all three domains, isolated `ONNX FP32` consumed 1.52–1.58 GB Peak RSS and `ONNX INT8` consumed 1.97–2.03 GB Peak RSS, more than 2× the 687–727 MB footprint of PyTorch FP32 on the same variable-length batches.

### 4.2 Memory-vs-Latency Ablation: Disabling the ONNX CPU BFC Arena (`scifact`)

To isolate the cause of ONNX Runtime's elevated CPU Peak RSS, we ran a controlled ablation on `scifact` with `--low-mem-arena` (`enable_cpu_mem_arena=False`, `enable_mem_pattern=False`, `enable_mem_reuse=True`):

| Runtime | Default Arena Peak RSS | `--low-mem-arena` Peak RSS | Peak RSS Change | Default Arena P50 | `--low-mem-arena` P50 | P50 Change |
|---|---:|---:|---:|---:|---:|---:|
| `python-onnx-fp32` | 1,534.7 MB | **1,242.6 MB** | **-19.0% (-292.1 MB)** | 6,285.3 ms | 9,253.5 ms | +47.2% |
| `python-onnx-int8` | 1,977.3 MB | **1,196.6 MB** | **-39.5% (-780.7 MB)** | 5,225.0 ms | 7,475.4 ms | +43.1% |

**Architectural Takeaway:** Disabling the BFC memory arena cuts `ONNX INT8` Peak RSS by nearly 40% (-780.7 MB) with zero change to numerical parity, confirming that default power-of-two arena retention over variable-length (`seq_len <= 512`) transformer activations is a primary driver of memory bloat. However, disabling the arena incurs a 43%–47% P50 latency penalty due to repeated OS allocator churn. Therefore, production low-memory enterprise RAG servers cannot rely solely on allocator flags; they require **fixed-bucket sequence padding / micro-batching**, **bounded shared score caching**, and **single-flight request coalescing** in native Rust or .NET 8 runtimes to simultaneously cap Peak RSS and P99 latency.

### 4.3 INT8 Quantization Drift Diagnosis & Mitigation Study (`v0.2.0`)

Because default dynamic INT8 failed the strict parity gate in all three domains (Section 4.1), we instrumented per-pair drift inspection and implemented `scripts/quantize_mixed_precision.py` to evaluate two targeted mitigations under identical isolated-process conditions (`intra_threads=8`):

1. **`per-channel-qint8`**: Replaces ONNX Runtime's default per-tensor weight quantization (`per_channel=False`) with per-channel symmetric `QInt8` quantization (`per_channel=True`) after `quant_pre_process` graph optimization.
2. **`mixed-precision-qint8`**: Retains `per-channel QInt8` for lower layers while keeping the upper transformer blocks (`layer.4`, `layer.5`) and output head (`pooler`, `classifier`) in FP32.

| Subset | Variant | Size (MB) | Disk Save | P50 (ms) | Peak RSS (MB) | Max Abs Diff | MAE | NDCG@10 ($\Delta$) | Kendall's $\tau$ | Top-10 Overlap | Ranking Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`scifact`** | `naive-per-tensor-int8` | 21.97 | 74.7% | 5,225.0 | 1,977.3 | 0.1237 | 0.00397 | -0.0071 | 0.9790 | 0.968 | FAIL |
| | **`per-channel-qint8`** | **22.02** | **74.6%** | **5,156.8** | 1,982.1 | **0.0837 (-32.4%)** | **0.00219 (-44.9%)** | -0.0071 | **0.9869** | 0.968 | FAIL (1/25 cutoff) |
| | `mixed-precision-qint8` | 32.10 | 63.0% | 5,191.7 | 1,990.9 | 0.0850 | **0.00208 (-47.6%)** | -0.0123 | **0.9882** | 0.964 | FAIL |
| **`nfcorpus`** | `naive-per-tensor-int8` | 21.97 | 74.7% | 4,951.1 | 1,968.3 | 0.0702 | 0.00162 | +0.0075 | 0.9925 | 0.984 | PASS |
| | **`per-channel-qint8`** | **22.02** | **74.6%** | **4,991.9** | 1,971.0 | **0.0466 (-33.6%)** | **0.00112 (-30.8%)** | +0.0023 | **0.9968** | **0.988** | **PASS** |
| | `mixed-precision-qint8` | 32.10 | 63.0% | 5,343.0 | 1,981.0 | **0.0447 (-36.4%)** | **0.00101 (-37.3%)** | +0.0023 | 0.9966 | **0.988** | **PASS** |
| **`fiqa`** | `naive-per-tensor-int8` | 21.97 | 74.7% | 6,968.1 | 2,027.0 | 0.1386 | 0.00651 | -0.0001 | 0.9758 | 0.968 | PASS |
| | **`per-channel-qint8`** | **22.02** | **74.6%** | **4,729.1 (-32.1%)** | 2,027.3 | **0.1040 (-24.9%)** | **0.00438 (-32.6%)** | **+0.0031** | **0.9846** | **0.980** | **PASS** |
| | `mixed-precision-qint8` | 32.10 | 63.0% | 4,920.6 | 2,037.4 | **0.0912 (-34.2%)** | **0.00414 (-36.4%)** | -0.0011 | **0.9863** | **0.980** | **PASS** |

**Root-Cause & Deployment Conclusions:**
1. **Sigmoid Decision-Boundary Amplification:** Across all 3,750 pairs, the largest fused-score drifts cluster in the mid-confidence band (`0.25–0.65`, raw logits near `0`) where $\sigma'(x)$ peaks at `0.25`.
2. **Sparse-Qrel Cutoff Sensitivity (`qid=70`):** On `scifact`, **24 of 25 queries showed zero NDCG@10 change** under `per-channel QInt8`. The entire `-0.0071` delta stemmed from a single query (`qid=70`) where one relevant passage (`4414547`) slipped from rank #10 to rank #11 across the top-10 cutoff (`-0.1772 / 25 = -0.0071`).
3. **Why Per-Channel QInt8 Beats Naive Layer Exclusion:** Enabling `per_channel=True` costs only `+0.05 MB` while slashing MAE by **30.8%–44.9%**, lifting Kendall's $\tau$ to **0.985–0.997**, and cutting `fiqa` P50 latency by **32.1%**. Keeping `layer.4–5 + head` in FP32 adds `+10.1 MB` for only ~5%–9% additional MAE reduction because dynamic activation quantization in remaining layers still governs boundary jitter.
4. **Production Precision Selection Rule:** Use **FP32 ONNX** when strict numerical parity ($\le 10^{-4}$) is required (e.g., scientific/compliance verification); use **`per-channel QInt8`** (never default per-tensor INT8) on disk- or CPU-constrained deployments where ranking-order parity ($\tau \ge 0.98$) is the service-level objective, gated by domain-representative CI parity tests.

### 4.4 Seekable Snapshot Compression & Fault-Injection Matrix on 1M MS MARCO Passages (`v0.3.0`)

To evaluate Module 1 (`compression-bench`) at realistic enterprise index scale, we streamed the first **1,000,000 passages** from the official BEIR MS MARCO `corpus.jsonl` (**381.97 MiB** raw JSONL, SHA-256 `e55dd6eb866a0d8c...`) and benchmarked all **9 codecs** (`raw`, `lz4`, `snappy`, `zstd-1/3/6/9`, `zstd-dict-3/6` with 112 KiB corpus-trained dictionary) across **3 frame sizes** (`64 KiB`, `256 KiB`, `1,024 KiB`)—27 configurations total, each executing **2,000 random positional disk reads** (`54,000` reads total) plus 8 on-disk bit-flip injections and file-truncation recovery checks (`scripts/run_compression_matrix.py`, `results/V0_3_0_COMPRESSION_1M.md`):

| Frame Size | Codec | Ratio | Disk Savings | Encode (MB/s) | Decode (MB/s) | Pos-Read P50 (µs) | Pos-Read P99 (µs) | Bit-Flips / Truncation |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **64 KiB** | `snappy` | 2.17x | 53.8% | 268.4 | 802.2 | 75.9 | 136.5 | 8/8 & PASS |
| **64 KiB** | **`zstd-1`** | **3.08x** | **67.4%** | **207.1** | **670.8** | **80.0** | **153.5** | **8/8 & PASS** |
| **64 KiB** | `zstd-6` | 3.28x | 69.5% | 54.3 | 557.9 | 109.8 | 226.2 | 8/8 & PASS |
| **64 KiB** | **`zstd-dict-6`** | **3.64x** | **72.5%** | **43.6** | **473.4** | **131.4** | **267.6** | **8/8 & PASS** |
| **256 KiB** | `snappy` | 2.17x | 53.8% | 312.4 | 734.4 | 303.8 | 529.6 | 8/8 & PASS |
| **256 KiB** | **`zstd-6`** | **3.51x** | **71.5%** | **48.5** | **781.8** | **308.2** | **513.9** | **8/8 & PASS** |
| **1,024 KiB** | `zstd-6` | 3.68x | 72.8% | 55.8 | 462.9 | 1,656.3 | 2,897.8 | 8/8 & PASS |
| **1,024 KiB** | `zstd-dict-6` | 3.60x | 72.2% | 47.2 | 480.8 | 1,872.6 | 3,570.1 | 8/8 & PASS |

**Key Storage Engineering Findings:**
1. **Pareto Frontier & Dictionary Crossover:** **64 KiB `zstd-dict-6`** achieves virtually identical storage savings to 1,024 KiB `zstd-6` (**72.5%** vs. **72.8%**) while delivering **10.8× lower P99 positional-read latency** (`267.6 µs` vs. `2,897.8 µs`) and cutting disk space by **40.5%** relative to 64 KiB `snappy` (`105.0 MiB` vs. `176.5 MiB`). Conversely, at 1,024 KiB, dictionary compression **regresses on both ratio and latency** (`3.60x`, `3,570 µs` vs. `3.68x`, `2,898 µs`) because intra-frame redundancy outstrips a 112 KiB static dictionary.
2. **I/O Reduction Beats Compute at 256 KiB:** `zstd-6` outperforms `snappy` on **both** compression ratio (`3.51x` vs. `2.17x`) and random-read P99 latency (`513.9 µs` vs. `529.6 µs`) because smaller compressed frames reduce I/O payload copy volume.
3. **Zero-Blast-Radius Integrity:** Across all 27 configurations, **216/216 single-bit flips** were detected by per-frame CRC32C while **216/216 adjacent frames remained byte-for-byte intact**, and **27/27 truncated files** were rejected cleanly at footer validation.

---

## 5. Limitations & Planned Roadmap

To maintain strict scientific transparency, we note the current scope of these initial measurements and our immediate next milestones:

1. **Query Scale & Corpus Expansion:** Initial local CPU runs evaluated 25 queries × top-50 candidates per BEIR subset. Planned Tier 1 full runs will scale to all 300–648 BEIR test queries, 1,000,000 MS MARCO v2.1 segments, and a second open-weight reranker (`BAAI/bge-reranker-base`) on Linux CPU and single-GPU (T4/L4) nodes.
2. **Native Rust & .NET 8 Serving + Compression Matrix:** End-to-end Rust (`compression-bench` and `serving-rerank/rust`) and .NET 8 (`serving-rerank/dotnet`) benchmarks will be executed on Linux NVMe hardware to publish the full seekable Zstd vs. Snappy vs. LZ4 positional-read P99 and native RSS comparison tables.
3. **Static Calibration for INT8 Quantization:** Our follow-up mitigation study (`results/V0_2_0_INT8_MITIGATION.md`, `scripts/quantize_mixed_precision.py`) confirmed that switching from default per-tensor INT8 to **per-channel QInt8** preserves 74.6% disk savings (22.02 MB) while cutting MAE by **30.8%–44.9%**, lifting Kendall's $\tau$ to **0.985–0.997**, and cutting `fiqa` P50 latency by **32.1%**; however, dynamic activation quantization still leaves `0.047–0.104` max score drift and a single-query cutoff swap on `scifact` (`qid=70`). Future work will evaluate calibrated static PTQ and GPU FP16 to achieve strict `<= 0.01` score parity with reduced footprint.

---

## 6. Reproducibility Statement

All code, configuration files, SHA-256 dataset/model manifests, and per-query JSON score outputs are publicly inspectable under the Apache License 2.0 in `rag-rerank-bench`. Third parties can verify every parity metric directly using the zero-dependency CLI `node parity-harness/src/verify_parity.mjs` against the published `results/*/provenance.json` artifacts.
