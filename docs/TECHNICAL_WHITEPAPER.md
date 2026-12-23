# Memory-Bounded Multi-Dimensional Neural Reranking and Cross-Runtime Parity Verification for Non-Hyperscaler Enterprise RAG

**Technical Whitepaper (Draft v1 — Companion to `rag-rerank-bench` v0.1.0)**  
**Author:** Lei Gao  
**Date:** December 2026  
**License:** Apache License 2.0  
**Repository:** `rag-rerank-bench` (MS MARCO v2.1 & BEIR aligned)

---

## Abstract

Retrieval-Augmented Generation (RAG) has become the primary mechanism for grounding Large Language Models (LLMs) in up-to-date, domain-specific knowledge. While open-weight cross-encoder rerankers and hybrid lexical-neural pipelines are widely accessible, enterprise engineering teams outside hyperscale cloud providers face three coupled systems bottlenecks when deploying RAG on bounded hardware (e.g., single 16–64 GB RAM CPU servers or entry-level GPUs): (1) high-ratio lossless index snapshot storage that still supports fast random positional reads and frame-level corruption recovery; (2) predictable peak memory (Peak RSS) and tail-latency behavior during multi-dimensional neural reranking under bursty traffic; and (3) numerical and ranking fidelity drift when quantizing models or migrating hot serving paths from Python prototypes to ONNX Runtime, Rust, or .NET 8 production services.

We present **`rag-rerank-bench`**, a reproducible open-source benchmark suite and reference serving architecture aligned with public information-retrieval standards (BEIR and the NIST TREC RAG MS MARCO v2.1 segmented corpus). This paper details the three-module architecture (`compression-bench`, `serving-rerank`, and `parity-harness`) and reports initial isolated-process empirical results across 3,750 query-passage pairs spanning three enterprise domains: scientific fact verification (`scifact`), biomedical retrieval (`nfcorpus`), and financial question answering (`fiqa`). Our measurements demonstrate that: (a) FP32 ONNX serving achieves exact cross-runtime parity (`1.0e-6` max absolute score drift, `0.0000` NDCG@10 delta, and `1.0000` Kendall's $\tau$) across all three domains; (b) uncalibrated dynamic INT8 quantization reduces model footprint by 74.7% (86.77 MB to 21.97 MB) but introduces domain-sensitive score drift (`0.0702–0.1386`) and a `-0.0071` NDCG@10 regression on `scifact` that is automatically intercepted by our CI parity gate; and (c) disabling ONNX Runtime's default CPU BFC memory arena reduces Peak RSS by 19.0%–39.5% (-292 MB to -781 MB) at a 43%–47% P50 latency trade-off, empirically motivating bounded caching, single-flight coalescing, and fixed-shape micro-batching in native serving runtimes.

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

---

## 5. Limitations & Planned Roadmap

To maintain strict scientific transparency, we note the current scope of these initial measurements and our immediate next milestones:

1. **Query Scale & Corpus Expansion:** Initial local CPU runs evaluated 25 queries × top-50 candidates per BEIR subset. Planned Tier 1 full runs will scale to all 300–648 BEIR test queries, 1,000,000 MS MARCO v2.1 segments, and a second open-weight reranker (`BAAI/bge-reranker-base`) on Linux CPU and single-GPU (T4/L4) nodes.
2. **Native Rust & .NET 8 Serving + Compression Matrix:** End-to-end Rust (`compression-bench` and `serving-rerank/rust`) and .NET 8 (`serving-rerank/dotnet`) benchmarks will be executed on Linux NVMe hardware to publish the full seekable Zstd vs. Snappy vs. LZ4 positional-read P99 and native RSS comparison tables.
3. **Static Calibration for INT8 Quantization:** Our follow-up mitigation study (`results/V0_2_0_INT8_MITIGATION.md`, `scripts/quantize_mixed_precision.py`) confirmed that switching from default per-tensor INT8 to **per-channel QInt8** preserves 74.6% disk savings (22.02 MB) while cutting MAE by **30.8%–44.9%**, lifting Kendall's $\tau$ to **0.985–0.997**, and cutting `fiqa` P50 latency by **32.1%**; however, dynamic activation quantization still leaves `0.047–0.104` max score drift and a single-query cutoff swap on `scifact` (`qid=70`). Future work will evaluate calibrated static PTQ and GPU FP16 to achieve strict `<= 0.01` score parity with reduced footprint.

---

## 6. Reproducibility Statement

All code, configuration files, SHA-256 dataset/model manifests, and per-query JSON score outputs are publicly inspectable under the Apache License 2.0 in `rag-rerank-bench`. Third parties can verify every parity metric directly using the zero-dependency CLI `node parity-harness/src/verify_parity.mjs` against the published `results/*/provenance.json` artifacts.
