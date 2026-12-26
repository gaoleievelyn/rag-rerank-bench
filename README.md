# `rag-rerank-bench`: Low-Memory Multi-Dimensional Neural Reranking & Lossless Index-Compression Benchmark for Enterprise RAG

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Benchmark](https://img.shields.io/badge/Corpus-MS%20MARCO%20v2.1%20%7C%20BEIR-green.svg)](docs/BENCHMARK_PROTOCOL.md)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-brightgreen.svg)](.github/workflows/ci.yml)

**`rag-rerank-bench`** is a reproducible open-source benchmark suite and reference serving architecture for **enterprise Retrieval-Augmented Generation (RAG) and hybrid AI search on bounded hardware**.

While open-weight embedding and cross-encoder reranking models are widely available, mid-sized enterprises, healthcare networks, financial institutions, and academic labs face three persistent production bottlenecks that are rarely benchmarked together:

1. **Index Snapshot Storage & Corruption Resilience**: Storing tens of millions of segmented passages and hybrid feature blocks with high lossless compression ratios, fast random positional reads, and frame-level corruption detection/recovery.
2. **Low-Memory Multi-Dimensional Neural Reranking Serving**: Serving neural cross-encoders fused with lexical (BM25) and freshness/authority signals under strict RAM budgets (8–32 GB) without cache stampedes or tail-latency spikes.
3. **Cross-Runtime Inference Parity**: Guaranteeing numerical and ranking fidelity (NDCG@10, MRR@10, Kendall's $\tau$, max-abs score drift) when migrating hot serving paths from Python baselines to low-memory **Rust** or **.NET 8 (C#)** ONNX runtimes.

---

## Architecture Overview

```text
                ┌──────────────────────────────────────────────────────────┐
                │   Public Corpora: MS MARCO v2.1 (TREC RAG) & BEIR       │
                └───────────────────────────┬──────────────────────────────┘
                                            │
         ┌──────────────────────────────────┼──────────────────────────────────┐
         ▼                                  ▼                                  ▼
┌─────────────────────────┐   ┌───────────────────────────────┐   ┌──────────────────────────┐
│ 1. compression-bench/   │   │ 2. serving-rerank/            │   │ 3. parity-harness/       │
│                         │   │                               │   │                          │
│ • Raw vs LZ4 vs Snappy  │   │ • Multi-dimensional fusion    │   │ • Python/PyTorch Ref     │
│   vs Zstd (L1/3/6/9/19) │   │   (BM25 + Neural + Freshness) │   │   vs Rust/C# ONNX        │
│ • Seekable frame blocks │   │ • Bounded Shared Cache        │   │ • Max-Abs Score Drift    │
│ • Random positional read│   │ • Single-Flight coalescing    │   │ • NDCG@10 / MRR@10       │
│ • CRC32C / xxHash3      │   │ • Deterministic preloading    │   │ • Kendall's Tau / Top-K  │
│   corruption recovery   │   │ • Peak RSS / P50 / P95 / P99  │   │ • Automated CI Gate      │
└─────────────────────────┘   └───────────────────────────────┘   └──────────────────────────┘
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed design specifications and [docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md) for the complete MS MARCO v2.1 / TREC RAG evaluation protocol.

---

## Repository Structure

```text
rag-rerank-bench/
├── README.md
├── CITATION.cff                    # Standard academic & industry citation metadata
├── LICENSE                         # Apache 2.0
├── .github/workflows/ci.yml        # Automated build, parity gate, and unit tests
├── configs/
│   └── msmarco_v2_1.yaml           # Reproducible benchmark configuration
├── docs/
│   ├── ARCHITECTURE.md             # System architecture, memory model & recovery framing
│   ├── BENCHMARK_PROTOCOL.md       # MS MARCO v2.1 (TREC RAG) & BEIR protocol
│   └── TECHNICAL_WHITEPAPER.md     # Empirical findings & memory-vs-latency analysis
├── compression-bench/              # Module 1: Lossless seekable snapshot compression & recovery
│   └── src/
├── serving-rerank/                 # Module 2: Low-memory serving (Rust & .NET 8 C#)
│   ├── rust/
│   └── dotnet/RerankServer/
├── parity-harness/                 # Module 3: Cross-runtime numerical & ranking parity gate
│   ├── src/
│   └── fixtures/
└── results/                        # Reproducible CSV/JSON benchmark outputs
```

---

## Quickstart (Sample Fixture Verification)

You can validate the cross-runtime parity harness immediately on the included synthetic TREC-style fixture before downloading the full MS MARCO v2.1 segment corpus:

```bash
# Run the built-in parity verification check (Node.js / zero external deps)
node parity-harness/src/verify_parity.mjs \
  --baseline parity-harness/fixtures/baseline_scores.json \
  --candidate parity-harness/fixtures/candidate_scores.json \
  --qrels parity-harness/fixtures/sample_qrels.json \
  --max-abs-tol 1e-4 \
  --ndcg-drop-tol 0.002
```

For full MS MARCO v2.1 segment corpus download and hardware-tier benchmark runs, see [docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md), or run the Tier 1 automation scripts in `scripts/`. Published empirical studies include:
- Cross-domain BEIR reranking & memory-arena ablations (`v0.1.0`): [results/TIER1_BEIR_SUMMARY.md](results/TIER1_BEIR_SUMMARY.md)
- INT8 quantization drift diagnosis & per-channel QInt8 mitigation (`v0.2.0`): [results/V0_2_0_INT8_MITIGATION.md](results/V0_2_0_INT8_MITIGATION.md)
- 1M MS MARCO seekable snapshot compression & fault-injection matrix (`v0.3.0`): [results/V0_3_0_COMPRESSION_1M.md](results/V0_3_0_COMPRESSION_1M.md)
- Full technical whitepaper: [docs/TECHNICAL_WHITEPAPER.md](docs/TECHNICAL_WHITEPAPER.md)

```bash
# 1. Smoke-test the Python runner + Node parity gate locally (no downloads required)
python scripts/run_tier1_benchmark.py --smoke

# 2. Run the full Tier 1 pipeline on a 16 GB RAM Linux CPU or single T4/L4 GPU host
bash scripts/run_tier1_all.sh
```

---

## Planned Public Benchmark Matrix (MS MARCO v2.1 Segment Corpus)

| Track | Primary Metrics | Hardware Tier | Target Deliverable |
|---|---|---|---|
| **Track 1: Lossless Compression & Recovery** | Compression ratio, MB/s decode, positional-read P99, bit-flip detection rate | Single 16 GB RAM CPU node | Reproducible Zstd vs Snappy vs LZ4 report |
| **Track 2: Low-Memory Neural Reranking** | Peak RSS (MB), P50/P95/P99 latency, QPS, cache-stampede amplification | 16 GB CPU / single 16 GB T4 or L4 GPU | Rust & .NET 8 ONNX reference servers |
| **Track 3: Cross-Runtime Parity Gate** | Max-abs score diff, NDCG@10 delta, Kendall's $\tau$, Top-10 overlap | CPU & GPU | Automated CLI + GitHub Actions parity gate |

---

## License

Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details. All benchmarks use publicly available datasets (MS MARCO v2.1, BEIR) and open-weight models.

## Citation

If you use `rag-rerank-bench` in your research or production benchmarking, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).
