# MS MARCO v2.1 (TREC RAG) & BEIR Benchmark Protocol

## 1. Benchmark Alignment

This protocol aligns directly with the **NIST TREC 2024/2025 RAG Track** corpus standard (**MS MARCO v2.1 segmented corpus**, ~113.5M segments) and **BEIR** zero-shot enterprise domain subsets (e.g., `scifact`, `fiqa`, `nfcorpus`, `trec-covid`), ensuring results are directly comparable with U.S. government and academic IR evaluations.

---

## 2. Dataset Tiers (Progressive Reproducibility)

To allow any engineer or researcher to reproduce results on modest hardware, benchmarks are defined in three explicit scales:

| Scale Tier | Corpus Slice | Queries | Target Hardware | Purpose |
|---|---|---|---|---|
| **Tier 0 (CI Smoke)** | Synthetic fixture (included in repo) | 20 queries | Any laptop / GitHub Actions runner | Automated parity & checksum CI gate |
| **Tier 1 (Dev / Paper)** | 1M MS MARCO v2.1 segments + BEIR (`fiqa`, `nfcorpus`, `scifact`) | TREC DL / RAG dev topics (100–300 queries) | Single 16 GB RAM CPU node or 1x T4/L4 GPU | Full compression, latency, RSS, and parity ablation |
| **Tier 2 (Enterprise Scale)** | 10M–113.5M MS MARCO v2.1 segments (partitioned shards) | TREC 2024/2025 RAG topics | Single 32–64 GB RAM server + NVMe SSD | End-to-end shard compression, failover, and positional-read P99 |

---

## 3. Open-Weight Reranker Baselines

All models are publicly available open-weight cross-encoders exported to ONNX (FP32, FP16, dynamic INT8):

1. `cross-encoder/ms-marco-MiniLM-L-6-v2` (fast CPU baseline)
2. `BAAI/bge-reranker-v2-m3` or `BAAI/bge-reranker-base` (modern enterprise RAG baseline)

First-stage candidate generation uses standard BM25 (Pyserini / Lucene / Tantivy) retrieving top-100 passages per query, followed by multi-dimensional reranking to top-10.

---

## 4. Experiment Tracks & Recorded Metrics

### Track A: Lossless Index Snapshot Compression & Positional Read

- **Variables**: Codec (`raw`, `lz4`, `snappy`, `zstd-1`, `zstd-3`, `zstd-6`, `zstd-9`, `zstd-dict-6`), frame size (`64 KB`, `256 KB`, `1 MB`).
- **Metrics**:
  - Compression ratio (`raw_bytes / compressed_bytes`) & storage savings % vs Snappy
  - Build throughput (MB/s)
  - Random positional-read latency (P50, P95, P99 in microseconds) over 10,000 uniform + Zipfian lookups
  - Corruption fault-injection recovery rate (100% detection of single-bit flips & truncated frames, mean time to quarantine/recover)

### Track B: Low-Memory Multi-Dimensional Reranking Serving

- **Variables**: Runtime (`Python/PyTorch`, `Python/ONNX`, `Rust/ONNX`, `.NET 8/ONNX`), quantization (`FP32`, `INT8`), concurrency (`1, 8, 32, 64` clients), cache policy (`none`, `LRU`, `TinyLFU + Single-Flight`).
- **Metrics**:
  - Peak Resident Set Size (Peak RSS in MB)
  - Throughput (QPS) and Latency (P50, P95, P99 ms)
  - Cold-start vs preloaded first-100-query P99 latency
  - Cache stampede amplification factor under Zipfian burst traffic

### Track C: Cross-Runtime Numerical & Ranking Parity

- **Reference**: Python PyTorch FP32 baseline scores on top-100 candidates per query.
- **Candidates**: Rust ONNX (FP32 / INT8) and .NET 8 ONNX (FP32 / INT8).
- **Metrics**: Max absolute score diff, mean absolute error (MAE), NDCG@10, MRR@10, Kendall's $\tau$, Top-10 set overlap.

---

## 5. Reproducibility Checklist

Every published result in `results/` must include:
1. Exact git commit SHA and `configs/*.yaml` used.
2. Hardware spec (CPU model, RAM, NVMe, OS, runtime versions).
3. Random seed and exact MS MARCO v2.1 / BEIR dataset version hash.
4. Raw per-query JSONL outputs so independent third parties can re-run `parity-harness/src/verify_parity.mjs` directly.
