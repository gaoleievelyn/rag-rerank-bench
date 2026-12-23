# System Architecture (`rag-rerank-bench`)

## 1. Design Goals

Enterprise RAG deployments outside hyperscale cloud providers typically run on bounded hardware (single 16–32 GB RAM CPU nodes or a single entry-level GPU). This repository provides a reference architecture across three tightly coupled layers:

1. **Storage & Index Snapshot Layer (`compression-bench/`)**
2. **Online Multi-Dimensional Reranking Layer (`serving-rerank/`)**
3. **Cross-Runtime Verification Layer (`parity-harness/`)**

---

## 2. Module 1: Seekable Lossless Snapshot Compression & Corruption Recovery

Standard monolithic `.zst` or `.gz` archives compress well but cannot support fast random positional reads for passage lookup during hybrid RAG retrieval. Conversely, uncompressed or Snappy-compressed blocks waste 40–60% of disk/SSD budget at tens of millions of passages.

### Seekable Framed Layout

```text
+-------------------------------------------------------------------+
| File Header (Magic, FormatVersion, CodecId, FrameSize, DocCount)  |
+-------------------------------------------------------------------+
| Frame 0 [Compressed Payload] | CRC32C(Frame 0)                    |
| Frame 1 [Compressed Payload] | CRC32C(Frame 1)                    |
| ...                                                               |
| Frame N [Compressed Payload] | CRC32C(Frame N)                    |
+-------------------------------------------------------------------+
| Seek Table Footer: [(compressed_offset, uncompressed_offset, crc)]|
+-------------------------------------------------------------------+
```

- **Codec Matrix**: Raw (baseline), LZ4, Snappy, Zstd (levels 1, 3, 6, 9, 19), and Zstd with corpus-trained dictionary (`zstd --train` on 1% MS MARCO v2.1 sample).
- **Positional Read Path**: Binary search on the footer seek table -> single `pread` of target frame -> decompress only 1 frame (e.g., 64 KB or 256 KB) -> zero extra buffer copies.
- **Corruption Detection & Recovery**:
  - Injects deterministic bit-flips and truncated-frame faults at configurable rates.
  - Verifies per-frame CRC32C / xxHash3 checksums on read; quarantines only the corrupted frame and falls back to replica/rebuild queue without crashing the serving process.

---

## 3. Module 2: Low-Memory Multi-Dimensional Neural Reranking Serving

A production enterprise RAG reranker rarely relies on a single cross-encoder logit. It combines:

$$S(q, d) = w_1 \cdot \hat{s}_{\text{neural}}(q, d) + w_2 \cdot \hat{s}_{\text{lexical}}(q, d) + w_3 \cdot s_{\text{freshness}}(d) + w_4 \cdot s_{\text{authority}}(d)$$

### Memory & Concurrency Safeguards

1. **Deterministic Model Preloading**: Warm up ONNX Runtime session graph optimizations and memory arenas at startup using fixed synthetic shapes so the first production queries do not trigger latency spikes or allocator fragmentation.
2. **Bounded Shared Cache (TinyLFU / Segmented LRU)**: Hard memory cap (e.g., 512 MB / 2 GB) storing `(query_hash, doc_id, model_version) -> rerank_score` and hot passage metadata, preventing unbounded heap growth.
3. **Single-Flight Request Coalescing**: When $K$ concurrent queries request the same uncached model artifact or hot `(query, doc)` scoring batch, only 1 in-flight computation executes while the remaining $K-1$ callers await the shared future/task, eliminating memory stampedes.
4. **Dual Runtime Implementations**:
   - `serving-rerank/rust/`: Rust + `ort` (ONNX Runtime) for minimal RSS and zero GC pauses.
   - `serving-rerank/dotnet/`: .NET 8 (C#) + `Microsoft.ML.OnnxRuntime` for enterprise Windows/Linux stacks.

---

## 4. Module 3: Cross-Runtime Numerical & Ranking Parity Gate

When quantizing models (FP32 -> FP16 / INT8) or porting serving paths between Python, C#, and Rust, subtle tokenizer differences, padding masks, or floating-point rounding can silently degrade retrieval quality.

The parity harness enforces four automated release gates:

| Gate Metric | Default Threshold | Purpose |
|---|---|---|
| **Max Absolute Score Drift** ($\max \|s_{\text{cand}} - s_{\text{base}}\|$) | $\le 10^{-4}$ (FP32) / $\le 10^{-2}$ (INT8) | Catches tokenizer / tensor-packing bugs |
| **NDCG@10 Delta** ($\Delta\text{NDCG@10}$) | $\ge -0.002$ | Guarantees end-to-end RAG ranking fidelity |
| **MRR@10 Delta** ($\Delta\text{MRR@10}$) | $\ge -0.002$ | Protects top-1 / top-3 precision for LLM context |
| **Kendall's $\tau$ & Top-10 Set Overlap** | $\tau \ge 0.98$, Overlap $\ge 0.95$ | Prevents unstable ordering swaps among top passages |
