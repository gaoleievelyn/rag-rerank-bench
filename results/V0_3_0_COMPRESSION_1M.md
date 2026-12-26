# `v0.3.0` Seekable Lossless Snapshot Compression & Fault-Injection Matrix (1M MS MARCO Passages)

**Repository:** `rag-rerank-bench` (Apache-2.0)  
**Date Recorded:** 2026-12-23  
**Corpus:** First **1,000,000** passages of BEIR official MS MARCO `corpus.jsonl` (**381.97 MiB** raw JSONL, SHA-256 `e55dd6eb866a0d8c...`)  
**Engine:** Native Rust `compression-bench --release` (`rustc 1.88.0`, cross-platform `seek_read`/`read_at`, hardware CRC32C)  
**Raw Outputs:** `results/v0.3.0_compression_1m/compression_matrix_1m.csv` & `compression_matrix_1m.json`

---

## 1. Benchmark Matrix (27 Configurations, 2,000 Random Positional Reads Each = 54,000 Reads)

### 1.1 64 KiB Frame Size (6,112 Frames — Latency-Optimal Frontier)

| Codec | Ratio | Disk Savings | Snapshot Size | Encode (MB/s) | Decode (MB/s) | Pos-Read P50 (µs) | Pos-Read P99 (µs) | Bit-Flips Detected | Neighbors Survived | Truncation Detected |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `raw` | 1.00x | 0.0% | 382.1 MiB | 1,082.1 | 2,900.6 | 19.2 | 77.7 | 8/8 | 8/8 | PASS |
| `lz4` | 2.12x | 52.7% | 180.6 MiB | 354.5 | 1,252.8 | 61.7 | 177.4 | 8/8 | 8/8 | PASS |
| `snappy` | 2.17x | 53.8% | 176.5 MiB | 268.4 | 802.2 | 75.9 | 136.5 | 8/8 | 8/8 | PASS |
| **`zstd-1`** | **3.08x** | **67.4%** | **124.4 MiB** | **207.1** | **670.8** | **80.0** | **153.5** | **8/8** | **8/8** | **PASS** |
| `zstd-3` | 3.18x | 68.5% | 120.2 MiB | 163.0 | 530.0 | 115.1 | 265.7 | 8/8 | 8/8 | PASS |
| `zstd-6` | 3.28x | 69.5% | 116.5 MiB | 54.3 | 557.9 | 109.8 | 226.2 | 8/8 | 8/8 | PASS |
| `zstd-9` | 3.32x | 69.9% | 115.1 MiB | 35.1 | 513.2 | 108.4 | 205.7 | 8/8 | 8/8 | PASS |
| `zstd-dict-3` (112 KiB) | 3.45x | 71.0% | 110.9 MiB | 138.1 | 496.5 | 122.9 | 203.9 | 8/8 | 8/8 | PASS |
| **`zstd-dict-6` (112 KiB)** | **3.64x** | **72.5%** | **105.0 MiB** | **43.6** | **473.4** | **131.4** | **267.6** | **8/8** | **8/8** | **PASS** |

### 1.2 256 KiB Frame Size (1,528 Frames — Balanced Throughput Tier)

| Codec | Ratio | Disk Savings | Encode (MB/s) | Decode (MB/s) | Pos-Read P50 (µs) | Pos-Read P99 (µs) | Bit-Flips / Truncation |
|---|---:|---:|---:|---:|---:|---:|---|
| `raw` | 1.00x | 0.0% | 2,198.5 | 2,224.6 | 86.0 | 295.9 | 8/8 & PASS |
| `lz4` | 2.17x | 53.9% | 319.8 | 1,590.3 | 167.1 | 344.8 | 8/8 & PASS |
| `snappy` | 2.17x | 53.8% | 312.4 | 734.4 | 303.8 | 529.6 | 8/8 & PASS |
| `zstd-1` | 3.20x | 68.8% | 236.4 | 725.3 | 403.5 | 1,223.1 | 8/8 & PASS |
| `zstd-3` | 3.26x | 69.4% | 148.4 | 480.5 | 373.3 | 702.2 | 8/8 & PASS |
| **`zstd-6`** | **3.51x** | **71.5%** | **48.5** | **781.8** | **308.2** | **513.9** | **8/8 & PASS** |
| `zstd-9` | 3.55x | 71.8% | 26.4 | 685.6 | 319.1 | 514.4 | 8/8 & PASS |
| `zstd-dict-3` | 3.45x | 70.9% | 151.9 | 631.7 | 407.3 | 790.1 | 8/8 & PASS |
| `zstd-dict-6` | 3.61x | 72.3% | 47.0 | 569.6 | 405.1 | 630.7 | 8/8 & PASS |

### 1.3 1,024 KiB Frame Size (382 Frames — Cold Archival Tier)

| Codec | Ratio | Disk Savings | Encode (MB/s) | Decode (MB/s) | Pos-Read P50 (µs) | Pos-Read P99 (µs) | Bit-Flips / Truncation |
|---|---:|---:|---:|---:|---:|---:|---|
| `raw` | 1.00x | 0.0% | 2,785.6 | 1,286.0 | 610.0 | 1,194.3 | 8/8 & PASS |
| `lz4` | 2.18x | 54.1% | 371.5 | 1,189.4 | 856.6 | 1,577.0 | 8/8 & PASS |
| `snappy` | 2.17x | 53.8% | 347.2 | 643.7 | 1,277.1 | 1,809.1 | 8/8 & PASS |
| `zstd-1` | 3.17x | 68.5% | 231.9 | 597.4 | 1,513.9 | 2,751.1 | 8/8 & PASS |
| `zstd-3` | 3.47x | 71.1% | 143.8 | 547.9 | 1,645.1 | 3,308.3 | 8/8 & PASS |
| `zstd-6` | 3.68x | 72.8% | 55.8 | 462.9 | 1,656.3 | 2,897.8 | 8/8 & PASS |
| `zstd-9` | 3.76x | 73.4% | 34.9 | 468.8 | 1,520.2 | 2,608.7 | 8/8 & PASS |
| `zstd-dict-3` | 3.44x | 70.9% | 161.8 | 559.6 | 1,724.7 | 3,185.2 | 8/8 & PASS |
| `zstd-dict-6` | 3.60x | 72.2% | 47.2 | 480.8 | 1,872.6 | 3,570.1 | 8/8 & PASS |

---

## 2. Counter-Intuitive Engineering Takeaways

1. **Zstd Dictionary Crossover Point (64 KiB Win vs. 1,024 KiB Regression):**
   - At **64 KiB**, training a 112 KiB corpus dictionary (`zstd-dict-6`) boosts compression ratio by **+11.0%** over plain `zstd-6` (`3.64x` vs. `3.28x`, **72.5%** total disk savings) while maintaining **267.6 µs** P99 positional-read latency. Compared to 1,024 KiB `zstd-6` (`3.68x`, `2,897.8 µs` P99), **64 KiB `zstd-dict-6` achieves virtually identical storage efficiency (72.5% vs. 72.8%) at 10.8x lower P99 read latency**.
   - At **1,024 KiB**, dictionary compression **regresses on both axes** (`zstd-dict-6` drops to `3.60x` and `3,570 µs` P99 vs. plain `zstd-6` at `3.68x` and `2,898 µs` P99), because intra-frame repetition inside a 1 MiB window dominates a 112 KiB static dictionary while dictionary loading adds decode overhead.
2. **`zstd-6` Beats `snappy` on Both Disk Space and P99 Read Latency at 256 KiB:**
   - At 256 KiB, `zstd-6` delivers **71.5% disk savings** (`3.51x`) with **513.9 µs** P99 read latency and **781.8 MB/s** decode throughput, outperforming `snappy` (`53.8%` savings, `529.6 µs` P99, `734.4 MB/s` decode). Smaller compressed frame payloads reduce I/O copy volume enough to offset Zstd's higher decompression compute.
3. **Write-Heavy Sweet Spot (`64 KiB zstd-1`):**
   - For high-churn ingestion pipelines, 64 KiB `zstd-1` encodes at **207.1 MB/s**, cuts disk footprint by **67.4%** (`3.08x`, 29.5% smaller than `snappy`), and keeps random-read P99 at **153.5 µs** (only `+17 µs` over `snappy`).
4. **100% Frame-Level Corruption Isolation:**
   - Across all 27 configurations, **216/216 on-disk single-bit flips** were detected by per-frame CRC32C with **216/216 immediate neighbor frames verified byte-for-byte lossless**, and **27/27 truncated snapshot files** were rejected cleanly at footer validation.

---

## 3. Exact Reproduction Command

```bash
python scripts/run_compression_matrix.py --max-docs 1000000 --frame-kbs 64 256 1024 --random-reads 2000
```
