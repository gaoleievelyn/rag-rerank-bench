# Tier 1 BEIR Benchmark & Memory-Arena Ablation Summary

**Repository:** `rag-rerank-bench` (Apache-2.0)  
**Date Recorded:** 2026-12-22  
**Model Evaluated:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (ONNX opset 17, `max_length=512`)  
**Hardware:** Windows 11 (`AMD64 Family 25 Model 1 Stepping 1, AuthenticAMD`), 16 logical CPU cores, 64 GB RAM, Python 3.12.10, Node.js v26.15.1  
**Evaluation Protocol:** BM25 first-stage top-50 candidates per query (25 queries per subset = 1,250 scored pairs/subset; 3,750 pairs total), multi-dimensional fusion (`0.65 * neural + 0.25 * bm25 + 0.05 * freshness + 0.05 * authority`), `batch_size=16`, `intra_threads=8`, `inter_threads=1`, **isolated OS subprocess per runtime**.

---

## 1. Reproducibility & Provenance Hashes

### Model Artifacts (`models/models_index.json`)

| Artifact | File Size | SHA-256 (prefix) | Sanity Max-Abs Diff vs PyTorch |
|---|---:|---|---:|
| `model_fp32.onnx` | 86.77 MB | `49817ccd3cb7696e...` | `2.38e-6` |
| `model_int8.onnx` (dynamic QInt8) | 21.97 MB (-74.7%) | `4f802c1979a0daf2...` | `7.64e-1` |

### Public BEIR Corpora (`datasets/tier1_manifest.json`)

| Subset | Domain | Corpus Docs | Test Qrels Queries | Corpus SHA-256 (prefix) |
|---|---|---:|---:|---|
| `scifact` | Scientific Fact Verification | 5,183 | 300 | `dec31c8182f3d744...` |
| `nfcorpus` | Biomedical / Medical | 3,633 | 323 | `10cc83ef1826b142...` |
| `fiqa` | Financial Opinion QA | 57,638 | 648 | `ff593e4df9933955...` |

---

## 2. Cross-Domain BEIR Results (Isolated Subprocess, Default ONNX Arena)

| Subset (Domain) | Runtime | QPS | P50 (ms) | P95 (ms) | P99 (ms) | Peak RSS (MB) | NDCG@10 (Δ vs Base) | MRR@10 (Δ vs Base) | Max Abs Diff | MAE | Kendall's $\tau$ | Top-10 Overlap | Parity Gate |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| **`scifact`** (Science) | `python-pytorch-fp32` | 0.366 | 2,646.9 | 3,319.3 | 3,447.7 | 704.2 | 0.7221 (base) | 0.7200 (base) | — | — | — | — | BASELINE |
| | `python-onnx-fp32` | 0.152 | 6,285.3 | 7,713.1 | 8,050.9 | 1,534.7 | 0.7221 (`0.0000`) | 0.7200 (`0.0000`) | `1.0e-6` | `2.64e-8` | 1.0000 | 1.0000 | **PASS** |
| | `python-onnx-int8` | 0.188 | 5,225.0 | 6,541.0 | 7,619.5 | 1,977.3 | 0.7150 (`-0.0071`) | 0.7200 (`0.0000`) | `0.1237` | `3.97e-3` | 0.9790 | 0.9680 | **FAIL** |
| **`nfcorpus`** (Medical) | `python-pytorch-fp32` | 0.287 | 3,432.6 | 3,965.2 | 4,077.0 | 686.7 | 0.2479 (base) | 0.5770 (base) | — | — | — | — | BASELINE |
| | `python-onnx-fp32` | 0.153 | 6,585.0 | 7,055.0 | 7,799.6 | 1,519.2 | 0.2479 (`0.0000`) | 0.5770 (`0.0000`) | `1.0e-6` | `1.36e-8` | 1.0000 | 1.0000 | **PASS** |
| | `python-onnx-int8` | 0.195 | 4,951.1 | 6,248.6 | 6,500.5 | 1,968.3 | 0.2554 (`+0.0075`) | 0.6087 (`+0.0317`) | `0.0702` | `1.62e-3` | 0.9925 | 0.9840 | **FAIL** |
| **`fiqa`** (Finance) | `python-pytorch-fp32` | 0.248 | 3,115.4 | 10,981.5 | 11,876.4 | 727.2 | 0.3084 (base) | 0.3863 (base) | — | — | — | — | BASELINE |
| | `python-onnx-fp32` | 0.142 | 6,813.0 | 8,959.3 | 10,701.5 | 1,582.9 | 0.3084 (`0.0000`) | 0.3863 (`0.0000`) | `1.0e-6` | `4.48e-8` | 1.0000 | 1.0000 | **PASS** |
| | `python-onnx-int8` | 0.145 | 6,968.1 | 10,647.6 | 11,116.8 | 2,027.0 | 0.3084 (`-0.0001`) | 0.3863 (`0.0000`) | `0.1386` | `6.51e-3` | 0.9758 | 0.9680 | **FAIL** |

Raw provenance files:
- `results/local_scifact_isolated_t8/provenance.json`
- `results/local_nfcorpus_isolated_t8/provenance.json`
- `results/local_fiqa_isolated_t8/provenance.json`

---

## 3. Ablation A: ONNX Runtime CPU BFC Memory Arena (`--low-mem-arena` on `scifact`)

Disabling ONNX Runtime's default CPU BFC memory arena (`enable_cpu_mem_arena=False`, `enable_mem_pattern=False`, `enable_mem_reuse=True`) under identical isolated-process settings (`scifact`, 25 queries × top-50, `batch_size=16`, `intra_threads=8`):

| Runtime | Default Arena Peak RSS | `--low-mem-arena` Peak RSS | Peak RSS Reduction | Default Arena P50 | `--low-mem-arena` P50 | P50 Latency Impact | Parity Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `python-pytorch-fp32` | 704.2 MB | 701.5 MB | — | 2,646.9 ms | 2,692.0 ms | — | BASELINE |
| `python-onnx-fp32` | 1,534.7 MB | **1,242.6 MB** | **-19.0% (-292.1 MB)** | 6,285.3 ms | 9,253.5 ms | +47.2% | **PASS** (`1.0e-6`) |
| `python-onnx-int8` | 1,977.3 MB | **1,196.6 MB** | **-39.5% (-780.7 MB)** | 5,225.0 ms | 7,475.4 ms | +43.1% | **FAIL** (`0.1237`) |

Raw provenance file: `results/local_scifact_lowmem_t8/provenance.json`

---

## 4. Ablation B: Shared-Process vs. Isolated-Subprocess RSS Measurement (`scifact`)

| Runtime | Shared Process Peak RSS (`local_scifact_trial`) | Isolated Process Peak RSS (`local_scifact_isolated_t8`) | Measurement Artifact Removed |
|---|---:|---:|---:|
| `python-onnx-fp32` | 1,839.4 MB | **1,534.7 MB** | -304.7 MB |
| `python-onnx-int8` | 2,284.7 MB | **1,977.3 MB** | -307.4 MB |

---

## 5. Key Engineering Findings

1. **Exact FP32 Cross-Runtime Parity:** Across all 3,750 scored pairs spanning scientific, medical, and financial corpora, `ONNX FP32` matches `PyTorch FP32` within `1.0e-6` max absolute score drift, `0.0000` NDCG@10 delta, and `1.0000` Kendall's $\tau$.
2. **Domain-Sensitive Dynamic INT8 Drift Caught by Automated Parity Gate:** Uncalibrated dynamic INT8 quantization shrinks model disk size by **74.7%** (86.77 MB to 21.97 MB), but produces `0.0702–0.1386` max absolute score drift across all three domains and causes a `-0.0071` NDCG@10 regression on `scifact` (failing the `-0.005` gate). Relying on a single domain metric (such as `fiqa`, where NDCG@10 dropped only `-0.0001`) would have silently shipped a degraded ranker to scientific/technical workloads.
3. **Explicit Memory-vs-Latency Frontier in CPU ONNX Serving:** Default ONNX Runtime CPU BFC arenas retain 1.52–2.03 GB Peak RSS on variable-length (`seq_len <= 512`) batches. Disabling the BFC arena cuts Peak RSS by **19.0%–39.5%** at the cost of **43%–47%** higher P50 latency due to repeated OS heap allocations. This motivates bounded shared caching, single-flight request coalescing, and fixed-shape micro-batching in native Rust / .NET 8 serving layers (`serving-rerank/`).

---

## 6. Exact Reproduction Commands

```bash
# 1. Download BEIR subsets
python scripts/download_tier1_datasets.py --only beir --beir-subsets scifact nfcorpus fiqa --skip-existing

# 2. Export FP32 & dynamic INT8 ONNX models
python scripts/export_onnx_models.py --models cross-encoder/ms-marco-MiniLM-L-6-v2 --skip-existing

# 3. Run isolated-process cross-domain benchmarks
for subset in scifact nfcorpus fiqa; do
  python scripts/run_tier1_benchmark.py \
    --subset "$subset" \
    --model-id cross-encoder/ms-marco-MiniLM-L-6-v2 \
    --top-k 50 --max-queries 25 --batch-size 16 \
    --intra-threads 8 --inter-threads 1 \
    --run-id "local_${subset}_isolated_t8"
done

# 4. Run low-memory arena ablation on scifact
python scripts/run_tier1_benchmark.py \
  --subset scifact \
  --model-id cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --top-k 50 --max-queries 25 --batch-size 16 \
  --intra-threads 8 --inter-threads 1 --low-mem-arena \
  --run-id local_scifact_lowmem_t8
```
