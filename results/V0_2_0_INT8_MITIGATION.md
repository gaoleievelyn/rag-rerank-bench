# `v0.2.0` INT8 Quantization Drift Diagnosis & Mitigation Study

**Repository:** `rag-rerank-bench` (Apache-2.0)  
**Date Recorded:** 2026-12-22  
**Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (ONNX opset 17, `max_length=512`)  
**Script:** `scripts/quantize_mixed_precision.py`  
**Raw Outputs:** `results/v0.2.0_int8_mitigation/int8_mitigation_summary.csv` & `int8_mitigation_report.json`

---

## 1. Root-Cause Findings

Analyzing all 3,750 scored query-passage pairs across BEIR `scifact`, `nfcorpus`, and `fiqa` revealed three root causes behind naive dynamic INT8 parity failures:

1. **Decision-Boundary Amplification:** The largest fused-score drifts (`0.070–0.139`) cluster in the mid-confidence band (`0.25–0.65`, raw logits near `0`), where the logistic sigmoid derivative $\sigma'(x)$ peaks at `0.25`.
2. **Coarse Per-Tensor Scaling:** ONNX Runtime's default `quantize_dynamic(..., per_channel=False)` applies a single scale/zero-point across entire weight matrices, amplifying outlier-channel rounding error across transformer projections.
3. **Top-K Cutoff Sensitivity on Sparse Qrels:** On `scifact` (average ~1.1 relevant passages/query), **24 of 25 queries had zero NDCG@10 change** under `per-channel QInt8`; the entire `-0.0071` NDCG@10 delta came from a single query (`qid=70`) where one relevant passage (`4414547`) slipped from rank #10 to rank #11 across the top-10 cutoff.

---

## 2. Three-Domain Mitigation Matrix (Isolated Subprocess, `intra_threads=8`)

| Subset | Variant | Size (MB) | Disk Save | P50 (ms) | Peak RSS (MB) | Max Abs Diff | MAE | NDCG@10 Δ | Kendall's $\tau$ | Top-10 Overlap | Ranking Gate | Strict Score Gate ($\le 0.01$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`scifact`** | `naive-per-tensor-int8` | 21.97 | 74.7% | 5,225.0 | 1,977.3 | 0.1237 | 0.00397 | -0.0071 | 0.9790 | 0.968 | FAIL | FAIL |
| | **`per-channel-qint8`** | **22.02** | **74.6%** | **5,156.8** | 1,982.1 | **0.0837 (-32.4%)** | **0.00219 (-44.9%)** | -0.0071 | **0.9869** | 0.968 | FAIL (1/25 cutoff) | FAIL |
| | `mixed-precision-qint8` (L4-5 + head FP32) | 32.10 | 63.0% | 5,191.7 | 1,990.9 | 0.0850 | **0.00208 (-47.6%)** | -0.0123 | **0.9882** | 0.964 | FAIL | FAIL |
| **`nfcorpus`** | `naive-per-tensor-int8` | 21.97 | 74.7% | 4,951.1 | 1,968.3 | 0.0702 | 0.00162 | +0.0075 | 0.9925 | 0.984 | PASS | FAIL |
| | **`per-channel-qint8`** | **22.02** | **74.6%** | 4,991.9 | 1,971.0 | **0.0466 (-33.6%)** | **0.00112 (-30.8%)** | +0.0023 | **0.9968** | **0.988** | **PASS** | FAIL |
| | `mixed-precision-qint8` (L4-5 + head FP32) | 32.10 | 63.0% | 5,343.0 | 1,981.0 | **0.0447 (-36.4%)** | **0.00101 (-37.3%)** | +0.0023 | 0.9966 | **0.988** | **PASS** | FAIL |
| **`fiqa`** | `naive-per-tensor-int8` | 21.97 | 74.7% | 6,968.1 | 2,027.0 | 0.1386 | 0.00651 | -0.0001 | 0.9758 | 0.968 | PASS | FAIL |
| | **`per-channel-qint8`** | **22.02** | **74.6%** | **4,729.1 (-32.1%)** | 2,027.3 | **0.1040 (-24.9%)** | **0.00438 (-32.6%)** | **+0.0031** | **0.9846** | **0.980** | **PASS** | FAIL |
| | `mixed-precision-qint8` (L4-5 + head FP32) | 32.10 | 63.0% | 4,920.6 | 2,037.4 | **0.0912 (-34.2%)** | **0.00414 (-36.4%)** | -0.0011 | **0.9863** | **0.980** | **PASS** | FAIL |

---

## 3. Counter-Intuitive Engineering Takeaways

1. **Always Enable `per_channel=True` for Dynamic INT8 Cross-Encoders:** At effectively zero size cost (+0.05 MB, preserving **74.6%** disk savings), `per-channel QInt8` cuts MAE by **30.8%–44.9%**, reduces max score drift by **24.9%–33.6%**, lifts Kendall's $\tau$ to **0.985–0.997** across all three domains, and reduces `fiqa` P50 CPU latency by **32.1%** (6,968 ms → 4,729 ms).
2. **Naive Layer Exclusion Has Diminishing Returns Under Dynamic Activation Quantization:** Excluding the upper two transformer layers (`layer.4`, `layer.5`) and output head (`pooler`, `classifier`) adds +10.1 MB (32.10 MB vs. 22.02 MB) but only trims MAE by an extra ~5%–9% because runtime dynamic activation quantization in remaining layers still dominates boundary jitter.
3. **Production Deployment Decision Rule:**
   - **Strict score-parity workloads** (scientific verification, regulated compliance): Deploy **FP32 ONNX** (`1.0e-6` max drift, `1.0000` Kendall's $\tau$, 100% gate pass) rather than uncalibrated dynamic INT8.
   - **Disk/CPU-constrained deployments** where ranking-order parity ($\tau \ge 0.98$) suffices: Deploy **`per-channel QInt8`** instead of default per-tensor INT8, gated by domain-representative parity checks in CI.

---

## 4. Exact Reproduction Command

```bash
python scripts/quantize_mixed_precision.py --subsets scifact nfcorpus fiqa
```
