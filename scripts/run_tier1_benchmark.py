#!/usr/bin/env python3
"""
Tier 1 Benchmark Runner (Track B Serving + Track C Parity) for rag-rerank-bench (Apache-2.0).

Workflow:
  1. Loads BEIR subset (fiqa, nfcorpus, or scifact) from datasets/beir/<subset>/
     and builds deterministic top-K BM25 candidates per query (cached to JSON).
  2. Runs multi-dimensional neural reranking across:
       - PyTorch FP32 reference baseline
       - ONNX Runtime FP32 (CPU or CUDA)
       - ONNX Runtime Dynamic INT8 (CPU)
     measuring Peak RSS (MB), QPS, cold-start latency, and warm P50/P95/P99 latency.
  3. Applies the fusion weights from configs/msmarco_v2_1.yaml:
       S(q, d) = 0.65 * neural + 0.25 * bm25 + 0.05 * freshness + 0.05 * authority
  4. Writes per-query score maps compatible with parity-harness/src/verify_parity.mjs
     and automatically executes the Node parity gate.
  5. Writes provenance.json, summary.json, and summary.csv under results/<run_id>/.

Supports --smoke to verify end-to-end orchestration and parity-harness integration
using the built-in synthetic fixtures without requiring PyTorch or dataset downloads.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_peak_rss_mb() -> float:
    try:
        import psutil  # type: ignore

        mi = psutil.Process(os.getpid()).memory_info()
        # Windows exposes peak_wset; fallback to current rss on other platforms
        peak = getattr(mi, "peak_wset", mi.rss)
        return max(peak, mi.rss) / (1024 * 1024)
    except ImportError:
        return 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((p / 100.0) * len(ordered))) - 1))
    return ordered[idx]


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def deterministic_signal(doc_id: str, salt: str) -> float:
    """Deterministic [0, 1] synthetic freshness/authority metadata signal for public corpora."""
    digest = hashlib.sha256(f"{salt}:{doc_id}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    return val / float(0xFFFFFFFF)


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo = min(scores.values())
    hi = max(scores.values())
    span = hi - lo
    if span <= 1e-12:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / span for k, v in scores.items()}


def load_config(config_path: Path) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "serving": {
            "fusion_weights": {
                "neural": 0.65,
                "lexical_bm25": 0.25,
                "freshness": 0.05,
                "authority": 0.05,
            }
        },
        "parity_gates": {
            "fp32": {
                "max_abs_diff": 1e-4,
                "min_ndcg10_delta": -0.002,
                "min_mrr10_delta": -0.002,
                "min_kendall_tau": 0.98,
                "min_topk_overlap": 0.95,
            },
            "int8": {
                "max_abs_diff": 1e-2,
                "min_ndcg10_delta": -0.005,
                "min_mrr10_delta": -0.005,
                "min_kendall_tau": 0.95,
                "min_topk_overlap": 0.90,
            },
        },
    }
    if not config_path.exists():
        return defaults
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        defaults.update(loaded)
    except ImportError:
        print("[warn] PyYAML not installed; using built-in default config values.")
    return defaults


def git_commit_sha(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "uncommitted-local"


def run_parity_gate(
    repo_root: Path,
    baseline_json: Path,
    candidate_json: Path,
    qrels_json: Path,
    gate_cfg: dict[str, Any],
) -> dict[str, Any]:
    script = repo_root / "parity-harness" / "src" / "verify_parity.mjs"
    cmd = [
        "node",
        str(script),
        "--baseline",
        str(baseline_json),
        "--candidate",
        str(candidate_json),
        "--qrels",
        str(qrels_json),
        "--max-abs-tol",
        str(gate_cfg.get("max_abs_diff", 1e-4)),
        "--ndcg-drop-tol",
        str(abs(float(gate_cfg.get("min_ndcg10_delta", -0.002)))),
        "--mrr-drop-tol",
        str(abs(float(gate_cfg.get("min_mrr10_delta", -0.002)))),
        "--min-tau",
        str(gate_cfg.get("min_kendall_tau", 0.98)),
        "--min-overlap",
        str(gate_cfg.get("min_topk_overlap", 0.95)),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stdout = proc.stdout.strip()
    try:
        parsed = json.loads(stdout)
    except json.JSONDecodeError:
        parsed = {"status": "ERROR", "stdout": stdout, "stderr": proc.stderr.strip()}
    parsed["exit_code"] = proc.returncode
    return parsed


def load_beir_data(
    subset_dir: Path, max_queries: int
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    corpus: dict[str, str] = {}
    with (subset_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_id = str(row["_id"])
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            corpus[doc_id] = f"{title} {text}".strip()

    qrels: dict[str, dict[str, int]] = json.loads(
        (subset_dir / "qrels_test.json").read_text(encoding="utf-8")
    )

    queries: dict[str, str] = {}
    with (subset_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["_id"])
            if qid in qrels:
                queries[qid] = str(row["text"])
                if len(queries) >= max_queries:
                    break
    return corpus, queries, {qid: qrels[qid] for qid in queries}


def build_or_load_bm25_candidates(
    corpus: dict[str, str],
    queries: dict[str, str],
    top_k: int,
    cache_path: Path,
) -> dict[str, dict[str, float]]:
    if cache_path.exists():
        print(f"[cache] Loaded BM25 candidates from {cache_path}")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    try:
        from rank_bm25 import BM25Okapi  # type: ignore
    except ImportError as exc:
        raise SystemExit("rank-bm25 is required. Run `pip install rank-bm25`.") from exc

    print(f"[bm25] Indexing {len(corpus):,} passages for top-{top_k} candidate generation...")
    doc_ids = list(corpus.keys())
    tokenized_corpus = [corpus[d].lower().split() for d in doc_ids]
    bm25 = BM25Okapi(tokenized_corpus)

    candidates: dict[str, dict[str, float]] = {}
    for qid, qtext in queries.items():
        scores = bm25.get_scores(qtext.lower().split())
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        candidates[qid] = {doc_ids[i]: float(scores[i]) for i in top_idx}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(candidates), encoding="utf-8")
    return candidates


def fuse_scores(
    neural_logits: dict[str, float],
    bm25_scores: dict[str, float],
    weights: dict[str, float],
) -> dict[str, float]:
    norm_bm25 = min_max_normalize(bm25_scores)
    w_n = float(weights.get("neural", 0.65))
    w_b = float(weights.get("lexical_bm25", 0.25))
    w_f = float(weights.get("freshness", 0.05))
    w_a = float(weights.get("authority", 0.05))
    fused: dict[str, float] = {}
    for doc_id, logit in neural_logits.items():
        s_neural = sigmoid(logit)
        s_bm25 = norm_bm25.get(doc_id, 0.0)
        s_fresh = deterministic_signal(doc_id, "freshness")
        s_auth = deterministic_signal(doc_id, "authority")
        fused[doc_id] = round(
            w_n * s_neural + w_b * s_bm25 + w_f * s_fresh + w_a * s_auth, 6
        )
    return fused


def benchmark_pytorch(
    model_id: str,
    corpus: dict[str, str],
    queries: dict[str, str],
    candidates: dict[str, dict[str, float]],
    fusion_weights: dict[str, float],
    batch_size: int,
    max_length: int,
    intra_threads: int,
    inter_threads: int,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(intra_threads)
    try:
        torch.set_num_interop_threads(inter_threads)
    except RuntimeError:
        pass

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    latencies_ms: list[float] = []
    peak_rss = get_peak_rss_mb()
    all_scores: dict[str, dict[str, float]] = {}

    t_total0 = time.perf_counter()
    with torch.no_grad():
        for qid, qtext in queries.items():
            doc_map = candidates[qid]
            doc_ids = list(doc_map.keys())
            t0 = time.perf_counter()
            raw_logits: dict[str, float] = {}
            for start in range(0, len(doc_ids), batch_size):
                batch_ids = doc_ids[start : start + batch_size]
                batch_q = [qtext] * len(batch_ids)
                batch_d = [corpus[d] for d in batch_ids]
                enc = tokenizer(
                    batch_q,
                    batch_d,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                logits = model(**enc).logits.squeeze(-1).cpu().tolist()
                if isinstance(logits, float):
                    logits = [logits]
                for did, val in zip(batch_ids, logits):
                    raw_logits[did] = float(val)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            peak_rss = max(peak_rss, get_peak_rss_mb())
            all_scores[qid] = fuse_scores(raw_logits, doc_map, fusion_weights)

    total_s = max(1e-9, time.perf_counter() - t_total0)
    metrics = {
        "runtime": "python-pytorch-fp32",
        "queries": len(queries),
        "qps": round(len(queries) / total_s, 3),
        "p50_ms": round(percentile(latencies_ms, 50), 2),
        "p95_ms": round(percentile(latencies_ms, 95), 2),
        "p99_ms": round(percentile(latencies_ms, 99), 2),
        "cold_first_query_ms": round(latencies_ms[0], 2) if latencies_ms else 0.0,
        "peak_rss_mb": round(peak_rss, 1),
        "intra_threads": intra_threads,
        "inter_threads": inter_threads,
        "low_mem_arena": False,
        "isolated_process": True,
    }
    return all_scores, metrics


def benchmark_onnx(
    onnx_path: Path,
    tokenizer_dir: Path,
    runtime_label: str,
    corpus: dict[str, str],
    queries: dict[str, str],
    candidates: dict[str, dict[str, float]],
    fusion_weights: dict[str, float],
    batch_size: int,
    max_length: int,
    warmup_batches: int,
    intra_threads: int,
    inter_threads: int,
    low_mem_arena: bool = False,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = intra_threads
    sess_opts.inter_op_num_threads = inter_threads
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if low_mem_arena:
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.enable_mem_pattern = False
        sess_opts.enable_mem_reuse = True
    session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_names = [inp.name for inp in session.get_inputs()]

    # Deterministic model preloading warmup
    if warmup_batches > 0:
        dummy = tokenizer(
            ["warmup query"] * min(batch_size, 4),
            ["warmup passage text for deterministic memory arena preloading"] * min(batch_size, 4),
            padding=True,
            truncation=True,
            max_length=min(max_length, 128),
            return_tensors="np",
        )
        feed = {k: dummy[k] for k in input_names if k in dummy}
        for _ in range(warmup_batches):
            session.run(["logits"], feed)

    latencies_ms: list[float] = []
    peak_rss = get_peak_rss_mb()
    all_scores: dict[str, dict[str, float]] = {}

    t_total0 = time.perf_counter()
    for qid, qtext in queries.items():
        doc_map = candidates[qid]
        doc_ids = list(doc_map.keys())
        t0 = time.perf_counter()
        raw_logits: dict[str, float] = {}
        for start in range(0, len(doc_ids), batch_size):
            batch_ids = doc_ids[start : start + batch_size]
            batch_q = [qtext] * len(batch_ids)
            batch_d = [corpus[d] for d in batch_ids]
            enc = tokenizer(
                batch_q,
                batch_d,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np",
            )
            feed = {k: enc[k] for k in input_names if k in enc}
            logits = session.run(["logits"], feed)[0].squeeze(-1).tolist()
            if isinstance(logits, float):
                logits = [logits]
            for did, val in zip(batch_ids, logits):
                raw_logits[did] = float(val)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_rss = max(peak_rss, get_peak_rss_mb())
        all_scores[qid] = fuse_scores(raw_logits, doc_map, fusion_weights)

    total_s = max(1e-9, time.perf_counter() - t_total0)
    metrics = {
        "runtime": runtime_label,
        "queries": len(queries),
        "qps": round(len(queries) / total_s, 3),
        "p50_ms": round(percentile(latencies_ms, 50), 2),
        "p95_ms": round(percentile(latencies_ms, 95), 2),
        "p99_ms": round(percentile(latencies_ms, 99), 2),
        "cold_first_query_ms": round(latencies_ms[0], 2) if latencies_ms else 0.0,
        "peak_rss_mb": round(peak_rss, 1),
        "intra_threads": intra_threads,
        "inter_threads": inter_threads,
        "low_mem_arena": low_mem_arena,
        "isolated_process": True,
    }
    return all_scores, metrics


def run_smoke_mode(repo_root: Path, cfg: dict[str, Any], out_dir: Path) -> int:
    """Fast local orchestration smoke test using built-in parity-harness fixtures."""
    fixtures = repo_root / "parity-harness" / "fixtures"
    parity = run_parity_gate(
        repo_root=repo_root,
        baseline_json=fixtures / "baseline_scores.json",
        candidate_json=fixtures / "candidate_scores.json",
        qrels_json=fixtures / "sample_qrels.json",
        gate_cfg=cfg["parity_gates"]["fp32"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "mode": "smoke",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_commit_sha(repo_root),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "parity_gate": parity,
    }
    (out_dir / "smoke_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if parity.get("status") == "PASS" else 1


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    default_intra = max(1, min(8, (os.cpu_count() or 4) // 2))
    p = argparse.ArgumentParser(
        description="Run Tier 1 BEIR reranking & cross-runtime parity benchmarks."
    )
    p.add_argument(
        "--config",
        type=Path,
        default=repo_root / "configs" / "msmarco_v2_1.yaml",
        help="Benchmark YAML config path.",
    )
    p.add_argument(
        "--subset",
        default="scifact",
        help="BEIR subset under datasets/beir/<subset> (default: scifact).",
    )
    p.add_argument(
        "--model-id",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="HuggingFace model ID (must match exported ONNX directory under models/).",
    )
    p.add_argument("--top-k", type=int, default=100, help="BM25 first-stage top-K (default: 100).")
    p.add_argument(
        "--max-queries", type=int, default=100, help="Max queries to evaluate (default: 100)."
    )
    p.add_argument("--batch-size", type=int, default=16, help="Inference batch size (default: 16).")
    p.add_argument("--max-length", type=int, default=512, help="Tokenizer max length (default: 512).")
    p.add_argument(
        "--warmup-batches",
        type=int,
        default=8,
        help="Deterministic ONNX warmup batches (default: 8).",
    )
    p.add_argument(
        "--intra-threads",
        type=int,
        default=default_intra,
        help=f"Intra-op CPU threads for PyTorch & ONNX Runtime (default: {default_intra}).",
    )
    p.add_argument(
        "--inter-threads",
        type=int,
        default=1,
        help="Inter-op CPU threads for PyTorch & ONNX Runtime (default: 1).",
    )
    p.add_argument(
        "--low-mem-arena",
        action="store_true",
        help="Disable ONNX Runtime CPU BFC memory arena & mem-pattern caching to minimize Peak RSS.",
    )
    p.add_argument(
        "--run-id",
        default=None,
        help="Output folder name under results/ (default: tier1_<subset>_<timestamp>).",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast offline orchestration check using parity-harness fixtures.",
    )
    # Internal worker-mode flags for isolated per-runtime Peak RSS measurement
    p.add_argument("--worker-runtime", choices=["pytorch-fp32", "onnx-fp32", "onnx-int8"], default=None)
    p.add_argument("--worker-candidates", type=Path, default=None)
    p.add_argument("--worker-scores-out", type=Path, default=None)
    p.add_argument("--worker-metrics-out", type=Path, default=None)
    return p.parse_args()


def run_worker_mode(args: argparse.Namespace, repo_root: Path, cfg: dict[str, Any]) -> int:
    subset_dir = repo_root / "datasets" / "beir" / args.subset
    model_slug = args.model_id.replace("/", "__").replace(":", "_")
    model_dir = repo_root / "models" / model_slug
    corpus, queries, _ = load_beir_data(subset_dir, args.max_queries)
    candidates = json.loads(args.worker_candidates.read_text(encoding="utf-8"))
    fusion_weights = cfg["serving"]["fusion_weights"]

    if args.worker_runtime == "pytorch-fp32":
        scores, metrics = benchmark_pytorch(
            args.model_id,
            corpus,
            queries,
            candidates,
            fusion_weights,
            args.batch_size,
            args.max_length,
            args.intra_threads,
            args.inter_threads,
        )
    elif args.worker_runtime == "onnx-fp32":
        scores, metrics = benchmark_onnx(
            model_dir / "model_fp32.onnx",
            model_dir,
            "python-onnx-fp32-lowmem" if args.low_mem_arena else "python-onnx-fp32",
            corpus,
            queries,
            candidates,
            fusion_weights,
            args.batch_size,
            args.max_length,
            args.warmup_batches,
            args.intra_threads,
            args.inter_threads,
            args.low_mem_arena,
        )
    elif args.worker_runtime == "onnx-int8":
        scores, metrics = benchmark_onnx(
            model_dir / "model_int8.onnx",
            model_dir,
            "python-onnx-int8-lowmem" if args.low_mem_arena else "python-onnx-int8",
            corpus,
            queries,
            candidates,
            fusion_weights,
            args.batch_size,
            args.max_length,
            args.warmup_batches,
            args.intra_threads,
            args.inter_threads,
            args.low_mem_arena,
        )
    else:
        raise ValueError(f"Unsupported worker runtime: {args.worker_runtime}")

    args.worker_scores_out.write_text(json.dumps(scores), encoding="utf-8")
    args.worker_metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


def invoke_isolated_worker(
    args: argparse.Namespace,
    worker_runtime: str,
    candidates_path: Path,
    scores_out: Path,
    metrics_out: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--config",
        str(args.config),
        "--subset",
        args.subset,
        "--model-id",
        args.model_id,
        "--top-k",
        str(args.top_k),
        "--max-queries",
        str(args.max_queries),
        "--batch-size",
        str(args.batch_size),
        "--max-length",
        str(args.max_length),
        "--warmup-batches",
        str(args.warmup_batches),
        "--intra-threads",
        str(args.intra_threads),
        "--inter-threads",
        str(args.inter_threads),
        "--worker-runtime",
        worker_runtime,
        "--worker-candidates",
        str(candidates_path),
        "--worker-scores-out",
        str(scores_out),
        "--worker-metrics-out",
        str(metrics_out),
    ]
    if args.low_mem_arena:
        cmd.append("--low-mem-arena")
    subprocess.run(cmd, check=True)
    return json.loads(metrics_out.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_config(args.config)

    if args.worker_runtime:
        return run_worker_mode(args, repo_root, cfg)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = args.run_id or (f"smoke_{ts}" if args.smoke else f"tier1_{args.subset}_{ts}")
    out_dir = repo_root / "results" / run_id

    if args.smoke:
        return run_smoke_mode(repo_root, cfg, out_dir)

    subset_dir = repo_root / "datasets" / "beir" / args.subset
    if not subset_dir.exists():
        raise SystemExit(
            f"Missing BEIR subset at {subset_dir}. Run scripts/download_tier1_datasets.py first."
        )

    model_slug = args.model_id.replace("/", "__").replace(":", "_")
    model_dir = repo_root / "models" / model_slug
    fp32_onnx = model_dir / "model_fp32.onnx"
    int8_onnx = model_dir / "model_int8.onnx"
    if not fp32_onnx.exists() or not int8_onnx.exists():
        raise SystemExit(
            f"Missing ONNX artifacts in {model_dir}. Run scripts/export_onnx_models.py first."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus, queries, qrels = load_beir_data(subset_dir, args.max_queries)
    qrels_out = out_dir / "qrels_eval.json"
    qrels_out.write_text(json.dumps(qrels, indent=2), encoding="utf-8")

    bm25_cache = repo_root / "results" / f"candidates_{args.subset}_top{args.top_k}_q{len(queries)}.json"
    build_or_load_bm25_candidates(corpus, queries, args.top_k, bm25_cache)

    print(
        f"[bench] Running isolated workers (intra_threads={args.intra_threads}, "
        f"inter_threads={args.inter_threads}, queries={len(queries)}, top_k={args.top_k})..."
    )

    pt_path = out_dir / "baseline_pytorch_fp32.json"
    pt_metrics_path = out_dir / "metrics_pytorch_fp32.json"
    print(f"[worker 1/3] PyTorch FP32 reference ({args.model_id})...")
    pt_metrics = invoke_isolated_worker(args, "pytorch-fp32", bm25_cache, pt_path, pt_metrics_path)

    fp32_path = out_dir / "candidate_onnx_fp32.json"
    fp32_metrics_path = out_dir / "metrics_onnx_fp32.json"
    print(f"[worker 2/3] ONNX Runtime FP32 ({fp32_onnx.name})...")
    onnx_fp32_metrics = invoke_isolated_worker(
        args, "onnx-fp32", bm25_cache, fp32_path, fp32_metrics_path
    )

    int8_path = out_dir / "candidate_onnx_int8.json"
    int8_metrics_path = out_dir / "metrics_onnx_int8.json"
    print(f"[worker 3/3] ONNX Runtime INT8 ({int8_onnx.name})...")
    onnx_int8_metrics = invoke_isolated_worker(
        args, "onnx-int8", bm25_cache, int8_path, int8_metrics_path
    )

    print("[gate] Running parity-harness/src/verify_parity.mjs ...")
    parity_fp32 = run_parity_gate(
        repo_root, pt_path, fp32_path, qrels_out, cfg["parity_gates"]["fp32"]
    )
    parity_int8 = run_parity_gate(
        repo_root, pt_path, int8_path, qrels_out, cfg["parity_gates"]["int8"]
    )

    rows = [
        {**pt_metrics, "parity_status": "BASELINE", "ndcg_delta": 0.0, "max_abs_diff": 0.0},
        {
            **onnx_fp32_metrics,
            "parity_status": parity_fp32.get("status"),
            "ndcg_delta": parity_fp32.get("report", {}).get("ndcg_delta"),
            "max_abs_diff": parity_fp32.get("report", {}).get("max_abs_diff"),
        },
        {
            **onnx_int8_metrics,
            "parity_status": parity_int8.get("status"),
            "ndcg_delta": parity_int8.get("report", {}).get("ndcg_delta"),
            "max_abs_diff": parity_int8.get("report", {}).get("max_abs_diff"),
        },
    ]

    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    provenance = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_commit_sha(repo_root),
        "subset": args.subset,
        "model_id": args.model_id,
        "top_k": args.top_k,
        "queries_evaluated": len(queries),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
        },
        "summary_rows": rows,
        "parity_fp32": parity_fp32,
        "parity_int8": parity_int8,
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"[done] Results written to {out_dir}")
    print(f"       CSV: {csv_path}")
    print(f"       FP32 parity: {parity_fp32.get('status')} | INT8 parity: {parity_int8.get('status')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
