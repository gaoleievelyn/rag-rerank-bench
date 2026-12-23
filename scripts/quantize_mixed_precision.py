#!/usr/bin/env python3
"""
INT8 Quantization Drift Diagnosis & Mixed-Precision Mitigation Benchmark.
Part of rag-rerank-bench (Apache-2.0).

Builds and evaluates two targeted mitigations against naive per-tensor dynamic INT8:
  1. Per-channel QInt8 dynamic quantization (`model_int8_per_channel.onnx`)
  2. Mixed-precision per-channel QInt8 keeping sensitive upper transformer layers
     (last 2 layers) + pooler + classification head in FP32 (`model_int8_mixed.onnx`)

Reuses cached BM25 candidates and PyTorch FP32 baselines from `results/local_<subset>_isolated_t8/`
and verifies each candidate through `parity-harness/src/verify_parity.mjs`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def export_mitigated_models(model_dir: Path, force: bool = False) -> dict[str, Any]:
    import onnx
    from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic

    fp32_path = model_dir / "model_fp32.onnx"
    if not fp32_path.exists():
        raise SystemExit(f"Missing FP32 model: {fp32_path}")

    prep_path = model_dir / "model_fp32_prep.onnx"
    if force or not prep_path.exists():
        print(f"[prep] Running quant_pre_process -> {prep_path.name}")
        try:
            quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
        except Exception as exc:
            print(f"[warn] quant_pre_process skipped ({exc}); using {fp32_path.name} directly.")

    src_model = prep_path if prep_path.exists() else fp32_path
    m = onnx.load(str(src_model))
    all_nodes = [n.name for n in m.graph.node if n.op_type in ("MatMul", "Gemm", "Gather")]

    # Identify layer indices dynamically so this works for 6-layer MiniLM or 12-layer BGE
    layer_ids = sorted(
        {
            int(part.split(".")[1])
            for name in all_nodes
            for part in name.split("/")
            if part.startswith("layer.") and part.split(".")[1].isdigit()
        }
    )
    sensitive_layers = set(layer_ids[-2:]) if len(layer_ids) >= 2 else set(layer_ids)
    mixed_exclude = [
        n
        for n in all_nodes
        if ("classifier" in n or "pooler" in n)
        or any(f"layer.{idx}/" in n for idx in sensitive_layers)
    ]

    pc_path = model_dir / "model_int8_per_channel.onnx"
    if force or not pc_path.exists():
        print(f"[quant] Exporting per-channel QInt8 -> {pc_path.name}")
        quantize_dynamic(
            model_input=str(src_model),
            model_output=str(pc_path),
            weight_type=QuantType.QInt8,
            per_channel=True,
        )

    mixed_path = model_dir / "model_int8_mixed.onnx"
    if force or not mixed_path.exists():
        print(
            f"[quant] Exporting mixed-precision QInt8 (FP32 layers={sorted(sensitive_layers)} + head, "
            f"excluded {len(mixed_exclude)} nodes) -> {mixed_path.name}"
        )
        quantize_dynamic(
            model_input=str(src_model),
            model_output=str(mixed_path),
            weight_type=QuantType.QInt8,
            per_channel=True,
            nodes_to_exclude=mixed_exclude,
        )

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    return {
        "fp32_mb": round(fp32_mb, 2),
        "sensitive_layers_kept_fp32": sorted(sensitive_layers),
        "mixed_excluded_node_count": len(mixed_exclude),
        "per_channel": {
            "path": str(pc_path),
            "size_mb": round(pc_path.stat().st_size / (1024 * 1024), 2),
            "savings_pct": round((1.0 - pc_path.stat().st_size / fp32_path.stat().st_size) * 100.0, 1),
        },
        "mixed_precision": {
            "path": str(mixed_path),
            "size_mb": round(mixed_path.stat().st_size / (1024 * 1024), 2),
            "savings_pct": round((1.0 - mixed_path.stat().st_size / fp32_path.stat().st_size) * 100.0, 1),
        },
    }


def run_worker_eval(
    repo_root: Path,
    subset: str,
    model_dir: Path,
    onnx_path: Path,
    runtime_label: str,
    candidates_path: Path,
    scores_out: Path,
    metrics_out: Path,
    max_queries: int,
    batch_size: int,
    intra_threads: int,
    inter_threads: int,
) -> dict[str, Any]:
    # Import helper functions from run_tier1_benchmark.py inside the isolated worker process
    worker_code = r"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "scripts"))
import run_tier1_benchmark as rtb

repo_root = pathlib.Path(sys.argv[1])
subset = sys.argv[2]
model_dir = pathlib.Path(sys.argv[3])
onnx_path = pathlib.Path(sys.argv[4])
runtime_label = sys.argv[5]
candidates_path = pathlib.Path(sys.argv[6])
scores_out = pathlib.Path(sys.argv[7])
metrics_out = pathlib.Path(sys.argv[8])
max_queries = int(sys.argv[9])
batch_size = int(sys.argv[10])
intra_threads = int(sys.argv[11])
inter_threads = int(sys.argv[12])

cfg = rtb.load_config(repo_root / "configs" / "msmarco_v2_1.yaml")
corpus, queries, _ = rtb.load_beir_data(repo_root / "datasets" / "beir" / subset, max_queries)
candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
scores, metrics = rtb.benchmark_onnx(
    onnx_path, model_dir, runtime_label, corpus, queries, candidates,
    cfg["serving"]["fusion_weights"], batch_size, 512, 8, intra_threads, inter_threads, False
)
scores_out.write_text(json.dumps(scores), encoding="utf-8")
metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
"""
    cmd = [
        sys.executable,
        "-c",
        worker_code,
        str(repo_root),
        subset,
        str(model_dir),
        str(onnx_path),
        runtime_label,
        str(candidates_path),
        str(scores_out),
        str(metrics_out),
        str(max_queries),
        str(batch_size),
        str(intra_threads),
        str(inter_threads),
    ]
    subprocess.run(cmd, check=True)
    return json.loads(metrics_out.read_text(encoding="utf-8"))


def run_parity(
    repo_root: Path,
    baseline_json: Path,
    candidate_json: Path,
    qrels_json: Path,
    max_abs_tol: float,
    ndcg_drop_tol: float = 0.005,
    mrr_drop_tol: float = 0.005,
    min_tau: float = 0.95,
    min_overlap: float = 0.90,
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
        str(max_abs_tol),
        "--ndcg-drop-tol",
        str(ndcg_drop_tol),
        "--mrr-drop-tol",
        str(mrr_drop_tol),
        "--min-tau",
        str(min_tau),
        "--min-overlap",
        str(min_overlap),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    parsed = json.loads(proc.stdout.strip())
    parsed["exit_code"] = proc.returncode
    return parsed


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(
        description="Build and evaluate per-channel & mixed-precision INT8 mitigations across BEIR."
    )
    p.add_argument(
        "--model-id",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="Model ID under models/.",
    )
    p.add_argument(
        "--subsets",
        nargs="+",
        default=["scifact", "nfcorpus", "fiqa"],
        help="BEIR subsets to evaluate.",
    )
    p.add_argument("--max-queries", type=int, default=25)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--intra-threads", type=int, default=8)
    p.add_argument("--inter-threads", type=int, default=1)
    p.add_argument("--force-export", action="store_true")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results" / "v0.2.0_int8_mitigation",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    model_slug = args.model_id.replace("/", "__").replace(":", "_")
    model_dir = repo_root / "models" / model_slug

    artifacts = export_mitigated_models(model_dir, force=args.force_export)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "artifacts": artifacts,
        "subsets": {},
    }

    for subset in args.subsets:
        base_dir = repo_root / "results" / f"local_{subset}_isolated_t8"
        baseline_json = base_dir / "baseline_pytorch_fp32.json"
        naive_int8_json = base_dir / "candidate_onnx_int8.json"
        qrels_json = base_dir / "qrels_eval.json"
        candidates_json = repo_root / "results" / f"candidates_{subset}_top{args.top_k}_q{args.max_queries}.json"

        # Naive per-tensor INT8 reference from existing isolated run
        naive_prov = json.loads((base_dir / "provenance.json").read_text(encoding="utf-8"))
        naive_row = next(r for r in naive_prov["summary_rows"] if r["runtime"] == "python-onnx-int8")
        naive_rank_gate = run_parity(repo_root, baseline_json, naive_int8_json, qrels_json, max_abs_tol=1.0)
        naive_strict_gate = run_parity(repo_root, baseline_json, naive_int8_json, qrels_json, max_abs_tol=0.01)

        rows.append(
            {
                "subset": subset,
                "variant": "naive-per-tensor-int8",
                "size_mb": 21.97,
                "p50_ms": naive_row["p50_ms"],
                "peak_rss_mb": naive_row["peak_rss_mb"],
                "max_abs_diff": naive_strict_gate["report"]["max_abs_diff"],
                "mae": naive_strict_gate["report"]["mae"],
                "ndcg_delta": naive_strict_gate["report"]["ndcg_delta"],
                "mrr_delta": naive_strict_gate["report"]["mrr_delta"],
                "kendall_tau": naive_strict_gate["report"]["mean_kendall_tau"],
                "topk_overlap": naive_strict_gate["report"]["mean_topk_overlap"],
                "ranking_gate": naive_rank_gate["status"],
                "strict_score_gate": naive_strict_gate["status"],
            }
        )

        subset_detail: dict[str, Any] = {"naive_per_tensor": naive_strict_gate}

        for variant_key, label, art_key in [
            ("per_channel", "per-channel-qint8", "per_channel"),
            ("mixed_precision", "mixed-precision-qint8", "mixed_precision"),
        ]:
            onnx_path = Path(artifacts[art_key]["path"])
            scores_out = args.out_dir / f"{subset}_{label}_scores.json"
            metrics_out = args.out_dir / f"{subset}_{label}_metrics.json"
            print(f"[eval] subset={subset} variant={label} ({onnx_path.name})...")
            metrics = run_worker_eval(
                repo_root,
                subset,
                model_dir,
                onnx_path,
                f"python-onnx-{label}",
                candidates_json,
                scores_out,
                metrics_out,
                args.max_queries,
                args.batch_size,
                args.intra_threads,
                args.inter_threads,
            )
            strict_gate = run_parity(repo_root, baseline_json, scores_out, qrels_json, max_abs_tol=0.01)
            rank_gate = run_parity(repo_root, baseline_json, scores_out, qrels_json, max_abs_tol=1.0)
            subset_detail[variant_key] = {"metrics": metrics, "strict_gate": strict_gate, "ranking_gate": rank_gate}
            rows.append(
                {
                    "subset": subset,
                    "variant": label,
                    "size_mb": artifacts[art_key]["size_mb"],
                    "p50_ms": metrics["p50_ms"],
                    "peak_rss_mb": metrics["peak_rss_mb"],
                    "max_abs_diff": strict_gate["report"]["max_abs_diff"],
                    "mae": strict_gate["report"]["mae"],
                    "ndcg_delta": strict_gate["report"]["ndcg_delta"],
                    "mrr_delta": strict_gate["report"]["mrr_delta"],
                    "kendall_tau": strict_gate["report"]["mean_kendall_tau"],
                    "topk_overlap": strict_gate["report"]["mean_topk_overlap"],
                    "ranking_gate": rank_gate["status"],
                    "strict_score_gate": strict_gate["status"],
                }
            )

        details["subsets"][subset] = subset_detail

    csv_path = args.out_dir / "int8_mitigation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (args.out_dir / "int8_mitigation_report.json").write_text(
        json.dumps(details, indent=2), encoding="utf-8"
    )
    print(f"[done] Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
