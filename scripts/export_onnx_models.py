#!/usr/bin/env python3
"""
ONNX Exporter & Dynamic INT8 Quantizer for Open-Weight Cross-Encoder Rerankers.
Export utility for rag-rerank-bench (Apache-2.0).

Exports models configured in configs/msmarco_v2_1.yaml:
  - cross-encoder/ms-marco-MiniLM-L-6-v2
  - BAAI/bge-reranker-base

Produces FP32 ONNX, dynamic INT8 ONNX, optional FP16 ONNX, tokenizer files,
and an export_metadata.json report with SHA-256 hashes and PyTorch-vs-ONNX
sanity-check max absolute score drift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_MODELS = [
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "BAAI/bge-reranker-base",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def export_single_model(
    model_id: str,
    out_root: Path,
    opset: int,
    max_length: int,
    export_fp16: bool,
    skip_existing: bool,
) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = out_root / slugify(model_id)
    model_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = model_dir / "model_fp32.onnx"
    int8_path = model_dir / "model_int8.onnx"
    fp16_path = model_dir / "model_fp16.onnx"

    print(f"[load] {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()
    tokenizer.save_pretrained(model_dir)

    sample_queries = [
        "low memory neural reranking for enterprise retrieval augmented generation",
        "seekable zstandard lossless compression positional read latency",
    ]
    sample_docs = [
        "Cross-encoder reranking fused with BM25 improves top-10 RAG retrieval precision.",
        "Framed Zstd compression with CRC32C checksums supports fast random passage reads.",
    ]
    encoded = tokenizer(
        sample_queries,
        sample_docs,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    input_names = ["input_ids", "attention_mask"]
    inputs_tuple = (encoded["input_ids"], encoded["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq_len"},
        "attention_mask": {0: "batch", 1: "seq_len"},
        "logits": {0: "batch"},
    }
    if "token_type_ids" in encoded:
        input_names.append("token_type_ids")
        inputs_tuple = (*inputs_tuple, encoded["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq_len"}

    if not (skip_existing and fp32_path.exists()):
        print(f"[export] FP32 ONNX (opset={opset}) -> {fp32_path}")
        import inspect

        export_kwargs: dict[str, Any] = {
            "input_names": input_names,
            "output_names": ["logits"],
            "dynamic_axes": dynamic_axes,
            "opset_version": opset,
            "do_constant_folding": True,
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(model, inputs_tuple, str(fp32_path), **export_kwargs)

    if not (skip_existing and int8_path.exists()):
        print(f"[quantize] Dynamic INT8 -> {int8_path}")
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
        )

    fp16_exported = False
    if export_fp16:
        try:
            import onnx
            from onnxconverter_common import float16  # type: ignore

            if not (skip_existing and fp16_path.exists()):
                print(f"[convert] FP16 ONNX -> {fp16_path}")
                m_fp32 = onnx.load(str(fp32_path))
                m_fp16 = float16.convert_float_to_float16(m_fp32, keep_io_types=True)
                onnx.save(m_fp16, str(fp16_path))
            fp16_exported = True
        except ImportError:
            print("[warn] Skipping FP16 conversion (install onnxconverter-common to enable).")

    # Numerical sanity check: PyTorch FP32 vs ONNX FP32 & ONNX INT8
    with torch.no_grad():
        pt_logits = model(**encoded).logits.squeeze(-1).cpu().numpy()

    ort_feed = {name: encoded[name].cpu().numpy() for name in input_names}
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_fp32_logits = sess_fp32.run(["logits"], ort_feed)[0].squeeze(-1)
    fp32_max_diff = float(np.max(np.abs(pt_logits - ort_fp32_logits)))

    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    ort_int8_logits = sess_int8.run(["logits"], ort_feed)[0].squeeze(-1)
    int8_max_diff = float(np.max(np.abs(pt_logits - ort_int8_logits)))

    meta: dict[str, Any] = {
        "model_id": model_id,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "opset": opset,
        "max_length": max_length,
        "input_names": input_names,
        "artifacts": {
            "fp32": {
                "path": fp32_path.name,
                "size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
                "sha256": sha256_file(fp32_path),
                "sanity_max_abs_diff_vs_pytorch": fp32_max_diff,
            },
            "int8": {
                "path": int8_path.name,
                "size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
                "sha256": sha256_file(int8_path),
                "sanity_max_abs_diff_vs_pytorch": int8_max_diff,
            },
        },
    }
    if fp16_exported and fp16_path.exists():
        meta["artifacts"]["fp16"] = {
            "path": fp16_path.name,
            "size_mb": round(fp16_path.stat().st_size / (1024 * 1024), 2),
            "sha256": sha256_file(fp16_path),
        }

    meta_path = model_dir / "export_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[ready] {model_id}: fp32={meta['artifacts']['fp32']['size_mb']} MB "
        f"(diff={fp32_max_diff:.2e}), int8={meta['artifacts']['int8']['size_mb']} MB "
        f"(diff={int8_max_diff:.2e})"
    )
    return meta


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(
        description="Export open-weight cross-encoders to FP32/INT8/(FP16) ONNX."
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="HuggingFace cross-encoder model IDs to export.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "models",
        help="Output directory for ONNX artifacts (default: <repo>/models).",
    )
    p.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    p.add_argument(
        "--max-length", type=int, default=512, help="Tokenizer max sequence length (default: 512)."
    )
    p.add_argument("--fp16", action="store_true", help="Also export FP16 ONNX model.")
    p.add_argument("--skip-existing", action="store_true", help="Skip existing ONNX files.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for model_id in args.models:
        summary.append(
            export_single_model(
                model_id=model_id,
                out_root=args.out_dir,
                opset=args.opset,
                max_length=args.max_length,
                export_fp16=args.fp16,
                skip_existing=args.skip_existing,
            )
        )
    index_path = args.out_dir / "models_index.json"
    index_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] Wrote ONNX model index: {index_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
