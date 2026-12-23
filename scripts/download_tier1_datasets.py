#!/usr/bin/env python3
"""
Tier 1 Dataset Downloader & Normalizer for rag-rerank-bench (Apache-2.0).

Downloads and normalizes:
  1. BEIR zero-shot enterprise domain subsets (fiqa, nfcorpus, scifact)
     from the official public UKP TU Darmstadt mirror, exporting qrels in
     the exact JSON format consumed by parity-harness/src/verify_parity.mjs.
  2. MS MARCO v2.1 segmented corpus Tier 1 slice (default: 1,000,000 segments)
     into datasets/msmarco_v2_1_tier1/segments.jsonl for compression-bench
     and serving-rerank benchmarks.

Generates datasets/tier1_manifest.json with SHA-256 checksums for full
reproducibility per docs/BENCHMARK_PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
DEFAULT_BEIR_SUBSETS = ["fiqa", "nfcorpus", "scifact"]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    try:
        with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
    except Exception as exc:
        curl_bin = shutil.which("curl")
        if not curl_bin:
            raise
        print(f"[warn] urllib download failed ({exc}); retrying via {curl_bin} ...")
        import subprocess

        subprocess.run(
            [curl_bin, "-fL", "--retry", "3", "-o", str(tmp), url],
            check=True,
        )
    tmp.replace(dest)


def convert_beir_qrels_tsv_to_json(tsv_path: Path, out_json: Path) -> tuple[int, int]:
    """Convert BEIR qrels/<split>.tsv (query-id, corpus-id, score) to parity-harness JSON."""
    qrels: dict[str, dict[str, int]] = {}
    pair_count = 0
    with tsv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            docid = str(row["corpus-id"])
            rel = int(float(row["score"]))
            qrels.setdefault(qid, {})[docid] = rel
            pair_count += 1
    out_json.write_text(json.dumps(qrels, indent=2, sort_keys=True), encoding="utf-8")
    return len(qrels), pair_count


def count_jsonl_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def prepare_beir_subsets(
    datasets_dir: Path, subsets: list[str], skip_existing: bool
) -> dict[str, Any]:
    beir_root = datasets_dir / "beir"
    beir_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    for subset in subsets:
        subset_dir = beir_root / subset
        zip_path = beir_root / f"{subset}.zip"
        corpus_jsonl = subset_dir / "corpus.jsonl"
        queries_jsonl = subset_dir / "queries.jsonl"
        qrels_tsv = subset_dir / "qrels" / "test.tsv"
        qrels_json = subset_dir / "qrels_test.json"

        if not (skip_existing and corpus_jsonl.exists() and queries_jsonl.exists() and qrels_tsv.exists()):
            url = f"{BEIR_BASE_URL}/{subset}.zip"
            if not (skip_existing and zip_path.exists()):
                download_file(url, zip_path)
            print(f"[extract] {zip_path} -> {beir_root}")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(beir_root)

        if not qrels_tsv.exists():
            # Fallback to dev.tsv if test.tsv is absent
            alt = subset_dir / "qrels" / "dev.tsv"
            if alt.exists():
                qrels_tsv = alt
            else:
                raise FileNotFoundError(f"No qrels TSV found in {subset_dir / 'qrels'}")

        q_count, pair_count = convert_beir_qrels_tsv_to_json(qrels_tsv, qrels_json)
        summary[subset] = {
            "corpus_path": str(corpus_jsonl.relative_to(datasets_dir)),
            "queries_path": str(queries_jsonl.relative_to(datasets_dir)),
            "qrels_json_path": str(qrels_json.relative_to(datasets_dir)),
            "corpus_docs": count_jsonl_lines(corpus_jsonl),
            "queries": count_jsonl_lines(queries_jsonl),
            "qrels_queries": q_count,
            "qrels_pairs": pair_count,
            "corpus_sha256": sha256_file(corpus_jsonl),
            "qrels_json_sha256": sha256_file(qrels_json),
        }
        print(
            f"[ready] BEIR/{subset}: docs={summary[subset]['corpus_docs']}, "
            f"qrels_queries={q_count}, qrels_pairs={pair_count}"
        )

    return summary


def prepare_msmarco_v2_1_tier1(
    datasets_dir: Path,
    max_segments: int,
    source: str,
    hf_dataset: str,
    skip_existing: bool,
) -> dict[str, Any]:
    """Stream the first `max_segments` passages from MS MARCO v2.1 into JSONL."""
    out_dir = datasets_dir / "msmarco_v2_1_tier1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "segments.jsonl"

    if skip_existing and out_jsonl.exists():
        existing = count_jsonl_lines(out_jsonl)
        if existing >= max_segments:
            print(f"[skip] {out_jsonl} already has {existing} segments.")
            return {
                "segments_path": str(out_jsonl.relative_to(datasets_dir)),
                "segments": existing,
                "source": source,
                "sha256": sha256_file(out_jsonl),
            }

    written = 0
    if source == "ir_datasets":
        try:
            import ir_datasets  # type: ignore
        except ImportError as exc:
            raise SystemExit(
                "ir_datasets is not installed. Run `pip install ir-datasets` or pass --msmarco-source hf."
            ) from exc

        ds = ir_datasets.load("msmarco-segment-v2.1")
        print(f"[stream] ir_datasets msmarco-segment-v2.1 (max={max_segments}) -> {out_jsonl}")
        with out_jsonl.open("w", encoding="utf-8") as out:
            for doc in ds.docs_iter():
                rec = {
                    "docid": getattr(doc, "doc_id", ""),
                    "title": getattr(doc, "title", "") or "",
                    "body": getattr(doc, "segment", getattr(doc, "text", "")) or "",
                    "url": getattr(doc, "url", "") or "",
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
                if written % 100_000 == 0:
                    print(f"  ... {written:,} / {max_segments:,} segments")
                if written >= max_segments:
                    break
    elif source == "hf":
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as exc:
            raise SystemExit(
                "HuggingFace `datasets` is not installed. Run `pip install datasets`."
            ) from exc

        print(f"[stream] HuggingFace `{hf_dataset}` (max={max_segments}) -> {out_jsonl}")
        stream = load_dataset(hf_dataset, split="train", streaming=True)
        with out_jsonl.open("w", encoding="utf-8") as out:
            for row in stream:
                rec = {
                    "docid": str(row.get("docid", row.get("id", f"seg_{written}"))),
                    "title": str(row.get("title", "") or ""),
                    "body": str(row.get("segment", row.get("text", row.get("body", ""))) or ""),
                    "url": str(row.get("url", "") or ""),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
                if written % 100_000 == 0:
                    print(f"  ... {written:,} / {max_segments:,} segments")
                if written >= max_segments:
                    break
    else:
        raise ValueError(f"Unsupported --msmarco-source: {source}")

    info = {
        "segments_path": str(out_jsonl.relative_to(datasets_dir)),
        "segments": written,
        "source": source,
        "hf_dataset": hf_dataset if source == "hf" else None,
        "sha256": sha256_file(out_jsonl),
    }
    print(f"[ready] MS MARCO v2.1 Tier 1: segments={written:,}, sha256={info['sha256'][:16]}...")
    return info


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(
        description="Download and normalize Tier 1 BEIR & MS MARCO v2.1 datasets."
    )
    p.add_argument(
        "--datasets-dir",
        type=Path,
        default=repo_root / "datasets",
        help="Destination directory for downloaded datasets (default: <repo>/datasets).",
    )
    p.add_argument(
        "--only",
        choices=["all", "beir", "msmarco"],
        default="all",
        help="Download only BEIR subsets, only MS MARCO v2.1 slice, or all.",
    )
    p.add_argument(
        "--beir-subsets",
        nargs="+",
        default=DEFAULT_BEIR_SUBSETS,
        help="BEIR subsets to download (default: fiqa nfcorpus scifact).",
    )
    p.add_argument(
        "--max-segments",
        type=int,
        default=1_000_000,
        help="Number of MS MARCO v2.1 segments for Tier 1 (default: 1000000).",
    )
    p.add_argument(
        "--msmarco-source",
        choices=["hf", "ir_datasets"],
        default="hf",
        help="Streaming source for MS MARCO v2.1 segmented corpus (default: hf).",
    )
    p.add_argument(
        "--hf-dataset",
        default="Tevatron/msmarco-v2.1-doc-segmented",
        help="HuggingFace dataset ID when --msmarco-source=hf.",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip downloading/extracting files that already exist.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.datasets_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tier": "tier1",
        "beir": {},
        "msmarco_v2_1": None,
    }

    if args.only in ("all", "beir"):
        manifest["beir"] = prepare_beir_subsets(
            args.datasets_dir, args.beir_subsets, args.skip_existing
        )

    if args.only in ("all", "msmarco"):
        manifest["msmarco_v2_1"] = prepare_msmarco_v2_1_tier1(
            args.datasets_dir,
            args.max_segments,
            args.msmarco_source,
            args.hf_dataset,
            args.skip_existing,
        )

    manifest_path = args.datasets_dir / "tier1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] Wrote dataset manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
