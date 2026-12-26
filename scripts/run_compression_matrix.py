#!/usr/bin/env python3
"""
Seekable Snapshot Compression Matrix Runner for rag-rerank-bench (Apache-2.0).

1. Extracts a deterministic 1,000,000-passage slice from BEIR's official
   msmarco.zip (corpus.jsonl) without needing to unpack the entire 8.84M archive.
2. Runs the native Rust `compression-bench` binary across 3 frame sizes
   (64 KiB, 256 KiB, 1024 KiB) x 9 codecs (raw, lz4, snappy, zstd-1/3/6/9,
   zstd-dict-3/6) = 27 configurations with random positional reads and
   on-disk CRC32C bit-flip + truncation fault injection.
3. Writes consolidated CSV, JSON, and provenance artifacts under results/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_msmarco_slice(zip_path: Path, out_jsonl: Path, max_docs: int) -> dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_jsonl.exists():
        with out_jsonl.open("rb") as f:
            existing_lines = sum(1 for _ in f)
        if existing_lines >= max_docs:
            size_bytes = out_jsonl.stat().st_size
            print(f"[skip] {out_jsonl} already has {existing_lines:,} docs ({size_bytes / 1e6:.1f} MB)")
            return {
                "path": str(out_jsonl),
                "docs": existing_lines,
                "bytes": size_bytes,
                "sha256": sha256_file(out_jsonl),
            }

    print(f"[extract] Streaming first {max_docs:,} passages from {zip_path} -> {out_jsonl}")
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        member = next((n for n in zf.namelist() if n.endswith("corpus.jsonl")), None)
        if member is None:
            raise FileNotFoundError(f"corpus.jsonl not found inside {zip_path}")
        with zf.open(member, "r") as src, out_jsonl.open("wb") as dst:
            for line in src:
                dst.write(line)
                count += 1
                if count % 250_000 == 0:
                    print(f"  ... {count:,} / {max_docs:,} passages")
                if count >= max_docs:
                    break

    size_bytes = out_jsonl.stat().st_size
    digest = sha256_file(out_jsonl)
    print(f"[ready] Extracted {count:,} passages ({size_bytes / (1024 * 1024):.2f} MiB, sha256={digest[:16]}...)")
    return {
        "path": str(out_jsonl),
        "docs": count,
        "bytes": size_bytes,
        "sha256": digest,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run 27-config Rust compression matrix on MS MARCO 1M passages.")
    parser.add_argument(
        "--msmarco-zip",
        type=Path,
        default=repo_root / "datasets" / "beir" / "msmarco.zip",
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=repo_root / "datasets" / "msmarco_1m" / "corpus_1m.jsonl",
    )
    parser.add_argument("--max-docs", type=int, default=1_000_000)
    parser.add_argument("--frame-kbs", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--random-reads", type=int, default=2000)
    parser.add_argument("--dict-kb", type=int, default=112)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results" / "v0.3.0_compression_1m",
    )
    args = parser.parse_args()

    exe_name = "compression-bench.exe" if platform.system() == "Windows" else "compression-bench"
    bench_bin = repo_root / "compression-bench" / "target" / "release" / exe_name
    if not bench_bin.exists():
        print("[build] Building compression-bench --release ...")
        subprocess.run(
            ["cargo", "build", "--release"],
            cwd=repo_root / "compression-bench",
            check=True,
        )

    corpus_info = extract_msmarco_slice(args.msmarco_zip, args.input_jsonl, args.max_docs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.out_dir / "_tmp_snapshots"

    all_rows: list[dict[str, Any]] = []
    for frame_kb in args.frame_kbs:
        sub_json = args.out_dir / f"matrix_{frame_kb}kb.json"
        sub_csv = args.out_dir / f"matrix_{frame_kb}kb.csv"
        cmd = [
            str(bench_bin),
            "--input",
            str(args.input_jsonl),
            "--codec",
            "all",
            "--frame-kb",
            str(frame_kb),
            "--random-reads",
            str(args.random_reads),
            "--dict-kb",
            str(args.dict_kb),
            "--seed",
            str(args.seed),
            "--work-dir",
            str(work_dir),
            "--output-json",
            str(sub_json),
            "--output-csv",
            str(sub_csv),
        ]
        print(f"\n[run] frame_kb={frame_kb} KiB (9 codecs, {args.random_reads} random reads each) ...")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        rows = json.loads(sub_json.read_text(encoding="utf-8"))
        all_rows.extend(rows)
        for r in rows:
            print(
                f"  {r['codec']:11s} | ratio={r['compression_ratio']:5.2f}x "
                f"save={r['disk_savings_pct']:5.1f}% | enc={r['encode_mb_s']:7.1f} MB/s "
                f"dec={r['decode_mb_s']:7.1f} MB/s | p50={r['pos_read_p50_us']:6.1f} us "
                f"p99={r['pos_read_p99_us']:7.1f} us | faults={r['bitflip_detected']}/{r['bitflip_injected']} "
                f"trunc={r['truncation_detected']}"
            )

    # Cleanup temp snapshot folder
    if work_dir.exists():
        for p in work_dir.glob("*"):
            p.unlink(missing_ok=True)
        work_dir.rmdir()

    # Write combined CSV & JSON
    combined_csv = args.out_dir / "compression_matrix_1m.csv"
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with combined_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "corpus": {
            "source": "BEIR official MS MARCO corpus.jsonl (first N passages)",
            "docs": corpus_info["docs"],
            "bytes": corpus_info["bytes"],
            "sha256": corpus_info["sha256"],
        },
        "config": {
            "frame_kbs": args.frame_kbs,
            "random_reads": args.random_reads,
            "dict_kb": args.dict_kb,
            "seed": args.seed,
        },
        "results": all_rows,
    }
    (args.out_dir / "compression_matrix_1m.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"\n[done] Saved combined matrix to {combined_csv}")


if __name__ == "__main__":
    main()
