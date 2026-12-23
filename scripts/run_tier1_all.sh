#!/usr/bin/env bash
# One-command Tier 1 reproducible benchmark entrypoint for Linux (16 GB RAM CPU / 1x T4 GPU).
# Part of rag-rerank-bench (Apache-2.0).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv-tier1}"
MAX_SEGMENTS="${MAX_SEGMENTS:-1000000}"
MAX_QUERIES="${MAX_QUERIES:-100}"
BEIR_SUBSETS="${BEIR_SUBSETS:-scifact nfcorpus fiqa}"

echo "==> [1/5] Preparing Python virtual environment at $VENV_DIR"
if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --upgrade pip >/dev/null
pip install -r scripts/requirements-tier1.txt

echo "==> [2/5] Downloading Tier 1 BEIR subsets and MS MARCO v2.1 slice ($MAX_SEGMENTS segments)"
python scripts/download_tier1_datasets.py \
  --beir-subsets $BEIR_SUBSETS \
  --max-segments "$MAX_SEGMENTS" \
  --skip-existing

echo "==> [3/5] Exporting open-weight cross-encoders to FP32 & dynamic INT8 ONNX"
python scripts/export_onnx_models.py --skip-existing

echo "==> [4/5] Running Track A (Seekable Lossless Compression) if cargo is available"
if command -v cargo >/dev/null 2>&1; then
  mkdir -p results/compression_tier1
  for codec in raw lz4 snappy zstd-1 zstd-3 zstd-6 zstd-9; do
    for frame_kb in 64 256 1024; do
      echo "    codec=$codec frame_kb=$frame_kb"
      (cd compression-bench && cargo run --release -- --codec "$codec" --frame-kb "$frame_kb" --frames 256) \
        > "results/compression_tier1/${codec}_${frame_kb}kb.json"
    done
  done
else
  echo "    [skip] cargo not found; install Rust toolchain to run Track A locally."
fi

echo "==> [5/5] Running Track B & C (BEIR Reranking + Cross-Runtime Parity Gate)"
for subset in $BEIR_SUBSETS; do
  python scripts/run_tier1_benchmark.py \
    --subset "$subset" \
    --model-id "cross-encoder/ms-marco-MiniLM-L-6-v2" \
    --max-queries "$MAX_QUERIES"
done

echo "==> Tier 1 benchmark run complete. Inspect results/ for CSV and provenance.json."
