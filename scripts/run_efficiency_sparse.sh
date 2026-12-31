#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export ROOT="${ROOT:-/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart}"
export CUDA_HOME="${OCC_CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$ROOT/torch_extensions}"
export MAX_JOBS="${MAX_JOBS:-4}" OCC_SAMPLE_EVERY="${OCC_SAMPLE_EVERY:-5}"
OUT="${OUT:-$ROOT/outputs/efficiency_sparse_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$ROOT/outputs" "$TORCH_EXTENSIONS_DIR"
python -m occtetheart.benchmark_efficiency_sparse --out "$OUT" "$@"
cat "$OUT/aggregate.csv"
