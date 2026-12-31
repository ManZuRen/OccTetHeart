#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export ROOT="${ROOT:-/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart}"
export CUDA_HOME="${OCC_CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$ROOT/torch_extensions}"
export MAX_JOBS="${MAX_JOBS:-4}" OCC_SAMPLE_EVERY="${OCC_SAMPLE_EVERY:-5}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$ROOT/outputs"
mode="${1:-joint}"
if (( $# )); then shift; fi
case "$mode" in
    check) ;;
    speed) study=projection_occ; base=cuda_combined200 ;;
    speed-pure) study=occupancy; base=combined200 ;;
    joint) study=projection_occ; base=cuda_combined200 ;;
    pure) study=occupancy; base=combined200 ;;
    cpu-projection) study=projection_occ; base=combined200 ;;
    *) echo 'Usage: bash scripts/run_cuda_occupancy.sh [check|joint|pure|cpu-projection|speed|speed-pure] [--cases tube ...]' >&2; exit 2 ;;
esac
stamp=$(date +%Y%m%d_%H%M%S)
out="${OUT:-$ROOT/outputs/occ_cuda_${mode}_$stamp}"
echo "[output] $out"
python -m tests.test_cuda_occupancy | tee "$out.micro.$stamp.csv"
if [[ "$mode" == check ]]; then exit 0; fi
if [[ "$mode" == joint || "$mode" == speed ]]; then
    python -m tests.test_cuda_projection
fi
arms=("$base" "prod_$base" "fused_$base")
if [[ "$mode" == speed || "$mode" == speed-pure ]]; then
    arms=("fused_$base" "tile_$base")
    if [[ "${OCC_GRAPH:-1}" == 1 ]]; then
        if python -m tests.check_graph_nvp; then
            arms+=("graph_$base" "both_$base")
        else
            echo '[warning] NVP graph preflight failed. Running only fused and tile arms.' >&2
        fi
    fi
fi
python -m occtetheart.benchmark_occupancy --study "$study" \
    --arms "${arms[@]}" --out "$out" "$@"
cat "$out/aggregate.csv"
