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
    complete) exec python -m occtetheart.complete_speed "$@" ;;
    fast-fit) exec python -m occtetheart fit --preset fast-v1 "$@" ;;
    fast) study=projection_occ; base=cuda_combined200 ;;
    check) ;;
    speed) study=projection_occ; base=cuda_combined200 ;;
    speed-pure) study=occupancy; base=combined200 ;;
    joint) study=projection_occ; base=cuda_combined200 ;;
    pure) study=occupancy; base=combined200 ;;
    cpu-projection) study=projection_occ; base=combined200 ;;
    *) echo 'Usage: bash scripts/run_cuda_occupancy.sh [fast|fast-fit|complete|check|joint|pure|cpu-projection|speed|speed-pure] [--cases tube ...]' >&2; exit 2 ;;
esac
stamp=$(date +%Y%m%d_%H%M%S)
out="${OUT:-$ROOT/outputs/occ_cuda_${mode}_$stamp}"
echo "[output] $out"
if [[ "$mode" == fast ]]; then
    # Already-validated baseline; do not rerun unrelated CUDA/Graph probes.
    python -m occtetheart.benchmark_occupancy --study projection_occ \
        --arms fused_cuda_combined200 --out "$out" "$@"
    cat "$out/aggregate.csv"
    exit 0
fi
python -m tests.test_cuda_occupancy | tee "$out.micro.$stamp.csv"
if [[ "$mode" == check ]]; then exit 0; fi
if [[ "$mode" == joint || "$mode" == speed ]]; then
    python -m tests.test_cuda_projection
fi
arms=("$base" "prod_$base" "fused_$base")
if [[ "$mode" == speed || "$mode" == speed-pure ]]; then
    arms=("fused_$base" "tile_$base")
    if [[ "${OCC_GRAPH:-1}" == 1 ]]; then
        python -u -m tests.check_graph_nvp 2>&1 | tee "$out.graph.$stamp.log"
        arms+=("graph_$base" "both_$base")
    elif [[ "$OCC_GRAPH" == 0 ]]; then
        echo "[speed] OCC_GRAPH=0 explicitly selects two arms" >&2
    else
        echo "Expected OCC_GRAPH=0 or 1" >&2
        exit 2
    fi
    echo "[arms] ${arms[*]}"
fi
python -m occtetheart.benchmark_occupancy --study "$study" \
    --arms "${arms[@]}" --out "$out" "$@"
cat "$out/aggregate.csv"
