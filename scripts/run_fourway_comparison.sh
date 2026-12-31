#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export ROOT="${ROOT:-/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart}"
export CUDA_HOME="${OCC_CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$ROOT/torch_extensions}"
export MAX_JOBS="${MAX_JOBS:-4}" OCC_SAMPLE_EVERY="${OCC_SAMPLE_EVERY:-5}"
export OCC_SURFACE_ROOT="${OCC_SURFACE_ROOT:-$ROOT/third_party}"
export VVF_ROOT="${VVF_ROOT:-$ROOT/third_party/vvf}"
OCC_PY="${OCC_PY:-python}"
export SURFACE_PY="${SURFACE_PY:-$OCC_PY}"
CMAKE="${CMAKE:-cmake}"
OUT="${OUT:-$ROOT/outputs/official_tile8_v3_norebase_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$ROOT/outputs" "$TORCH_EXTENSIONS_DIR"
command -v ffmpeg >/dev/null || { echo 'ffmpeg is required for MP4 videos'; exit 1; }
"$SURFACE_PY" -c 'import torch; from pytorch3d import _C; import torch_scatter; assert torch.cuda.is_available()'
"$SURFACE_PY" -c 'import trimesh, rtree; assert trimesh.creation.box().contains([[0.,0.,0.]]).tolist() == [True]' || {
  echo 'GHD CPD requires trimesh R-tree containment. Install rtree in SURFACE_PY environment.' >&2; exit 1;
}
for repo in GHDHeart; do
  test -f "$OCC_SURFACE_ROOT/$repo/ops/mesh_geometry.py" || { echo 'Run scripts/setup_surface_baselines.sh first'; exit 1; }
done
if [[ ! -f "$VVF_ROOT/build/CMakeCache.txt" ]]; then
  echo 'Run scripts/setup_volume_baseline.sh first'; exit 1
fi
# Reconfigure the existing build only; no reinstall or upstream changes.
"$CMAKE" -S scripts/vvf -B "$VVF_ROOT/build"
"$CMAKE" --build "$VVF_ROOT/build" --target geogram_smooth_trajectory -j "${BUILD_JOBS:-4}"
echo "[output] $OUT"
"$OCC_PY" -m occtetheart.benchmark_fourway --out "$OUT" "$@"
cat "$OUT/aggregate.csv"
