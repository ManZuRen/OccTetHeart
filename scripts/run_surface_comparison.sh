#!/usr/bin/env bash
# Run on same input as the freshly generated tube demo, or pass existing CASE_DIR.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="${ROOT:-/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart}"
THIRD="${OCC_SURFACE_ROOT:-$ROOT/third_party}"
OCC_PY="${OCC_PY:-python}"
SURFACE_PY="${SURFACE_PY:-$OCC_PY}"
ITERATIONS="${ITERATIONS:-300}"
SNAPSHOT="${SNAPSHOT_EVERY:-1}"
GHD_ITERATIONS="${GHD_ITERATIONS:-200}"
OUT="${OUT:-$ROOT/outputs/compare_$(date +%Y%m%d_%H%M%S)}"
CASE_DIR="${CASE_DIR:-$OUT/case}"
command -v "$SURFACE_PY" >/dev/null || { echo 'Run scripts/setup_surface_baselines.sh first'; exit 1; }
# Import torch first to load libc10/libtorch before native extensions.
"$SURFACE_PY" -c 'import torch; from pytorch3d import _C; import torch_scatter; print("[comparison] torch", torch.__version__, "CUDA", torch.version.cuda)' || {
  echo "Surface dependency import failed with $SURFACE_PY; check the traceback above (not necessarily a missing installation)." >&2
  exit 1
}
"$SURFACE_PY" -c 'import trimesh, rtree; assert trimesh.creation.box().contains([[0.,0.,0.]]).tolist() == [True]' || {
  echo 'GHD CPD requires trimesh R-tree containment. Install rtree in SURFACE_PY environment.' >&2; exit 1;
}
SUPPORT_ARGS=(--soft-boundary-width 0)
DEMO_SUPPORT_ARGS=()
if [[ "${ADAPTIVE_SUPPORT:-0}" == 1 ]]; then
  SUPPORT_ARGS=(--adaptive-support)
  DEMO_SUPPORT_ARGS=(--adaptive-support)
fi
mkdir -p "$OUT"
if [[ ! -d "$CASE_DIR" ]]; then
  "$OCC_PY" -m occtetheart demo --case tube --output-root "$CASE_DIR" --fit --iterations "$ITERATIONS" --rebase-every 100 --snapshot-every "$SNAPSHOT" "${DEMO_SUPPORT_ARGS[@]}"
fi
# Reuse only if an actual completed fit is present; otherwise run current phased settings on the existing source.
if ! find "$CASE_DIR/fit" -name training_summary.json -print -quit 2>/dev/null | grep -q .; then
  "$OCC_PY" -m occtetheart fit --mesh "$CASE_DIR/source_local.msh" --mesh-space local \
    --label-nifti "$CASE_DIR/target.nii.gz" --label-value 1 --model-path "$CASE_DIR/fit" \
    --iterations "$ITERATIONS" --rebase-every 100 --snapshot-every "$SNAPSHOT" --save-final-volume \
    --render-mode prob_union "${SUPPORT_ARGS[@]}" --loss-roi-z-mode full --optimize-global-transform \
    --alpha 16 --alpha-mid 32 --alpha-final 100 --halfspace-bias .05 --halfspace-bias-mid .025 --halfspace-bias-final .005 \
    --sharpness-schedule phases --lambda_quality .05 --lambda-quality-mid .2 --lambda_quality_final 1 --quality-schedule phases
fi
RUN="$(find "$CASE_DIR/fit" -name training_summary.json -printf '%T@ %h\n' | sort -nr | sed -n '1s/^[^ ]* //p')"
[[ -n "$RUN" ]] || exit 1
echo "[comparison] OccTetHeart result: $RUN (existing completed results reused if CASE_DIR was supplied)"
if [[ ! -f "$RUN/trajectory_dice.json" ]]; then "$OCC_PY" -m occtetheart video --run-dir "$RUN"; fi
for method in ghd; do
  "$SURFACE_PY" -m occtetheart.surface_baseline --method "$method" --third-party-root "$THIRD" \
      --case-dir "$CASE_DIR" --output-dir "$OUT/$method" --iterations "$GHD_ITERATIONS"
  "$OCC_PY" -m occtetheart video --run-dir "$OUT/$method" --winding-device cuda:0
done
"$OCC_PY" - "$RUN" "$OUT" <<'PY'
import json,sys
from pathlib import Path
run,out=map(Path,sys.argv[1:])
results={}
for name,path in [('OccTetHeart',run),('GHDHeart/DOPH',out/'ghd')]:
    trajectory=json.loads((path/'trajectory_dice.json').read_text())
    s=json.loads((path/'training_summary.json').read_text())
    results[name]=dict(run=str(path),initial_dice=trajectory[0]['geometric_dice'],
        final_dice=trajectory[-1]['geometric_dice'],best_dice=max(x['geometric_dice'] for x in trajectory),
        optimization_time_sec=s.get('optimizer_wall_time_sec',s.get('training_loop_wall_time_sec')),
        basis_sec=s.get('basis_sec'), registration_sec=s.get('registration_sec'),
        fit_sec=s.get('fit_wall_time_sec',s.get('training_loop_wall_time_sec')),
        output_type='tetrahedral' if name=='OccTetHeart' else 'surface_only',
        video=str(path/'optimization.mp4'))
(out/'comparison.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
PY
if command -v ffmpeg >/dev/null && [[ -f "$RUN/optimization.mp4" && -f "$OUT/ghd/optimization.mp4" ]]; then
  ffmpeg -hide_banner -loglevel error -y -i "$RUN/optimization.mp4" -i "$OUT/ghd/optimization.mp4" \
    -filter_complex "[0:v]scale=840:-2,setsar=1,drawtext=text=OccTetHeart:fontsize=25:fontcolor=white:box=1:boxcolor=black@0.75:x=8:y=8[a];[1:v]scale=840:-2,setsar=1,drawtext=text=GHDHeart/DOPH:fontsize=25:fontcolor=white:box=1:boxcolor=black@0.75:x=8:y=8[b];[a][b]hstack=inputs=2[v]" \
    -map '[v]' -c:v libx264 -pix_fmt yuv420p "$OUT/comparison.mp4" || echo "Side-by-side video unavailable; individual videos saved."
fi

