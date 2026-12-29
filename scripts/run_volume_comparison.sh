#!/usr/bin/env bash
# Same already-aligned mesh + mask, no use of target_local.msh.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="${ROOT:-/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart}"
OCC_PY="${OCC_PY:-python}"
VVF_ROOT="${VVF_ROOT:-$ROOT/third_party/vvf}"
export VVF_ROOT
OUT="${OUT:-$ROOT/outputs/vvf_$(date +%Y%m%d_%H%M%S)}"
CASE_DIR="${CASE_DIR:-$OUT/case}"
mkdir -p "$OUT"
if [[ ! -d "$CASE_DIR" ]]; then
  "$OCC_PY" -m occtetheart demo --case tube --output-root "$CASE_DIR"
fi
SUPPORT_ARGS=(--soft-boundary-width 0)
if [[ "${ADAPTIVE_SUPPORT:-0}" == 1 ]]; then SUPPORT_ARGS=(--adaptive-support); fi
COMPARE=()
if [[ -n "${COMPARE_RUN:-}" ]]; then
  COMPARE+=(--compare-run "$COMPARE_RUN")
elif [[ "${RUN_OURS:-0}" == 1 ]]; then
  "$OCC_PY" -m occtetheart fit --mesh "$CASE_DIR/source_local.msh" --mesh-space local \
    --label-nifti "$CASE_DIR/target.nii.gz" --label-value 1 --model-path "$OUT/ours" \
    --iterations "${ITERATIONS:-300}" --rebase-every 100 --snapshot-every 1 --save-final-volume \
    --render-mode prob_union "${SUPPORT_ARGS[@]}" --loss-roi-z-mode full --optimize-global-transform \
    --alpha 16 --alpha-mid 32 --alpha-final 100 --halfspace-bias .05 --halfspace-bias-mid .025 --halfspace-bias-final .005 \
    --sharpness-schedule phases --lambda_quality .05 --lambda-quality-mid .2 --lambda_quality_final 1 --quality-schedule phases
  RUN="$(find "$OUT/ours" -name training_summary.json -printf '%h\n' | head -1)"
  [[ -n "$RUN" ]]
  COMPARE+=(--compare-run "$RUN")
fi
"$OCC_PY" -m occtetheart volume-baseline --case-dir "$CASE_DIR" --output-dir "$OUT/vvf" \
  --threads "${OMP_THREADS:-8}" --device "${EVAL_DEVICE:-cpu}" "${COMPARE[@]}"
echo "[ok] compare=$OUT/vvf/comparison.json"
echo "[ok] scene=$OUT/vvf/visualization/scene.html"
