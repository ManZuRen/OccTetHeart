#!/usr/bin/env bash
# Build the unmodified upstream optimizer; keep Python dependencies constrained.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="${ROOT:-/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart}"
THIRD="${VVF_ROOT:-$ROOT/third_party/vvf}"
PY="${OCC_PY:-python}"
JOBS="${BUILD_JOBS:-4}"
mkdir -p "$THIRD"
THIRD="$(cd "$THIRD" && pwd)"
PIP_ARGS=()
if [[ "${INSECURE_SSL:-0}" == 1 ]]; then
  export GIT_SSL_NO_VERIFY=true
  PIP_ARGS+=(--trusted-host pypi.org --trusted-host files.pythonhosted.org --trusted-host pypi.python.org)
fi
# Preserve installed numpy/scipy/torch; prevent tifffile pulling numpy 2.
"$PY" -m pip install "${PIP_ARGS[@]}" -c requirements-fit.txt 'scikit-image==0.25.2' 'tifffile==2025.5.10'
if ! command -v cmake >/dev/null; then
  "$PY" -m pip install "${PIP_ARGS[@]}" 'cmake==3.31.6'
fi
CMAKE="${CMAKE:-cmake}"
command -v "$CMAKE" >/dev/null || { echo 'Activate the current Python environment or set CMAKE=/path/to/cmake'; exit 1; }
command -v c++ >/dev/null || { echo 'C++ compiler required (sudo apt-get install build-essential)'; exit 1; }
clone_pin() {
  local url="$1" path="$2" rev="$3"
  if [[ ! -d "$path/.git" ]]; then
    git init "$path"
    git -C "$path" remote add origin "$url"
  fi
  if [[ "$(git -C "$path" rev-parse HEAD 2>/dev/null || true)" != "$rev" ]]; then
    git -C "$path" fetch --depth 1 origin "$rev"
    git -C "$path" checkout --detach FETCH_HEAD
  fi
  [[ "$(git -C "$path" rev-parse HEAD)" == "$rev" ]]
}
clone_pin https://github.com/fprotais/Mesh_optimization.git "$THIRD/Mesh_optimization" 010e04ff10478e25e1e5c85713f6061bbe69cd29
# Eigen is a header-only dependency. Prefer system package, otherwise install locally without sudo.
EIGEN_ARGS=()
if [[ -n "${Eigen3_DIR:-}" ]]; then
  EIGEN_ARGS+=("-DEigen3_DIR=$Eigen3_DIR")
elif [[ ! -f /usr/share/eigen3/cmake/Eigen3Config.cmake && ! -f /usr/local/share/eigen3/cmake/Eigen3Config.cmake ]]; then
  if [[ ! -d "$THIRD/eigen/.git" ]]; then
    git clone --depth 1 --branch 3.3.7 https://github.com/eigenteam/eigen-git-mirror.git "$THIRD/eigen"
  fi
  "$CMAKE" -S "$THIRD/eigen" -B "$THIRD/eigen-build" -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF -DCMAKE_INSTALL_PREFIX="$THIRD/eigen-install"
  "$CMAKE" --build "$THIRD/eigen-build" --target install
  EIGEN_ARGS+=("-DEigen3_DIR=$THIRD/eigen-install/share/eigen3/cmake")
fi
CLONE_GEO="$THIRD/geogram"
clone_pin https://github.com/BrunoLevy/geogram.git "$CLONE_GEO" 72bfd854d4fb6bac360689a87fc7b10db87bb5f8
git -C "$CLONE_GEO" submodule update --init --recursive
"$CMAKE" -S scripts/vvf -B "$THIRD/build" -DVVF_SOURCE="$THIRD/Mesh_optimization" \
  -DFETCHCONTENT_SOURCE_DIR_GEOGRAM="$CLONE_GEO" -DCMAKE_BUILD_TYPE=Release "${EIGEN_ARGS[@]}"
"$CMAKE" --build "$THIRD/build" --target geogram_smooth geogram_smooth_capped geogram_smooth_trajectory -j "$JOBS"
test -x "$THIRD/build/bin/geogram_smooth"
test -x "$THIRD/build/bin/geogram_smooth_capped"
test -x "$THIRD/build/bin/geogram_smooth_trajectory"
git -C "$THIRD/Mesh_optimization" rev-parse HEAD > "$THIRD/build/upstream_commit.txt"
echo "[ok] solver=$THIRD/build/bin/geogram_smooth"
