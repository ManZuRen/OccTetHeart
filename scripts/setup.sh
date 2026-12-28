#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "Setup failed at line $LINENO" >&2' ERR
cd "$(dirname "${BASH_SOURCE[0]}")/.."
fail() { echo "$*" >&2; exit 1; }
case "${1:-}" in
  --cpu-test) target=cpu; default_env=.venv-cpu ;;
  "") target=cu124; default_env=.venv ;;
  *) fail "Usage: bash scripts/setup.sh [--cpu-test]" ;;
esac
venv="${OCC_ENV:-$PWD/$default_env}"
python_bin="${PYTHON:-python3}"
if [[ -f "$venv/pyvenv.cfg" ]]; then
  python_bin="$venv/bin/python"
elif [[ -e "$venv" ]]; then
  fail "Set OCC_ENV to a new path or an existing venv."
fi
"$python_bin" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12)' || fail "Set PYTHON to Python 3.10, 3.11 or 3.12."
if [[ "$target" != cpu ]]; then
  if [[ -n "${CUDA_HOME:-}" ]]; then export PATH="$CUDA_HOME/bin:$PATH"; fi
  for bin in git nvcc c++; do command -v "$bin" >/dev/null || fail "Missing $bin. Load CUDA Toolkit 12.4 and a C++ compiler."; done
  nvcc --version | grep -q 'release 12\.4,' || fail "Expected nvcc 12.4. Set CUDA_HOME to the CUDA 12.4 toolkit directory."
  export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")}"
  export MAX_JOBS="${MAX_JOBS:-4}"
fi
if [[ ! -f "$venv/pyvenv.cfg" ]]; then "$python_bin" -m venv "$venv"; fi
py="$venv/bin/python"
export PATH="$venv/bin:$PATH"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
"$py" -m pip install 'pip>=24,<26' 'setuptools==75.8.0' 'wheel==0.45.1' 'ninja==1.11.1.3' 'packaging==24.2'
"$py" -m pip install -r requirements-fit.txt
"$py" -m pip install "torch==2.5.1+$target" --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/$target}"
if [[ "$target" != cpu ]]; then
  "$py" -c 'import torch; assert torch.cuda.is_available(), "No visible CUDA GPU. Check driver/CUDA_VISIBLE_DEVICES."; print(torch.cuda.get_device_name())'
  if [[ -n "${TCNN_SRC:-}" ]]; then
    "$py" -m pip install --no-build-isolation --no-deps "$TCNN_SRC/bindings/torch"
  elif ! "$py" -c 'import tinycudann; from importlib.metadata import version; assert version("tinycudann") in ("2.0", "2.0.0")' 2>/dev/null; then
    "$py" -m pip install --no-build-isolation --no-deps 'git+https://github.com/NVlabs/tiny-cuda-nn.git@v2.0#subdirectory=bindings/torch'
  fi
fi
"$py" -m pip check
"$py" -m occtetheart fit --help >/dev/null
"$py" -m unittest discover -s tests -v
if [[ "$target" != cpu ]]; then
  "$py" -m tests.cuda_smoke
else
  echo 'CPU tests only. Training requires CUDA.'
fi
printf 'Activate with: source %q\n' "$venv/bin/activate"
