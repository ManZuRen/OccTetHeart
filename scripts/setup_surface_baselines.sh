#!/usr/bin/env bash
# Reuse active OccTetHeart environment. Never replace installed torch or numpy.
set -Eeuo pipefail
trap 'echo "Surface baseline setup failed at line $LINENO; existing packages were constrained." >&2' ERR
ROOT="${ROOT:-/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart}"
THIRD="${OCC_SURFACE_ROOT:-$ROOT/third_party}"
PY="${SURFACE_PY:-python}"
mkdir -p "$THIRD"
# Prefer the server CA bundle (PIP_CERT / GIT_SSL_CAINFO). On explicitly
# requested proxy workarounds, scope insecure TLS to this script and hosts.
git_public=(git)
if [[ "${OCC_INSECURE_SSL:-0}" == 1 ]]; then
  export PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-} pypi.org files.pythonhosted.org pypi.nvidia.com download.pytorch.org download-r2.pytorch.org data.pyg.org"
  git_public+=( -c http.https://github.com/.sslVerify=false )
  echo "[warning] TLS certificate verification bypassed for listed pip hosts and public GitHub clones in this run only." >&2
fi
export PYTHONDONTWRITEBYTECODE=1
checkout() {
  local repo="$1" sha="$2" owner="$3" path="$THIRD/$1"
  if [[ ! -d "$path/.git" ]]; then "${git_public[@]}" clone "https://github.com/$owner/$repo.git" "$path"; fi
  if [[ -n "$(git -C "$path" status --porcelain)" ]]; then echo "Dirty upstream checkout: $path" >&2; exit 1; fi
  if ! git -C "$path" cat-file -e "$sha^{commit}" 2>/dev/null; then
    "${git_public[@]}" -C "$path" fetch origin "$sha"
  fi
  git -C "$path" checkout --detach "$sha"
}
checkout DOPH 6f86203981aa26c8c5d418eaf7aea36dccb3c23d Luo-Yihao
checkout GHDHeart f150dbd6fedbdedce656be2012f784870b41c2ce Luo-Yihao
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}"
export PYTHONNOUSERSITE=1
"$PY" -c 'import torch; assert torch.__version__.split("+")[0]=="2.5.1" and torch.version.cuda=="12.4", "Expected existing PyTorch 2.5.1/cu124"; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name())'
# Freeze all already installed distributions, so pip fails rather than upgrading or
# downgrading packages on which OccTetHeart and tiny-cuda-nn depend.
CONSTRAINT="$THIRD/existing_constraints.txt"
"$PY" - "$CONSTRAINT" <<'PY'
import importlib.metadata as m,sys
from pathlib import Path
d={x.metadata["Name"]:x.version for x in m.distributions() if x.metadata.get("Name")}
Path(sys.argv[1]).write_text("".join(f"{n}=={v}\n" for n,v in sorted(d.items())))
PY
"$PY" -m pip install -c "$CONSTRAINT" iopath fvcore ninja setuptools wheel pybind11 einops trimesh torch_geometric
# Native GHD CPD uses trimesh.sample.volume_mesh -> mesh.contains -> R-tree.
"$PY" -m pip install -c "$CONSTRAINT" --only-binary=:all: rtree
if ! "$PY" -c 'import torch_scatter' 2>/dev/null; then
  "$PY" -m pip install -c "$CONSTRAINT" --no-index --no-deps --only-binary=:all: 'torch_scatter==2.1.2+pt25cu124' \
    -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
fi
if ! "$PY" -c 'import torch; from pytorch3d import _C; from pytorch3d.structures import Meshes' 2>/dev/null; then
  nvcc --version | grep -q 'release 12\.4,'
  # No ABI-mismatched old wheel. Build against the currently installed Torch.
  checkout pytorch3d 33824be3cbc87a7dd1db0f6a9a9de9ac81b2d0ba facebookresearch
  echo "[build] PyTorch3D v0.7.9 against current PyTorch/CUDA; this can take several minutes."
  FORCE_CUDA=1 "$PY" -m pip install -v -c "$CONSTRAINT" --no-build-isolation --no-deps \
    "$THIRD/pytorch3d"
fi
# GHD imports probreg from core (even when this experiment does not run CPD).
if ! "$PY" -c 'from probreg import cpd' 2>/dev/null; then
  "$PY" -m pip install -c "$CONSTRAINT" 'open3d>=0.19' probreg
fi
"$PY" -m pip check
"$PY" - <<'PY'
import torch
from pytorch3d import _C
from pytorch3d.structures import Meshes
from pytorch3d.ops import knn_points
from torch_scatter import scatter
v=torch.rand(4,3,device="cuda",requires_grad=True)
m=Meshes(verts=[v],faces=[torch.tensor([[0,1,2],[0,2,3]],device="cuda")])
loss=m.faces_areas_packed().sum()+knn_points(v[None],v[None],K=1).dists.sum()
loss.backward()
a=scatter(torch.ones(4,device="cuda"),torch.tensor([0,0,1,1],device="cuda"))
assert torch.isfinite(v.grad).all() and a.tolist()==[2.,2.]
print("PyTorch3D and torch-scatter CUDA/gradient OK")
PY
for repo in DOPH GHDHeart; do
  "$PY" - "$THIRD/$repo" <<'PY'
import sys,torch
sys.path.insert(0,sys.argv[1])
from ops import mesh_geometry
from pytorch3d.structures import Meshes
v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],device="cuda",requires_grad=True)
f=torch.tensor([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],device="cuda")
m=Meshes(verts=[v],faces=[f])
q=torch.tensor([[.2,.2,.2],[.9,.1,.1]],device="cuda")
w=getattr(mesh_geometry,"winding_occupancy",None) or mesh_geometry.Winding_Occupancy
w(m,q).sum().backward()
assert v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0
print(mesh_geometry.__file__,"winding gradient OK")
PY
done
"$PY" - "$THIRD/GHDHeart" <<'PY'
import sys
import trimesh, rtree
assert trimesh.creation.box().contains([[0.,0.,0.]]).tolist() == [True]
sys.path.insert(0,sys.argv[1])
from GHD import GHD_config,GHDmesh
print("GHD import and trimesh R-tree containment OK")
PY
echo "SURFACE_PY=$("$PY" -c 'import sys;print(sys.executable)')"
