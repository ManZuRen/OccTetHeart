"""Optional exact nearest-triangle CUDA search. Imported only when explicitly selected."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from occtetheart.surface_projection import SurfaceProjector


@lru_cache(maxsize=1)
def load_kernel():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA projection requires a CUDA-enabled PyTorch and visible GPU")
    from torch.utils.cpp_extension import load
    # Compile once before timing. No fast math: shared-edge ties affect plane normals.
    load(name="occtet_projection", sources=[str(Path(__file__).with_name("csrc")/"projection.cu")],
         extra_cuda_cflags=["-O3", "--fmad=false"], is_python_module=False)
    return torch.ops.occtet_projection.nearest


def pack_tree(projector):
    """Re-use spatial ordering from the CPU KD tree. Bounds cover whole triangles."""
    tri = projector.tri
    count = len(tri)
    if count >= 2**31:
        raise ValueError("Too many triangles for int32 ids")
    size = 1 << ((count - 1) // 32).bit_length()
    # Evenly partition the sorted ids. Every leaf has 1..32 real triangles.
    ids = projector.tree.indices
    offsets = np.arange(size + 1, dtype=np.int64) * count // size
    pos = offsets[:-1, None] + np.arange(32)
    valid = pos < offsets[1:, None]
    index = ids[np.where(valid, pos, offsets[:-1, None])]
    data = np.empty((size, 13, 32), np.float64)
    data[:, :9] = tri[index].reshape(size,32,9).transpose(0,2,1)
    data[:, 9:12] = projector.normals[index].transpose(0,2,1)
    data[:, 12] = np.where(valid, index, -1)
    # Root is 1, nodes [size, 2*size) are leaves. Padded lanes repeat a real
    # triangle for min/max, but never participate in the closest-point query.
    boxes = np.zeros((2*size, 6), np.float64)
    coords = data[:, :9].reshape(size,3,3,32)
    boxes[size:, :3] = coords.min(axis=(1,3))
    boxes[size:, 3:] = coords.max(axis=(1,3))
    k = size
    while k > 1:
        children = boxes[k:2*k].reshape(k//2,2,6)
        boxes[k//2:k, :3] = children[:,:,:3].min(axis=1)
        boxes[k//2:k, 3:] = children[:,:,3:].max(axis=1)
        k //= 2
    return boxes, data


class CudaSurfaceProjector(SurfaceProjector):
    def __init__(self, vertices, faces, voxel_spacing, *, device="cuda"):
        super().__init__(vertices, faces, voxel_spacing)
        self.kernel = load_kernel()
        self.boxes, self.leaves = (torch.as_tensor(x, device=device) for x in pack_tree(self))

    @torch.no_grad()
    def planes(self, centers):
        if centers.device != self.boxes.device:
            raise ValueError("Build projector on the same GPU as the source mesh")
        pairs = self.kernel(centers.double().contiguous(), self.boxes, self.leaves)
        return pairs.to(centers.dtype).split(3, dim=1)
