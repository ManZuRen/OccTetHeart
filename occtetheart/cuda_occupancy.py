"""Optional float32 probability union kernels. Inputs are sorted by tile."""
from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable


@lru_cache(maxsize=1)
def load_kernel():
    from torch.utils.cpp_extension import load
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA occupancy needs a visible GPU")
    load(name="occtet_occ", sources=[str(Path(__file__).with_name("csrc")/"occupancy.cu")],
         extra_cuda_cflags=["-O3", "--fmad=false"], is_python_module=False)
    return torch.ops.occtet_occ


class _Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, xyz, counts, alpha, bias, fused, owner):
        if xyz.requires_grad:
            raise ValueError("CUDA occupancy requires fixed voxel spacing")
        ends = counts.cumsum(0)
        state = load_kernel().forward(rows, xyz, ends, alpha, bias, fused, owner is not None)
        ctx.save_for_backward(rows, xyz, counts, state, owner)
        ctx.params = alpha, bias, fused
        return state[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        rows, xyz, counts, state, owner = ctx.saved_tensors
        if owner is None:
            owner = torch.repeat_interleave(counts, output_size=rows.shape[0])
        dx = load_kernel().backward(rows, xyz, owner, state, grad.contiguous(), *ctx.params)
        return dx, None, None, None, None, None, None


def product(rows, xyz, counts, alpha=1., bias=0., fused=False, owner=None):
    return _Product.apply(rows.contiguous(), xyz.contiguous(), counts.contiguous(),
                          float(alpha), float(bias), fused, owner)
