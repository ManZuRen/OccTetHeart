"""Optional fit controls. Reference geometry and L1 denominator stay fixed across rebases."""
import math
import numpy as np
import torch
from torch.nn.functional import pad


def union_count(vertices, origin, spacing, shape_zyx, gt_zyx, margin):
    """Clipped initial mesh + foreground bounding box, margin in sample intervals."""
    if margin < 0:
        raise ValueError("ROI margin must be nonnegative")
    v = (np.asarray(vertices) - np.asarray(origin)) / np.asarray(spacing)
    pos = np.argwhere(gt_zyx)[:, ::-1]
    if not len(pos):
        raise ValueError("Empty target")
    lo = np.minimum(np.floor(v.min(0)), pos.min(0)) - margin
    hi = np.maximum(np.ceil(v.max(0)), pos.max(0)) + margin + 1
    return int(np.prod(np.minimum(hi, shape_zyx[::-1]) - np.maximum(lo, 0)))


class ActiveBlocks:
    """Exact tile loss, optionally masked observations and stratified tile sampling."""
    def __init__(self, gt, tile, denominator=None, valid=None):
        if gt.ndim != 4 or gt.shape[0] != 1:
            raise ValueError("Expected one binary target [1,Z,Y,X]")
        z,y,x = gt.shape[1:]
        a,b,c = (min(s,t) for s,t in zip((z,y,x),tile))
        if valid is not None:
            if valid.shape != gt.shape or valid.dtype != torch.bool:
                raise ValueError("Observation mask must match target")
            gt = gt.masked_fill(~valid, -1.)
        p = pad(gt[0], (0,(-x)%c,0,(-y)%b,0,(-z)%a),value=-1.)
        u,v,w = p.shape
        self.target = p.reshape(u//a,a,v//b,b,w//c,c).permute(0,2,4,1,3,5).reshape(-1,a*b*c)
        self.total = gt.clamp_min(0).sum()
        self.denominator = denominator if denominator is not None else (gt.numel() if valid is None else int(valid.sum()))
        if self.denominator <= 0:
            raise ValueError("No observed voxels")
        self.observed_blocks = None if valid is None else (self.target >= 0).any(1)
        self.gt_by_block = self.target.clamp_min(0).sum(1)
        self.groups = None

    def select(self, fraction, generator=None):
        """Select entire tiles; keep every contributing tet inside selected tiles.

        Foreground and background tile strata are sampled without replacement.
        Return inclusion-probability correction weights for sufficient statistics.
        """
        if fraction == 1:
            return self.observed_blocks, None
        if not 0 < fraction < 1:
            raise ValueError("Block sample fraction must be in (0,1]")
        if self.groups is None:
            observed = self.observed_blocks
            if observed is None:
                observed = torch.ones_like(self.gt_by_block,dtype=torch.bool)
            self.groups = tuple(torch.nonzero(observed & mask).flatten()
                                for mask in (self.gt_by_block>0,self.gt_by_block==0))
        weights = torch.zeros_like(self.gt_by_block)
        for ids in self.groups:
            n = ids.numel()
            if n:
                k = max(1,math.ceil(n*fraction))
                picked = ids[torch.randperm(n,device=ids.device,generator=generator)[:k]]
                weights[picked] = n/k
        return weights > 0, weights

    def losses(self, pred, ids, args, weights=None):
        target = self.target.index_select(0,ids)
        valid = target >= 0
        gt = target.clamp_min(0)
        p = pred * valid
        if weights is None:
            total = self.total
            overlap = (p*gt).sum()
            pred_sum = p.sum()
            l1_sum = (p-gt).abs().sum() + (total-gt.sum())
        else:
            w = weights.index_select(0,ids)[:,None]
            total = (self.gt_by_block*weights).sum()
            overlap = (w*p*gt).sum()
            pred_sum = (w*p).sum()
            # All sampled foreground tiles absent from the renderer remain FN.
            l1_sum = (w*(p-gt).abs()).sum() + (total-(w*gt).sum()).clamp_min(0)
        dice = 1. - (2.*overlap+1.)/(pred_sum+total+1.+1e-6)
        l1 = l1_sum/self.denominator
        return dice,l1,args.lambda_volume_dice*dice + args.lambda_volume_l1*l1


def signed_volumes(vertices,cells):
    a,b,c,d = vertices[cells].unbind(1)
    return (torch.cross(b-a,c-a,dim=1)*(d-a)).sum(1)/6.


def volume_barrier(ratio, threshold):
    """IPC-style activation on relative volume, with C1 tangent continuation below 1% of threshold.

    L2 norm avoids dilution by healthy cells. This penalty alone cannot prevent
    a finite optimizer step from crossing zero.
    """
    eps = .01
    x = (ratio / threshold).clamp_max(1.)
    u = x.clamp_min(eps)
    energy = -(1.-u).square()*u.log()
    slope = 2.*(1.-eps)*math.log(eps) - (1.-eps)**2/eps
    return torch.linalg.vector_norm(energy + slope*(x-u))


def tail_lr(initial, final, iteration, total):
    """Hold for the first half, cosine decay on the remaining steps."""
    t = max(0., (iteration-total//2)/(total-total//2))
    return final + (initial-final)*.5*(1.+math.cos(math.pi*t))
