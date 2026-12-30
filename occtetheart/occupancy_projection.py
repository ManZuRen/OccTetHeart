"""Directed occupancy-profile traction; no target surface or nearest-triangle query."""
import numpy as np
import torch
import torch.nn.functional as F


def oriented_boundary_faces(vertices, cells):
    """Extract oriented source face indices once from initial positive tets."""
    c = np.asarray(cells, dtype=np.int64)
    v = np.asarray(vertices)
    faces = np.concatenate([c[:, ids] for ids in ((1,2,3),(0,2,3),(0,1,3),(0,1,2))])
    opposite = c.T.reshape(-1)
    _, first, counts = np.unique(np.sort(faces,axis=1),axis=0,return_index=True,return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Nonmanifold source faces")
    keep = first[counts == 1]
    faces, opposite = faces[keep], opposite[keep]
    tri = v[faces]
    inward = (np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*(v[opposite]-tri[:,0])).sum(1)>0
    faces[inward] = faces[inward][:,[0,2,1]]
    if not len(faces):
        raise ValueError("No boundary faces")
    return faces


def _nearest_fall(profile, offsets, reference):
    a,b = profile[:,:-1],profile[:,1:]
    falling = (a>=.5)&(b<.5)
    crossing = offsets[:-1]+((a-.5)/(a-b).clamp_min(1e-8)).clamp(0,1)*(offsets[1:]-offsets[:-1])
    cost = (crossing-reference[:,None]).abs().masked_fill(~falling,float("inf"))
    ix = cost.argmin(dim=1,keepdim=True)
    return crossing.gather(1,ix).squeeze(1),falling.any(dim=1)


@torch.no_grad()
def profile_displacement(pred, target, offsets, near=1., far=3., source_tolerance=2.):
    """Estimate normal motion in directional voxel units from paired profiles.

    Find descending 0.5 crossings (same directed boundary, not nearest
    arbitrary sheet). Integrate soft occupancy residual between and around
    these crossings. Reject ambiguous profiles containing a rising crossing
    in that window, missing crossings, or a disagreeing residual direction.
    """
    p, p_ok = _nearest_fall(pred,offsets,torch.zeros_like(pred[:,0]))
    g, g_ok = _nearest_fall(target,offsets,p)
    shift = g-p
    valid = p_ok & g_ok & (p.abs()<=source_tolerance)
    lo = torch.minimum(p,g)-.5
    hi = torch.maximum(p,g)+.5
    a,b = offsets[:-1],offsets[1:]
    # Integrate linearly interpolated residual on clipped intervals, not a
    # sample-count approximation. The clipping also handles ray endpoints.
    left = torch.maximum(a,lo[:,None])
    right = torch.minimum(b,hi[:,None])
    length = (right-left).clamp_min(0)
    r = target-pred
    slope = (r[:,1:]-r[:,:-1])/(b-a)
    lval = r[:,:-1]+slope*(left-a)
    rval = r[:,:-1]+slope*(right-a)
    delta = (.5*(lval+rval)*length).sum(1)
    rising = ((pred[:,:-1]<.5)&(pred[:,1:]>=.5)) | ((target[:,:-1]<.5)&(target[:,1:]>=.5))
    ambiguous = (rising & (length>0)).any(1)
    valid &= ~ambiguous & (delta*shift>0) & torch.isfinite(delta)
    # The local residual determines magnitude; cap by observed crossing
    # separation so soft-occupancy bias cannot overshoot the directed match.
    delta = delta.sign()*torch.minimum(delta.abs(),shift.abs())
    t = ((shift.abs()-near)/(far-near)).clamp(0,1)
    weight = t.square()*(3-2*t)*valid
    return torch.where(valid,delta,torch.zeros_like(delta)),weight,valid


class OccupancyProjector:
    def __init__(self, faces, radius=5., samples=21, near=1., far=3.):
        if not (0<=near<far<=radius) or samples<3 or samples%2!=1:
            raise ValueError("Require 0 <= near < far <= radius and odd samples >= 3")
        self.faces = faces
        self.radius = radius
        self.samples = samples
        self.near = near
        self.far = far

    @staticmethod
    def _sample(volume, grid):
        # volume shape (1,Z,Y,X); grid shape (1,F,S,1,3), xyz coordinates.
        return F.grid_sample(volume.detach().unsqueeze(1),grid,
                             mode="bilinear",padding_mode="zeros",align_corners=True)[0,0,:,:,0]

    def loss(self, vertices, pred, target, spacing, origin):
        xyz = vertices[self.faces]
        centers = xyz.mean(1)
        with torch.no_grad():
            cross = torch.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0],dim=1)
            area2 = cross.norm(dim=1)
            normal = cross/area2[:,None].clamp_min(1e-12)
            directional_spacing = ((normal/spacing).square().sum(1)).clamp_min(1e-12).rsqrt()
            offsets = torch.linspace(-self.radius,self.radius,self.samples,
                                     device=vertices.device,dtype=vertices.dtype)
            query = centers.detach()[:,None]+normal[:,None]*directional_spacing[:,None,None]*offsets[None,:,None]
            size = torch.tensor(pred.shape[-3:][::-1],device=vertices.device,dtype=vertices.dtype)
            grid = (2*(query-origin)/spacing/(size-1).clamp_min(1)-1)[None,:,:,None]
            p = self._sample(pred,grid)
            g = self._sample(target,grid)
            delta,weight,valid = profile_displacement(p,g,offsets,self.near,self.far)
            weight = weight*(area2>1e-12)
            area_weight = area2/area2.sum().clamp_min(1e-12)
            stats = dict(projection_matched_fraction=valid.float().mean(),
                         projection_active_fraction=(weight>0).float().mean(),
                         projection_mean_abs_delta=(delta.abs()*area_weight).sum())
        # Fixed local target displacement; gradients only through source
        # centers/NVP. No extra occupancy backward or target-grid gradients.
        movement = ((centers-centers.detach())*normal).sum(1)/directional_spacing
        loss = (area_weight*weight*(movement-delta).square()).sum()
        return loss,stats
