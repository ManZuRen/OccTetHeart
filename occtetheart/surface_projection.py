"""Closest-triangle, point-to-plane supervision from a binary voxel mask."""
import numpy as np
from scipy.spatial import cKDTree
import torch


def phase_flags(iteration, only_steps, until, weight):
    return weight > 0 and iteration <= until, not (weight > 0 and iteration <= only_steps)


class SurfaceProjector:
    def __init__(self, vertices, faces, voxel_spacing, chunk_size=128):
        tri = np.asarray(vertices, dtype=np.float64)[faces]
        normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        keep = lengths > 0
        self.tri = tri[keep]
        if not len(self.tri):
            raise ValueError("No nondegenerate target triangles")
        self.normals = normals[keep] / lengths[keep, None]
        centroids = self.tri.mean(axis=1)
        self.tree = cKDTree(centroids)
        self.radius = np.linalg.norm(self.tri-centroids[:, None], axis=2).max()
        self.spacing = float(np.mean(voxel_spacing))
        self.chunk_size = chunk_size
        if not np.isfinite(self.spacing) or self.spacing <= 0:
            raise ValueError("Invalid voxel spacing")

    @classmethod
    def from_mask(cls, mask, volume, scale, spacing):
        from occtetheart.volume_baseline import mask_surface
        try:
            v, f = mask_surface(mask, volume, scale)
        except ModuleNotFoundError as exc:
            if exc.name == "skimage":
                raise RuntimeError("Projection requires scikit-image==0.25.2 (already installed by setup_volume_baseline.sh)") from exc
            raise
        return cls(v, f, spacing)

    def _closest_pairs(self, points, ids):
        tri = self.tri[ids]
        n = self.normals[ids]
        # Orthogonal projection onto the plane; use the triangle only when
        # inside all three oriented edges. Otherwise project onto each edge.
        plane = points - np.sum((points-tri[:, 0])*n, axis=1)[:, None]*n
        b = np.roll(tri, -1, axis=1)
        edge = b-tri
        inside = (np.einsum("mki,mi->mk", np.cross(edge, plane[:, None]-tri), n) >= 0).all(axis=1)
        edge_t = np.clip(np.sum((points[:, None]-tri)*edge, axis=2) /
                         np.sum(edge*edge, axis=2), 0, 1)
        edge_q = tri + edge_t[:, :, None]*edge
        edge_d2 = np.sum((edge_q-points[:, None])**2, axis=2)
        q = edge_q[np.arange(len(ids)), edge_d2.argmin(axis=1)]
        q[inside] = plane[inside]
        return q

    def nearest(self, points):
        points = np.asarray(points, dtype=np.float64)
        closest = np.empty_like(points)
        normals = np.empty_like(points)
        for start in range(0, len(points), self.chunk_size):
            p = points[start:start+self.chunk_size]
            d, _ = self.tree.query(p)
            # The nearest centroid is itself on its triangle. Therefore a
            # triangle farther than d + its maximum radius cannot be closest.
            candidates = self.tree.query_ball_point(p, d+self.radius+1e-12)
            ids = np.concatenate(candidates).astype(np.int64)
            owners = np.repeat(np.arange(len(p)), [len(c) for c in candidates])
            q = self._closest_pairs(p[owners], ids)
            d2 = np.sum((q-p[owners])**2, axis=1)
            order = np.lexsort((ids, d2, owners))
            best = order[np.r_[True, owners[order][1:] != owners[order][:-1]]]
            closest[start:start+len(p)] = q[best]
            normals[start:start+len(p)] = self.normals[ids[best]]
        return closest, normals

    def planes(self, centers):
        q, n = self.nearest(centers.cpu().numpy())
        return (torch.as_tensor(q, device=centers.device, dtype=centers.dtype),
                torch.as_tensor(n, device=centers.device, dtype=centers.dtype))

    def loss(self, vertices, boundary_faces):
        # Fixed correspondences per optimizer step, but differentiable source
        # vertices. Each source face shares the target tangent plane.
        xyz = vertices[boundary_faces]
        if not len(xyz):
            raise ValueError("No source boundary faces")
        q, n = self.planes(xyz.detach().mean(dim=1))
        return (((xyz-q[:, None])*n[:, None]).sum(dim=-1)/self.spacing).square().mean()
