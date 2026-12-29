"""Coordinate contract shared by registration, fitting and evaluation.

NIfTI voxel indices are xyz; arrays passed to the renderer are zyx.
All fitting geometry uses centered image axes with a single mm-to-model scale.
"""
from pathlib import Path
import numpy as np
import nibabel as nib
import meshio

SPACES = ("local", "world-mm", "voxel", "image-mm", "centered-direction")


def load_volume(path):
    image = nib.load(str(path))
    data = image.get_fdata(dtype=np.float32)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError(f"Expected finite 3D label or singleton time axis: {path}, {data.shape}")
    units = image.header.get_xyzt_units()[0]
    if units not in ("mm", "unknown"):
        raise ValueError(f"NIfTI spatial units must be mm (or unspecified, assumed mm), got {units}")
    affine = np.asarray(image.affine, dtype=np.float64)
    basis = affine[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    if not np.isfinite(affine).all() or np.any(spacing <= 0):
        raise ValueError("Invalid NIfTI affine/spacing")
    direction = basis / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4, rtol=0):
        raise ValueError("Sheared NIfTI affine is unsupported; resample to an orthogonal grid first")
    size = np.asarray(data.shape, dtype=np.int32)
    return dict(image=image, array=np.transpose(data, (2, 1, 0)), spacing=spacing,
                direction=direction, inv_direction=np.linalg.inv(direction),
                origin=affine[:3, 3], size_xyz=size, affine=affine)


def foreground(data, labels):
    labels = list(labels)
    if not labels:
        raise ValueError("At least one foreground label is required")
    mask = np.zeros(data.shape, dtype=bool)
    for label in labels:
        mask |= data > 0 if float(label) < 0 else data == float(label)
    return mask


def grid_spacing(volume, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Coordinate scale must be finite and positive")
    return np.asarray(volume["spacing"]) * scale


def grid_origin(size_xyz, spacing_xyz):
    return -0.5 * (np.asarray(size_xyz, dtype=float) - 1) * np.asarray(spacing_xyz)


def space_to_local(volume, space, scale):
    """Return a homogeneous transform for column vectors, source -> local."""
    s = grid_spacing(volume, scale)
    center = (np.asarray(volume["size_xyz"]) - 1) / 2
    mat = np.eye(4)
    if space == "local":
        return mat
    if space == "centered-direction":
        mat[:3, :3] = volume["inv_direction"]
        return mat
    if space == "voxel":
        mat[:3, :3] = np.diag(s)
        mat[:3, 3] = -center * s
        return mat
    if space == "image-mm":
        mat[:3, :3] *= scale
        mat[:3, 3] = -center * s
        return mat
    if space == "world-mm":
        return space_to_local(volume, "voxel", scale) @ np.linalg.inv(volume["affine"])
    raise ValueError(f"Unknown mesh space: {space}")


def coordinate_transform(volume, source, target, scale):
    return np.linalg.solve(space_to_local(volume, target, scale),
                           space_to_local(volume, source, scale))


def transform_points(points, matrix):
    points = np.asarray(points)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def transform_cells(cells, matrix):
    cells = np.asarray(cells).copy()
    if np.linalg.det(matrix[:3, :3]) < 0:
        cells[:, [0, 1]] = cells[:, [1, 0]]
    return cells


def transformed_mesh(mesh, matrix):
    if any(b.type.startswith("tetra") and b.type != "tetra" for b in mesh.cells):
        raise ValueError("Only linear tetrahedra are supported")
    if not any(b.type == "tetra" and len(b.data) for b in mesh.cells):
        raise ValueError("No tetrahedra found")
    if not np.isfinite(mesh.points).all():
        raise ValueError("Non-finite mesh vertices")
    blocks = []
    for block in mesh.cells:
        if np.linalg.det(matrix[:3, :3]) < 0 and block.type not in ("tetra", "triangle", "line", "vertex"):
            raise ValueError(f"Reflection of unsupported cell type: {block.type}")
        cells = transform_cells(block.data, matrix) if block.type in ("tetra", "triangle") else block.data.copy()
        blocks.append((block.type, cells))
    return meshio.Mesh(transform_points(mesh.points[:, :3], matrix), blocks,
                       point_data=mesh.point_data, cell_data=mesh.cell_data, field_data=mesh.field_data)


def write_mesh(path, mesh):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(path, mesh, file_format="gmsh22", binary=True)


def coordinate_metadata(volume, scale):
    return dict(scale=float(scale), size_xyz=volume["size_xyz"].tolist(),
                spacing_mm_xyz=volume["spacing"].tolist(), affine=volume["affine"].tolist(),
                local_origin_xyz=grid_origin(volume["size_xyz"], grid_spacing(volume, scale)).tolist(),
                local_to_world_mm=coordinate_transform(volume, "local", "world-mm", scale).tolist())


def tetra_with_geometry(source_mesh, points, cells):
    """Carry per-tet/point data through fixed-connectivity fitting (no remeshing)."""
    indices = [i for i, block in enumerate(source_mesh.cells) if block.type == "tetra"]
    if sum(len(source_mesh.cells[i].data) for i in indices) != len(cells) or len(source_mesh.points) != len(points):
        raise ValueError("Cannot preserve metadata after topology changed")
    data = {key: [np.concatenate([blocks[i] for i in indices], axis=0)]
            for key, blocks in source_mesh.cell_data.items()}
    return meshio.Mesh(points, [("tetra", cells)], point_data=source_mesh.point_data,
                       cell_data=data, field_data=source_mesh.field_data)
