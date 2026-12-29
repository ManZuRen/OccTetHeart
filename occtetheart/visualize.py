"""Export a fitting run as OBJ surfaces, occupied voxel PLY and headless PNG."""
import argparse
import json
from pathlib import Path

import meshio
import numpy as np
import nibabel as nib
from plyfile import PlyData, PlyElement
from occtetheart.scene_html import save_scene

from occtetheart.geometry import (
    SPACES, coordinate_transform, foreground, load_volume, transform_points,
)


def surface(mesh):
    """Extract only faces shared by one tet; orient away from its opposite vertex."""
    if any(b.type.startswith("tetra") and b.type != "tetra" for b in mesh.cells):
        raise ValueError("Only linear tetrahedra are supported")
    cells = mesh.get_cells_type("tetra")
    if not len(cells):
        raise ValueError("No tetrahedra found")
    pts = np.asarray(mesh.points[:, :3], dtype=float)
    if not np.isfinite(pts).all():
        raise ValueError("Nonfinite mesh points")
    faces = np.concatenate([cells[:, ids] for ids in ((1,2,3),(0,2,3),(0,1,3),(0,1,2))])
    opposite = cells.T.reshape(-1)
    keys = np.sort(faces, axis=1)
    _, first, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    if (counts > 2).any():
        raise ValueError("Nonmanifold tetrahedral faces")
    keep = first[counts == 1]
    faces, opposite = faces[keep], opposite[keep]
    tri = pts[faces]
    inward = (np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]) *
              (pts[opposite]-tri[:,0])).sum(axis=1) > 0
    faces[inward] = faces[inward][:, [0,2,1]]
    if not len(faces):
        raise ValueError("No boundary faces")
    ids, compact = np.unique(faces, return_inverse=True)
    return pts[ids], compact.reshape(-1,3)


def export_surface(path, points, faces, transform):
    points = transform_points(points, transform)
    if np.linalg.det(transform[:3,:3]) < 0:
        faces = faces[:, [0,2,1]]
    with path.open("w") as f:
        f.write("# Occtetheart exterior tetrahedron faces; coordinates in NIfTI RAS+ mm\n")
        np.savetxt(f, points, fmt="v %.9g %.9g %.9g")
        np.savetxt(f, faces+1, fmt="f %d %d %d")


def mask_points(mask, matrix):
    return transform_points(np.argwhere(mask), matrix)


def write_ply(path, points, color):
    verts = np.empty(len(points), dtype=[("x","f4"),("y","f4"),("z","f4"),
                                        ("red","u1"),("green","u1"),("blue","u1")])
    for j,key in enumerate(("x","y","z")):
        verts[key] = points[:,j]
    for j,key in enumerate(("red","green","blue")):
        verts[key] = color[j]
    PlyData([PlyElement.describe(verts, "vertex")], text=False).write(str(path))


def aligned_volume(path, reference):
    vol = load_volume(path)
    if not np.array_equal(vol["size_xyz"], reference["size_xyz"]) or not np.allclose(
            vol["affine"], reference["affine"], atol=1e-4, rtol=0):
        raise ValueError(f"Volume does not share reference voxel grid: {path}")
    return vol["array"].transpose(2,1,0)


def save_preview(path, init, final, pred, gt, ref, soft, max_points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(13, 9), layout="constrained")
    # Shared local millimeter axes, not the reflected world axes.
    spacing = ref["spacing"]
    center = (ref["size_xyz"]-1)/2
    def samples(mask):
        ids = np.argwhere(mask)
        if len(ids) > max_points:
            ids = ids[np.random.default_rng(0).choice(len(ids), max_points, replace=False)]
        return (ids-center)*spacing
    p_points, g_points = samples(pred), samples(gt)
    items = [final[0], g_points, p_points] + ([] if init is None else [init[0]])
    bbox = np.concatenate([p for p in items if len(p)], axis=0)
    low, high = bbox.min(0), bbox.max(0)
    pad = max((high-low).max()*.035, .01)
    def axes3(num, title):
        ax = fig.add_subplot(2,3,num,projection="3d")
        ax.set_title(title)
        ax.set(xlim=(low[0]-pad,high[0]+pad), ylim=(low[1]-pad,high[1]+pad),
               zlim=(low[2]-pad,high[2]+pad))
        ax.set_box_aspect(high-low+2*pad)
        ax.set_axis_off()
        ax.view_init(elev=22, azim=-60)
        return ax
    for n,mesh,title in ((1,init,"Initial mesh"),(2,final,"Final mesh")):
        ax = axes3(n,title if mesh is not None else "Initial mesh not saved")
        if mesh is not None:
            v, f = mesh
            # Bound only the preview complexity; OBJ retains all faces.
            if len(f) > 30000:
                f = f[np.linspace(0,len(f)-1,30000,dtype=int)]
            ax.add_collection3d(Poly3DCollection(v[f], facecolor="#6db5e4",
                                                edgecolor="#264e69", linewidth=.25, alpha=.85))
    ax = axes3(3,"Occupied voxel centers")
    for p,c,label in ((g_points,"#e6a03e","GT"),(p_points,"#208cc2","Prediction")):
        if len(p):
            ax.scatter(*p.T, s=2, alpha=.22, color=c, label=label)
    ax.legend(loc="upper right", fontsize=8)
    union = np.argwhere(gt|pred)
    mid = np.rint(np.median(union,axis=0)).astype(int) if len(union) else np.floor(center).astype(int)
    # Each mask slice uses one common grid. Gray fill is soft occupancy when available.
    for j,(axis,name) in enumerate(((2,"Axial"),(1,"Coronal"),(0,"Sagittal")),4):
        ax = fig.add_subplot(2,3,j)
        ix = mid[axis]
        take = lambda a: np.take(a,ix,axis=axis).T
        g,p = take(gt),take(pred)
        dims = [i for i in range(3) if i != axis]
        ax.imshow(take(soft) if soft is not None else p, origin="lower", cmap="gray",
                  vmin=0,vmax=1,aspect=spacing[dims[1]]/spacing[dims[0]])
        for a,c in ((g,"#ffad44"),(p,"#24baff")):
            if a.any() and not a.all():
                ax.contour(a,levels=[.5],colors=[c],linewidths=1.3,origin="lower",
                           extent=(-.5,a.shape[1]-.5,-.5,a.shape[0]-.5))
        ax.set_title(f"{name} | slice {ix}")
        ax.axis("off")
    den = int(pred.sum()+gt.sum())
    dice = 2*int((pred & gt).sum())/den if den else 1.
    fig.suptitle(f"Occupancy comparison | hard Dice = {dice:.4f}   •   Blue: prediction   Orange: target", fontsize=14)
    fig.savefig(path,dpi=160)
    plt.close(fig)
    return dice


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, help="Completed fit directory containing training_summary.json")
    p.add_argument("--mesh", type=Path, help="Final mesh override; or standalone input")
    p.add_argument("--initial-mesh",type=Path)
    p.add_argument("--mesh-space",choices=SPACES, default="local")
    p.add_argument("--gt-nifti",type=Path,help="Reference NIfTI override")
    p.add_argument("--label-value",type=int)
    p.add_argument("--physical-scale",type=float)
    p.add_argument("--pred-mask",type=Path,help="Saved prediction mask; default run/pred_mask_final.nii.gz")
    p.add_argument("--pred-occ",type=Path,help="Saved soft occupancy NIfTI, optional")
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--max-preview-points",type=int,default=15000)
    p.add_argument("--max-scene-points",type=int,default=200000,help="Maximum points per cloud in HTML; PLY retains all")
    a=p.parse_args()
    run=a.run_dir
    summary=json.loads((run/"training_summary.json").read_text()) if run and (run/"training_summary.json").exists() else {}
    mesh=a.mesh or (run/"tetra_final_soft_volume_rebase.msh" if run else None)
    init=a.initial_mesh or (run/"tetra_initial_local.msh" if run and (run/"tetra_initial_local.msh").exists() else None)
    gtpath=a.gt_nifti or (run/"gt_mask.nii.gz" if run and (run/"gt_mask.nii.gz").exists() else Path(summary["label_nifti"]) if summary.get("label_nifti") else None)
    label=a.label_value if a.label_value is not None else (1 if run and gtpath==run/"gt_mask.nii.gz" else summary.get("label_value",1))
    maskpath=a.pred_mask or (run/"pred_mask_final.nii.gz" if run else None)
    softpath=a.pred_occ or (run/"pred_occ_final.nii.gz" if run and (run/"pred_occ_final.nii.gz").exists() else None)
    out=a.output_dir or (run/"visualization" if run else None)
    scale=a.physical_scale if a.physical_scale is not None else summary.get("target_rescale",.01)
    if not all(x is not None and x.is_file() for x in (mesh,gtpath,maskpath)) or out is None:
        p.error("Need final mesh, reference NIfTI, predicted mask and output directory. If fit did not save volumes, use render --render-full-volume first.")
    if a.max_preview_points<=0 or a.max_scene_points<=0:
        p.error("--max-preview-points must be positive")
    ref=load_volume(gtpath)
    gt=foreground(ref["array"],[label]).transpose(2,1,0)
    mask=aligned_volume(maskpath,ref)
    if not np.all((mask==0)|(mask==1)):
        raise ValueError("Expected a binary 0/1 prediction mask; use --pred-occ for soft occupancy")
    pred=mask>0
    soft=aligned_volume(softpath,ref) if softpath else None
    surf=surface(meshio.read(mesh))
    transform=coordinate_transform(ref,a.mesh_space,"world-mm",scale)
    local_mm=coordinate_transform(ref,a.mesh_space,"local",scale)
    local_mm[:3,:]/=scale
    final=(transform_points(surf[0],local_mm),surf[1])
    initial=None
    init_surf=None
    if init:
        init_surf=surface(meshio.read(init))
        initial=(transform_points(init_surf[0],local_mm),init_surf[1])
    out.mkdir(parents=True,exist_ok=True)
    export_surface(out/"final.obj",*surf,transform)
    if init_surf:
        export_surface(out/"initial.obj",*init_surf,transform)
    write_ply(out/"pred_occupied.ply",mask_points(pred,ref["affine"]),(32,140,194))
    write_ply(out/"gt_occupied.ply",mask_points(gt,ref["affine"]),(230,160,62))
    for name,value in (("pred_mask.nii.gz",pred),("gt_mask.nii.gz",gt)):
        nii=nib.Nifti1Image(value.astype(np.uint8),ref["affine"])
        nii.header.set_xyzt_units("mm")
        nib.save(nii,out/name)
    if soft is not None:
        nii=nib.Nifti1Image(soft.astype(np.float32),ref["affine"])
        nii.header.set_xyzt_units("mm")
        nib.save(nii,out/"pred_occ.nii.gz")
    local_from_voxel=coordinate_transform(ref,"voxel","local",scale)
    local_from_voxel[:3,:]/=scale
    save_scene(out/"scene.html",initial,final,mask_points(pred,local_from_voxel),
               mask_points(gt,local_from_voxel),a.max_scene_points)
    dice=save_preview(out/"comparison.png",initial,final,pred,gt,ref,soft,a.max_preview_points)
    (out/"visualization.json").write_text(json.dumps(dict(mesh=str(mesh),mesh_space=a.mesh_space,
        coordinates="NIfTI RAS+ mm for OBJ and PLY",pred_mask=str(maskpath),gt_nifti=str(gtpath),
        pred_voxels=int(pred.sum()),gt_voxels=int(gt.sum()),hard_dice=dice),indent=2))
    print(f"[ok] visualization={out} hard_dice={dice:.6f}")


if __name__=="__main__":
    main()
