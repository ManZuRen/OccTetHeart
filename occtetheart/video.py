"""Render actual post-step meshes with independent occupancy and volume diagnostics."""
import argparse
import json
from pathlib import Path
import shutil

import meshio
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from occtetheart.geometry import load_volume, foreground, grid_spacing
from occtetheart.synthetic import rasterize_tets
from occtetheart.visualize import surface


def make_video(run, fps=12, winding_device=None, evaluation_label=None):
    run=Path(run)
    meta=json.loads((run/"training_summary.json").read_text())
    paths=sorted((run/"trajectory").glob("iter_*.msh"))
    is_surface = not paths
    if is_surface:
        paths=sorted((run/"trajectory").glob("iter_*.obj"))
    if len(paths)<2:
        raise ValueError("No optimization trajectory. Rerun fit with --snapshot-every 1.")
    if meta.get("observed_z") is not None and evaluation_label is None:
        raise ValueError("Sparse runs require explicit --evaluation-label for dense-truth video")
    gtpath=Path(evaluation_label) if evaluation_label is not None else run/"gt_mask.nii.gz"
    ref=load_volume(gtpath if gtpath.exists() else meta["label_nifti"])
    gt=foreground(ref["array"],[1 if gtpath.exists() else meta["label_value"]]).transpose(2,1,0)
    method = meta.get("method") or ("OccTetHeart " + meta["preset"] if meta.get("preset") else "OccTetHeart")
    scale=meta.get("target_rescale",.01)
    spacing=grid_spacing(ref,scale)
    center=(ref["size_xyz"]-1)/2
    xyz=(np.argwhere(gt)-center)*ref["spacing"]
    if not len(xyz):
        raise ValueError("Empty target")
    lo,hi=xyz.min(0),xyz.max(0)
    if len(xyz)>6000:
        xyz=xyz[np.random.default_rng(42).choice(len(xyz),6000,replace=False)]
    mid=np.rint(np.median(np.argwhere(gt),axis=0)).astype(int)
    axes=(2,1)
    gslices=[np.take(gt,mid[a],axis=a).T for a in axes]
    gcount=int(gt.sum())
    records=[]
    slices=[]
    initial_abs_volume=None
    # Analyze each saved state before rendering, so camera/axes do not move when the
    # mesh grows or collapses; use full trajectory bounds, not merely endpoints.
    for path in paths:
        mesh=meshio.read(path)
        cells=mesh.get_cells_type("tetra")
        pts=mesh.points
        lo=np.minimum(lo,(pts/scale).min(0))
        hi=np.maximum(hi,(pts/scale).max(0))
        if winding_device is not None:
            from occtetheart.volume_baseline import winding_mask
            sv, sf = (pts, mesh.get_cells_type("triangle")) if is_surface else surface(mesh)
            pred = winding_mask(sv, sf, ref, scale, gt.shape[::-1], winding_device).transpose(2,1,0)
        elif is_surface:
            with np.load(path.with_suffix(".npz")) as cached:
                pred=cached["mask"]
            if pred.shape!=gt.shape:
                raise ValueError("Surface snapshot mask shape mismatch")
        else:
            pred=rasterize_tets(pts,cells,ref["size_xyz"],spacing)
        tp=int((gt & pred).sum())
        pc=int(pred.sum())
        if is_surface:
            tr=pts[mesh.get_cells_type("triangle")]
            abs_volume=abs(float((tr[:,0]*np.cross(tr[:,1],tr[:,2])).sum()/6))
            signed=np.empty(0)
        else:
            signed=np.linalg.det(pts[cells[:,1:]]-pts[cells[:,0,None]])/6
            abs_volume=float(np.abs(signed).sum())
        if initial_abs_volume is None:
            initial_abs_volume=abs_volume
        if initial_abs_volume<=0:
            raise ValueError("Initial mesh has zero volume")
        records.append(dict(iteration=int(path.stem.split("_")[-1]),geometric_dice=2*tp/(gcount+pc),
                            pred_voxels=pc,gt_voxels=gcount,false_positive_voxels=pc-tp,false_negative_voxels=gcount-tp,
                            occupancy_volume_ratio=pc/gcount,tet_abs_volume_ratio=abs_volume/initial_abs_volume,
                            negative_tets=None if is_surface else int((signed<0).sum()),zero_tets=None if is_surface else int((signed==0).sum())))
        slices.append([np.take(pred,mid[a],axis=a).T.copy() for a in axes])
    (run/"trajectory_dice.json").write_text(json.dumps(records,indent=2))
    pad=max((hi-lo).max()*.08,.01)
    fig=plt.figure(figsize=(14,7),dpi=120,layout="constrained")
    grid=fig.add_gridspec(2,3,width_ratios=(1.45,1,1))
    ax=fig.add_subplot(grid[:,0],projection="3d")
    ax2=fig.add_subplot(grid[0,1])
    ax3=fig.add_subplot(grid[0,2])
    curve=fig.add_subplot(grid[1,1:])
    ratio_ax=curve.twinx()
    it=np.array([r["iteration"] for r in records])
    dice_vals=np.array([r["geometric_dice"] for r in records])
    occ_ratio=np.array([r["occupancy_volume_ratio"] for r in records])
    tet_ratio=np.array([r["tet_abs_volume_ratio"] for r in records])
    curve.plot(it,dice_vals,color="#168bba",alpha=.8,label="Geometric Dice")
    ratio_ax.plot(it,occ_ratio,color="#d88422",label="Occupied voxels / GT")
    ratio_ax.plot(it,tet_ratio,color="#8b5bb8",label=("Enclosed signed volume magnitude / initial" if is_surface else "Sum |tet volume| / initial"),linestyle="--")
    curve.set(xlim=(it[0],max(it[-1],it[0]+1)),ylim=(0,1.02),xlabel="Optimizer iteration",ylabel="Dice")
    ratio_ax.set_ylim(0,max(1.1,float(max(occ_ratio.max(),tet_ratio.max()))*1.06))
    ratio_ax.set_ylabel("Volume ratio")
    curve.grid(alpha=.2)
    curve.legend(loc="upper left",fontsize=8)
    ratio_ax.legend(loc="upper right",fontsize=8)
    marker=curve.axvline(it[0],color="#263849",lw=1)
    cursor,=curve.plot([it[0]],[dice_vals[0]],"o",color="#168bba")
    writer=FFMpegWriter(fps=fps,codec="libx264",extra_args=["-pix_fmt","yuv420p"]) if shutil.which("ffmpeg") else PillowWriter(fps=fps)
    video=run/("optimization.mp4" if shutil.which("ffmpeg") else "optimization.gif")
    with writer.saving(fig,str(video),120):
        for i,path in enumerate(paths):
            mesh=meshio.read(path)
            v,f=(mesh.points,mesh.get_cells_type("triangle")) if is_surface else surface(mesh)
            r=records[i]
            ax.clear()
            ax.scatter(*xyz.T,color="#e8a241",s=2,alpha=.14,depthshade=False)
            ax.add_collection3d(Poly3DCollection(v[f]/scale,facecolor="#278fc0",edgecolor="#184961",linewidth=.25,alpha=.42))
            ax.set(xlim=(lo[0]-pad,hi[0]+pad),ylim=(lo[1]-pad,hi[1]+pad),zlim=(lo[2]-pad,hi[2]+pad))
            ax.set_box_aspect(hi-lo+2*pad)
            ax.view_init(elev=25,azim=-55)
            ax.set_axis_off()
            ax.set_title("Deformed mesh + target voxel centers")
            for a,axis,name,g,p in zip((ax2,ax3),axes,("Axial","Coronal"),gslices,slices[i]):
                a.clear()
                rgb=np.zeros((*g.shape,3))+.06
                rgb[g & ~p]=[.94,.55,.14]
                rgb[p & ~g]=[.12,.60,.92]
                rgb[g & p]=[.31,.78,.51]
                dims=[j for j in range(3) if j!=axis]
                a.imshow(rgb,origin="lower",aspect=ref["spacing"][dims[1]]/ref["spacing"][dims[0]])
                a.set_title(f"{name} | orange FN / blue FP / green TP",fontsize=9)
                a.axis("off")
            marker.set_xdata([r["iteration"],r["iteration"]])
            cursor.set_data([r["iteration"]],[r["geometric_dice"]])
            fig.suptitle(
                f"{method} | Iteration {r['iteration']:04d} / {meta['iterations']}  |  Dice {r['geometric_dice']:.4f}  |  "
                f"FP {r['false_positive_voxels']}  FN {r['false_negative_voxels']}" + ("" if is_surface else f"  |  negative tets {r['negative_tets']}"),
                fontsize=14)
            for _ in range(fps if i in (0,len(paths)-1) else 1):
                writer.grab_frame()
    plt.close(fig)
    print(f"[ok] video={video} frames={len(paths)} geometric_dice={records[0]['geometric_dice']:.4f}->{records[-1]['geometric_dice']:.4f}")
    return video


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--fps",type=int,default=12)
    p.add_argument("--evaluation-label",type=Path,help="Explicit held-out binary evaluation volume; never used in training")
    p.add_argument("--winding-device", help="Use common exact winding evaluator for each frame (cpu or cuda).")
    a=p.parse_args()
    if a.fps<=0: p.error("--fps must be positive")
    make_video(a.run_dir,a.fps,a.winding_device,a.evaluation_label)
