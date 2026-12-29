"""Render actual saved optimization snapshots; no interpolated vertices."""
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


def make_video(run, fps=12):
    run=Path(run)
    meta=json.loads((run/"training_summary.json").read_text())
    paths=sorted((run/"trajectory").glob("iter_*.msh"))
    if len(paths)<2:
        raise ValueError("No optimization trajectory. Rerun fit with --snapshot-every 5.")
    gtpath=run/"gt_mask.nii.gz"
    ref=load_volume(gtpath if gtpath.exists() else meta["label_nifti"])
    gt=foreground(ref["array"],[1 if gtpath.exists() else meta["label_value"]]).transpose(2,1,0)
    scale=meta.get("target_rescale",.01)
    spacing=grid_spacing(ref,scale)
    center=(ref["size_xyz"]-1)/2
    xyz=(np.argwhere(gt)-center)*ref["spacing"]
    if not len(xyz):
        raise ValueError("Empty target")
    if len(xyz)>6000:
        xyz=xyz[np.random.default_rng(42).choice(len(xyz),6000,replace=False)]
    first=meshio.read(paths[0])
    last=meshio.read(paths[-1])
    all_pts=np.concatenate([first.points/scale,last.points/scale,xyz],axis=0)
    lo,hi=all_pts.min(0),all_pts.max(0)
    mid=np.rint(np.median(np.argwhere(gt),axis=0)).astype(int)
    pad=max((hi-lo).max()*.08,.01)
    fig=plt.figure(figsize=(12,6),dpi=120,layout="constrained")
    ax=fig.add_subplot(1,2,1,projection="3d")
    ax2=fig.add_subplot(2,2,2)
    ax3=fig.add_subplot(2,2,4)
    writer=FFMpegWriter(fps=fps,codec="libx264",extra_args=["-pix_fmt","yuv420p"]) if shutil.which("ffmpeg") else PillowWriter(fps=fps)
    video=run/("optimization.mp4" if shutil.which("ffmpeg") else "optimization.gif")
    records=[]
    with writer.saving(fig,str(video),120):
        for i,path in enumerate(paths):
            mesh=meshio.read(path)
            cells=mesh.get_cells_type("tetra")
            pred=rasterize_tets(mesh.points,cells,ref["size_xyz"],spacing)
            dice=2*int((gt & pred).sum())/int(gt.sum()+pred.sum())
            iteration=int(path.stem.split("_")[-1])
            records.append(dict(iteration=iteration,geometric_dice=dice))
            v,f=surface(mesh)
            ax.clear()
            ax.scatter(*xyz.T,color="#e8a241",s=2,alpha=.14,depthshade=False)
            ax.add_collection3d(Poly3DCollection(v[f]/scale,facecolor="#278fc0",edgecolor="#184961",linewidth=.25,alpha=.42))
            ax.set(xlim=(lo[0]-pad,hi[0]+pad),ylim=(lo[1]-pad,hi[1]+pad),zlim=(lo[2]-pad,hi[2]+pad))
            ax.set_box_aspect(hi-lo+2*pad)
            ax.view_init(elev=25,azim=-55)
            ax.set_axis_off()
            ax.set_title("Deformed mesh + target voxel centers")
            for a,axis,name in ((ax2,2,"Axial"),(ax3,1,"Coronal")):
                a.clear()
                g,p=np.take(gt,mid[axis],axis).T,np.take(pred,mid[axis],axis).T
                rgb=np.zeros((*g.shape,3))+.06
                rgb[g & ~p]=[.94,.55,.14]
                rgb[p & ~g]=[.12,.60,.92]
                rgb[g & p]=[.31,.78,.51]
                dims=[j for j in range(3) if j!=axis]
                a.imshow(rgb,origin="lower",aspect=ref["spacing"][dims[1]]/ref["spacing"][dims[0]])
                a.set_title(f"{name}  |  target-only / prediction-only / overlap",fontsize=9)
                a.axis("off")
            fig.suptitle(f"Iteration {iteration:04d} / {meta['iterations']}  |  geometric Dice {dice:.4f}",fontsize=16)
            # Repeat endpoints only for readability, not interpolated states.
            for _ in range(fps if i in (0,len(paths)-1) else 1):
                writer.grab_frame()
    plt.close(fig)
    (run/"trajectory_dice.json").write_text(json.dumps(records,indent=2))
    print(f"[ok] video={video} frames={len(paths)} geometric_dice={records[0]['geometric_dice']:.4f}->{records[-1]['geometric_dice']:.4f}")
    return video


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--fps",type=int,default=12)
    a=p.parse_args()
    if a.fps<=0: p.error("--fps must be positive")
    make_video(a.run_dir,a.fps)
