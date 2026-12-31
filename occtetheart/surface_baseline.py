"""Run the official GHDHeart/DOPH cardiac morphing solver on a shared voxel case.

DOPH's repository points to GHDHeart for mesh morphing; it does not publish
a separate mesh fitting optimizer. Only the input/coordinate adapter,
artifact recording, and common geometric evaluation live here.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import subprocess

import meshio
import numpy as np
import torch

from occtetheart.geometry import load_volume, foreground, grid_spacing, grid_origin
from occtetheart.visualize import surface
from occtetheart.volume_baseline import winding_mask, save_mask, write_obj

GHD_COMMIT = "f150dbd6fedbdedce656be2012f784870b41c2ce"
OFFICIAL_ITERATIONS = 500  # Demo/example.py
OFFICIAL_LR = .005
OFFICIAL_LOSSES = {"Loss_occupancy": 1., "Loss_Laplacian": .001, "Loss_thickness": .001}


def target_samples(gt, ref, scale):
    """Apply upstream Demo/example.py foreground-box negative selection."""
    # Synthetic cases are already in the same centered local frame as the
    # source mesh. Official normalized units are 0.01 per mm (4 mm = .04).
    shape = np.asarray(ref["size_xyz"])
    spacing = grid_spacing(ref, scale)
    origin = grid_origin(shape, spacing)
    xyz = np.moveaxis(np.indices(tuple(shape)), 0, -1)*spacing + origin
    mask = gt.transpose(2, 1, 0)
    positive = xyz[mask]
    negative = xyz[~mask]
    if not len(positive):
        raise ValueError("Empty target")
    lo, hi = positive.min(0)-.05, positive.max(0)+.05
    negative = negative[((negative > lo) & (negative < hi)).all(1)]
    if not len(negative):
        raise ValueError("No background inside the official foreground bounding box")
    return positive, negative


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--third-party-root",type=Path,required=True)
    p.add_argument("--method",choices=("ghd","doph"),default="ghd")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--iterations",type=int,default=OFFICIAL_ITERATIONS,
                   help="Official Demo/example.py default: 500")
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.method=="doph":
        p.error("DOPH has no independent official fitting optimizer; use --method ghd (the linked official morphing pipeline).")
    if a.iterations<1:
        p.error("Positive iteration count required")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev=torch.device(a.device)
    repo=a.third_party_root/"GHDHeart"
    if not (repo/"GHD/GHD_cardiac.py").is_file():
        p.error(f"Run scripts/setup_surface_baselines.sh first: {repo}")
    sha=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if sha != GHD_COMMIT:
        p.error(f"Expected pinned official GHDHeart revision {GHD_COMMIT}; got {sha}")
    sys.path.insert(0,str(repo.resolve()))
    from GHD import GHD_config
    from GHD.GHD_cardiac import GHD_Cardiac

    out=a.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    traj=out/"trajectory"
    traj.mkdir()
    case=a.case_dir.resolve()
    meta=json.loads((case/"demo.json").read_text())
    label=case/"target.nii.gz"
    ref=load_volume(label)
    gt=foreground(ref["array"],[meta["label_value"]])
    scale=float(meta["scale"])
    if not np.isclose(scale,.01,rtol=0,atol=1e-9):
        raise ValueError("Official GHD cardiac thickness and box margin need 0.01 coordinate units/mm")
    if meta.get("source_space","local")!="local":
        raise ValueError("Expected shared already aligned grid-local input")
    v,f=surface(meshio.read(case/"source_local.msh"))
    write_obj(out/"source_local.obj",v,f)
    write_obj(traj/"iter_000000.obj",v,f)
    pos,neg=target_samples(gt,ref,scale)
    pos=torch.as_tensor(pos,device=dev,dtype=torch.float32)
    neg=torch.as_tensor(neg,device=dev,dtype=torch.float32)
    cfg=GHD_config(base_shape_path=str(out/"source_local.obj"),
                   num_basis=36,mix_laplacian_tradeoff={"cotlap":1.,"dislap":.1,"stdlap":.1},
                   device=str(dev),if_nomalize=True,if_return_scipy=True)
    def sync():
        if dev.type=="cuda":
            torch.cuda.synchronize(dev)
    sync()
    start=time.perf_counter()
    model=GHD_Cardiac(cfg)
    sync()
    basis_sec=time.perf_counter()-start

    # The same source is supplied to each method. Synthetic cases do not
    # contain LV/RV/cavity anatomy for the 4-chamber initial frame.
    # Retain the upstream identity default and official rigid CPD operation.
    nreg=min(2000,len(pos))
    registration_indices=torch.as_tensor(np.random.choice(len(pos),nreg,replace=False),device=dev,dtype=torch.long)
    registration_points=pos[registration_indices]
    sync()
    start=time.perf_counter()
    model.global_registration(registration_points.detach().cpu().numpy())
    sync()
    registration_sec=time.perf_counter()-start
    with torch.no_grad():
        registered=model.rendering()
        rv=registered.verts_packed().cpu().numpy()
        rf=registered.faces_packed().cpu().numpy()
    write_obj(out/"registered.obj",rv,rf)

    # Use upstream function directly: sampling, weighted Dice, thickness,
    # Laplacian, AdamW, scheduler, deformation, and convergence recording.
    sync()
    start=time.perf_counter()
    convergence, losses=model.fitting2target(
        pos,neg,loss_dict=dict(OFFICIAL_LOSSES),lr_start=OFFICIAL_LR,
        num_iter=a.iterations,if_reset=True,if_fit_R=False,if_fit_s=True,if_fit_T=True,
        record_convergence=True,Distance_weighted=1.)
    sync()
    optimizer_sec=time.perf_counter()-start
    steps=list(range(0,min(1000,a.iterations),10))
    if len(losses)!=a.iterations or len(convergence)!=len(steps):
        raise RuntimeError("Unexpected upstream convergence record length")
    if not np.allclose(convergence[0].cpu().numpy(),rv,rtol=1e-5,atol=1e-6):
        raise RuntimeError("Registered state and official first recorded state differ")
    with torch.no_grad():
        final=model.rendering()
        fv=final.verts_packed().cpu().numpy()
        ff=final.faces_packed().cpu().numpy()
    if not np.isfinite(fv).all() or any(not np.isfinite(float(x)) for r in losses for x in r.values()):
        raise FloatingPointError("Official GHD fitting returned nonfinite mesh/loss")
    if not np.array_equal(f,ff):
        raise RuntimeError("Official GHD changed surface connectivity")

    # Native records represent the pre-step mesh at j=0,10,..., hence j
    # completed optimizer updates. Keep source frame 0 and record CPD result
    # separately, rather than mislabel the registered mesh as initial source.
    for step, state in zip(steps,convergence):
        if step:
            write_obj(traj/f"iter_{step:06d}.obj",state.cpu().numpy(),ff)
    write_obj(traj/f"iter_{a.iterations:06d}.obj",fv,ff)
    write_obj(out/"final.obj",fv,ff)
    with (out/"loss_history.jsonl").open("w") as stream:
        for j,loss in enumerate(losses,1):
            stream.write(json.dumps(dict(iteration=j,**{k:float(x) for k,x in loss.items()}))+"\n")
    # Same saved-geometry evaluator used for the comparison table and video.
    initial_mask=winding_mask(v,f,ref,scale,gt.shape,a.device)
    final_mesh=meshio.read(out/"final.obj")
    pred=winding_mask(final_mesh.points,final_mesh.get_cells_type("triangle"),ref,scale,gt.shape,a.device)
    save_mask(out/"gt_mask.nii.gz",gt,ref)
    save_mask(out/"pred_mask_final.nii.gz",pred,ref)
    dice=lambda x: 2*int((x & gt).sum())/max(1,int(x.sum()+gt.sum()))
    info=dict(method="GHDHeart / DOPH",backend="official-ghd-cardiac-fitting2target",
              upstream_commit=sha,protocol="official Demo/example.py fitting settings, shared aligned source instead of anatomical frame, CPD retained",
              label_nifti=str(label),label_value=meta["label_value"],target_rescale=scale,
              iterations=a.iterations,snapshot_every=10,lr=OFFICIAL_LR,num_basis=36,
              losses=OFFICIAL_LOSSES,num_positive_samples=2000,negative_positive_ratio=3,
              num_positive_candidates=len(pos),num_negative_candidates=len(neg),
              fit_rotation=False,fit_scale=True,fit_translation=True,distance_weighted=1.,
              basis_sec=basis_sec,registration_sec=registration_sec,registration_samples=nreg,
              optimizer_wall_time_sec=optimizer_sec,fit_wall_time_sec=basis_sec+registration_sec+optimizer_sec,
              initial_geometric_dice=dice(initial_mask),final_geometric_dice=dice(pred),
              output_type="surface_only",num_vertices=len(v),num_faces=len(f),
              trajectory="official pre-step convergence j=10,20,...,990 plus common source and final; registered.obj stores CPD state")
    (out/"training_summary.json").write_text(json.dumps(info,indent=2))
    print("[ok]",info,flush=True)


if __name__=="__main__":
    main()
