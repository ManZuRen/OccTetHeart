"""Official DOPH approximate winding and GHDHeart core, adapted to the same NIfTI.
Training uses common full-grid Dice + L1 instead of the native cardiac protocol.
No ground-truth surface or correspondence is used for optimization.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import subprocess
import numpy as np
import meshio
import nibabel as nib
import torch
from occtetheart.geometry import load_volume, foreground, grid_spacing
from occtetheart.visualize import surface
from compute_msh_nii_geometric_dice import _solid_angle_sum_torch


def write_obj(path,v,f):
    with Path(path).open("w") as o:
        np.savetxt(o,v,fmt="v %.9g %.9g %.9g")
        np.savetxt(o,f+1,fmt="f %d %d %d")


@torch.no_grad()
def exact_mask(v,f,points,shape,chunk=2048):
    tri=v[f]
    result=[]
    for q in points.split(chunk):
        w=_solid_angle_sum_torch(q,tri,face_chunk_size=256)
        result.append((w.abs()/(4*np.pi)>=.5).cpu().numpy())
    return np.concatenate(result).reshape(shape)


def stats(pred,gt):
    tp=int((pred & gt).sum()); pc=int(pred.sum()); gc=int(gt.sum())
    return dict(geometric_dice=2*tp/max(1,pc+gc),pred_voxels=pc,gt_voxels=gc,
                false_positive_voxels=pc-tp,false_negative_voxels=gc-tp)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--third-party-root",type=Path,required=True)
    p.add_argument("--method",choices=("doph","ghd"),required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--iterations",type=int,default=300)
    p.add_argument("--snapshot-every",type=int,default=1)
    p.add_argument("--query-batch",type=int,default=2048)
    p.add_argument("--lr",type=float,default=.005)
    p.add_argument("--num-basis",type=int,default=36)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if min(a.iterations,a.snapshot_every,a.query_batch,a.num_basis)<=0 or a.lr<=0:
        p.error("Positive iteration, snapshot, chunk, basis and lr required")
    torch.manual_seed(a.seed)
    dev=torch.device(a.device)
    repo=a.third_party_root/("DOPH" if a.method=="doph" else "GHDHeart")
    if not (repo/"ops/mesh_geometry.py").is_file():
        p.error(f"Run scripts/setup_surface_baselines.sh first: {repo}")
    sys.path.insert(0,str(repo.resolve()))
    from pytorch3d.structures import Meshes
    from pytorch3d.transforms import axis_angle_to_matrix
    from ops import mesh_geometry as geom
    from pytorch3d.loss import mesh_laplacian_smoothing
    if a.method=="ghd":
        from GHD import GHD_config,GHDmesh
    out=a.output_dir
    out.mkdir(parents=True,exist_ok=False)
    trajectory=out/"trajectory";trajectory.mkdir()
    meta=json.loads((a.case_dir/"demo.json").read_text())
    scale=meta["scale"]
    label=a.case_dir/"target.nii.gz"
    ref=load_volume(label)
    gt=foreground(ref["array"],[meta["label_value"]]).transpose(2,1,0)
    shape=tuple(ref["size_xyz"])
    spacing=grid_spacing(ref,scale)
    v,f=surface(meshio.read(a.case_dir/"source_local.msh"))
    # One fixed isotropic coordinate change, shared by mesh and all query voxels.
    factor=1./max(float(np.abs(v).max()),1e-8)
    vn=v*factor
    ft=torch.tensor(f,device=dev,dtype=torch.long)
    base=torch.tensor(vn,device=dev,dtype=torch.float32)
    grid=(np.moveaxis(np.indices(shape),0,-1)-(np.array(shape)-1)/2)*spacing*factor
    pts=torch.as_tensor(grid.reshape(-1,3),device=dev,dtype=torch.float32)
    target=torch.as_tensor(gt.ravel().astype(np.float32),device=dev)
    write_obj(out/"source_normalized.obj",vn,f)
    if a.method=="ghd":
        cfg=GHD_config(base_shape_path=str((out/"source_normalized.obj").resolve()),
                       num_basis=min(a.num_basis,len(v)-1),device=str(dev),if_return_scipy=True)
        # eigensolver operates on the official mixed Laplacian.
        model=GHDmesh(cfg)
        params=[model.GHD_param,model.R,model.s,model.T]
        current=lambda: model.rendering()
        winding=geom.Winding_Occupancy
    else:
        displacement=torch.nn.Parameter(torch.zeros_like(base))
        rotation=torch.nn.Parameter(torch.zeros((1,3),device=dev))
        log_scale=torch.nn.Parameter(torch.zeros(1,device=dev))
        translation=torch.nn.Parameter(torch.zeros(3,device=dev))
        params=[displacement,rotation,log_scale,translation]
        def current():
            v=(base+displacement) @ axis_angle_to_matrix(rotation)[0].T * log_scale.exp()+translation
            return Meshes(verts=[v],faces=[ft])
        winding=geom.winding_occupancy
    optim=torch.optim.AdamW(params,lr=a.lr)
    scheduler=torch.optim.lr_scheduler.StepLR(optim,step_size=100,gamma=.8)
    records=[]; step_losses=[]; elapsed=0.0; snapshot_elapsed=0.0
    profile_steps=max(0,int(os.environ.get("OCC_PROFILE_STEPS","0")))
    def occ(mesh,q):
        # Actual upstream approximate winding, not the locally constant exact solid angle.
        return torch.sigmoid((winding(mesh,q)-.5)*10).reshape(-1)
    def snapshot(step):
        nonlocal snapshot_elapsed
        start=time.perf_counter()
        with torch.no_grad():
            mesh=current()
            vv=mesh.verts_packed()
            ff=mesh.faces_packed()
            mask=exact_mask(vv,ff,pts,shape,a.query_batch)
            rec=dict(iteration=step,**stats(mask,gt))
            records.append(rec)
            path=trajectory/f"iter_{step:06d}.obj"
            write_obj(path,vv.cpu().numpy()/factor,ff.cpu().numpy())
            np.savez_compressed(path.with_suffix(".npz"),mask=mask)
            print(f"[{a.method}] iteration={step} geometric_dice={rec['geometric_dice']:.6f}",flush=True)
            snapshot_elapsed+=time.perf_counter()-start
            return mask
    snapshot(0)
    gsum=target.sum()
    for step in range(1,a.iterations+1):
        if dev.type=="cuda": torch.cuda.synchronize()
        start=time.perf_counter()
        # Exact full-grid global Dice/L1 gradient in two passes, bounded memory.
        with torch.no_grad():
            mesh=current()
            pred=torch.cat([occ(mesh,q) for q in pts.split(a.query_batch)])
            numerator=2*(pred*target).sum()+1
            den=pred.sum()+gsum+1+1e-6
            loss_dice=1-numerator/den
            l1=(pred-target).abs().mean()
            dp=numerator/den.square()-2*target/den+.5*(pred-target).sign()/len(target)
        optim.zero_grad(set_to_none=True)
        for q,d in zip(pts.split(a.query_batch),dp.split(a.query_batch)):
            (occ(current(),q)*d).sum().backward()
        # Same modest surface Laplacian for the two surface variants; no tetra loss.
        smooth=.001*mesh_laplacian_smoothing(current(),method="uniform")
        smooth.backward()
        if any(x.grad is None or not torch.isfinite(x.grad).all() for x in params):
            raise FloatingPointError(f"Missing/nonfinite gradient at step {step}")
        optim.step();scheduler.step()
        if dev.type=="cuda": torch.cuda.synchronize()
        optimizer_time=time.perf_counter()-start
        elapsed+=optimizer_time
        step_losses.append(dict(iteration=step,soft_dice=float(1-loss_dice),l1=float(l1),surface_loss=float(smooth.detach())))
        before_snapshot=snapshot_elapsed
        if step==1 or step%a.snapshot_every==0 or step==a.iterations:
            mask=snapshot(step)
        if step<=profile_steps:
            print(f"[profile:{a.method}] iter={step} optimizer={1e3*optimizer_time:.1f}ms "
                  f"exact_eval_and_snapshot={1e3*(snapshot_elapsed-before_snapshot):.1f}ms "
                  f"voxels={len(target)} query_batches={(len(target)+a.query_batch-1)//a.query_batch}",flush=True)
    import shutil
    shutil.copyfile(trajectory/f"iter_{a.iterations:06d}.obj",out/"final.obj")
    nii=nib.Nifti1Image(mask.astype(np.uint8),ref["affine"]);nii.header.set_xyzt_units("mm");nib.save(nii,out/"pred_mask_final.nii.gz")
    gtnii=nib.Nifti1Image(gt.astype(np.uint8),ref["affine"]);gtnii.header.set_xyzt_units("mm");nib.save(gtnii,out/"gt_mask.nii.gz")
    info=dict(method=a.method,backend="official-upstream-kernel",upstream_commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip(),
              protocol="common full-grid Dice+0.5 L1, fixed normalization, modest surface Laplacian, no native cardiac thickness/CPD",
              label_nifti=str(label.resolve()),label_value=meta["label_value"],target_rescale=scale,
              iterations=a.iterations,snapshot_every=a.snapshot_every,lr=a.lr,optimizer_wall_time_sec=elapsed, snapshot_wall_time_sec=snapshot_elapsed,
              initial_geometric_dice=records[0]["geometric_dice"],final_geometric_dice=records[-1]["geometric_dice"],
              output_type="surface_only",num_vertices=len(v),num_faces=len(f))
    (out/"training_summary.json").write_text(json.dumps(info,indent=2))
    (out/"loss_history.jsonl").write_text("".join(json.dumps(r)+"\n" for r in step_losses))
    (out/"trajectory_dice.json").write_text(json.dumps(records,indent=2))
    print("[ok]",info,flush=True)


if __name__=="__main__":
    main()
