"""Controlled no-rebase occupancy speed and sparse observation studies.

Only training labels/observed planes enter the solver; dense synthetic truth
is held back for geometric evaluation. Every run uses the same seed and losses
except the one indicated by the arm.
"""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from occtetheart.benchmark_fourway import commands, OCC_STEPS, DEFAULT_GHD_STEPS
from occtetheart.benchmark_vvf_refine import run_command, checked_mesh, FINAL
from occtetheart.synthetic import BENCHMARK_CASES

# name: (tile zyx, projection weight, sample fraction, slice stride)
ARMS = {
    "tile8": ((8,8,8), .1, 1., 1),
    "tile6": ((6,6,6), .1, 1., 1),
    "tile4": ((4,4,4), .1, 1., 1),
    "proj02": ((6,6,6), .2, 1., 1),
    "proj04": ((6,6,6), .4, 1., 1),
    "sample50": ((6,6,6), .1, .5, 1),
    "sample25": ((6,6,6), .1, .25, 1),
    "dense_occ": ((1,6,6), 0., 1., 1),
    "sparse3": ((1,6,6), 0., 1., 3),
    "sparse5": ((1,6,6), 0., 1., 5),
}
GROUPS = {
    "dense": ("tile8","tile6","tile4","proj02","proj04","sample50","sample25"),
    "sparse": ("dense_occ","sparse3","sparse5"),
}
GROUPS["all"] = GROUPS["dense"] + GROUPS["sparse"]


def slice_indices(n, stride):
    if stride < 1 or n < 1:
        raise ValueError("Invalid slice grid")
    return list(range(min(stride//2,n-1),n,stride))


def build_command(case, run, meta, arm, snapshot, label, observed):
    tile, projection, fraction, stride = ARMS[arm]
    cmd = commands(case,run.parent,meta,snapshot,DEFAULT_GHD_STEPS,
                   Path("."),sys.executable,8,"cuda:0")["occtetheart"]
    def replace(flag,value):
        cmd[cmd.index(flag)+1] = str(value)
    replace("--model-path",run)
    replace("--label-nifti",label)
    i=cmd.index("--block-size")
    cmd[i+1:i+4] = list(map(str,tile))
    replace("--projection-weight",projection)
    if projection==0:
        replace("--projection-backend","cpu")
    cmd += ["--block-sample-fraction",str(fraction)]
    if stride>1:
        cmd += ["--observed-z",*map(str,observed)]
    return cmd


def mask_dice(pred,gt,mask):
    p,g = pred[mask],gt[mask]
    denom=int(p.sum()+g.sum())
    return None if denom==0 else 2*int((p&g).sum())/denom


def write_csv(path,rows):
    if rows:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    elif path.exists():
        path.unlink()


def main():
    from occtetheart.demo import make_demo
    from occtetheart.geometry import load_volume,foreground
    from occtetheart.volume_baseline import evaluate,tets_of,write_obj,save_mask
    from occtetheart.visualize import surface
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--group",choices=GROUPS,default="all")
    p.add_argument("--arms",nargs="+",choices=ARMS)
    p.add_argument("--cases",nargs="+",choices=BENCHMARK_CASES,default=list(BENCHMARK_CASES))
    p.add_argument("--cases-root",type=Path,help="Reuse identical initial mesh and dense evaluation masks")
    p.add_argument("--snapshot-every",type=int,default=10)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--videos",action="store_true",help="Encode actual trajectory videos using dense evaluation truth after fitting")
    a=p.parse_args()
    arms=a.arms or GROUPS[a.group]
    if len(set(arms))!=len(arms) or len(set(a.cases))!=len(a.cases) or a.snapshot_every<1:
        p.error("Invalid duplicate cases/arms or snapshot interval")
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=a.resume)
    case_root=a.cases_root.resolve() if a.cases_root else out/"cases"
    protocol=dict(version="efficiency-sparse-v1",arms=list(arms),cases=a.cases,case_root=str(case_root),
                  snapshot=a.snapshot_every,device=a.device,seed=42,iterations=OCC_STEPS,videos=a.videos,
                  configurations={n:list(ARMS[n]) for n in arms})
    # JSON round trip normalizes tuples.
    protocol=json.loads(json.dumps(protocol))
    pp=out/"protocol.json"
    if a.resume:
        if json.loads(pp.read_text())!=protocol: p.error("Resume requires the identical protocol")
    else: pp.write_text(json.dumps(protocol,indent=2))
    results,curves,failures=[],[],[]
    print("[output]",out,flush=True)
    for name in a.cases:
        case=case_root/name
        if not case.exists() and a.cases_root is None:
            make_demo(case,name)
        meta=json.loads((case/"demo.json").read_text())
        original=checked_mesh(case/"source_local.msh")
        ref=load_volume(case/"target.nii.gz")
        gt=foreground(ref["array"],[meta["label_value"]])
        if meta.get("source_space","local")!="local":
            raise ValueError("Expected prealigned local mesh")
        case_out=out/"runs"/name
        case_out.mkdir(parents=True,exist_ok=True)
        for arm in arms:
            tile,w,fraction,stride=ARMS[arm]
            run=case_out/arm
            try:
                observed=slice_indices(gt.shape[0],stride)
                valid=np.zeros_like(gt,dtype=bool);valid[observed]=True
                label=case/"target.nii.gz"
                if stride>1:
                    # Separate disk file contains only acquired planes, not hidden truth.
                    label=case_out/f"observed_stride{stride}.nii.gz"
                    save_mask(label,gt & valid,ref)
                cmd=build_command(case,run,meta,arm,a.snapshot_every,label,observed)
                record=case_out/f"{arm}.done.json"
                if record.exists():
                    saved=json.loads(record.read_text())
                    results.append(saved["result"]);curves.extend(saved["curve"])
                    continue
                if run.exists():
                    # Preserve partial attempts; never silently overwrite.
                    from datetime import datetime
                    run.rename(case_out/f"{arm}.partial_{datetime.now():%Y%m%d_%H%M%S_%f}")
                (case_out/f"{arm}.command.json").write_text(json.dumps(cmd,indent=2))
                process=run_command(cmd,case_out/f"{arm}.log")
                s=json.loads((run/"training_summary.json").read_text())
                if (s["iterations"]!=OCC_STEPS or s["rebase_count"]!=0 or s["optimize_global_transform"]
                    or s["optimizer_groups"]!=["inn_network"] or s["reference_trainable"]
                    or s["deformation_code_trainable"] or s["block_size_zyx"]!=list(tile)
                    or s["occupancy_backend"]!="cuda_fused" or s["projection_weight"]!=w
                    or s["block_sample_fraction"]!=fraction
                    or s["observed_z"]!=(observed if stride>1 else None)):
                    raise RuntimeError("Unexpected training configuration")
                hist={r["iteration"]:r for r in map(json.loads,(run/"loss_history.jsonl").read_text().splitlines())}
                if len(hist)!=OCC_STEPS+1: raise RuntimeError("Incomplete training history")
                checked_mesh(run/"tetra_initial_local.msh",original,same_points=True)
                final=checked_mesh(run/FINAL,original)
                write_obj(run/"final.obj",*surface(final))
                pred,g=evaluate(final.points,tets_of(final),ref,meta["scale"],gt,a.device)
                save_mask(run/"pred_mask_geometric.nii.gz",pred,ref)
                (run/"geometric.json").write_text(json.dumps(g,indent=2))
                curve=[]
                for path in sorted((run/"trajectory").glob("iter_*.msh")):
                    step=int(path.stem.split("_")[-1])
                    mesh=checked_mesh(path,original)
                    pred_step,m=evaluate(mesh.points,tets_of(mesh),ref,meta["scale"],gt,a.device)
                    curve.append(dict(case=name,arm=arm,iteration=step,
                       elapsed_sec=hist[step].get("elapsed_sec",0 if step==0 else None),
                       winding_dice=m["geometric_dice"],observed_dice=mask_dice(pred_step,gt,valid),
                       unobserved_dice=mask_dice(pred_step,gt,~valid),
                       RR05=m["radius_ratio_p05"],MR05=m["mean_ratio_p05"],neg=m["negative_signed_volume_count"]))
                if not curve or curve[-1]["iteration"]!=OCC_STEPS or abs(curve[-1]["winding_dice"]-g["geometric_dice"])>1e-6:
                    raise RuntimeError("Missing final trajectory state or evaluation mismatch")
                stats=list(hist.values())[1:]
                profile=s.get("sampled_phase_ms",{})
                first=lambda q: next((r["iteration"] for r in curve if r["winding_dice"]>=q),None)
                result=dict(case=name,arm=arm,block_zyx="x".join(map(str,tile)),projection_weight=w,
                    block_fraction=fraction,slice_stride=stride,observed_slices=len(observed),
                    winding_dice=g["geometric_dice"],observed_dice=mask_dice(pred,gt,valid),
                    unobserved_dice=mask_dice(pred,gt,~valid),RR05=g["radius_ratio_p05"],MR05=g["mean_ratio_p05"],
                    RR_lt_02=g["radius_ratio_lt_0p2_count"],neg=g["negative_signed_volume_count"],zero=g["zero_signed_volume_count"],
                    step_dice90=first(.90),step_dice95=first(.95),
                    optimizer_sec=s["iterations_sec"],process_sec=process,ms_step=s["ms_per_step"],
                    it_s=1000/s["ms_per_step"],M_pair_vox=mean(r["pair_voxels"] for r in stats)/1e6,
                    occupancy_ms=profile.get("occupancy"),projection_ms=profile.get("projection"),
                    backward_ms=profile.get("backward"),peak_MB=s["peak_cuda_memory_allocated_mb"],run=str(run))
                if a.videos:
                    run_command([sys.executable,"-m","occtetheart","video","--run-dir",str(run),
                                 "--winding-device",a.device,"--evaluation-label",str(case/"target.nii.gz")],
                                case_out/f"{arm}_video.log")
                temp=record.with_suffix(".partial")
                temp.write_text(json.dumps(dict(result=result,curve=curve),indent=2))
                temp.replace(record)
                results.append(result);curves.extend(curve)
                print(f"[result] {name}/{arm} Dice={result['winding_dice']:.5f} it/s={result['it_s']:.2f}",flush=True)
            except Exception as exc:
                failures.append(dict(case=name,arm=arm,error=str(exc)))
                print(f"[failed] {name}/{arm}: {exc}",flush=True)
            write_csv(out/"summary.csv",results);write_csv(out/"trajectory.csv",curves);write_csv(out/"failures.csv",failures)
    aggregate=[]
    for arm in arms:
        rr=[r for r in results if r["arm"]==arm]
        if rr:
            aggregate.append(dict(arm=arm,complete_cases=len(rr),expected_cases=len(a.cases),
               **{f"mean_{k}":mean(r[k] for r in rr) for k in ("winding_dice","RR05","MR05","optimizer_sec","it_s","M_pair_vox")},
               invalid_cases=sum(bool(r["neg"] or r["zero"]) for r in rr)))
    write_csv(out/"aggregate.csv",aggregate)
    if failures or len(results)!=len(a.cases)*len(arms): raise SystemExit("Incomplete study; see failures.csv")


if __name__=="__main__":
    main()
