"""Four-way controlled comparison: VVF, projection, projection+occ, occ."""
import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
from statistics import mean

from occtetheart.benchmark_fit import command, ARMS
from occtetheart.benchmark_vvf_refine import FINAL, run_command, checked_mesh, check_target
from occtetheart.synthetic import BENCHMARK_CASES
from occtetheart.surface_projection import phase_flags
from occtetheart.presets import FAST_V1, FAST_V1_ARM

METHODS = ("vvf", "projection", "projection_occ", "occupancy")
ALL_METHODS = (*METHODS, "profile_occ")


def fit_command(case, out, meta, method, seed, lr, weight, snapshot, iterations=300):
    base = next(arm for arm in ARMS if arm[0] == "batch16k")
    cmd = command(case, out, iterations, seed, (method, *base[1:]))
    for flag,value in (("--label-value", meta["label_value"]),("--target-rescale",meta["scale"]),
                       ("--snapshot-every",snapshot)):
        cmd[cmd.index(flag)+1] = str(value)
    cmd += ["--inn_lr_init",str(lr),"--save-final-volume","--no-timestamp-output"]
    if method != "occupancy":
        # Identical projection weight for projection-only and joint.
        cmd += ["--projection-weight",str(weight),
                "--projection-only-steps",str(iterations) if method=="projection" else "0",
                "--projection-until",str(iterations)]
    if method=="profile_occ":
        cmd += ["--projection-kind","occupancy-profile"]
    return cmd


# Reference -> packed computation -> optional denominator change.
# Compare barrier and LR independently against packed200, then in combination.
STUDY = {
    "base300": (300, False, False, False, False),
    "base200": (200, False, False, False, False),
    "packed200": (200, True, False, False, False),
    "roi200": (200, True, True, False, False),
    "barrier200": (200, True, False, True, False),
    "lr200": (200, True, False, False, True),
    "combined200": (200, True, False, True, True),
}


# Optional CUDA arms mirror the existing controls without changing old defaults.
CUDA_STUDY = {"cuda_"+name: settings for name, settings in STUDY.items()}
OCC_ARMS = {prefix+name: (name, backend) for name in (*STUDY, *CUDA_STUDY)
            for prefix, backend in (("prod_", "cuda_prod"), ("fused_", "cuda_fused"))}
# Keep the speed study small. Cross tile dispatch with graph replay.
for base in ("combined200", "cuda_combined200"):
    OCC_ARMS["tile_"+base]=(base,"cuda_tile")
    OCC_ARMS["graph_"+base]=(base,"cuda_fused")
    OCC_ARMS["both_"+base]=(base,"cuda_tile")
ALL_STUDY = {**STUDY, **CUDA_STUDY}
ALL_STUDY.update({name: ALL_STUDY[base] for name,(base,_) in OCC_ARMS.items()})


def arm_backends(name):
    base, occupancy = OCC_ARMS.get(name, (name, "batched"))
    return ("cuda" if base in CUDA_STUDY else "cpu"), occupancy


def study_command(case, out, meta, name, seed, lr, weight, snapshot, method):
    steps, packed, roi, barrier, decay = ALL_STUDY[name]
    projection, occupancy = arm_backends(name)
    if projection == "cuda" and method != "projection_occ":
        raise ValueError("CUDA projection arms require projection_occ")
    cmd = fit_command(case, out, meta, method, seed, lr, weight, snapshot, steps)
    cmd[cmd.index("--model-path")+1] = str(out/name)
    cmd += ["--track-volumes"]
    if name == FAST_V1_ARM:
        cmd += ["--preset", FAST_V1]
    cmd[cmd.index("--occupancy-backend")+1] = occupancy
    if name.startswith(("graph_", "both_")):
        cmd += ["--graph-nvp"]
    if projection == "cuda":
        cmd += ["--projection-backend","cuda"]
    if packed:
        cmd += ["--active-block-loss"]
    if roi:
        cmd += ["--l1-union-margin","2"]
    if barrier:
        cmd += ["--flip-mode","log","--flip-start","0.2","--lambda_relu_tet","0.001"]
    if decay:
        cmd += ["--nvp-tail-lr",str(lr*.2)]
    return cmd


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def validate_fit(run, method, weight, lr, iterations=300, backend="cpu", *, rebase_every=100):
    s=json.loads((run/"training_summary.json").read_text())
    if (s["iterations"]!=iterations or s["rebase_count"]!=(iterations-1)//rebase_every or s["optimize_global_transform"]
        or set(s["optimizer_groups"])!={"inn_network"} or s["reference_trainable"]
        or s["deformation_code_trainable"] or not math.isclose(s["inn_lr_init"],lr)
        or s["loss_roi_z_mode"]!="full"
        or s.get("projection_kind","surface")!=("occupancy-profile" if method=="profile_occ" else "surface")):
        raise RuntimeError(f"Unexpected training configuration: {run}")
    if method in ("projection_occ", "projection") and s.get("projection_backend","cpu") != backend:
        raise RuntimeError(f"Wrong projection backend: {run}")
    hist=[json.loads(x) for x in (run/"loss_history.jsonl").read_text().splitlines()][1:]
    if len(hist)!=iterations:
        raise RuntimeError(f"Incomplete training: {run}")
    for i,r in enumerate(hist,1):
        proj,occ=phase_flags(i,iterations if method=="projection" else 0,iterations,
                             0 if method=="occupancy" else weight)
        q=(.05,.2,1.)[int(i>round(iterations/3))+int(i>round(2*iterations/3))]
        if (r["iteration"]!=i or r["projection_active"]!=proj or r["occupancy_active"]!=occ
            or r["optimizer_groups"]!=["inn_network"] or not math.isclose(r["quality_weight"],q)
            or (not occ and (r["pair_voxels"]!=0 or r["soft_dice_score"] is not None))):
            raise RuntimeError(f"Wrong loss schedule: {run} at step {i}")
    return s


def is_speed_extension(old, new):
    base={"projection_occ":"cuda_combined200","occupancy":"combined200"}.get(new["study"])
    if not base:
        return False
    arms=[prefix+"_"+base for prefix in ("fused","tile","graph","both")]
    if new["methods"]!=arms or old["methods"]!=arms[:2]:
        return False
    original=dict(new, methods=arms[:2])
    for field in ("nvp_steps","projection_backend","occupancy_backend"):
        original[field]={m:new[field][m] for m in arms[:2]}
    return old==original


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",nargs="+",choices=BENCHMARK_CASES,
                   help="Generate selected analytic cases; defaults to all six if no --case-dir.")
    p.add_argument("--case-dir",type=Path,action="append",default=[],
                   help="Add an existing case containing source_local.msh, target.nii.gz, demo.json. Repeat for multiple.")
    p.add_argument("--out",type=Path)
    p.add_argument("--extend-speed", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--resume",action="store_true",help="Reuse completed arms in the same --out directory.")
    p.add_argument("--methods",nargs="+",choices=ALL_METHODS,default=METHODS)
    p.add_argument("--study", choices=("projection_occ","occupancy"),
                   help="Controlled 300/200 step study; fixed steps per arm.")
    p.add_argument("--arms", nargs="+", choices=tuple(ALL_STUDY))
    p.add_argument("--projection-backend",choices=("cpu","cuda"),default="cpu",
                   help="Surface correspondence search for ordinary --methods; study arms select their own backend.")
    p.add_argument("--iterations",type=int,default=300)
    p.add_argument("--inn-lr",type=float,default=.001)
    p.add_argument("--projection-weight",type=float,default=.1)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--snapshot-every",type=int,default=50)
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--eval-device",default="cuda")
    p.add_argument("--visualize",action="store_true")
    a=p.parse_args()
    if a.resume and a.out is None:
        p.error("--resume requires --out")
    if a.arms and not a.study:
        p.error("--arms requires --study")
    if a.study:
        if a.projection_backend != "cpu":
            p.error("Use cuda_* arms to select CUDA for a study")
        if a.methods != METHODS or a.iterations != 300:
            p.error("--study selects its own steps and methods")
        a.methods = a.arms or list(STUDY)
        if len(set(a.methods)) != len(a.methods):
            p.error("Duplicate study arm")
    if a.study=="occupancy" and any(arm_backends(m)[0]=="cuda" for m in a.methods):
        p.error("CUDA projection arms require --study projection_occ")
    if (not all(math.isfinite(x) and x>0 for x in (a.inn_lr,a.projection_weight))
        or a.snapshot_every<0 or a.threads<1 or a.iterations<3):
        p.error("Invalid weights, snapshot interval or thread count")
    from occtetheart.demo import make_demo
    from occtetheart.geometry import load_volume,foreground
    from occtetheart.volume_baseline import evaluate,tets_of,save_mask,quality
    root=Path(os.getenv("ROOT","/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart"))
    out=(a.out or root/"outputs"/datetime.now().strftime("occupancy_bench_%Y%m%d_%H%M%S")).resolve()
    if a.resume:
        if not (out/"protocol.json").is_file():
            p.error("No saved protocol in --out")
    else:
        out.mkdir(parents=True,exist_ok=False)
    print(f"[output] {out}",flush=True)
    selected=a.cases if a.cases is not None else ([] if a.case_dir else BENCHMARK_CASES)
    cases={name:out/"cases"/name if a.resume else make_demo(out/"cases"/name,name) for name in selected}
    for folder in a.case_dir:
        folder=folder.resolve()
        if folder.name in cases:
            p.error(f"Duplicate case name: {folder.name}")
        cases[folder.name]=folder
    protocol=dict(methods=list(a.methods), study=a.study,
        snapshot_every=a.snapshot_every, threads=a.threads, eval_device=a.eval_device, visualize=a.visualize,
        sample_every=os.getenv("OCC_SAMPLE_EVERY","0"),
        nvp_steps={m:ALL_STUDY[m][0] for m in a.methods} if a.study else a.iterations,
        vvf_outer_iteration_cap=100, projection_weight=a.projection_weight, inn_lr=a.inn_lr,
        occupancy_backend={m:arm_backends(m)[1] for m in a.methods},
        projection_backend={m: arm_backends(m)[0] if a.study else a.projection_backend for m in a.methods},
        quality_weights=[.05,.2,1.], seed=a.seed, rebase_every=100,
        dice="full-volume voxel-center winding threshold .5, no smoothing",
        cases={k:str(v) for k,v in cases.items()})
    if a.resume:
        old=json.loads((out/"protocol.json").read_text())
        if a.extend_speed and is_speed_extension(old,protocol):
            backup=out/"protocol.before_graph.json"
            if not backup.exists():
                backup.write_text(json.dumps(old,indent=2))
            temp=out/"protocol.json.partial"
            temp.write_text(json.dumps(protocol,indent=2))
            temp.replace(out/"protocol.json")
        elif protocol != old:
            p.error("Resume requires the original protocol and options (including OCC_SAMPLE_EVERY)")
    else:
        (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    if a.resume:
        for filename in ("summary.csv","trajectory.csv","aggregate.csv","failures.csv"):
            file=out/filename
            if file.exists():
                file.rename(out/(filename+"."+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".bak"))
    rows,curve,failures=[],[],[]
    def flush():
        write_csv(out/"summary.csv",rows)
        write_csv(out/"trajectory.csv",curve)
        write_csv(out/"failures.csv",failures)
    for name,case in cases.items():
        case_out=out/"runs"/name
        case_out.mkdir(parents=True,exist_ok=a.resume)
        meta=json.loads((case/"demo.json").read_text())
        if meta.get("source_space","local")!="local":
            raise ValueError(f"Case source must already be local: {case}")
        scale=float(meta["scale"])
        ref=load_volume(case/"target.nii.gz")
        gt=foreground(ref["array"],[meta["label_value"]])
        original=checked_mesh(case/"source_local.msh")
        if not gt.any() or not math.isfinite(scale) or scale<=0:
            raise ValueError(f"Invalid case: {case}")
        initial_quality=quality(original.points,tets_of(original))
        if initial_quality["negative_signed_volume_count"] or initial_quality["zero_signed_volume_count"]:
            raise ValueError(f"Initial mesh must have positive tetrahedra: {case}")
        def metrics(path):
            mesh=checked_mesh(path,original)
            return evaluate(mesh.points,tets_of(mesh),ref,scale,gt,a.eval_device)
        def row(method,iteration,result,run=None,optimizer_sec=None,process_sec=None,soft=None,profile=None):
            profile = profile or {}
            return dict(case=name,method=method,iteration=iteration,
                winding_dice=result["geometric_dice"],soft_occ_threshold_dice=soft,
                RR05=result["radius_ratio_p05"],MR05=result["mean_ratio_p05"],
                RR50=result["radius_ratio_p50"],MR50=result["mean_ratio_p50"],
                RR_lt_02=result["radius_ratio_lt_0p2_count"],
                neg=result["negative_signed_volume_count"],zero=result["zero_signed_volume_count"],
                fp=result["false_positive_voxels"],fn=result["false_negative_voxels"],
                optimizer_sec=optimizer_sec,process_sec=process_sec,
                pre_step_peak_neg=profile.get("peak_neg"), first_invalid_step=profile.get("first_invalid"),
                l1_denominator=profile.get("denominator"), ms_per_step=profile.get("ms_step"),
                occupancy_backend=profile.get("occupancy_backend"), peak_MB=profile.get("peak_MB"),
                projection_backend=profile.get("projection_backend"), projection_ms=profile.get("projection"),occupancy_ms=profile.get("occupancy"),
                it_s=iteration/optimizer_sec if iteration and optimizer_sec else None,
                capture_sec=profile.get("capture_sec"),deform_ms=profile.get("deform"),
                loss_to_vertices_ms=profile.get("loss_to_vertices"),nvp_backward_ms=profile.get("nvp_backward"),
                logging_rebase_ms=profile.get("logging_rebase"),adam_ms=profile.get("adam"),
                backward_ms=profile.get("backward"),profile_active_fraction=profile.get("active_fraction"),
                profile_matched_fraction=profile.get("matched_fraction"),
                run=str(run or ""))
        _,initial=metrics(case/"source_local.msh")
        rows.append(row("initial",0,initial))
        commands={}
        for method in a.methods:
            if a.study:
                cmd=study_command(case,case_out,meta,method,a.seed,a.inn_lr,a.projection_weight,a.snapshot_every,a.study)
            elif method=="vvf":
                cmd=[sys.executable,"-m","occtetheart","volume-baseline","--case-dir",str(case),
                     "--output-dir",str(case_out/method),"--solver-iterations","100",
                     "--threads",str(a.threads),"--device",a.eval_device,"--no-visualize"]
            else:
                cmd=fit_command(case,case_out,meta,method,a.seed,a.inn_lr,a.projection_weight,a.snapshot_every,a.iterations)
                if a.projection_backend=="cuda" and method in ("projection","projection_occ"):
                    cmd += ["--projection-backend","cuda"]
            commands[method]=cmd
        (case_out/"commands.json").write_text(json.dumps(commands,indent=2))
        for method,cmd in commands.items():
            steps = ALL_STUDY[method][0] if a.study else a.iterations
            run=case_out/method
            done = run/"benchmark_done.json"
            if a.resume and done.is_file():
                saved=json.loads(done.read_text())
                rows.append(saved["final"])
                curve.extend(saved["curve"])
                flush()
                print(f"[resume] {name} / {method} already complete",flush=True)
                continue
            if a.resume and run.exists():
                # Preserve incomplete runs, rather than mix old trajectory frames with new ones.
                archive=case_out/"interrupted"/f"{method}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
                archive.parent.mkdir(parents=True,exist_ok=True)
                run.rename(archive)
                log=case_out/f"{method}.log"
                if log.exists():
                    log.rename(archive/"benchmark.log")
            print(f"[case] {name} / {method}",flush=True)
            try:
                seconds=run_command(cmd,case_out/f"{method}.log")
                checked_mesh(run/"tetra_initial_local.msh",original,same_points=True)
                check_target(run/"gt_mask.nii.gz",ref,gt)
                if method=="vvf":
                    s=json.loads((run/"training_summary.json").read_text())
                    if s["solver_iteration_cap"]!=100 or not s["connectivity_preserved"]:
                        raise RuntimeError("Wrong VVF configuration")
                    opt=s["optimizer_wall_time_sec"]
                    it=s["logged_outer_iterations"]
                    soft=None
                    profile={}
                else:
                    backend = arm_backends(method)[0] if a.study else a.projection_backend
                    s=validate_fit(run,a.study or method,a.projection_weight,a.inn_lr,steps,backend)
                    opt=s["iterations_sec"]
                    it=steps
                    soft=s.get("hard_dice_score")
                    profile=dict(s.get("sampled_phase_ms",{}))
                    if s["occupancy_backend"] != arm_backends(method)[1]:
                        raise RuntimeError("Unexpected occupancy backend")
                    if s["graph_nvp"] != method.startswith(("graph_","both_")):
                        raise RuntimeError("Unexpected NVP graph setting")
                    profile["capture_sec"]=s["graph_capture_sec"]
                    profile.update(occupancy_backend=s["occupancy_backend"],peak_MB=s["peak_cuda_memory_allocated_mb"])
                    profile["projection_backend"]=s.get("projection_backend")
                    profile["ms_step"]=s.get("ms_per_step")
                    if a.study:
                        _, packed, roi, barrier, decay = ALL_STUDY[method]
                        if (s["active_block_loss"] != packed or s["l1_union_margin"] != (2 if roi else None)
                            or s["flip_mode"] != ("log" if barrier else "relu")
                            or s["nvp_tail_lr"] != (a.inn_lr*.2 if decay else None)):
                            raise RuntimeError("Wrong study settings")
                        hist=[json.loads(line) for line in (run/"loss_history.jsonl").read_text().splitlines()][1:]
                        profile.update(peak_neg=max(r["pre_step_neg"] for r in hist),
                            first_invalid=next((r["iteration"]-1 for r in hist if r["pre_step_neg"] or r["pre_step_zero"]),None),
                            denominator=s["fixed_l1_denominator"] or math.prod(gt.shape),ms_step=s["ms_per_step"])
                    if method=="profile_occ":
                        history=[json.loads(line) for line in (run/"loss_history.jsonl").read_text().splitlines()][1:]
                        profile["active_fraction"]=mean(r["projection_active_fraction"] for r in history)
                        profile["matched_fraction"]=mean(r["projection_matched_fraction"] for r in history)
                pred,res=metrics(run/FINAL)
                save_mask(run/"pred_mask_geometric.nii.gz",pred,ref)
                (run/"geometric.json").write_text(json.dumps(res,indent=2))
                if a.study and (res["negative_signed_volume_count"] or res["zero_signed_volume_count"]) and profile["first_invalid"] is None:
                    profile["first_invalid"] = it
                final=row(method,it,res,run,opt,seconds,soft,profile)
                individual_curve=[row(method,0,initial,run)]
                if method!="vvf":
                    for path in sorted((run/"trajectory").glob("iter_*.msh")):
                        step=int(path.stem.split("_")[-1])
                        if step not in (0,steps):
                            _,r=metrics(path)
                            individual_curve.append(row(method,step,r,run))
                individual_curve.append(final)
                temp=run/"benchmark_done.json.partial"
                temp.write_text(json.dumps(dict(final=final,curve=individual_curve)))
                temp.replace(done)
                rows.append(final)
                curve.extend(individual_curve)
                print(f"[result] {name}/{method} winding_dice={res['geometric_dice']:.6f} "
                      f"RR05={res['radius_ratio_p05']:.4f} neg={res['negative_signed_volume_count']} "
                      f"optimizer_sec={opt:.3f}",flush=True)
            except Exception as exc:
                failures.append(dict(case=name,method=method,error=str(exc),log=str(case_out/f"{method}.log")))
                print(f"[failed] {name}/{method}: {exc}",flush=True)
                if method.startswith(("graph_", "both_")):
                    log=case_out/f"{method}.log"
                    if log.exists():
                        print(log.read_text(errors="replace")[-1800:],flush=True)
            flush()
            if a.visualize and any(r["case"]==name and r["method"]==method for r in rows):
                try:
                    run_command([sys.executable,"-m","occtetheart","visualize","--run-dir",str(run),
                                 "--pred-mask",str(run/"pred_mask_geometric.nii.gz")],
                                case_out/f"{method}_visualize.log")
                except Exception as exc:
                    failures.append(dict(case=name,method=method+"_visualize",error=str(exc),
                                         log=str(case_out/f"{method}_visualize.log")))
                    flush()
    # Paired aggregate only on complete cases; no silent averaging over different inputs.
    by_case={name:{r["method"]:r for r in rows if r["case"]==name} for name in cases}
    complete=[name for name,d in by_case.items() if all(m in d for m in a.methods)]
    aggregate=[]
    for method in a.methods:
        rr=[by_case[name][method] for name in complete]
        if rr:
            aggregate.append(dict(method=method,complete_cases=len(rr),total_cases=len(cases),
                mean_winding_dice=mean(r["winding_dice"] for r in rr),
                mean_RR05=mean(r["RR05"] for r in rr),mean_MR05=mean(r["MR05"] for r in rr),
                cases_with_invalid=sum(bool(r["neg"] or r["zero"]) for r in rr),
                mean_optimizer_sec=mean(r["optimizer_sec"] for r in rr),
                mean_dice_delta_vs_projection=(mean(by_case[n][method]["winding_dice"]-
                                                    by_case[n]["projection"]["winding_dice"] for n in complete)
                                                    if "projection" in a.methods else None)))
    write_csv(out/"aggregate.csv",aggregate)
    print(f"[ok] {out}/summary.csv; complete cases {len(complete)}/{len(cases)}",flush=True)
    if failures:
        print(f"[warning] see {out}/failures.csv",flush=True)
        sys.exit(1)


if __name__=="__main__":
    main()
