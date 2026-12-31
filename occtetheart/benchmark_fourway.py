"""Three distinct official fitting methods on six shared voxel cases."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime
from statistics import mean

from occtetheart.presets import FAST_V1, FAST_V1_ARM
from occtetheart.synthetic import BENCHMARK_CASES
from occtetheart.benchmark_occupancy import study_command, validate_fit
from occtetheart.benchmark_vvf_refine import FINAL, run_command, checked_mesh, check_target

METHODS = ("occtetheart", "ghd", "vvf")
DEFAULT_NVP_LR = .001
OCC_STEPS = 200
# Training never rebases at its final iteration, so an interval equal to
# the complete run disables rebasing without changing the core trainer.
OCC_REBASE_EVERY = OCC_STEPS
DEFAULT_GHD_STEPS = 200
DEFAULT_VVF_STEPS = 50


def commands(case, out, meta, snapshot, surface_steps, surface_root, surface_python, threads, device,
             inn_lr=DEFAULT_NVP_LR, vvf_steps=DEFAULT_VVF_STEPS):
    ours = study_command(case, out, meta, FAST_V1_ARM, 42, inn_lr, .1, snapshot, "projection_occ")
    # Explicitly disable the independent affine branch; keep the original preset immutable.
    if "--no-optimize-global-transform" not in ours:
        ours += ["--no-optimize-global-transform"]
    ours[ours.index("--model-path")+1] = str(out/"occtetheart")
    if int(ours[ours.index("--iterations")+1]) != OCC_STEPS:
        raise ValueError("Unexpected fast-v1 iteration count")
    ours[ours.index("--rebase-every")+1] = str(OCC_REBASE_EVERY)
    i = ours.index("--block-size")
    ours[i+1:i+4] = ["8"]*3
    result = {"occtetheart": ours}
    for method in ("ghd",):
        result[method] = [surface_python, "-m", "occtetheart.surface_baseline",
                          "--method", method, "--case-dir", str(case),
                          "--output-dir", str(out/method), "--third-party-root", str(surface_root),
                          "--iterations", str(surface_steps),
                          "--device", device, "--seed", "42"]
    result["vvf"] = [sys.executable, "-m", "occtetheart", "volume-baseline",
                     "--case-dir", str(case), "--output-dir", str(out/"vvf"),
                     "--solver-iterations", str(vvf_steps), "--threads", str(threads),
                     "--device", device, "--trajectory", "--no-visualize"]
    return result


def matches_volume_protocol(summary, method, inn_lr, vvf_steps):
    """Do not reuse completed runs with a different LR, iteration budget or rebase policy."""
    if method == "occtetheart":
        return (summary.get("preset") == FAST_V1
                and summary.get("block_size_zyx") == [8]*3
                and summary.get("iterations") == OCC_STEPS
                and summary.get("rebase_every") == OCC_REBASE_EVERY
                and summary.get("rebase_count") == 0
                and summary.get("optimize_global_transform") is False
                and summary.get("optimizer_groups") == ["inn_network"]
                and math.isclose(summary.get("inn_lr_init", -1), inn_lr)
                and math.isclose(summary.get("nvp_tail_lr") or -1, inn_lr*.2)
                and summary.get("occupancy_backend") == "cuda_fused"
                and not summary.get("graph_nvp"))
    return (summary.get("solver_iteration_cap") == vvf_steps
            and summary.get("connectivity_preserved") is True)


def motion_metrics(source, fitted, scale):
    """Separate mean vertex displacement from residual deformation (all vertices)."""
    import numpy as np
    source, fitted = np.asarray(source), np.asarray(fitted)
    d = fitted - source
    mean_delta = d.mean(axis=0)
    diag = float(np.linalg.norm(np.ptp(source,axis=0)))
    if diag <= 0 or scale <= 0:
        raise ValueError("Invalid source extent or coordinate scale")
    mean_norm = float(np.linalg.norm(mean_delta))
    return dict(centroid_dx_mm=float(mean_delta[0]/scale),
                centroid_dy_mm=float(mean_delta[1]/scale),
                centroid_dz_mm=float(mean_delta[2]/scale),
                centroid_shift_mm=mean_norm/scale,
                centroid_shift_over_source_diag=mean_norm/diag,
                residual_rms_mm=float(np.sqrt(np.mean(np.sum((d-mean_delta)**2,axis=1)))/scale),
                max_vertex_displacement_mm=float(np.linalg.norm(d,axis=1).max()/scale))


def motion_history(run, original, scale):
    paths=sorted((run/"trajectory").glob("iter_*.msh"))
    if not paths:
        raise RuntimeError("Missing NVP mesh snapshots")
    rows=[]
    for path in paths:
        mesh=checked_mesh(path,original)
        rows.append(dict(iteration=int(path.stem.split("_")[-1]),
                         **motion_metrics(original.points,mesh.points,scale)))
    return rows


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    elif path.exists():
        path.unlink()


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix+".partial")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def montage(case_out):
    videos = [case_out/m/"optimization.mp4" for m in METHODS]
    if not all(p.is_file() for p in videos):
        raise RuntimeError("One or more individual MP4 videos missing")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-filter_complex_threads", "1"]
    for p in videos:
        cmd += ["-i", str(p)]
    filters = ";".join(f"[{i}:v]scale=840:420,setsar=1[v{i}]" for i in range(3))
    filters += ";[v0][v1][v2]hstack=inputs=3:shortest=0[v]"
    cmd += ["-filter_complex", filters, "-map", "[v]", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", str(case_out/"comparison.mp4")]
    run_command(cmd, case_out/"comparison_video.log")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", nargs="+", choices=BENCHMARK_CASES, default=list(BENCHMARK_CASES))
    p.add_argument("--cases-root", type=Path, help="Reuse previously generated identical case directories")
    p.add_argument("--snapshot-every", type=int, default=5)
    p.add_argument("--surface-iterations", type=int, default=DEFAULT_GHD_STEPS)
    p.add_argument("--vvf-iterations", type=int, default=DEFAULT_VVF_STEPS)
    p.add_argument("--inn-lr", type=float, default=DEFAULT_NVP_LR)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--surface-python", default=os.getenv("SURFACE_PY", sys.executable))
    p.add_argument("--surface-root", type=Path, default=Path(os.environ.get("OCC_SURFACE_ROOT",
                   "/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart/third_party")))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reuse-volume-from", type=Path, help="Copy completed OccTetHeart/VVF runs from a previous comparison; never reuse old surface fits.")
    a = p.parse_args()
    if min(a.snapshot_every,a.surface_iterations,a.vvf_iterations,a.threads) < 1 or not (0 < a.inn_lr < float("inf")) or len(set(a.cases)) != len(a.cases):
        p.error("Invalid snapshot interval, iterations, threads or duplicate cases")
    import meshio
    import numpy as np
    from occtetheart.demo import make_demo
    from occtetheart.geometry import load_volume, foreground
    from occtetheart.visualize import surface
    from occtetheart.volume_baseline import evaluate, winding_mask, save_mask, tets_of, write_obj, connectivity_signature

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=a.resume)
    cases = {name: (a.cases_root.resolve() if a.cases_root else out/"cases")/name for name in a.cases}
    reuse = a.reuse_volume_from.resolve() if a.reuse_volume_from else None
    if reuse == out:
        p.error("Reuse source must be a different output directory")
    protocol = dict(version="official-ghd-v3-no-rebase",reuse_volume_from=str(reuse) if reuse else None,cases={k:str(v) for k,v in cases.items()}, methods=list(METHODS),
                    preset=FAST_V1, block_size=[8]*3, seed=42, occ_iterations=OCC_STEPS,
                    occ_rebase_every=OCC_REBASE_EVERY, occ_rebase_count=0,
                    surface_iterations=a.surface_iterations, vvf_iteration_cap=a.vvf_iterations,
                    inn_lr=a.inn_lr,nvp_tail_lr=a.inn_lr*.2,optimize_global_transform=False,
                    snapshot_every=a.snapshot_every, threads=a.threads, device=a.device,
                    surface_python=a.surface_python, surface_root=str(a.surface_root.resolve()),
                    sample_every=os.getenv("OCC_SAMPLE_EVERY","0"),
                    winding="abs solid angle / 4pi >= .5 on original voxel centers")
    if a.resume:
        if json.loads((out/"protocol.json").read_text()) != protocol:
            p.error("Resume requires the same options and input paths")
    else:
        atomic_json(out/"protocol.json", protocol)
    rows, curves, failures = [], [], []
    print(f"[output] {out}", flush=True)
    for name, case in cases.items():
        if not case.exists() and not a.cases_root:
            make_demo(case, name)
        meta = json.loads((case/"demo.json").read_text())
        if meta.get("source_space","local") != "local":
            raise ValueError("A comparison case must contain an already aligned local mesh")
        ref = load_volume(case/"target.nii.gz")
        gt = foreground(ref["array"], [meta["label_value"]])
        scale = meta["scale"]
        original = checked_mesh(case/"source_local.msh")
        case_out = out/"runs"/name
        case_out.mkdir(parents=True,exist_ok=a.resume)
        _, initial = evaluate(original.points,tets_of(original),ref,scale,gt,a.device)
        def row(method, metrics, steps, opt=None, process=None, run=None, timing=None):
            return dict(case=name,method=method,iteration=steps,
                output_type="surface" if method=="ghd" else "tetrahedral",
                winding_dice=metrics["geometric_dice"],
                fp=metrics["false_positive_voxels"],fn=metrics["false_negative_voxels"],
                RR05=metrics.get("radius_ratio_p05"),MR05=metrics.get("mean_ratio_p05"),
                RR50=metrics.get("radius_ratio_p50"),MR50=metrics.get("mean_ratio_p50"),
                RR_lt_02=metrics.get("radius_ratio_lt_0p2_count"),
                neg=metrics.get("negative_signed_volume_count"),zero=metrics.get("zero_signed_volume_count"),
                optimizer_sec=opt,process_sec=process,timing_scope=timing,
                basis_sec=None,registration_sec=None,fit_sec=opt,
                run=str(run or ""),video=str(run/"optimization.mp4") if run else "")
        rows.append(row("initial",initial,0))
        cmds = commands(case,case_out,meta,a.snapshot_every,a.surface_iterations,
                        a.surface_root.resolve(),a.surface_python,a.threads,a.device,a.inn_lr,a.vvf_iterations)
        atomic_json(case_out/"commands.json",cmds)
        for method, cmd in cmds.items():
            run = case_out/method
            done = run/"comparison_done.json"
            fit_done = run/"fit_process.json"
            try:
                if reuse and method!="ghd" and not run.exists():
                    old = reuse/"runs"/name/method
                    if ((old/"fit_process.json").is_file() and (old/"training_summary.json").is_file()
                        and matches_volume_protocol(json.loads((old/"training_summary.json").read_text()),method,a.inn_lr,a.vvf_iterations)):
                        checked_mesh(old/"tetra_initial_local.msh",original,same_points=True)
                        check_target(old/"gt_mask.nii.gz",ref,gt)
                        checked_mesh(old/FINAL,original)
                        shutil.copytree(old,run,ignore=shutil.ignore_patterns("comparison_done.json"))
                        atomic_json(run/"reused_from.json",dict(run=str(old)))
                if done.is_file():
                    record = json.loads(done.read_text())
                else:
                    if not fit_done.is_file():
                        if run.exists():
                            archive=case_out/"interrupted"/f"{method}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
                            archive.parent.mkdir(exist_ok=True)
                            run.rename(archive)
                        process = run_command(cmd,case_out/f"{method}.log")
                        atomic_json(fit_done,dict(process_sec=process))
                    process = json.loads(fit_done.read_text())["process_sec"]
                    s = json.loads((run/"training_summary.json").read_text())
                    check_target(run/"gt_mask.nii.gz",ref,gt)
                    if method=="ghd":
                        expected_v,expected_f = surface(original)
                        first = meshio.read(run/"trajectory/iter_000000.obj")
                        fitted = meshio.read(run/"final.obj")
                        f0, ff = first.get_cells_type("triangle"), fitted.get_cells_type("triangle")
                        if (first.points.shape != expected_v.shape or not np.allclose(first.points,expected_v,atol=1e-6,rtol=1e-5)
                            or not np.array_equal(connectivity_signature(f0),connectivity_signature(expected_f))
                            or fitted.points.shape != first.points.shape or not np.array_equal(connectivity_signature(ff),connectivity_signature(f0))
                            or not np.isfinite(fitted.points).all()):
                            raise RuntimeError("Surface baseline changed initial geometry or surface connectivity")
                        pred = winding_mask(fitted.points,ff,ref,scale,gt.shape,a.device)
                        tp = int((pred & gt).sum())
                        metrics = dict(geometric_dice=2*tp/max(1,int(pred.sum()+gt.sum())),
                                       false_positive_voxels=int(pred.sum())-tp,false_negative_voxels=int(gt.sum())-tp)
                        steps,opt = s["iterations"],s["optimizer_wall_time_sec"]
                        if steps!=a.surface_iterations or s.get("backend")!="official-ghd-cardiac-fitting2target":
                            raise RuntimeError("Unexpected surface iteration count")
                        timing = "official fitting2target incl target weighting; excludes CPD/basis/evaluation"
                    else:
                        checked_mesh(run/"tetra_initial_local.msh",original,same_points=True)
                        fitted = checked_mesh(run/FINAL,original)
                        pred,metrics = evaluate(fitted.points,tets_of(fitted),ref,scale,gt,a.device)
                        write_obj(run/"final.obj",*surface(fitted))
                        if method=="occtetheart":
                            validate_fit(run,"projection_occ",.1,a.inn_lr,OCC_STEPS,"cuda",
                                         rebase_every=OCC_REBASE_EVERY)
                            if not matches_volume_protocol(s,method,a.inn_lr,a.vvf_iterations):
                                raise RuntimeError("Unexpected OccTetHeart preset or block size")
                            steps,opt=200,s["iterations_sec"]
                            timing="training loop; includes rebase and mesh snapshots"
                        else:
                            if not matches_volume_protocol(s,method,a.inn_lr,a.vvf_iterations):
                                raise RuntimeError("Unexpected VVF settings")
                            steps,opt=s["logged_outer_iterations"],s["optimizer_wall_time_sec"]
                            timing=s["optimizer_timing_scope"]
                    save_mask(run/"pred_mask_geometric.nii.gz",pred,ref)
                    atomic_json(run/"geometric.json",metrics)
                    record=row(method,metrics,steps,opt,process,run,timing)
                    if method=="ghd":
                        record.update(basis_sec=s["basis_sec"],registration_sec=s["registration_sec"],fit_sec=s["fit_wall_time_sec"])
                    atomic_json(done,record)
                rows.append(record)
                write_csv(out/"summary.csv",rows)
                print(f"[result] {name}/{method}: Dice={record['winding_dice']:.6f}, sec={record['optimizer_sec']:.3f}",flush=True)
                if method=="occtetheart":
                    write_csv(run/"nvp_motion.csv",motion_history(run,original,scale))
                video_done=run/"video_done.json"
                if not video_done.is_file() or not (run/"optimization.mp4").is_file():
                    run_command([sys.executable,"-m","occtetheart","video","--run-dir",str(run),
                                 "--winding-device",a.device],case_out/f"{method}_video.log")
                trajectory=json.loads((run/"trajectory_dice.json").read_text())
                if abs(trajectory[-1]["geometric_dice"]-record["winding_dice"])>1e-6:
                    raise RuntimeError("Video endpoint does not agree with common geometric Dice")
                atomic_json(video_done,dict(frames=len(trajectory),winding_dice=trajectory[-1]["geometric_dice"]))
                curves.extend(dict(case=name,method=method,iteration=r["iteration"],
                    winding_dice=r["geometric_dice"],fp=r["false_positive_voxels"],
                    fn=r["false_negative_voxels"],neg=r["negative_tets"],zero=r["zero_tets"])
                    for r in trajectory)
                write_csv(out/"trajectory.csv",curves)
            except Exception as e:
                failures.append(dict(case=name,method=method,error=str(e)))
                print(f"[failed] {name}/{method}: {e}",flush=True)
                write_csv(out/"failures.csv",failures)
        try:
            montage(case_out)
        except Exception as e:
            failures.append(dict(case=name,method="comparison_video",error=str(e)))
            write_csv(out/"failures.csv",failures)
    by_case={name:{r["method"]:r for r in rows if r["case"]==name} for name in cases}
    complete=[name for name,d in by_case.items() if all(m in d for m in METHODS)]
    aggregate=[]
    for m in METHODS:
        rr=[by_case[n][m] for n in complete]
        if rr:
            aggregate.append(dict(method=m,complete_cases=len(rr),total_cases=len(cases),
                mean_winding_dice=mean(r["winding_dice"] for r in rr),
                mean_RR05=mean(r["RR05"] for r in rr) if rr[0]["RR05"] is not None else None,
                mean_MR05=mean(r["MR05"] for r in rr) if rr[0]["MR05"] is not None else None,
                cases_with_invalid=sum(bool(r["neg"] or r["zero"]) for r in rr) if rr[0]["neg"] is not None else None,
                mean_optimizer_sec=mean(r["optimizer_sec"] for r in rr),
                mean_fit_sec=mean(r["fit_sec"] for r in rr),
                mean_process_sec=mean(r["process_sec"] for r in rr)))
    write_csv(out/"summary.csv",rows)
    write_csv(out/"aggregate.csv",aggregate)
    write_csv(out/"trajectory.csv",curves)
    write_csv(out/"failures.csv",failures)
    print(f"[ok] {out}/summary.csv; complete fitted cases {len(complete)}/{len(cases)}",flush=True)
    if failures or len(complete)!=len(cases):
        raise SystemExit("Incomplete comparison; inspect failures.csv and logs, then resume")


if __name__ == "__main__":
    main()
