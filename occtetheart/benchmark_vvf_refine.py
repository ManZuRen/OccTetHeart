"""VVF -> OccTetHeart continuation on exactly the same voxel labels.

No registration or access to target_local.msh. Use the same fit configuration
for direct and warm-start fitting except the explicit warm-start quality weights. Evaluate all stages with the common hard
geometric occupancy evaluator, rather than a threshold on soft occupancy.
"""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from occtetheart.benchmark_fit import command as fit_command, ARMS

FINAL = "tetra_final_soft_volume_rebase.msh"


def run_command(cmd, log):
    print(f"[run] {log}", flush=True)
    start = time.perf_counter()
    with log.open("w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONUNBUFFERED="1"))
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}), log: {log}")
    return time.perf_counter() - start


def checked_mesh(path, original=None, same_points=False):
    import meshio
    import numpy as np
    from occtetheart.volume_baseline import tets_of, connectivity_signature
    mesh = meshio.read(path)
    cells = tets_of(mesh)
    if not np.isfinite(mesh.points).all():
        raise ValueError(f"Nonfinite mesh: {path}")
    if original is not None:
        if (mesh.points.shape != original.points.shape or
                not np.array_equal(connectivity_signature(cells),
                                   connectivity_signature(tets_of(original)))):
            raise ValueError(f"Changed volume connectivity: {path}")
        if same_points and not np.allclose(mesh.points, original.points, rtol=1e-6, atol=1e-7):
            raise ValueError(f"Changed initial coordinates: {path}")
    return mesh


def check_target(path, ref, gt):
    import numpy as np
    from occtetheart.geometry import load_volume
    actual = load_volume(path)
    if (not np.array_equal(actual["array"] > .5, gt)
            or not np.allclose(actual["affine"], ref["affine"], atol=1e-6)):
        raise ValueError(f"Target mask mismatch: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-dir", type=Path, help="Existing tube case, otherwise generate one")
    p.add_argument("--vvf-run", type=Path, help="Reuse a completed VVF run (requires --case-dir)")
    p.add_argument("--out", type=Path)
    p.add_argument("--iterations", type=int, default=150)
    p.add_argument("--vvf-iterations", type=int, default=25, help="VVF outer iteration cap")
    p.add_argument("--refine-quality", type=float, nargs=3, default=(1., 3., 5.),
                   metavar=("EARLY", "MID", "LATE"), help="Quality weights for VVF warm-start fitting")
    p.add_argument("--also-matched", action="store_true", help="Also use original quality weights on the same VVF output")
    p.add_argument("--snapshot-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--eval-device", default="cuda")
    p.add_argument("--visualize", action="store_true", help="Export final interactive HTML scenes")
    a = p.parse_args()
    if a.iterations < 1 or a.vvf_iterations < 1 or a.snapshot_every < 0 or a.threads < 1:
        p.error("Invalid iteration, snapshot or thread count")
    import math
    if any(not math.isfinite(w) or w < 0 for w in a.refine_quality):
        p.error("Quality weights must be finite and nonnegative")
    if a.vvf_run and not a.case_dir:
        p.error("--vvf-run requires --case-dir")
    from occtetheart.volume_baseline import evaluate, quality, tets_of, save_mask
    from occtetheart.geometry import load_volume, foreground

    root = Path(os.getenv("ROOT", "/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart"))
    out = (a.out or root/"outputs"/datetime.now().strftime("vvf_refine_%Y%m%d_%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    case = a.case_dir.resolve() if a.case_dir else out/"case"
    print(f"[output] {out}", flush=True)
    if not a.case_dir:
        run_command([sys.executable, "-m", "occtetheart", "demo", "--case", "tube",
                     "--output-root", str(case)], out/"case.log")
    meta = json.loads((case/"demo.json").read_text())
    if meta["label_value"] != 1 or meta["scale"] != .01:
        p.error("Expected existing demo with label=1, scale=.01, local source mesh")
    source = case/"source_local.msh"
    original = checked_mesh(source)
    ref = load_volume(case/"target.nii.gz")
    gt = foreground(ref["array"], [1])
    vvf = a.vvf_run.resolve() if a.vvf_run else out/"vvf"
    commands = {}
    if not a.vvf_run:
        cmd = [sys.executable, "-m", "occtetheart", "volume-baseline", "--case-dir", str(case),
               "--output-dir", str(vvf), "--threads", str(a.threads),
               "--device", a.eval_device, "--solver-iterations", str(a.vvf_iterations), "--no-visualize"]
        commands["vvf"] = cmd
        run_command(cmd, out/"vvf.log")
    vvf_summary = json.loads((vvf/"training_summary.json").read_text())
    if (vvf_summary.get("method") != "Versatile Volume Fitting" or
            vvf_summary.get("solver_iteration_cap") != a.vvf_iterations or
            not vvf_summary.get("connectivity_preserved")):
        raise ValueError(f"Expected VVF output with {a.vvf_iterations}-outer-iteration cap")
    checked_mesh(vvf/"tetra_initial_local.msh", original, same_points=True)
    check_target(vvf/"gt_mask.nii.gz", ref, gt)
    vvf_mesh = checked_mesh(vvf/FINAL, original)
    vvf_quality = quality(vvf_mesh.points, tets_of(vvf_mesh))
    if vvf_quality["negative_signed_volume_count"] or vvf_quality["zero_signed_volume_count"]:
        raise ValueError("VVF returned invalid elements; cannot silently reorient them for continuation")

    # Use exactly the previous batch16k configuration (pure NVP, 6^3,
    # 16384 pair batch, full loss ROI, zero expansion). The main warm-start
    # arm increases the quality weights explicitly; optional matched arm
    # isolates initialization from the change in weights.
    base = next(arm for arm in ARMS if arm[0] == "batch16k")
    runs = {}
    process_times = {}
    arms = [("direct", source), ("vvf_then_occ", vvf/FINAL)]
    if a.also_matched:
        arms.append(("vvf_then_occ_matched", vvf/FINAL))
    for name, mesh_path in arms:
        arm = (name, *base[1:])
        cmd = fit_command(case, out, a.iterations, a.seed, arm)
        cmd[cmd.index("--mesh")+1] = str(mesh_path)
        cmd[cmd.index("--snapshot-every")+1] = str(a.snapshot_every)
        if name == "vvf_then_occ":
            for flag, weight in zip(("--lambda_quality", "--lambda-quality-mid", "--lambda_quality_final"), a.refine_quality):
                cmd[cmd.index(flag)+1] = str(weight)
        cmd += ["--save-final-volume", "--no-timestamp-output"]
        commands[name] = cmd
        runs[name] = out/name
    (out/"commands.json").write_text(json.dumps(commands, indent=2))
    (out/"protocol.json").write_text(json.dumps(dict(dice="geometric winding-number, full NIfTI, binary",
        vvf_iteration_cap=a.vvf_iterations, vvf_logged_outer_iterations=vvf_summary.get("logged_outer_iterations"),
        refine_quality=a.refine_quality, vvf_run=str(vvf)), indent=2))
    for name in runs:
        process_times[name] = run_command(commands[name], out/f"{name}.log")
    vvf_sec = float(vvf_summary["optimizer_wall_time_sec"])

    def metrics(path, expected):
        mesh = checked_mesh(path, expected)
        pred, result = evaluate(mesh.points, tets_of(mesh), ref, .01, gt, a.eval_device)
        return pred, result

    rows, curve = [], []
    def row(name, it, result, opt_sec=None, total_opt_sec=None, run="", fit_process_sec=None):
        return dict(method=name, iteration=it, dice=result["geometric_dice"],
                    neg=result["negative_signed_volume_count"], zero=result["zero_signed_volume_count"],
                    RR05=result["radius_ratio_p05"], RR50=result["radius_ratio_p50"],
                    MR05=result["mean_ratio_p05"], MR50=result["mean_ratio_p50"],
                    RR_lt_02=result["radius_ratio_lt_0p2_count"],
                    fp=result["false_positive_voxels"], fn=result["false_negative_voxels"],
                    occ_iterations_sec=opt_sec, combined_optimizer_sec=total_opt_sec,
                    occ_process_sec=fit_process_sec, run=str(run))

    _, initial = metrics(source, original)
    rows.append(row("initial", 0, initial))
    pred, vvf_result = metrics(vvf/FINAL, original)
    rows.append(row("vvf", "", vvf_result, total_opt_sec=vvf_sec, run=vvf))
    curve.append(row("vvf_then_occ", 0, vvf_result, run=vvf))
    if a.also_matched:
        curve.append(row("vvf_then_occ_matched", 0, vvf_result, run=vvf))
    curve.append(row("direct", 0, initial, run=case))
    for name, run in runs.items():
        expected = original if name == "direct" else vvf_mesh
        checked_mesh(run/"tetra_initial_local.msh", expected, same_points=True)
        check_target(run/"gt_mask.nii.gz", ref, gt)
        s = json.loads((run/"training_summary.json").read_text())
        if (set(s["optimizer_groups"]) != {"inn_network"} or s["reference_trainable"]
                or s["deformation_code_trainable"] or s["iterations"] != a.iterations):
            raise RuntimeError(f"Unexpected fitting configuration: {run}")
        seconds = float(s["iterations_sec"])
        pred, result = metrics(run/FINAL, original)
        mask_path = run/"pred_mask_geometric.nii.gz"
        save_mask(mask_path, pred, ref)
        (run/"geometric.json").write_text(json.dumps(result, indent=2))
        final = row(name, a.iterations, result, seconds,
                    seconds + (vvf_sec if name != "direct" else 0),
                    run, process_times[name])
        rows.append(final)
        for snapshot in sorted((run/"trajectory").glob("iter_*.msh")):
            it = int(snapshot.stem.split("_")[-1])
            if it in (0, a.iterations):
                continue
            _, mid = metrics(snapshot, original)
            curve.append(row(name, it, mid, run=run))
        curve.append(final)

    def write_csv(path, data):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    write_csv(out/"summary.csv", rows)
    write_csv(out/"trajectory.csv", curve)
    for r in rows:
        print(f'{r["method"]}: Dice={r["dice"]:.6f} RR05={r["RR05"]:.5f} '
              f'MR05={r["MR05"]:.5f} neg={r["neg"]} zero={r["zero"]} '
              f'optimizer_sec={r["combined_optimizer_sec"]}', flush=True)
    print(f"[ok] {out/'summary.csv'}", flush=True)
    if a.visualize:
        for name, run in runs.items():
            run_command([sys.executable, "-m", "occtetheart", "visualize", "--run-dir", str(run),
                         "--pred-mask", str(run/"pred_mask_geometric.nii.gz")],
                        out/f"{name}_visualize.log")


if __name__ == "__main__":
    main()
