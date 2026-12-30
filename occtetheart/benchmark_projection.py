"""300-step staged projection ablations, evaluated by geometric winding Dice."""
import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys

from occtetheart.benchmark_fit import command, ARMS
from occtetheart.benchmark_vvf_refine import FINAL, run_command, checked_mesh, check_target
from occtetheart.surface_projection import phase_flags


ARMS_PROJECTION = ("projection", "no_early_regularizers", "high_nvp_lr", "xyz_then_nvp", "direct")


def build_command(case, out, seed, name, projection_weight, xyz_lr):
    base = next(arm for arm in ARMS if arm[0] == "batch16k")
    cmd = command(case, out, 300, seed, (name, *base[1:]))
    cmd[cmd.index("--snapshot-every")+1] = "25"
    cmd += ["--save-final-volume", "--no-timestamp-output"]
    if name != "direct":
        cmd += ["--projection-weight", str(projection_weight),
                "--projection-only-steps", "100", "--projection-until", "200"]
    if name == "no_early_regularizers":
        cmd[cmd.index("--lambda_quality")+1] = "0"
        cmd += ["--projection-no-early-surface"]
    elif name == "high_nvp_lr":
        cmd += ["--inn_lr_init", ".001"]
    elif name == "xyz_then_nvp":
        cmd += ["--projection-vertex-steps", "100",
                "--position_lr_init", str(xyz_lr), "--position_lr_final", str(xyz_lr)]
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-dir", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--projection-weight", type=float, default=.1)
    p.add_argument("--arms", nargs="+", choices=ARMS_PROJECTION, default=ARMS_PROJECTION[:-1],
                   help="Default: staged control and the three new ablations. Add direct for occupancy-only.")
    p.add_argument("--xyz-lr", type=float, default=.001,
                   help="Constant local-coordinate Adam LR for the first 100 XYZ steps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-device", default="cuda")
    p.add_argument("--visualize", action="store_true")
    a = p.parse_args()
    if not math.isfinite(a.projection_weight) or a.projection_weight <= 0:
        p.error("Projection weight must be finite and positive")
    if not math.isfinite(a.xyz_lr) or a.xyz_lr <= 0:
        p.error("XYZ learning rate must be finite and positive")
    from occtetheart.volume_baseline import evaluate, tets_of, save_mask
    from occtetheart.geometry import load_volume, foreground

    case = a.case_dir.resolve()
    meta = json.loads((case/"demo.json").read_text())
    if meta["label_value"] != 1 or meta["scale"] != .01:
        p.error("Expected existing demo with label=1, scale=.01, local source mesh")
    source = case/"source_local.msh"
    original = checked_mesh(source)
    ref = load_volume(case/"target.nii.gz")
    gt = foreground(ref["array"], [1])
    root = Path(os.getenv("ROOT", "/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart"))
    out = (a.out or root/"outputs"/datetime.now().strftime("projection_%Y%m%d_%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"[output] {out}", flush=True)
    commands = {name: build_command(case, out, a.seed, name, a.projection_weight, a.xyz_lr)
                for name in a.arms}
    (out/"commands.json").write_text(json.dumps(commands, indent=2))
    seconds = {name: run_command(cmd, out/f"{name}.log") for name, cmd in commands.items()}

    def metrics(path):
        mesh = checked_mesh(path, original)
        return evaluate(mesh.points, tets_of(mesh), ref, .01, gt, a.eval_device)

    def row(name, iteration, result, summary=None, run=None):
        return dict(method=name, iteration=iteration, winding_dice=result["geometric_dice"],
                    soft_occ_threshold_dice=None if summary is None else summary.get("hard_dice_score"),
                    RR05=result["radius_ratio_p05"], MR05=result["mean_ratio_p05"],
                    RR50=result["radius_ratio_p50"], MR50=result["mean_ratio_p50"],
                    RR_lt_02=result["radius_ratio_lt_0p2_count"],
                    neg=result["negative_signed_volume_count"], zero=result["zero_signed_volume_count"],
                    fp=result["false_positive_voxels"], fn=result["false_negative_voxels"],
                    optimizer_sec=None if summary is None else summary["iterations_sec"],
                    process_sec=seconds.get(name) if summary is not None else None,
                    stage_timings=None if summary is None else json.dumps(summary["stage_timings"]),
                    run=str(run or ""))
    _, initial = metrics(source)
    rows = [row("initial", 0, initial)]
    curve = []
    for name in commands:
        run = out/name
        checked_mesh(run/"tetra_initial_local.msh", original, same_points=True)
        check_target(run/"gt_mask.nii.gz", ref, gt)
        s = json.loads((run/"training_summary.json").read_text())
        if (set(s["optimizer_groups"]) != {"inn_network"} or s["reference_trainable"]
                or s["deformation_code_trainable"] or s["iterations"] != 300 or s["rebase_count"] != 2):
            raise RuntimeError(f"Unexpected fitting configuration: {run}")
        hist = [json.loads(x) for x in (run/"loss_history.jsonl").read_text().splitlines()][1:]
        if len(hist) != 300:
            raise RuntimeError(f"Incomplete fit: {run}")
        for i, record in enumerate(hist, 1):
            proj, occ = phase_flags(i, 100, 200, a.projection_weight if name != "direct" else 0.)
            expected_mode = "vertex" if name == "xyz_then_nvp" and i <= 100 else "nvp"
            expected_group = "_xyz" if expected_mode == "vertex" else "inn_network"
            if (record["deformation_mode"] != expected_mode or record["optimizer_groups"] != [expected_group]):
                raise RuntimeError(f"Incorrect optimizer group: {run}, iter={i}")
            if name == "no_early_regularizers" and i <= 100 and (
                record["quality_weight"] != 0 or record["surface_smooth_weight"] != 0
            ):
                raise RuntimeError(f"Early regularizers unexpectedly enabled: {run}, iter={i}")
            if (record["iteration"] != i or record["projection_active"] != proj
                    or record["occupancy_active"] != occ or
                    (not occ and (record["pair_voxels"] != 0 or record["soft_dice_score"] is not None))):
                raise RuntimeError(f"Incorrect objective schedule: {run}, iter={i}")
        curve.append(row(name, 0, initial, run=run))
        seen = set()
        for path in sorted((run/"trajectory").glob("iter_*.msh")):
            it = int(path.stem.split("_")[-1])
            if it in (0, 300):
                continue
            _, result = metrics(path)
            seen.add(it)
            curve.append(row(name, it, result, run=run))
        if not {100, 200}.issubset(seen):
            raise RuntimeError(f"Missing phase snapshots: {run}")
        pred, result = metrics(run/FINAL)
        save_mask(run/"pred_mask_geometric.nii.gz", pred, ref)
        (run/"geometric.json").write_text(json.dumps(result, indent=2))
        final = row(name, 300, result, s, run)
        rows.append(final)
        curve.append(final)
    for path, data in ((out/"summary.csv", rows), (out/"trajectory.csv", curve)):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for r in rows:
        print(f'{r["method"]}: winding_dice={r["winding_dice"]:.6f} '
              f'soft_occ_threshold_dice={r["soft_occ_threshold_dice"]} RR05={r["RR05"]:.5f} '
              f'MR05={r["MR05"]:.5f} neg={r["neg"]} zero={r["zero"]} '
              f'optimizer_sec={r["optimizer_sec"]} stage_timings={r["stage_timings"]}', flush=True)
    print(f"[ok] {out/'summary.csv'} (winding_dice is the comparison metric)", flush=True)
    if a.visualize:
        for name in commands:
            run = out/name
            run_command([sys.executable, "-m", "occtetheart", "visualize", "--run-dir", str(run),
                         "--pred-mask", str(run/"pred_mask_geometric.nii.gz")], out/f"{name}_visualize.log")


if __name__ == "__main__":
    main()
