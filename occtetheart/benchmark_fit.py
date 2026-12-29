"""同一输入逐组运行，计时只取训练迭代，几何评估单独执行。"""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

# 每组相对 parent 只改变一项。最后一组仅用于诊断。
# name, parent, global, snapshot, tile, pair batch, surface
ARMS = [
    ("frames", "", True, 1, 12, 2048, True),
    ("global", "frames", True, 0, 12, 2048, True),
    ("nvp", "global", False, 0, 12, 2048, True),
    ("tile6", "nvp", False, 0, 6, 2048, True),
    ("batch16k", "tile6", False, 0, 6, 16384, True),
    ("no_surface", "batch16k", False, 0, 6, 16384, False),
]


def command(case, out, steps, seed, arm):
    name, _, use_global, snapshot, tile, batch, surface = arm
    return [sys.executable, "-m", "occtetheart", "fit",
            "--mesh", str(case/"source_local.msh"), "--mesh-space", "local",
            "--label-nifti", str(case/"target.nii.gz"), "--label-value", "1",
            "--target-rescale", ".01", "--model-path", str(out/name),
            "--iterations", str(steps), "--seed", str(seed), "--rebase-every", "100",
            "--deformation-mode", "nvp", "--snapshot-every", str(snapshot),
            "--optimize-global-transform" if use_global else "--no-optimize-global-transform",
            "--occupancy-backend", "batched", "--block-size", *([str(tile)]*3),
            "--block-pair-batch-size", str(batch), "--max-pair-voxels", "4194304",
            "--render-mode", "prob_union", "--soft-boundary-width", "0",
            "--loss-roi-z-mode", "full", "--alpha", "16", "--alpha-mid", "32",
            "--alpha-final", "100", "--halfspace-bias", ".05", "--halfspace-bias-mid", ".025",
            "--halfspace-bias-final", ".005", "--sharpness-schedule", "phases",
            "--lambda_quality", ".05", "--lambda-quality-mid", ".2", "--lambda_quality_final", "1",
            "--quality-schedule", "phases", "--lambda_surface_smooth", ".001" if surface else "0"]


def summarize(case, out, arm, steps, device):
    import meshio
    from occtetheart.volume_baseline import evaluate, tets_of, load_volume, foreground
    name, parent, use_global, *_ = arm
    summary_path, = (out/name).rglob("training_summary.json")
    run = summary_path.parent
    s = json.loads(summary_path.read_text())
    groups = {"inn_network"}
    if use_global:
        groups.update(("global_translation", "global_quaternion", "global_raw_scale"))
    if (set(s["optimizer_groups"]) != groups or s["reference_trainable"]
            or s["deformation_code_trainable"] or s["rebase_count"] != (steps-1)//100):
        raise RuntimeError(f"Unexpected optimizer or rebase state in {summary_path}")
    hist = [json.loads(line) for line in (run/"loss_history.jsonl").read_text().splitlines()]
    hist = [x for x in hist if x["iteration"] > 0]
    if len(hist) != steps:
        raise RuntimeError("Incomplete loss history")
    ref = load_volume(case/"target.nii.gz")
    mesh = meshio.read(run/"tetra_final_soft_volume_rebase.msh")
    _, geo = evaluate(mesh.points[:, :3], tets_of(mesh), ref, .01, foreground(ref["array"], [1]), device)
    (run/"geometric.json").write_text(json.dumps(geo, indent=2))
    return dict(name=name, parent=parent, ms_step=round(s["ms_per_step"],3),
                it_s=round(1000/s["ms_per_step"],3), dice=round(geo["geometric_dice"],6),
                neg=geo["negative_signed_volume_count"], zero=geo["zero_signed_volume_count"],
                RR05=round(geo["radius_ratio_p05"],5), MR05=round(geo["mean_ratio_p05"],5),
                peak_MB=round(s["peak_cuda_memory_allocated_mb"],1),
                M_pair_vox=round(mean(x["pair_voxels"] for x in hist)/1e6,3),
                batches=round(mean(x["num_pair_batches"] for x in hist),2),
                recompute_steps=sum(x["checkpoint_pair_batches"] for x in hist),
                groups="+".join(sorted(groups)), run=str(run), samples=s["sample_count"],
                **{k+"_ms": round(v,3) for k,v in s["sampled_phase_ms"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-dir", type=Path, help="已有 tube 目录，内含 source_local.msh 和 target.nii.gz")
    p.add_argument("--out", type=Path)
    p.add_argument("--iterations", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--arms", nargs="+", choices=[a[0] for a in ARMS])
    p.add_argument("--eval-device", default="cuda")
    args = p.parse_args()
    if args.iterations < 1:
        p.error("iterations must be positive")
    root = Path(os.getenv("ROOT", "/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart"))
    out = (args.out or root/"outputs"/datetime.now().strftime("speed_%Y%m%d_%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"[output] {out}", flush=True)
    case = args.case_dir.resolve() if args.case_dir else out/"case"
    if not args.case_dir:
        subprocess.run([sys.executable, "-m", "occtetheart", "demo", "--case", "tube",
                        "--output-root", str(case)], check=True)
    for f in ("source_local.msh", "target.nii.gz"):
        if not (case/f).is_file():
            p.error(f"Missing {case/f}")
    if (case/"demo.json").exists():
        meta = json.loads((case/"demo.json").read_text())
        if meta["label_value"] != 1 or meta["scale"] != .01:
            p.error("Expected tube convention: label=1, scale=.01")
    arms = [arm for arm in ARMS if not args.arms or arm[0] in args.arms]
    cmds = {a[0]: command(case, out, args.iterations, args.seed, a) for a in arms}
    (out/"commands.json").write_text(json.dumps(cmds, indent=2))
    os.environ.setdefault("OCC_SAMPLE_EVERY", "10")
    failed = []
    completed = []
    # Finish all training processes before the evaluator opens a CUDA context.
    for name, cmd in cmds.items():
        print(f"[fit] {name}  {out/name}.log", flush=True)
        with (out/f"{name}.log").open("w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        if result.returncode:
            failed.append(name)
            print((out/f"{name}.log").read_text(errors="replace")[-1200:], flush=True)
        else:
            completed.append(name)
    with (out/"summary.csv").open("w", newline="") as f:
        writer = None
        for arm in arms:
            if arm[0] not in completed:
                continue
            try:
                row = summarize(case, out, arm, args.iterations, args.eval_device)
            except Exception as exc:
                failed.append(arm[0])
                print(f"[eval error] {arm[0]} {exc!r}", flush=True)
                continue
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(" ".join(f"{k}={v}" for k,v in row.items() if k not in ("groups","run")), flush=True)
    print(out/"summary.csv")
    if failed:
        raise SystemExit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
