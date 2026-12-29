"""Persistent synthetic mesh and NIfTI with known ground truth; optional CUDA fit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import meshio
import nibabel as nib
import numpy as np

from occtetheart.geometry import load_volume, coordinate_transform, transformed_mesh, write_mesh


def make_demo(root, case="box"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    # A connected 2x2x2 hexahedral lattice split into 48 tetrahedra.
    grid = np.stack(np.meshgrid(*[np.linspace(-.065, .065, 3)] * 3, indexing="ij"), -1)
    vertices = grid.reshape(-1, 3)
    ids = np.arange(27).reshape(3, 3, 3)
    cells = []
    pattern = [[0,1,2,6], [0,2,3,6], [0,3,7,6], [0,7,4,6], [0,4,5,6], [0,5,1,6]]
    for i,j,k in np.ndindex(2,2,2):
        corners = ids[i + np.array([0,1,1,0,0,1,1,0]),
                      j + np.array([0,0,1,1,0,0,1,1]),
                      k + np.array([0,0,0,0,1,1,1,1])]
        cells.extend(corners[np.array(pattern)])
    cells = np.array(cells)
    if np.any(np.linalg.det(vertices[cells[:,1:]] - vertices[cells[:,0,None]]) <= 0):
        raise RuntimeError("Incorrect synthetic tet orientation")
    shape = (25, 23, 21)
    spacing = np.array([1., 1.2, 1.4])
    # Nontrivial orientation and origin test spatial bookkeeping.
    angle = .4
    direction = np.array([[-np.cos(angle), -np.sin(angle), 0],
                          [-np.sin(angle), np.cos(angle), 0], [0,0,1]])
    affine = np.eye(4)
    affine[:3,:3] = direction @ np.diag(spacing)
    affine[:3,3] = [120, -33, 60]
    stretch = np.array([1.15, .90, 1.05])
    shift = np.array([.02, -.014, .009])
    target = vertices * stretch + shift
    points = (np.moveaxis(np.indices(shape), 0, -1) - (np.array(shape)-1)/2)*spacing*.01
    labels = (np.abs((points-shift)/stretch) <= .065).all(axis=-1).astype(np.uint8)
    if case == "tube":
        from occtetheart.synthetic import tube
        vertices,target,cells,shape,spacing,labels=tube()
        affine[:3,:3]=direction@np.diag(spacing)
    label = root/"target.nii.gz"
    image = nib.Nifti1Image(labels, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, label)
    volume = load_volume(label)
    mesh = meshio.Mesh(vertices, [("tetra", cells)])
    write_mesh(root/"source_local.msh", mesh)
    write_mesh(root/"source_world.msh", transformed_mesh(mesh, coordinate_transform(volume, "local", "world-mm", .01)))
    write_mesh(root/"target_local.msh", meshio.Mesh(target, [("tetra", cells)]))
    (root/"demo.json").write_text(json.dumps(dict(label_value=1, scale=.01, source_space="local",
                                                  case=case, shift=shift.tolist() if case=="box" else None,
                                                  stretch=stretch.tolist() if case=="box" else None), indent=2))
    return root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", required=True, type=Path, help="Create a new directory; no existing files overwritten")
    p.add_argument("--fit", action="store_true", help="Run the real CUDA fitting trainer")
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--mode", choices=("nvp", "vertex", "hybrid"), default="nvp")
    p.add_argument("--case",choices=("box","tube"),default="tube")
    p.add_argument("--snapshot-every",type=int,default=1)
    p.add_argument("--video-fps",type=int,default=12)
    p.add_argument("--loss-roi-z-mode",choices=("full","union","gt_nonempty_slices"),default="full")
    p.add_argument("--rebase-every",type=int,default=100)
    p.add_argument("--adaptive-support", action="store_true", help="Opt in to adaptive AABB expansion (default: zero expansion).")
    p.add_argument("--lambda-quality",type=float,default=None)
    p.add_argument("--lambda-quality-final",type=float,default=None)
    p.add_argument("--lambda-quality-mid",type=float,default=.2)
    p.add_argument("--quality-threshold",type=float,default=.8)
    p.add_argument("--quality-ramp-start",type=float,default=.25)
    p.add_argument("--global-transform",action=argparse.BooleanOptionalAction,default=True,
                   help="Enable the trainable global transform (default on; no-global-transform for pure NVP).")
    a = p.parse_args()
    root = make_demo(a.output_root.resolve(),a.case)
    print(f"[demo] {root}", flush=True)
    if a.fit:
        global_enabled = a.global_transform
        extra = [] if global_enabled else ["--no-optimize-global-transform"]
        extra += ["--adaptive-support"] if a.adaptive_support else ["--soft-boundary-width", "0"]
        q0 = a.lambda_quality if a.lambda_quality is not None else (.05 if a.case=="tube" else 3.)
        q1 = a.lambda_quality_final if a.lambda_quality_final is not None else (1. if a.case=="tube" else 3.)
        extra += ["--lambda_quality",str(q0),"--lambda_quality_final",str(q1),
                  "--quality_threshold",str(a.quality_threshold),"--quality-schedule",("phases" if a.case=="tube" else "linear"),
                  "--lambda-quality-mid",str(a.lambda_quality_mid),
                  "--quality-ramp-start",str(a.quality_ramp_start)]
        if a.case=="tube":
            extra += ["--alpha","16","--alpha-mid","32","--alpha-final","100","--halfspace-bias","0.05",
                      "--halfspace-bias-mid","0.025","--halfspace-bias-final","0.005","--sharpness-schedule","phases"]
        subprocess.run([sys.executable, "-m", "occtetheart", "fit",
                        "--mesh", str(root/"source_local.msh"), "--mesh-space", "local",
                        "--label-nifti", str(root/"target.nii.gz"), "--label-value", "1",
                        "--iterations", str(a.iterations), "--deformation-mode", a.mode,
                        "--rebase-every", str(a.rebase_every), "--render-mode", "prob_union",
                        "--loss-roi-z-mode", a.loss_roi_z_mode,
                        "--save-final-volume", "--model-path", str(root/"fit"),
                        "--snapshot-every",str(a.snapshot_every),*extra], check=True)
        runs = list((root/"fit").glob("*/training_summary.json"))
        if (root/"fit"/"training_summary.json").exists():
            runs.append(root/"fit"/"training_summary.json")
        if len(runs) != 1:
            raise RuntimeError(f"Expected one fit result in {root/'fit'}, found {len(runs)}")
        subprocess.run([sys.executable, "-m", "occtetheart", "visualize", "--run-dir",
                        str(runs[0].parent)], check=True)
        if a.snapshot_every>0:
            subprocess.run([sys.executable,"-m","occtetheart","video","--run-dir",str(runs[0].parent),"--fps",str(a.video_fps)],check=True)


if __name__ == "__main__":
    main()
