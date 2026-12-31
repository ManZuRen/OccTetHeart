"""Versatile Volume Fitting, using an isosurface of the same NIfTI mask.

The published GeoGram solver is unchanged. This adapter only converts inputs,
validates connectivity, evaluates both meshes on the original voxel grid,
and exports the ordinary OccTetHeart visualization artifacts.
"""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import time

import meshio
import numpy as np
import nibabel as nib

from occtetheart.geometry import (
    SPACES, load_volume, foreground, grid_spacing, grid_origin,
    coordinate_transform, transformed_mesh,
)
from occtetheart.visualize import surface
from compute_msh_nii_geometric_dice import (
    _make_grid_points_zyx, points_inside_closed_surface,
    points_inside_closed_surface_torch,
)
from tet_mesh_quality import tetra_metrics


def write_msh(path, points, tets):
    meshio.write(path, meshio.Mesh(points, [("tetra", tets)]),
                 file_format="gmsh22", binary=False)


def mask_surface(gt_zyx, ref, scale):
    from skimage.measure import marching_cubes
    # Foreground is defined at voxel centers; the .5 level is halfway across
    # neighboring voxel centers. Padding closes surfaces touching image edges.
    if not gt_zyx.any():
        raise ValueError("The selected label is empty")
    xyz = gt_zyx.transpose(2, 1, 0).astype(np.float32)
    v, f, _, _ = marching_cubes(np.pad(xyz, 1), level=.5, allow_degenerate=False)
    spacing = grid_spacing(ref, scale)
    v = (v.astype(np.float64) - 1.) * spacing + grid_origin(ref["size_xyz"], spacing)
    # Orient surface consistently outward (MC orientation can depend on convention).
    tri = v[f]
    if np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() < 0:
        f = f[:, [0, 2, 1]]
    return v, f


def write_obj(path, v, f):
    with path.open("w") as stream:
        np.savetxt(stream, v, fmt="v %.17g %.17g %.17g")
        np.savetxt(stream, f+1, fmt="f %d %d %d")


def tets_of(mesh):
    if any(c.type.startswith("tetra") and c.type != "tetra" for c in mesh.cells):
        raise ValueError("Only linear tetrahedra are supported")
    if any(c.type in ("hexahedron", "wedge", "pyramid", "voxel") for c in mesh.cells):
        raise ValueError("This comparison accepts pure tetrahedral volume meshes")
    c = mesh.get_cells_type("tetra")
    if not len(c):
        raise ValueError("No tetrahedra found")
    return np.asarray(c, dtype=np.int64)


def positive_input(v, c):
    c = c.copy()
    d = np.linalg.det(v[c[:, 1:]] - v[c[:, 0, None]])
    if np.any(d == 0) or not np.isfinite(d).all():
        raise ValueError("Degenerate or nonfinite initial tetrahedron")
    # VTK orientation expected by upstream. Only correct a globally reversed
    # convention; mixed signs may represent real initial inversions.
    neg = d < 0
    if neg.any() and not neg.all():
        raise ValueError("Mixed initial orientations; repair or validate the input rather than hiding inverted elements")
    c[neg] = c[neg][:, [1, 0, 2, 3]]
    return c, int(neg.sum())


def connectivity_signature(c):
    c = np.sort(c, axis=1)
    return c[np.lexsort(c.T[::-1])]


def validate_solver_output(initial, output, v, c):
    # GeoGram saves input.mesh after loading; verify vertex indexing before
    # using original cell order (otherwise orientation comparisons are invalid).
    loaded = meshio.read(initial)
    if loaded.points.shape != v.shape or not np.allclose(loaded.points, v, rtol=1e-6, atol=1e-9):
        raise RuntimeError("Solver changed input vertex order or coordinates")
    expected = connectivity_signature(c)
    for m in (loaded, output):
        ct = tets_of(m)
        if m.points.shape != v.shape or ct.shape != c.shape or not np.array_equal(connectivity_signature(ct), expected):
            raise RuntimeError("Solver changed tetrahedral connectivity or vertex count")
    if not np.isfinite(output.points).all():
        raise RuntimeError("Nonfinite solver result")
    return np.asarray(output.points, dtype=np.float64)


def quality(v, c):
    vals = [tetra_metrics(v[t]) for t in c]
    mr = np.array([x["mean_ratio"] for x in vals])
    rr = np.array([x["radius_ratio"] for x in vals])
    vol = np.array([x["signed_volume"] for x in vals])
    return dict(num_tetrahedra=len(c), mean_ratio_p05=float(np.percentile(mr, 5)),
                mean_ratio_p50=float(np.median(mr)), radius_ratio_p05=float(np.percentile(rr, 5)),
                radius_ratio_p50=float(np.median(rr)), radius_ratio_lt_0p2_count=int((rr < .2).sum()),
                negative_signed_volume_count=int((vol < 0).sum()),
                zero_signed_volume_count=int((vol == 0).sum()))


def winding_mask(sv, sf, ref, scale, shape_zyx, device):
    """Common geometric evaluator for both volume boundaries and surface meshes."""
    pts = _make_grid_points_zyx(shape_zyx, grid_origin(ref["size_xyz"], grid_spacing(ref, scale)),
                              grid_spacing(ref, scale))
    # Under a closed boundary model, points outside its AABB have zero occupancy.
    # Add tiny slack for boundary points and use the project's common winding evaluator.
    keep = ((pts >= sv.min(0)-1e-10) & (pts <= sv.max(0)+1e-10)).all(1)
    pred = np.zeros(len(pts), bool)
    if keep.any():
        if device == "cpu":
            pred[keep] = points_inside_closed_surface(pts[keep], sv, sf, 2048, 256, .5)
        else:
            pred[keep] = points_inside_closed_surface_torch(pts[keep], sv, sf, 2048, 256, .5, device)
    return pred.reshape(shape_zyx)


def evaluate(v, c, ref, scale, gt, device):
    sv, sf = surface(meshio.Mesh(v, [("tetra", c)]))
    pred = winding_mask(sv, sf, ref, scale, gt.shape, device)
    tp = int((pred & gt).sum())
    fp, fn = int(pred.sum())-tp, int(gt.sum())-tp
    return pred, dict(geometric_dice=2*tp/max(1, 2*tp+fp+fn),
                      false_positive_voxels=fp, false_negative_voxels=fn,
                      pred_voxels=int(pred.sum()), gt_voxels=int(gt.sum()), **quality(v,c))


def save_mask(path, mask, ref):
    image = nib.Nifti1Image(mask.transpose(2,1,0).astype(np.uint8), ref["affine"])
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-dir", type=Path, help="Existing synthetic case; consumes source_local.msh, target.nii.gz and demo.json only")
    p.add_argument("--mesh", type=Path)
    p.add_argument("--label-nifti", type=Path)
    p.add_argument("--mesh-space", choices=SPACES, default="local")
    p.add_argument("--label-value", type=int)
    p.add_argument("--target-rescale", type=float)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--binary", type=Path)
    p.add_argument("--solver-iterations", type=int, default=100, help="VVF outer iteration cap; early convergence may stop earlier")
    p.add_argument("--compare-run", type=Path, help="Optional completed OccTetHeart run on exactly the same source and mask")
    p.add_argument("--device", default="cpu", help="Device for geometric evaluation only; solver is CPU/OpenMP")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--no-visualize", action="store_true")
    p.add_argument("--trajectory", action="store_true", help="Record actual VVF outer-iteration states using its monitoring callback.")
    a = p.parse_args()
    if a.threads < 1 or a.solver_iterations < 1:
        p.error("--threads and --solver-iterations must be positive")
    if a.case_dir:
        if a.mesh or a.label_nifti:
            p.error("Use either --case-dir or --mesh/--label-nifti")
        meta = json.loads((a.case_dir/"demo.json").read_text())
        a.mesh = a.case_dir/"source_local.msh"
        a.label_nifti = a.case_dir/"target.nii.gz"
        a.mesh_space = "local"
        if a.label_value is None: a.label_value = meta["label_value"]
        if a.target_rescale is None: a.target_rescale = meta["scale"]
    if not a.mesh or not a.label_nifti:
        p.error("Provide --case-dir or both --mesh and --label-nifti")
    scale = .01 if a.target_rescale is None else a.target_rescale
    label = 1 if a.label_value is None else a.label_value
    ref = load_volume(a.label_nifti)
    gt = foreground(ref["array"], [label])
    source = transformed_mesh(meshio.read(a.mesh), coordinate_transform(ref, a.mesh_space, "local", scale))
    v = np.asarray(source.points[:, :3], dtype=np.float64)
    c, corrected = positive_input(v, tets_of(source))
    target_v, target_f = mask_surface(gt, ref, scale)
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_msh(out/"tetra_initial_local.msh", v, c)
    meshio.write(out/"source.mesh", meshio.Mesh(v,[("tetra",c)]),file_format="medit")
    write_obj(out/"target.obj", target_v, target_f)
    save_mask(out/"gt_mask.nii.gz", gt, ref)
    summary = dict(method="Versatile Volume Fitting", protocol="official geogram_smooth, NIfTI marching cubes level 0.5, no smoothing or extra registration",
        label_nifti=str(a.label_nifti.resolve()), label_value=label, target_rescale=scale,
        mesh_space="local", input_mesh=str(a.mesh.resolve()), input_reoriented_tetrahedra=corrected,
        target_surface_vertices=len(target_v), target_surface_faces=len(target_f),
        output_type="tetrahedral", solver_iteration_cap=a.solver_iterations, omp_threads=a.threads)
    (out/"input_summary.json").write_text(json.dumps(summary, indent=2))
    if a.prepare_only:
        print("[prepared]", out)
        return
    root = Path(os.environ.get("VVF_ROOT", "/mnt/nas/PrivateSpace/limingxuan/z/OccTetHeart/third_party/vvf"))
    binary_name = "geogram_smooth_trajectory" if a.trajectory else ("geogram_smooth" if a.solver_iterations == 100 else "geogram_smooth_capped")
    binary = (a.binary or root/"build/bin"/binary_name).resolve()
    if not binary.is_file():
        raise FileNotFoundError(f"Solver missing: {binary}. Run scripts/setup_volume_baseline.sh")
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
    solver_cmd = [str(binary), str(out/"source.mesh"), str(out/"target.obj")]
    if a.trajectory or a.solver_iterations != 100:
        solver_cmd.append(str(a.solver_iterations))
    start = time.perf_counter()
    with (out/"solver.log").open("w") as log:
        subprocess.run(solver_cmd,
                       cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.perf_counter()-start
    solver_log = (out/"solver.log").read_text(errors="replace")
    if (a.trajectory or a.solver_iterations != 100) and f"[occ-vvf] outer_iteration_cap={a.solver_iterations}\n" not in solver_log:
        raise RuntimeError("Capped VVF binary did not confirm the requested iteration cap")
    result = meshio.read(out/"output.mesh")
    final = validate_solver_output(out/"input.mesh", result, v, c)
    write_msh(out/"tetra_final_soft_volume_rebase.msh", final, c)
    logged_steps = solver_log.count("Optimization iteration #")
    solver_sec = elapsed
    if a.trajectory:
        match = re.search(r"\[occ-vvf\] solver_sec=([0-9.eE+-]+)", solver_log)
        if not match or logged_steps < 1:
            raise RuntimeError("VVF trajectory binary did not report its actual solver time/iterations")
        solver_sec = float(match.group(1))
        raw = out/"trajectory_raw"
        paths = sorted(raw.glob("iter_*.mesh"), key=lambda p: int(p.stem.split("_")[-1]))
        if [int(p.stem.split("_")[-1]) for p in paths] != list(range(logged_steps+1)):
            raise RuntimeError("VVF callback trajectory is incomplete")
        trajectory = out/"trajectory"
        trajectory.mkdir()
        for step, path in enumerate(paths):
            snapshot = validate_solver_output(out/"input.mesh", meshio.read(path), v, c)
            if step == 0 and not np.allclose(snapshot, v, rtol=1e-6, atol=1e-9):
                raise RuntimeError("VVF callback initial mesh mismatch")
            if step == logged_steps and not np.allclose(snapshot, final, rtol=1e-6, atol=1e-9):
                raise RuntimeError("VVF callback final mesh mismatch")
            write_msh(trajectory/f"iter_{step:06d}.msh", snapshot, c)
        # The final frame is precisely the saved solver result.
        write_msh(trajectory/f"iter_{logged_steps:06d}.msh", final, c)
    _, initial = evaluate(v,c,ref,scale,gt,a.device)
    pred, fitted = evaluate(final,c,ref,scale,gt,a.device)
    save_mask(out/"pred_mask_final.nii.gz", pred, ref)
    sha_path = binary.parent.parent/"upstream_commit.txt"
    summary.update(initial=initial, final=fitted, optimizer_wall_time_sec=solver_sec, solver_process_sec=elapsed,
                   solver_command=solver_cmd, logged_outer_iterations=logged_steps,
                   initial_geometric_dice=initial["geometric_dice"], final_geometric_dice=fitted["geometric_dice"],
                   upstream_commit=sha_path.read_text().strip() if sha_path.exists() else None,
                   connectivity_preserved=True, iterations=logged_steps,
                   visualization_trajectory="actual outer-iteration callback" if a.trajectory else "initial/final only",
                   optimizer_timing_scope="smoother.run including monitoring callback, excluding snapshot disk writes" if a.trajectory else "solver process")
    (out/"training_summary.json").write_text(json.dumps(summary, indent=2))
    comparison = {"VersatileVolumeFitting": summary}
    if a.compare_run:
        run = a.compare_run
        initial_mesh = meshio.read(run/"tetra_initial_local.msh")
        ini = tets_of(initial_mesh)
        if initial_mesh.points.shape != v.shape or not np.allclose(initial_mesh.points, v, atol=1e-7, rtol=1e-6) or not np.array_equal(connectivity_signature(ini), connectivity_signature(c)):
            raise ValueError("--compare-run initial mesh is not identical to the baseline source")
        fitgt = load_volume(run/"gt_mask.nii.gz")
        if not np.array_equal(fitgt["array"]>0, gt) or not np.allclose(fitgt["affine"],ref["affine"]):
            raise ValueError("--compare-run target mask differs")
        fm = meshio.read(run/"tetra_final_soft_volume_rebase.msh")
        fc = tets_of(fm)
        _, oc = evaluate(fm.points,fc,ref,scale,gt,a.device)
        ours = json.loads((run/"training_summary.json").read_text())
        comparison["OccTetHeart"] = dict(initial=initial, final=oc,
            optimizer_wall_time_sec=ours.get("training_loop_wall_time_sec"), run=str(run.resolve()))
    (out/"comparison.json").write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison,indent=2))
    if not a.no_visualize:
        import sys
        subprocess.run([sys.executable,"-m","occtetheart","visualize","--run-dir",str(out)],check=True)


if __name__ == "__main__":
    main()
