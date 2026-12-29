"""Prepare an aligned local tetrahedral mesh, or convert coordinate frames."""
import argparse
import json
from pathlib import Path
import meshio
import numpy as np

from occtetheart.geometry import (
    SPACES, load_volume, coordinate_metadata, coordinate_transform,
    transformed_mesh, write_mesh,
)
from utils.template_registration import (
    load_template_registration_inputs, align_template_mesh_to_label,
    label_boundary_direction_points_with_z_bounds,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh", required=True, type=Path)
    p.add_argument("--label-nifti", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--scale", type=float, default=0.01, help="mm to model units")
    p.add_argument("--from-space", choices=SPACES, help="Required for coordinate conversion")
    p.add_argument("--to-space", choices=SPACES, default="local")
    p.add_argument("--register", action="store_true", help="PCA + similarity ICP of an unaligned template to target")
    p.add_argument("--labels", type=float, nargs="+", default=[2])
    p.add_argument("--template-scale", default="auto", help="Multiplier before ICP or auto based on PCA extents")
    p.add_argument("--scale-min", type=float, default=.35)
    p.add_argument("--scale-max", type=float, default=2.5)
    p.add_argument("--source-points", type=int, default=6000)
    p.add_argument("--target-points", type=int, default=8000)
    p.add_argument("--coarse-points", type=int, default=5000)
    p.add_argument("--maxiter", type=int, default=120)
    p.add_argument("--trim", type=float, default=.88)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--z-constraint", action="store_true", help="Constrain along LOCAL slice axis (sparse scans only)")
    a = p.parse_args()
    if a.output.resolve() == a.mesh.resolve():
        p.error("Use a distinct output path")
    if a.output.exists() or a.output.with_suffix(".json").exists():
        p.error("Output exists; choose a fresh path")
    if a.output.suffix != ".msh":
        p.error("Output must be .msh")
    volume = load_volume(a.label_nifti)
    report = dict(input=str(a.mesh.resolve()), reference=str(a.label_nifti.resolve()),
                  output=str(a.output.resolve()), output_space=a.to_space, coordinates=coordinate_metadata(volume, a.scale))
    if a.register:
        if a.from_space is not None or a.to_space != "local":
            p.error("Registration expects an independent template, and outputs local coordinates")
        if not (0 < a.scale_min <= a.scale_max and 0 < a.trim <= 1):
            p.error("Invalid ICP scale limits or trim")
        if min(a.source_points, a.target_points, a.coarse_points, a.maxiter) <= 0:
            p.error("ICP sample counts and maxiter must be positive")
        mesh, nodes, faces, samples = load_template_registration_inputs(a.mesh, a.source_points, a.seed)
        if a.template_scale == "auto":
            dst, _ = label_boundary_direction_points_with_z_bounds(a.label_nifti, a.labels, a.scale, "local")
            def extent(points):
                return np.sqrt(np.mean(((points - points.mean(axis=0))**2).sum(axis=1)))
            source_extent = extent(samples)
            if source_extent <= 0:
                p.error("Degenerate template")
            unit_scale = extent(dst) / source_extent
        else:
            unit_scale = float(a.template_scale)
        if not np.isfinite(unit_scale) or unit_scale <= 0:
            p.error("Template scale must be finite and positive")
        # All ICP search bounds are relative to this coarse unit conversion.
        record = align_template_mesh_to_label(
            mesh, nodes * unit_scale, faces, samples * unit_scale,
            a.label_nifti, a.output, a.output.with_suffix(".registration.json"),
            a.labels, a.scale, a.target_points, a.coarse_points, a.maxiter,
            1e-7, a.trim, a.scale_min, a.scale_max, a.seed,
            z_constraint=a.z_constraint, target_space="local")
        report.update(mode="register", template_pre_scale=unit_scale, registration=record,
                      total_similarity_scale=unit_scale * record["icp_scale"])
    else:
        if a.from_space is None:
            p.error("--from-space is required without --register")
        matrix = coordinate_transform(volume, a.from_space, a.to_space, a.scale)
        write_mesh(a.output, transformed_mesh(meshio.read(a.mesh), matrix))
        report.update(mode="convert", input_space=a.from_space, transform=matrix.tolist())
    a.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
