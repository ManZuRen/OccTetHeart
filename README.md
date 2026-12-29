# OccTetHeart

**[中文部署与维护指南](GUIDE_CN.md)** — coordinate frames, preparation/ICP, synthetic demo, fitting and evaluation.

OccTetHeart reconstructs cardiac tetrahedral volume meshes from 3D segmentation supervision. Starting from a template or an aligned tetrahedral mesh, it renders a differentiable occupancy field on the target NIfTI grid and optimizes the mesh with occupancy and geometric regularization losses.

This repository contains the research implementation accompanying the OccTetHeart method. Run all commands from the repository root.

## Framework

<p align="center">
  <img src="assets/framework1.png" alt="OccTetHeart framework" width="100%">
</p>

<p align="center">
  <a href="assets/framework1.pdf">View the framework figure as PDF</a>
</p>

## Demo Video

<p align="center">
  <a href="https://github.com/ManZuRen/OccTetHeart/raw/refs/heads/main/assets/demo-video-latest.mp4">
    <img src="assets/demo-video-latest-preview.jpg" alt="Watch the OccTetHeart demo video" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://github.com/ManZuRen/OccTetHeart/raw/refs/heads/main/assets/demo-video-latest.mp4"><strong>▶ Play the full OccTetHeart demo (MP4, 2:27)</strong></a>
</p>

## Results

### ACDC Result

![ACDC result](assets/demo-acdc.gif)

### Motion2011 Result

![Motion2011 result](assets/demo-motion2011.gif)

### Whole-Heart Result

![Whole-heart result](assets/demo-wholeheart.gif)

## Method

OccTetHeart uses:

- a deformable tetrahedral volume mesh;
- a differentiable soft occupancy renderer based on tetrahedral half-spaces;
- 3D Dice and L1 supervision from NIfTI label volumes;
- non-inversion, tetrahedral quality, and boundary-surface regularization;
- optional global translation, rotation and per-axis scaling and periodic mesh rebasing.

The current fitting path uses `train_tet_soft_volume_rebase_nvp_global_clean.py`. The simpler trainer is retained for compatibility with the whole-heart workflow.

## Installation

For a Linux GPU server, load a visible NVIDIA GPU, CUDA Toolkit 12.4 (including nvcc), a compatible C++ compiler, Git and Python 3.10–3.12 with venv. Run from the repository root.

```bash
bash scripts/setup.sh
source .venv/bin/activate
python -m occtetheart --help
```

The script creates a project venv and installs PyTorch 2.5.1+cu124, tiny-cuda-nn v2.0 and `requirements-fit.txt`. It checks the dependencies, runs synthetic tests, then exercises CUDA gradients and a two-iteration fit with a rebase and export. No patient data is used. It leaves drivers and system packages alone. The old `environment.yml` and `requirements.txt` describe the inherited research environment. The fit workflow does not require simple-knn or Nerfstudio.

- Select an interpreter or toolkit with `PYTHON=python3.11 CUDA_HOME=/usr/local/cuda-12.4 bash scripts/setup.sh`.
- Set `TCNN_SRC` to a local recursive tiny-cuda-nn v2.0 checkout if the server cannot clone GitHub. PyPI and PyTorch wheel access or equivalent caches are still needed. Set `MAX_JOBS=2` to reduce compiler memory use.
- For CPU checks and rendering, use `bash scripts/setup.sh --cpu-test` and `source .venv-cpu/bin/activate`. The trainers require CUDA.
- Set `OCC_TEST_OUTPUT_DIR=/your/output/smoke_tests` to keep the render round-trip and CUDA fit meshes, masks and summaries. Each run gets a unique directory and is retained after the tests exit. This works with `scripts/setup.sh` and with `python -m unittest discover -s tests -v` / `python -m tests.cuda_smoke` directly. Without the variable, these tests clean up their temporary files.
- Re-run the numerical diagnostics with `python -m tests.probe_occupancy`. See [experiment notes](EXPERIMENTS.md) before comparing to older runs.

## Code map

Use `python -m occtetheart COMMAND --help`. Existing script names remain available.

| Command | Purpose | Relevant code |
| --- | --- | --- |
| fit | Fit one aligned mesh or register a template, then optimize | `train_tet_soft_volume_rebase_nvp_global_clean.py` |
| acdc / ghd | Batch local meshes with dataset-specific naming and block sizes | `occtetheart/acdc.py` |
| motion | Sequential frame fitting | `batch_train_motion2011_template.py` |
| whole / whole-batch / template-batch | Workflows using the earlier trainer | `train_tet_soft_volume_rebase_nvp.py` |
| render / dice / quality | Soft occupancy, independent geometric Dice, element quality | `render_tet_soft_volume.py`, `compute_msh_nii_geometric_dice.py`, `eval_tet_mesh.py` |

Follow a case through `utils/template_registration.py` (alignment), `utils/volume_training_helpers.py` (coordinates and ROI), `scene/nvp_model.py` (deformation), `gaussian_renderer/tetra_soft_occ_grid.py` (soft occupancy), then `scene/hierarchical_tetrahedra_model.py` (regularization and rebase). The historical projection option `hashgrid` instantiates a 2D **DenseGrid** per coupling layer.

## Input

The single-case trainer requires a target label volume:

- `--label-nifti`: a NIfTI label volume (`.nii` or `.nii.gz`);
- `--label-value`: the foreground label, such as `2` for ACDC myocardium.

Provide one of the following mesh inputs:

- `--template-msh`: a template tetrahedral mesh registered to the target before optimization;
- `--mesh`: an already aligned tetrahedral mesh; add `--mesh-is-local` if it is already in OccTetHeart's centered training coordinates.

The default scale is `0.01`. Specify `--mesh-space` explicitly: local, world-mm, voxel, image-mm or centered-direction (historical default). The preferred `prepare --register` route outputs local coordinates. `--mesh-is-local` is an alias for local. CLI fit defaults to NVP-only reference deformation; `--deformation-mode vertex` reproduces the old direct-vertex path, while historical scripts keep their original default. Keep the scale consistent across fitting (`--target-rescale`), rendering (`--physical-scale`) and geometric Dice (`--target-rescale`).

## Training

Single-case reconstruction from a template:

```bash
python -m occtetheart fit \
  --template-msh path/to/template.msh \
  --label-nifti path/to/label.nii.gz \
  --label-value 2 \
  --model-path outputs/case001 \
  --iterations 2000 \
  --rebase-every 100 \
  --save-final-volume
```

Training from an aligned local mesh:

```bash
python -m occtetheart fit \
  --mesh path/to/aligned_local_mesh.msh \
  --mesh-is-local \
  --label-nifti path/to/label.nii.gz \
  --label-value 2 \
  --model-path outputs/case001 \
  --iterations 1000 \
  --save-final-volume
```

The most commonly adjusted options are `--iterations`, `--rebase-every`, `--tetra-chunk-size`, `--block-size`, and the `--lambda-*` loss weights. Run a script with `--help` for the full option list.

## Batch workflows

The main dataset entry points are:

- `batch_register_and_train_template.py`: generic template registration and training for NIfTI label datasets;
- `batch_train_acdc_shift_corrected_global_clean.py`: ACDC aligned-mesh workflow;
- `batch_train_acdc_testing_ghd_global_clean.py`: ACDC/GHD-style workflow;
- `batch_train_motion2011_template.py`: sequential Motion2011 reconstruction;
- `batch_train_whole_heart_direct.py`: binary whole-heart reconstruction.

Example generic batch command:

```bash
python -m occtetheart template-batch \
  --template-msh path/to/template.msh \
  --data-root path/to/labels \
  --label-glob "**/*label.nii.gz" \
  --output-root outputs/template_batch \
  --registration-labels 2 \
  --label-value 2 \
  --iterations 2000
```

## Outputs

Each run writes a final tetrahedral mesh, configuration and training summaries, loss history, and rebased intermediate meshes. With `--save-final-volume`, it also exports predicted occupancy/masks and the ground-truth mask as NumPy and NIfTI files.

Typical files include:

```text
tetra_final_soft_volume_rebase.msh
training_summary.json
final_evaluation.json
loss_history.jsonl
loss_curve.png
rebased_meshes/
pred_occ_final.nii.gz
pred_mask_final.nii.gz
gt_mask.nii.gz
```

## Utilities

- `eval_tet_mesh.py`: tetrahedral mesh quality evaluation;
- `compute_msh_nii_geometric_dice.py`: mesh-to-label geometric Dice;
- `render_tet_soft_volume.py`: occupancy rendering on a NIfTI-aligned grid;
- `utils/template_registration.py`: template-to-label similarity registration;
- `utils/volume_training_helpers.py`: volume loading, losses, and export helpers.

## Acknowledgements

The environment and parts of the inherited model infrastructure build on StructuredField. The main OccTetHeart medical-volume path uses its own tetrahedral occupancy renderer and does not require the inherited Gaussian rasterizer.

## Citation

Please cite the associated OccTetHeart paper when it becomes available.
