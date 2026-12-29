"""Dispatch to the original scripts without changing the user's working directory."""
import os
from pathlib import Path
import sys

COMMANDS = {
    "prepare": "occtetheart/prepare.py",
    "demo": "occtetheart/demo.py",
    "visualize": "occtetheart/visualize.py",
    "video": "occtetheart/video.py",
    "surface-baseline": "occtetheart/surface_baseline.py",
    "volume-baseline": "occtetheart/volume_baseline.py",
    "fit": "train_tet_soft_volume_rebase_nvp_global_clean.py",
    "acdc": "batch_train_acdc_shift_corrected_global_clean.py",
    "ghd": "batch_train_acdc_testing_ghd_global_clean.py",
    "motion": "batch_train_motion2011_template.py",
    "render": "render_tet_soft_volume.py",
    "dice": "compute_msh_nii_geometric_dice.py",
    "quality": "eval_tet_mesh.py",
    "whole": "train_whole_heart_direct.py",
    "whole-batch": "batch_train_whole_heart_direct.py",
    "template-batch": "batch_register_and_train_template.py",
    "cmrxmotion": "batch_train_cmrxmotion_template.py",
    "acdc-template": "batch_train_acdc_test_template.py",
    "legacy-fit": "train_tet_soft_volume_rebase_nvp.py",
    "legacy-acdc": "batch_train_acdc_shift_corrected_occtetheart.py",
}


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "--help"
    if command not in COMMANDS:
        print("Usage: python -m occtetheart COMMAND [options]\n")
        for key, script in COMMANDS.items():
            print(f"  {key:16} {script}" + (" (default: nvp)" if key == "fit" else ""))
        return 0 if command in ("--help", "-h") else 2
    args = sys.argv[2:]
    if command in ("prepare", "demo", "visualize", "video", "surface-baseline", "volume-baseline"):
        os.execv(sys.executable, [sys.executable, "-m", "occtetheart." + command.replace("-", "_"), *args])
    if command == "fit" and not any(x == "--deformation-mode" or x.startswith("--deformation-mode=") for x in args):
        args = ["--deformation-mode", "nvp", *args]
    path = Path(__file__).resolve().parents[1] / COMMANDS[command]
    os.execv(sys.executable, [sys.executable, str(path), *args])


if __name__ == "__main__":
    sys.exit(main())
