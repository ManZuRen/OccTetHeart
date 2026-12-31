"""Only parse/compare configurations; no GPU fitting."""
from pathlib import Path
from unittest.mock import patch
import unittest
import sys

from occtetheart.benchmark_occupancy import study_command
from occtetheart.presets import FAST_V1, FAST_V1_ARM
from train_tet_soft_volume_rebase_nvp_global_clean import parse_args


class FastPreset(unittest.TestCase):
    @staticmethod
    def args(flags):
        with patch.object(sys, "argv", ["fit", *flags]):
            return vars(parse_args()[0])

    def test_matches_previous_fused_arm(self):
        command = study_command(Path("case"), Path("out"), dict(scale=.01, label_value=1),
                                FAST_V1_ARM, 42, .001, .1, 50, "projection_occ")
        flags = command[4:]
        pos = flags.index("--preset")
        old = self.args(flags[:pos] + flags[pos+2:])
        new = self.args(flags)
        self.assertEqual(new.pop("preset"), FAST_V1)
        self.assertIsNone(old.pop("preset"))
        self.assertEqual(old, new)
        # Check using the preset alone, without the benchmark's explicit flags.
        baseline = self.args(["--preset", FAST_V1, "--mesh", "case/source_local.msh",
                              "--mesh-space", "local", "--label-nifti", "case/target.nii.gz",
                              "--label-value", "1", "--model-path", old["model_path"],
                              "--no-timestamp-output"])
        baseline.pop("preset")
        self.assertEqual(old, baseline)

    def test_explicit_overrides_and_dynamic_horizon(self):
        a = self.args(["--preset", FAST_V1, "--mesh", "mesh.msh", "--label-nifti", "target.nii.gz",
                       "--iterations", "300", "--inn_lr_init", ".002", "--snapshot-every", "0",
                       "--occupancy-backend", "cuda_tile", "--graph-nvp"])
        self.assertEqual(a["projection_until"], 300)
        self.assertEqual(a["nvp_tail_lr"], .0004)
        self.assertEqual(a["snapshot_every"], 0)
        self.assertEqual(a["occupancy_backend"], "cuda_tile")
        self.assertTrue(a["graph_nvp"])

    def test_legacy_defaults_unchanged(self):
        a = self.args(["--mesh","mesh.msh","--label-nifti","target.nii.gz"])
        self.assertIsNone(a["preset"])
        self.assertEqual(a["iterations"], 2000)
        self.assertEqual(a["render_mode"], "max")
        self.assertIn(a["occupancy_backend"], ("batched", "serial", "cuda_prod", "cuda_fused", "cuda_tile"))
        self.assertFalse(a["active_block_loss"])
        self.assertFalse(a["graph_nvp"])
