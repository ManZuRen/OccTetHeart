import unittest
from pathlib import Path
from unittest.mock import patch
import sys
from occtetheart.benchmark_efficiency_sparse import ARMS, build_command, slice_indices
from train_tet_soft_volume_rebase_nvp_global_clean import parse_args

class EfficiencySparse(unittest.TestCase):
    def test_commands(self):
        for arm,(tile,weight,fraction,stride) in ARMS.items():
            slices=slice_indices(35,stride)
            self.assertEqual(len(slices),len(set(slices)))
            cmd=build_command(Path("case"),Path("run"),dict(scale=.01,label_value=1),arm,10,Path("label"),slices)
            with patch.object(sys,"argv",["fit",*cmd[4:]]):
                args,pipe,opt=parse_args()
            self.assertEqual(args.block_size,list(tile))
            self.assertEqual(args.block_sample_fraction,fraction)
            self.assertEqual(args.projection_weight,weight)
            self.assertEqual(args.projection_backend,"cuda" if weight else "cpu")
            self.assertEqual(args.observed_z,slices if stride>1 else None)
            self.assertEqual(opt.inn_lr_init,.001)
            self.assertEqual(args.rebase_every,opt.iterations)
            self.assertFalse(args.optimize_global_transform)
