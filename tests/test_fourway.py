"""Configuration and evaluator checks; not a fitting benchmark."""
import sys
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np
from occtetheart.benchmark_fourway import commands, METHODS, DEFAULT_GHD_STEPS, motion_metrics, matches_volume_protocol
from occtetheart.volume_baseline import winding_mask
from train_tet_soft_volume_rebase_nvp_global_clean import parse_args


class TestFourway(unittest.TestCase):
    def test_commands(self):
        cmd=commands(Path("case"),Path("out"),dict(scale=.01,label_value=1),5,DEFAULT_GHD_STEPS,
                     Path("third"),"python",8,"cuda:0")
        self.assertEqual(tuple(cmd),METHODS)
        with patch.object(sys,"argv",["fit",*cmd["occtetheart"][4:]]):
            args,pipe,opt=parse_args()
        self.assertEqual(args.preset,"fast-v1")
        self.assertEqual(args.block_size,[8]*3)
        self.assertEqual(args.snapshot_every,5)
        self.assertEqual(opt.iterations,200)
        self.assertEqual(args.occupancy_backend,"cuda_fused")
        self.assertEqual(args.projection_backend,"cuda")
        self.assertFalse(args.graph_nvp)
        self.assertFalse(args.optimize_global_transform)
        self.assertEqual(opt.inn_lr_init,.001)
        self.assertEqual(args.rebase_every,opt.iterations)
        self.assertEqual((opt.iterations-1)//args.rebase_every,0)
        self.assertAlmostEqual(args.nvp_tail_lr,.0002)
        for m in ("ghd","vvf"):
            self.assertEqual(cmd[m][cmd[m].index("--case-dir")+1],"case")
        self.assertNotIn("doph",cmd)
        self.assertEqual(cmd["ghd"][cmd["ghd"].index("--iterations")+1],"200")
        self.assertNotIn("--snapshot-every",cmd["ghd"])
        self.assertIn("--trajectory",cmd["vvf"])
        self.assertEqual(cmd["vvf"][cmd["vvf"].index("--solver-iterations")+1],"50")

    def test_motion_metrics(self):
        v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        m=motion_metrics(v,v+np.array([.01,.02,0]),.01)
        self.assertAlmostEqual(m["centroid_dx_mm"],1.)
        self.assertAlmostEqual(m["centroid_shift_mm"],np.sqrt(5))
        self.assertAlmostEqual(m["residual_rms_mm"],0.)
        q=motion_metrics(v,v*2-v.mean(0),.01)
        self.assertAlmostEqual(q["centroid_shift_mm"],0.)
        self.assertGreater(q["residual_rms_mm"],0.)

    def test_old_protocol_not_reused(self):
        s=dict(solver_iteration_cap=100,connectivity_preserved=True)
        self.assertFalse(matches_volume_protocol(s,"vvf",.0005,50))
        self.assertTrue(matches_volume_protocol(s,"vvf",.0005,100))
        s=dict(preset="fast-v1",block_size_zyx=[8]*3,iterations=200,
               optimize_global_transform=False,optimizer_groups=["inn_network"],
               inn_lr_init=.001,nvp_tail_lr=.0002,occupancy_backend="cuda_fused",graph_nvp=False,
               rebase_every=100,rebase_count=1)
        self.assertFalse(matches_volume_protocol(s,"occtetheart",.0005,50))
        self.assertFalse(matches_volume_protocol(s,"occtetheart",.001,50))
        s.update(rebase_every=200,rebase_count=0)
        self.assertTrue(matches_volume_protocol(s,"occtetheart",.001,50))

    def test_official_target_bbox(self):
        from occtetheart.surface_baseline import target_samples
        gt=np.zeros((11,11,11),dtype=bool)
        gt[5,5,5]=True
        ref=dict(size_xyz=np.array([11,11,11]),spacing=np.ones(3))
        pos,neg=target_samples(gt,ref,.01)
        self.assertEqual(len(pos),1)
        self.assertTrue((np.abs(neg-pos[0])<.05).all())
        self.assertGreater(len(neg),0)
        self.assertLess(len(neg),gt.size-1)

    def test_winding_mask(self):
        v=np.array([[-1.,-1.,-1.],[3.,-1.,-1.],[-1.,3.,-1.],[-1.,-1.,3.]])
        f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        ref=dict(size_xyz=np.array([5,3,3]),spacing=np.ones(3))
        m=winding_mask(v,f,ref,1.,(3,3,5),"cpu")
        self.assertEqual(m.shape,(3,3,5))
        self.assertTrue(m[1,1,2])
        self.assertFalse(m[2,2,4])
