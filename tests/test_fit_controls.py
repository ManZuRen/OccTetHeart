import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import sys
import torch
from gaussian_renderer.tetra_soft_occ_grid import render_occ_volume_from_tetrahedra as render
from utils.volume_training_helpers import _compute_occ_losses
from occtetheart.fit_controls import ActiveBlocks, tail_lr, volume_barrier, union_count, signed_volumes
from occtetheart.benchmark_occupancy import STUDY, study_command
from train_tet_soft_volume_rebase_nvp_global_clean import parse_args, _tet_regularizers


class FitControls(unittest.TestCase):
    def test_packed(self):
        args = SimpleNamespace(lambda_volume_dice=1.,lambda_volume_l1=.5)
        gt = torch.zeros(1,7,9,11,dtype=torch.double)
        gt[0,0,0,0]=1
        gt[0,6,8,10]=1
        gt[0,3,4,4]=1
        for tile in [(2,3,4),(10,4,5)]:
            v = torch.tensor([[3.,3.,2.],[5.1,3.,2.],[3.,5.,2.],[3.,3.,4.],
                              [3.,3.,5.]],dtype=torch.double,requires_grad=True)
            kw = dict(vertices=v,cells=torch.tensor([[0,1,2,3],[0,1,2,4]]),
                      volume_shape_zyx=gt.shape[1:],voxel_spacing_xyz=(1.,1.,1.),
                      block_size=tile,block_pair_batch_size=1,soft_boundary_width=0.,alpha=16.)
            dense = render(**kw)
            packed = render(**kw,active_only=True)
            self.assertEqual(packed["stats"], dense["stats"])
            a = _compute_occ_losses(dense['render'],gt,args)
            b = ActiveBlocks(gt,tile).losses(packed['render'],packed['block_ids'],args)
            torch.testing.assert_close(a,b)
            torch.testing.assert_close(torch.autograd.grad(a[2],v),torch.autograd.grad(b[2],v))

    def test_missed_and_outside(self):
        gt=torch.zeros(1,1,1,12)
        gt[...,2]=1
        n=union_count([[3,0,0]], [0]*3, [1]*3, gt.shape[1:],gt[0].numpy(),1)
        self.assertEqual(n,4)
        pred=torch.tensor([[.7,.0]],requires_grad=True)
        _,l1,_=ActiveBlocks(gt,(1,1,2),n).losses(pred,torch.tensor([5]),
            SimpleNamespace(lambda_volume_dice=1.,lambda_volume_l1=.5))
        self.assertAlmostEqual(l1.item(),1.7/4)
        self.assertAlmostEqual(torch.autograd.grad(l1,pred)[0][0,0].item(),.25)

    def test_sparse_selected_tiles_and_gradients(self):
        args=SimpleNamespace(lambda_volume_dice=1.,lambda_volume_l1=.5)
        gt=torch.zeros(1,7,9,11,dtype=torch.double)
        gt[0,0,0,0]=1
        gt[0,3,4,4]=1
        gt[0,6,8,10]=1
        valid=torch.zeros_like(gt,dtype=torch.bool)
        valid[:,[0,3]]=True
        v=torch.tensor([[3.,3.,2.],[5.1,3.,2.],[3.,5.,2.],[3.,3.,4.],
                        [3.,3.,5.]],dtype=torch.double,requires_grad=True)
        tile=(1,3,4)
        kw=dict(vertices=v,cells=torch.tensor([[0,1,2,3],[0,1,2,4]]),
                volume_shape_zyx=gt.shape[1:],voxel_spacing_xyz=(1.,1.,1.),
                block_size=tile,block_pair_batch_size=2,soft_boundary_width=0.,alpha=16.)
        dense=render(**kw)
        active=ActiveBlocks(gt,tile,valid=valid)
        block_mask,weights=active.select(1.)
        self.assertIsNone(weights)
        sparse=render(**kw,active_only=True,allowed_block_mask=block_mask)
        self.assertTrue(block_mask[sparse["block_ids"]].all())
        self.assertLessEqual(sparse["stats"]["pair_voxels"],dense["stats"]["pair_voxels"])
        a=_compute_occ_losses(dense["render"][valid][None],gt[valid][None],args)
        b=active.losses(sparse["render"],sparse["block_ids"],args)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(torch.autograd.grad(a[2],v),torch.autograd.grad(b[2],v))
        # Unknown planes are ignored even when given arbitrary foreground labels.
        modified=gt.clone(); modified[~valid]=1
        torch.testing.assert_close(active.total,ActiveBlocks(modified,tile,valid=valid).total)

    def test_stratified_sampling(self):
        args=SimpleNamespace(lambda_volume_dice=1.,lambda_volume_l1=.5)
        gt=torch.tensor([[[[1.,1.,0.,0.]]]])
        a=ActiveBlocks(gt,(1,1,1))
        sel,w=a.select(.5,torch.Generator().manual_seed(42))
        self.assertEqual(sel.sum().item(),2)
        self.assertEqual(w.sum().item(),4)
        self.assertEqual((w*a.gt_by_block).sum().item(),2)
        pred=torch.full((2,1),.25,requires_grad=True)
        ids=torch.nonzero(sel).flatten()
        d,l,_=a.losses(pred,ids,args,w)
        expected=_compute_occ_losses(torch.full_like(gt,.25),gt,args)
        torch.testing.assert_close((d,l),expected[:2])
        _,missed,_=a.losses(pred[:0],ids[:0],args,w)
        self.assertAlmostEqual(missed.item(),.5)

    def test_barrier(self):
        r=torch.tensor([1.,.2,.15,.05,.01,0.,-.01],dtype=torch.double,requires_grad=True)
        g=torch.autograd.grad(volume_barrier(r,.2),r)[0]
        self.assertTrue(torch.isfinite(g).all())
        self.assertTrue(g[0]==g[1]==0)
        self.assertTrue((g[1:-1]>g[2:]).all())
        self.assertLess(g[-1],0)
        torch.testing.assert_close(volume_barrier(r,.2),volume_barrier(torch.cat((r,r.new_ones(1000))),.2))
        self.assertTrue(torch.autograd.gradcheck(lambda x:volume_barrier(x,.2),r))
        for scale in (.01,10.):
            v=torch.eye(4,3,dtype=torch.double)[[3,0,1,2]]*scale
            c=torch.tensor([[0,1,2,3]])
            ref=signed_volumes(v,c)
            v[3,2]*=.1
            a,_=_tet_regularizers(v,c,SimpleNamespace(lambda_relu_tet=.001),0,v.new_zeros(()),ref)
            self.assertAlmostEqual(a.item(),.001*.25*np.log(2))

    def test_commands(self):
        for name,(steps,packed,roi,barrier,decay) in STUDY.items():
            cmd=study_command(Path("case"),Path("out"),dict(scale=.01,label_value=1),name,
                              42,.001,.1,50,"projection_occ")
            with patch.object(sys,"argv",["fit", *cmd[4:]]):
                args,pipe,opt=parse_args()
            self.assertEqual(opt.iterations,steps)
            self.assertEqual(args.active_block_loss,packed)
            self.assertEqual(args.l1_union_margin,2 if roi else None)
            self.assertEqual(args.flip_mode,"log" if barrier else "relu")
            self.assertEqual(opt.lambda_relu_tet,.001 if barrier else 1.)
            self.assertEqual(args.nvp_tail_lr,.0002 if decay else None)
            self.assertFalse(args.optimize_global_transform)
        self.assertAlmostEqual(tail_lr(.001,.0002,100,200),.001)
        self.assertAlmostEqual(tail_lr(.001,.0002,150,200),.0006)
        self.assertAlmostEqual(tail_lr(.001,.0002,200,200),.0002)
