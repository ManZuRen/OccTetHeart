import unittest
import numpy as np
from occtetheart.synthetic import tube,rasterize_tets


class Synthetic(unittest.TestCase):
    def test_tube_nonaffine(self):
        v,t,c,shape,s,mask=tube()
        self.assertEqual(len(c),1152)
        self.assertEqual(len(v),336)
        self.assertTrue(np.array_equal(mask,rasterize_tets(t,c,shape,s*.01)))
        self.assertTrue(np.all(np.linalg.det(t[c[:,1:]]-t[c[:,0,None]])>0))
        h=np.c_[v,np.ones(len(v))]
        affine=h@np.linalg.lstsq(h,t,rcond=None)[0]
        self.assertGreater(np.sqrt(np.mean(np.sum((affine-t)**2,axis=1))),.01)
        self.assertFalse(mask[shape[0]//2,shape[1]//2,shape[2]//2])

    def test_joint_schedule_is_monotonic_across_rebases(self):
        from argparse import Namespace
        from train_tet_soft_volume_rebase_nvp_global_clean import (
            _scheduled_quality_weight, _scheduled_train_render_args)
        a=Namespace(alpha=32.,alpha_final=160.,halfspace_bias=.05,halfspace_bias_final=.005,
                    sharpness_start_fraction=0.,sharpness_schedule="linear",rebase_every=100,
                    quality_schedule="linear",quality_ramp_start=.25)
        o=Namespace(lambda_quality=.1,lambda_quality_final=1.,lambda_quality_final_iter=20000)
        r=[_scheduled_train_render_args(a,i,300) for i in range(1,301)]
        q=[_scheduled_quality_weight(a,o,i,300) for i in range(1,301)]
        self.assertAlmostEqual(r[0].alpha,32.)
        self.assertAlmostEqual(r[-1].alpha,160.)
        self.assertTrue(np.all(np.diff([x.alpha for x in r])>=0))
        self.assertTrue(np.all(np.diff([x.halfspace_bias for x in r])<=0))
        self.assertTrue(np.all(np.diff(q)>=0))
        self.assertAlmostEqual(q[74],.1)
        self.assertAlmostEqual(q[-1],1.)
        self.assertGreater(q[100],q[99])
        self.assertGreater(q[200],q[199])
        a.quality_schedule="step"
        self.assertAlmostEqual(_scheduled_quality_weight(a,o,300,300),.1)

    def test_three_constant_phases_and_affine_bake(self):
        from argparse import Namespace
        import torch
        from train_tet_soft_volume_rebase_nvp_global_clean import (
            GlobalAnisotropicTransform,_scheduled_train_render_args,_scheduled_quality_weight)
        a=Namespace(phase_breaks=(1/3,2/3),alpha=16.,alpha_mid=32.,alpha_final=100.,
                    halfspace_bias=.05,halfspace_bias_mid=.025,halfspace_bias_final=.005,
                    sharpness_schedule="phases",quality_schedule="phases",lambda_quality_mid=.2)
        o=Namespace(lambda_quality=.05,lambda_quality_final=1.)
        for i,alpha,bias,q in ((1,16,.05,.05),(100,16,.05,.05),(101,32,.025,.2),
                              (200,32,.025,.2),(201,100,.005,1.),(300,100,.005,1.)):
            r=_scheduled_train_render_args(a,i,300)
            self.assertAlmostEqual(r.alpha,alpha)
            self.assertAlmostEqual(r.halfspace_bias,bias)
            self.assertAlmostEqual(_scheduled_quality_weight(a,o,i,300),q)
        tr=GlobalAnisotropicTransform(np.zeros(3),.5,2.,device="cpu")
        v=torch.tensor([[.1,.2,.3],[-.1,.05,.2]])
        with torch.no_grad():
            tr.translation.copy_(torch.tensor([.01,.02,-.03]))
            tr.quaternion.copy_(torch.tensor([.9,0,.2,.1]))
            tr.raw_scale.add_(torch.tensor([.2,-.3,.4]))
            baked=tr(v).clone()
            tr.bake_center()
            tr.reset_identity()
            torch.testing.assert_close(tr(baked),baked,atol=1e-7,rtol=1e-6)


    def test_actual_rebase_bakes_nvp_and_global(self):
        from argparse import Namespace
        from pathlib import Path
        import torch
        import meshio
        from tests.artifacts import artifact_dir
        from scene.hierarchical_tetrahedra_model import HierarchicalTetrahedraModel
        from scene.nvp_model import NVPSimplified
        from utils.graphics_utils import BasicTetrahedra
        from train_tet_soft_volume_rebase_nvp_global_clean import (
            GlobalAnisotropicTransform, _configure_deformation, _bake_current_deformation_and_reset_nvp)
        torch.manual_seed(6)
        t=HierarchicalTetrahedraModel.__new__(HierarchicalTetrahedraModel)
        t._xyz=torch.nn.Parameter(torch.tensor([[0.,0.,0.],[.06,0,0],[0,.06,0],[0,0,.06]])-.03)
        t.level_cells=[torch.tensor([[0,1,2,3]])]
        t.get_cells=lambda lod:t.level_cells[lod]
        t.current_lod_depth=0
        t.level_parent_vertex_indices=[]
        t.get_barycoords=lambda _:[]
        t.spatial_lr_scale=1.
        t.inn_network=NVPSimplified(3,4,8,6,proj_type="simple",device="cpu")
        t.deformation_code=torch.nn.Parameter(torch.zeros(4))
        tr=GlobalAnisotropicTransform(np.zeros(3),.5,2.,device="cpu")
        t.optimizer=torch.optim.Adam([
            dict(params=[t._xyz],name="_xyz"),
            dict(params=[t.deformation_code],name="deformation_code"),
            dict(params=list(t.inn_network.parameters()),name="inn_network"),
            dict(params=[tr.translation],name="global_translation"),
            dict(params=[tr.quaternion],name="global_quaternion"),
            dict(params=[tr.raw_scale],name="global_raw_scale"),
        ],lr=.001)
        _configure_deformation(t,"nvp")
        initial=t._xyz.detach().clone()
        (tr(t.get_vertices(0))*torch.tensor([1.,2.,3.])).square().sum().backward()
        t.optimizer.step()
        with torch.no_grad():
            torch.testing.assert_close(t._xyz,initial)
            baked=tr(t.get_vertices(0)).clone()
            self.assertFalse(torch.allclose(baked,initial))
        template=BasicTetrahedra(initial.numpy(),t.level_cells[0].numpy(),np.zeros((4,3)))
        args=Namespace(model_type="NVP",embedding_dim=4,n_blocks=3,hidden_size=8,proj_dims=6,
                       proj_type="simple",pe_freq=4,normalization=False,deformation_mode="nvp")
        gt=np.zeros((13,13,13),dtype=np.float32);gt[3:7,3:7,3:7]=1
        with artifact_dir("actual_rebase") as tmp:
            event=_bake_current_deformation_and_reset_nvp(t,template,args,tr,gt,np.array([13]*3),
                   np.array([.01]*3),Path(tmp),100,"full")
            torch.testing.assert_close(t._xyz,baked)
            torch.testing.assert_close(tr(t.get_vertices(0)),baked,atol=1e-7,rtol=1e-6)
            torch.testing.assert_close(tr.center,baked.mean(0))
            torch.testing.assert_close(tr.translation,torch.zeros(3))
            torch.testing.assert_close(tr.rotation_matrix(),torch.eye(3))
            torch.testing.assert_close(tr.scale_xyz(),torch.ones(3))
            self.assertLess(event["max_abs_vertex_error"],1e-6)
            np.testing.assert_allclose(meshio.read(event["mesh_path"]).points,baked.numpy(),atol=1e-7)
            self.assertEqual(set(g["name"] for g in t.optimizer.param_groups),
                             {"inn_network","global_translation","global_quaternion","global_raw_scale"})
            for value in t.optimizer.state.values():
                for item in value.values():
                    if torch.is_tensor(item):
                        self.assertEqual(torch.count_nonzero(item).item(),0)
            self.assertFalse(t._xyz.requires_grad)
            self.assertFalse(t.deformation_code.requires_grad)
