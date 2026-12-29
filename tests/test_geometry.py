import tempfile
from tests.artifacts import artifact_dir
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import meshio
import nibabel as nib
import numpy as np
import torch

from eval_tet_mesh import evaluate_tetra_mesh_quality
from gaussian_renderer.tetra_soft_occ_grid import render_occ_volume_from_tetrahedra as render
from scene.dataset_readers import fetchmsh
from scene.nvp_model import NVPSimplified
from scene.hierarchical_tetrahedra_model import HierarchicalTetrahedraModel
from utils.volume_training_helpers import _build_training_tetra, _compute_training_roi, _load_label_volume_compat, _compute_occ_losses
from utils.template_registration import label_boundary_direction_points

torch.set_num_threads(1)


class Geometry(unittest.TestCase):
    def test_block_support(self):
        v = torch.tensor([[4., 0, 0], [14, 0, 0], [4, 10, 0], [4, 0, 10]], requires_grad=True)
        cells = torch.tensor([[0, 1, 2, 3]])

        def sample(block, adaptive):
            out = render(v, cells, (12, 12, 16), (1.,)*3, mode="max", block_size=(block,)*3,
                         soft_boundary_width=0., adaptive_support=adaptive)["render"]
            grad = torch.autograd.grad(out[0, 2, 2, 3], v)[0]
            return out, grad

        reference, ref_grad = sample(16, False)
        clipped, _ = sample(4, False)
        fixed, grad = sample(4, True)
        self.assertGreater(float((clipped-reference).abs().max()), 0.16)
        self.assertGreater(ref_grad.abs().sum().item(), 0.1)
        torch.testing.assert_close(fixed, reference, rtol=0, atol=1e-4)
        torch.testing.assert_close(grad, ref_grad)

    def test_anisotropic_grid(self):
        v = torch.tensor([[0., 0, 0], [0.8, 0, 0], [0, 0.5, 0], [0, 0, 1.2], [-0.4, 0, 0]])
        c = torch.tensor([[0, 1, 2, 3], [0, 2, 4, 3]])
        args = v, c, (13, 9, 25), (.09, .1, .2), (-.9, -.15, -.5)
        full = render(*args, block_size=32, mode="max", soft_boundary_width=0.)["render"]
        tiled = render(*args, block_size=(4, 3, 5), tetra_chunk_size=1, mode="max", adaptive_support=True)["render"]
        torch.testing.assert_close(full, tiled, rtol=0, atol=1e-4)

    def test_parallel_block_values_and_gradients(self):
        # Uneven candidate lists, non-divisible block edges, and a pair batch
        # boundary *inside* a block. Compare to the historical implementation.
        v=torch.tensor([[.01,.0,.03],[.84,.02,.02],[.05,.73,-.02],[.03,.1,.99],
                        [-.53,.09,.03],[.4,.8,.45]],dtype=torch.double,requires_grad=True)
        c=torch.tensor([[0,1,2,3],[0,2,4,3],[1,2,3,5]])
        opacity=torch.tensor([[.91],[.83],[.72]],dtype=torch.double,requires_grad=True)
        shape=(7,9,11)
        weights=torch.linspace(.1,1.3,7*9*11,dtype=torch.double).reshape(1,*shape)
        common=dict(volume_shape_zyx=shape,voxel_spacing_xyz=(.12,.13,.15),grid_origin_xyz=(-.59,-.23,-.16),
                    block_size=(3,4,5),alpha=23.,halfspace_bias=.03,
                    adaptive_support=True,opacities=opacity,multiply_opacity=True,global_gate_thresh=.35)
        for mode in ("sum","sum_clip","max","prob_union"):
            with self.subTest(mode=mode):
                r=render(v,c,**common,mode=mode,tetra_chunk_size=2,occupancy_backend="serial")
                a=render(v,c,**common,mode=mode,block_pair_batch_size=11)
                b=render(v,c,**common,mode=mode,block_pair_batch_size=2)
                for actual in (a,b):
                    torch.testing.assert_close(actual["render"],r["render"],rtol=1e-10,atol=1e-11)
                    expected=torch.autograd.grad((r["render"]*weights).sum(),(v,opacity),retain_graph=True)
                    got=torch.autograd.grad((actual["render"]*weights).sum(),(v,opacity))
                    for e,g in zip(expected,got):
                        torch.testing.assert_close(g,e,rtol=1e-8,atol=1e-9)
                self.assertLess(a["stats"]["num_pair_batches"],a["stats"]["num_nonempty_blocks"])
        with patch("gaussian_renderer.tetra_soft_occ_grid._CHECKPOINT_PAIR_VOXELS",0):
            a=render(v,c,**common,mode="prob_union",block_pair_batch_size=11)
            self.assertTrue(a["stats"]["checkpoint_pair_batches"])
            r=render(v,c,**common,mode="prob_union",occupancy_backend="serial")
            torch.testing.assert_close(a["render"],r["render"])
            for e,g in zip(torch.autograd.grad((r["render"]*weights).sum(),(v,opacity)),
                           torch.autograd.grad((a["render"]*weights).sum(),(v,opacity))):
                torch.testing.assert_close(g,e,rtol=1e-8,atol=1e-9)

    def test_inverse_nonidentity(self):
        torch.manual_seed(5)
        m = NVPSimplified(3, 4, 8, 6, device="cpu").double()
        with torch.no_grad():
            for layer in m.layers1:
                layer.map_st[0].mlp[-1].weight.normal_(std=0.1)
        feat = torch.randn(4, dtype=torch.double)
        x = torch.randn(11, 3, dtype=torch.double, requires_grad=True)
        y = m(feat, x)
        self.assertFalse(torch.allclose(x, y))
        restored = m.inverse(feat, y)
        torch.testing.assert_close(restored, x, rtol=0, atol=1e-10)
        torch.testing.assert_close(torch.autograd.grad(restored.sum(), x)[0], torch.ones_like(x))

    def test_shared_deformed_vertices_gradient(self):
        # Use the same real NVP and losses, comparing six independent forwards
        # against a single shared graph. A non-identity network is important.
        torch.manual_seed(17)
        model = HierarchicalTetrahedraModel.__new__(HierarchicalTetrahedraModel)
        model._xyz = torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=torch.double)
        model.level_cells = [torch.tensor([[0,1,2,3]])]
        model.current_lod_depth = 0
        model.freeze = False
        model.level_parent_vertex_indices = []
        model.get_barycoords = lambda _: []
        model.inn_network = NVPSimplified(3,4,8,6,device="cpu").double()
        model.deformation_code = torch.randn(4,dtype=torch.double,requires_grad=True)
        with torch.no_grad():
            for layer in model.inn_network.layers1:
                layer.map_st[0].mlp[-1].weight.normal_(std=.1)
        model.boundary_edge_indices = torch.tensor([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
        model.boundary_vertex_indices = torch.arange(4)
        model.boundary_face_indices = torch.tensor([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        model.boundary_adjacent_face_pairs = torch.tensor([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
        model.boundary_initial_vertices = model._xyz.clone()
        params = [model.deformation_code,*model.inn_network.parameters()]
        def loss(shared):
            v=model.get_vertices(0) if shared else None
            occ=render(v if shared else model.get_vertices(0),model.level_cells[0],
                       (5,5,5),(.25,)*3,block_size=3,adaptive_support=True)["render"].mean()
            return (occ + model.compute_quality_loss(vertices=v)
                    + model.signed_volume_tet_loss(vertices=v)
                    + model.compute_boundary_laplacian_loss(vertices=v)
                    + model.compute_boundary_displacement_laplacian_loss(vertices=v)
                    + model.compute_boundary_dihedral_preservation_loss(vertices=v))
        old,new=loss(False),loss(True)
        g0=torch.autograd.grad(old,params,allow_unused=True)
        g1=torch.autograd.grad(new,params,allow_unused=True)
        torch.testing.assert_close(old,new)
        for a,b in zip(g0,g1):
            if a is None:
                self.assertIsNone(b)
            else:
                torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9)

    def test_nvp_only_optimizer(self):
        from train_tet_soft_volume_rebase_nvp_global_clean import _configure_deformation
        model=HierarchicalTetrahedraModel.__new__(HierarchicalTetrahedraModel)
        model._xyz=torch.nn.Parameter(torch.ones(2,3))
        model.deformation_code=torch.nn.Parameter(torch.ones(4))
        model.inn_network=torch.nn.Linear(3,3)
        weights=torch.nn.Parameter(torch.ones(2))
        model.optimizer=torch.optim.Adam([
            dict(params=[model._xyz],name="_xyz"),
            dict(params=[model.deformation_code],name="deformation_code"),
            dict(params=[weights],name="weights"),
            dict(params=list(model.inn_network.parameters()),name="inn_network"),
        ])
        def assert_nvp_only():
            self.assertEqual([g["name"] for g in model.optimizer.param_groups],["inn_network"])
            self.assertFalse(model._xyz.requires_grad)
            self.assertFalse(model.deformation_code.requires_grad)
            self.assertTrue(all(p.requires_grad for p in model.inn_network.parameters()))
        _configure_deformation(model,"nvp")
        assert_nvp_only()
        self.assertFalse(weights.requires_grad)
        xyz=model._xyz.detach().clone()
        model.inn_network(model._xyz).sum().backward()
        model.optimizer.step()
        torch.testing.assert_close(model._xyz,xyz)
        model.reset_inn(SimpleNamespace(embedding_dim=4))
        _configure_deformation(model,"nvp")
        assert_nvp_only()

    def test_rebase_adam(self):
        model = HierarchicalTetrahedraModel.__new__(HierarchicalTetrahedraModel)
        model._xyz = torch.nn.Parameter(torch.ones(2, 3))
        model.inn_network = torch.nn.Linear(3, 3)
        model.optimizer = torch.optim.Adam([dict(params=[model._xyz], name="xyz")])
        model._xyz.sum().backward()
        model.optimizer.step()
        model.reset_inn(SimpleNamespace(embedding_dim=4))
        self.assertEqual(model.optimizer.state[model._xyz]["step"].item(), 1)

    def test_multiblock(self):
        mesh = meshio.Mesh(np.vstack([np.zeros(3), np.eye(3), -np.ones(3)]),
                           [("tetra", [[0, 1, 2, 3]]), ("tetra", [[0, 1, 3, 4]])])
        with patch("scene.dataset_readers.meshio.read", return_value=mesh):
            self.assertEqual(fetchmsh("mock.msh").cells.tolist(), [[0, 1, 2, 3], [0, 1, 3, 4]])

    def test_roi(self):
        mask = np.zeros((9, 9, 9))
        mask[4, 4, 4] = 1
        args = (SimpleNamespace(vertices=[[0, 0, -3], [0, 0, 3]]), mask, [9]*3, [1.]*3)
        self.assertEqual(_compute_training_roi(*args, margin_units=0)["roi_shape_zyx"][0], 1)
        self.assertEqual(_compute_training_roi(*args, margin_units=0, z_mode="union")["roi_shape_zyx"][0], 7)
        full = _compute_training_roi(*args, margin_units=0, z_mode="full")
        np.testing.assert_array_equal(full["roi_shape_zyx"], [9,9,9])
        np.testing.assert_array_equal(full["start_idx_zyx"], [0,0,0])
        np.testing.assert_array_equal(full["end_idx_zyx"], [9,9,9])
        np.testing.assert_array_equal(full["roi_origin_xyz"], full["full_origin_xyz"])
        self.assertEqual(full["loss_roi_z_mode"], "full")
        # An occupied voxel outside the old cropped domain must receive a gradient.
        pred=torch.zeros((1,9,9,9))
        pred[0,0,0,0]=.5
        pred[0,4,4,4]=.5
        pred.requires_grad_()
        gt=torch.tensor(mask,dtype=torch.float32)[None]
        _,_,loss=_compute_occ_losses(pred,gt,SimpleNamespace(lambda_volume_dice=1.,lambda_volume_l1=.5))
        grad=torch.autograd.grad(loss,pred)[0]
        self.assertGreater(float(grad[0,0,0,0]),0.)
        self.assertLess(float(grad[0,4,4,4]),0.)


    def test_mesh_and_volume(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.msh"
            nii = Path(d) / "label.nii.gz"
            a = np.zeros((10, 12, 14), dtype=np.uint8)
            a[1:9, 1:9, 1:9] = 2
            nib.save(nib.Nifti1Image(a, np.diag([-2., 3., 5., 1.])), nii)
            np.testing.assert_allclose(label_boundary_direction_points(nii, [-1], .01),
                                       label_boundary_direction_points(nii, [2], .01))
            volume = _load_label_volume_compat(nii)
            xyz = np.vstack([np.zeros(3), np.eye(3)])
            meshio.write_points_cells(path, xyz, [("tetra", [[0, 1, 2, 3]])], file_format="gmsh22", binary=True)
            local = _build_training_tetra(path, volume)
            np.testing.assert_allclose(local.vertices, xyz * [-1, 1, 1])
            np.testing.assert_equal(local.cells, [[1, 0, 2, 3]])
            np.testing.assert_allclose(_build_training_tetra(path, volume, False).vertices, xyz)
            stats = evaluate_tetra_mesh_quality(path, bad_radius_ratio=0.99)
            self.assertEqual(stats["radius_ratio_lt_0p2_count"], 0)
            self.assertEqual(stats["bad_radius_ratio_count"], 1)

    def test_render_round_trip(self):
        import json
        from render_tet_soft_volume import main
        with artifact_dir('render_round_trip') as temp:
            path = Path(temp)
            affine = np.diag([-2., 3., 4., 1.])
            mask = np.zeros((9, 11, 13), dtype=np.uint8)
            mask[4, 5, 6] = 2
            nii = path / "labels.nii.gz"
            nib.save(nib.Nifti1Image(mask, affine), nii)
            msh = path / "input.msh"
            points = np.vstack([np.zeros(3), .16 * np.eye(3)]) - .03
            meshio.write_points_cells(msh, points, [("tetra", [[0, 1, 2, 3]])], file_format="gmsh")
            for full in ([], ["--render-full-volume"]):
                argv = ["render", "--gt-nifti", str(nii), "--mesh", str(msh), "--mesh-is-local",
                        "--output-dir", temp, "--device", "cpu", "--adaptive-support", *full]
                with patch("sys.argv", argv):
                    main()
            files = list(path.glob("*/render_summary.json"))
            self.assertEqual(len(files), 2)
            for f in files:
                result = json.loads(f.read_text())
                out = nib.load(result["pred_mask_final_nifti"])
                self.assertEqual(out.shape, mask.shape)
                np.testing.assert_allclose(out.affine, affine)
                self.assertEqual(out.get_fdata()[4, 5, 6], 1)
