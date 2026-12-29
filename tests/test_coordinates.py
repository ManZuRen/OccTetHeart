import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

import meshio
import numpy as np
import torch

from occtetheart.demo import make_demo
from occtetheart.geometry import (SPACES, load_volume, coordinate_transform, transform_points,
                                  transform_cells, tetra_with_geometry, grid_spacing, grid_origin)
from occtetheart.prepare import main
from compute_msh_nii_geometric_dice import (
    _extract_boundary_faces, _make_grid_points_zyx, points_inside_closed_surface, _dice
)
from gaussian_renderer.tetra_soft_occ_grid import render_occ_volume_from_tetrahedra as render
from gaussian_renderer.volume_grid import binary_dice_loss_3d
from scene.nvp_model import NVPSimplified
from train_tet_soft_volume_rebase_nvp_global_clean import _configure_deformation, _nvp_gradient_norm


class Coordinates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.root = make_demo(Path(cls.temp.name)/"case")
        cls.volume = load_volume(cls.root/"target.nii.gz")
        cls.mesh = meshio.read(cls.root/"source_local.msh")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_roundtrip_all_frames(self):
        point = self.mesh.points
        cell = self.mesh.get_cells_type("tetra")
        for frame in SPACES:
            with self.subTest(frame=frame):
                forward = coordinate_transform(self.volume, "local", frame, .01)
                backward = coordinate_transform(self.volume, frame, "local", .01)
                np.testing.assert_allclose(transform_points(transform_points(point, forward), backward), point, atol=1e-12)
                np.testing.assert_array_equal(transform_cells(transform_cells(cell, forward), backward), cell)

    def test_metadata(self):
        m = self.mesh
        cells = m.get_cells_type("tetra")
        tagged = meshio.Mesh(m.points, [("tetra", cells[:24]), ("tetra", cells[24:])],
                             cell_data={"gmsh:physical": [np.ones(24,int), np.ones(24,int)*2]})
        out = tetra_with_geometry(tagged, m.points + .01, cells)
        np.testing.assert_array_equal(out.cell_data["gmsh:physical"][0], np.repeat([1,2],24))

    def test_prepare_and_register(self):
        out = self.root/"converted.msh"
        arguments = ["prepare", "--mesh", str(self.root/"source_world.msh"), "--label-nifti",
                     str(self.root/"target.nii.gz"), "--output", str(out), "--from-space", "world-mm"]
        with patch.object(sys, "argv", arguments):
            main()
        m = meshio.read(out)
        np.testing.assert_allclose(m.points, self.mesh.points, atol=1e-12)
        np.testing.assert_array_equal(m.get_cells_type("tetra"), self.mesh.get_cells_type("tetra"))
        target = self.root/"aligned.msh"
        arguments = ["prepare", "--mesh", str(out), "--label-nifti", str(self.root/"target.nii.gz"),
                     "--output", str(target), "--register", "--labels", "1", "--source-points", "1500"]
        with patch.object(sys, "argv", arguments):
            main()
        self.assertEqual(json.loads(target.with_suffix(".json").read_text())["output_space"], "local")
        aligned = meshio.read(target)
        self.assertEqual(len(aligned.get_cells_type("tetra")), len(self.mesh.get_cells_type("tetra")))
        def dice(mesh):
            pts = _make_grid_points_zyx(self.volume["array"].shape, grid_origin(self.volume["size_xyz"], grid_spacing(self.volume, .01)), grid_spacing(self.volume, .01))
            f = _extract_boundary_faces(mesh.get_cells_type("tetra"), mesh.points)
            pred = points_inside_closed_surface(pts, mesh.points, f, 4096, 256, .5)
            return _dice(pred, self.volume["array"].ravel() > 0)
        self.assertGreater(dice(aligned), dice(self.mesh))
        self.assertGreater(dice(meshio.read(self.root/"target_local.msh")), .999)

    def test_cpu_nvp_gradient_and_fit(self):
        # Actual half-space renderer + CPU NVP, not the complete CUDA trainer.
        torch.manual_seed(5)
        torch.set_num_threads(1)
        net = NVPSimplified(3, 4, 16, 8, device="cpu")
        code = torch.zeros(4)
        v = torch.tensor([[.1,.1,.1],[.7,.1,.1],[.1,.7,.1],[.1,.1,.7]])
        c = torch.tensor([[0,1,2,3]])
        def occ(x):
            return render(x,c,(10,)*3,(.1,)*3,mode="max",alpha=64,halfspace_bias=.01,
                          block_size=10,soft_boundary_width=0.)["render"]
        target = occ(v + torch.tensor([.12,.02,0])).detach()
        opt = torch.optim.Adam(net.parameters(), lr=.003)
        initial = float(binary_dice_loss_3d(occ(net(code,v)), target))
        for i in range(30):
            opt.zero_grad()
            loss = binary_dice_loss_3d(occ(net(code,v)), target)
            loss.backward()
            if i == 0:
                self.assertGreater(_nvp_gradient_norm(type("Model",(),{"inn_network":net})()),0)
            opt.step()
        final = float(binary_dice_loss_3d(occ(net(code,v)), target))
        self.assertLess(final, initial)
        print(f"[cpu-nvp] soft Dice {1-initial:.5f} -> {1-final:.5f}")

    def test_sheared_affine_rejected(self):
        import nibabel as nib
        affine = np.eye(4)
        affine[0,1] = .25
        path = self.root/"shear.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros((4,4,4), dtype=np.uint8), affine),path)
        with self.assertRaisesRegex(ValueError, "Sheared"):
            load_volume(path)
