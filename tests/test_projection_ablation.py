import unittest
from pathlib import Path
import numpy as np
import meshio

from occtetheart.benchmark_projection import build_command, ARMS_PROJECTION
from occtetheart.volume_baseline import evaluate
from occtetheart.visualize import surface
from compute_msh_nii_geometric_dice import points_inside_closed_surface


class TestProjectionAblation(unittest.TestCase):
    def test_commands(self):
        from arguments import OptimizationParams
        from argparse import ArgumentParser
        parser = ArgumentParser()
        OptimizationParams(parser)
        for name in ARMS_PROJECTION:
            cmd = build_command(Path("case"), Path("out"), 42, name, .1, .001)
            opt, _ = parser.parse_known_args(cmd[4:])
            def get(flag):
                return cmd[cmd.index(flag)+1] if flag in cmd else None
            self.assertEqual(opt.iterations, 300)
            self.assertEqual(opt.lambda_quality, 0. if name == "no_early_regularizers" else .05)
            self.assertEqual(opt.inn_lr_init, .001 if name == "high_nvp_lr" else .0003)
            self.assertEqual(get("--projection-vertex-steps"), "100" if name == "xyz_then_nvp" else None)
            self.assertEqual(opt.position_lr_init, .001 if name == "xyz_then_nvp" else .00016)
            self.assertEqual("--projection-no-early-surface" in cmd, name == "no_early_regularizers")
            self.assertEqual(get("--projection-until"), "200" if name != "direct" else None)
            self.assertIn("--no-optimize-global-transform", cmd)

    def test_winding_on_voxel_centers(self):
        v = np.array([[-.4,-.4,-.4],[1.2,-.4,-.4],[-.4,1.2,-.4],[-.4,-.4,1.2]])
        c = np.array([[0,1,2,3]])
        gt = np.zeros((3,3,3), bool)
        gt[1,1,1] = True
        ref = {"size_xyz":np.array([3,3,3]), "spacing":np.ones(3)}
        pred, m = evaluate(v, c, ref, 1., gt, "cpu")
        np.testing.assert_array_equal(pred, gt)
        self.assertEqual(m["geometric_dice"], 1.)

    def test_interior_shared_face_not_boundary(self):
        v = np.array([[-2.,-2,0],[2,-2,0],[0,2,0],[0,0,2],[0,0,-2]])
        c = np.array([[0,1,2,3],[0,2,1,4]])
        sv, sf = surface(meshio.Mesh(v, [("tetra", c)]))
        self.assertEqual(len(sf), 6)
        pts = np.array([[0,0,0],[0,0,.4],[0,0,-.4],[3,0,0]])
        actual = points_inside_closed_surface(pts, sv, sf, 16, 16, .5)
        np.testing.assert_array_equal(actual, [True, True, True, False])


if __name__ == "__main__":
    unittest.main()
