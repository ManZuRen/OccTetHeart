import unittest
from pathlib import Path
import tempfile
import numpy as np
import meshio
from occtetheart.volume_baseline import mask_surface, positive_input, validate_solver_output


class VolumeBaselineTest(unittest.TestCase):
    def test_voxel_surface_coordinates(self):
        # Single foreground voxel at a known offset in an anisotropic grid.
        gt = np.zeros((3, 5, 7), bool)
        gt[1, 2, 4] = True
        ref = {"size_xyz":np.array([7,5,3]),"spacing":np.array([2.,3.,4.])}
        v, f = mask_surface(gt, ref, .1)
        np.testing.assert_allclose(v.min(0), [.1,-.15,-.2])
        np.testing.assert_allclose(v.max(0), [.3,.15,.2])
        edges = np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
        self.assertTrue(np.all(np.unique(edges,axis=0,return_counts=True)[1]==2))
    def test_border_surface_closed(self):
        gt = np.ones((2,3,4), bool)
        v, f = mask_surface(gt,{"size_xyz":np.array([4,3,2]),"spacing":np.ones(3)},1)
        np.testing.assert_allclose(v.min(0),[-2,-1.5,-1])
        np.testing.assert_allclose(v.max(0),[2,1.5,1])
    def test_orientation_and_connectivity(self):
        v = np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        c, n = positive_input(v, np.array([[1,0,2,3]]))
        self.assertEqual(n,1)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"input.mesh"
            meshio.write(p,meshio.Mesh(v,[("tetra",c)]),file_format="medit")
            out=meshio.Mesh(v+.2,[("tetra",c[:,[1,0,2,3]])])
            np.testing.assert_allclose(validate_solver_output(p,out,v,c),v+.2)
            with self.assertRaises(RuntimeError):
                validate_solver_output(p,meshio.Mesh(v,[("tetra",np.array([[0,1,2,2]]))]),v,c)
