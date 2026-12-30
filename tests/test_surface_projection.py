import unittest
import numpy as np
import torch
from occtetheart.surface_projection import SurfaceProjector, phase_flags


class TestProjection(unittest.TestCase):
    def setUp(self):
        self.proj = SurfaceProjector(np.array([[0,0,0],[1,0,0],[0,1,0]]),
                                     np.array([[0,1,2]]), [1,1,1])

    def test_closest(self):
        p = np.array([[.2,.2,2],[2,0,1],[1,1,1],[-1,-1,-1]])
        q, n = self.proj.nearest(p)
        np.testing.assert_allclose(q, [[.2,.2,0],[1,0,0],[.5,.5,0],[0,0,0]])
        np.testing.assert_allclose(n, [[0,0,1]]*4)

    def test_nearest_not_centroid(self):
        v = np.array([[0,0,0],[10,0,0],[0,10,0],[.5,0,1],[1.5,0,1],[.5,1,1]])
        proj = SurfaceProjector(v, np.array([[0,1,2],[3,4,5]]), [1,1,1])
        q, _ = proj.nearest([[.6,.2,.1]])
        np.testing.assert_allclose(q, [[.6,.2,0]])

    def test_gradient(self):
        v = torch.tensor([[.1,.1,2.],[.2,.1,2.],[.1,.2,2.]], requires_grad=True)
        loss = self.proj.loss(v, torch.tensor([[0,1,2]]))
        loss.backward()
        torch.testing.assert_close(loss, torch.tensor(4.))
        torch.testing.assert_close(v.grad, torch.tensor([[0.,0.,4/3]]*3))

    def test_schedule(self):
        for i, expected in [(1,(True,False)),(100,(True,False)),(101,(True,True)),
                            (200,(True,True)),(201,(False,True)),(300,(False,True))]:
            self.assertEqual(phase_flags(i,100,200,.1), expected)
            self.assertEqual(phase_flags(i,100,200,0), (False,True))


if __name__ == "__main__":
    unittest.main()
