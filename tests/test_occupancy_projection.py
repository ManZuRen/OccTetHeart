import unittest
import torch
import numpy as np
from occtetheart.occupancy_projection import (
    profile_displacement, OccupancyProjector, oriented_boundary_faces)


class TestOccupancyProjection(unittest.TestCase):
    def test_profiles(self):
        t=torch.linspace(-5,5,41)
        p=(.5-t).clamp(0,1).expand(4,-1).clone()
        g=torch.stack([(.5-(t-3)).clamp(0,1),
                       (.5-(t+2)).clamp(0,1),
                       (.5-(t-.5)).clamp(0,1),
                       torch.zeros_like(t)])
        d,w,valid=profile_displacement(p,g,t)
        torch.testing.assert_close(d,torch.tensor([3.,-2.,.5,0.]))
        torch.testing.assert_close(w,torch.tensor([1.,.5,0.,0.]))
        self.assertEqual(valid.tolist(),[True,True,True,False])

    def test_other_wall_rejected(self):
        t=torch.linspace(-5,5,41)
        p=(.5-t).clamp(0,1)[None]
        g=((t-1).clamp(-.5,.5)+.5)*(.5-(t-3)).clamp(0,1)
        d,w,valid=profile_displacement(p,g[None],t)
        self.assertFalse(valid.item())
        self.assertEqual(w.item(),0.)

    def test_outward_faces(self):
        v=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        faces=oriented_boundary_faces(v,np.array([[0,1,2,3]]))
        tri=v[faces]
        n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        self.assertTrue(((tri.mean(1)-v.mean(0))*n).sum(1).min()>0)

    def test_grid_and_gradient(self):
        # X voxel spacing .5; current crossing x=.25, target x=1.75.
        x=torch.arange(-6,7)*.5
        p=(x<=0).float()[None,None,None].expand(1,5,5,-1).clone().requires_grad_()
        g=(x<=1.5).float()[None,None,None].expand(1,5,5,-1).clone()
        v=torch.tensor([[.25,0.,0.],[.25,1.,0.],[.25,0.,1.]],requires_grad=True)
        projector=OccupancyProjector(torch.tensor([[0,1,2]]),radius=5,samples=21)
        l,stats=projector.loss(v,p,g,torch.tensor([.5,1.,2.]),torch.tensor([-3.,-2.,-4.]))
        self.assertEqual(stats["projection_active_fraction"].item(),1.)
        torch.testing.assert_close(l,torch.tensor(9.))
        l.backward()
        self.assertIsNone(p.grad)
        torch.testing.assert_close(v.grad,torch.tensor([[-4.,0,0]]*3))

    def test_small_residual_no_traction(self):
        t=torch.linspace(-5,5,21)
        p=(.5-t).clamp(0,1)[None]
        d,w,_=profile_displacement(p,p,t)
        self.assertEqual(d.item(),0.)
        self.assertEqual(w.item(),0.)


if __name__=="__main__":
    unittest.main()
