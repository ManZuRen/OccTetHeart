import unittest
import torch
from torch import nn
from occtetheart.graph_nvp import _split, _apply
from scene.nvp_model import NVPSimplified


class GridLike(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Linear(2, 8)
        self.proj = nn.Sequential(nn.Linear(8, 6), nn.Softplus())

    def forward(self, uv):
        return self.proj(self.model(uv))


class TestGraphSplit(unittest.TestCase):
    def test_chain(self):
        torch.manual_seed(42)
        net = NVPSimplified(6, 4, 8, 6, device="cpu")
        for layer in net.layers1:
            layer.projection = GridLike()
        net.double()
        code = torch.randn(4, dtype=torch.double)
        xyz = torch.randn(47,3,dtype=torch.double)
        tails, samples = _split(net,code,xyz)
        params = tuple(net.layers1.parameters())
        for i,(tail, sample) in enumerate(zip(tails,samples)):
            self.assertFalse(any(isinstance(m,GridLike) for m in tail.modules()))
            self.assertNotIn(net.layers1[i].projection.model, list(tail.modules()))
            self.assertEqual([x.requires_grad for x in sample],[False,i>0,True])
            self.assertNotEqual(xyz.data_ptr(),sample[1].data_ptr())
            torch.autograd.grad(tail(*sample).sum(),tuple(tail.parameters())+tuple(x for x in sample if x.requires_grad))
        for _ in range(3):
            with torch.no_grad():
                for layer in net.layers1:
                    layer.map_st[0].mlp[-1].weight.normal_(std=.05)
            w=torch.randn_like(xyz)
            a,b=net(code,xyz),_apply(net.layers1,tails,code,xyz)
            torch.testing.assert_close(a,b)
            torch.testing.assert_close(torch.autograd.grad(a,params,w),torch.autograd.grad(b,params,w))
