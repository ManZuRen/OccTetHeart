"""Local algebra and gradient checks only. No mesh fitting."""
import unittest
from types import SimpleNamespace

import torch
from scene.nvp_model import NVPSimplified
from train_tet_soft_volume_rebase_nvp_global_clean import _tet_regularizers
from utils.geo_utils import compute_rms_edge_ratio, compute_tetrahedron_signed_volume


class FitSpeed(unittest.TestCase):
    def test_quality_and_inversion(self):
        xyz = torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[.1,.2,.23]],
                           dtype=torch.double, requires_grad=True)
        cells = torch.tensor([[0,1,2,3],[1,0,2,3]])
        opt = SimpleNamespace(lambda_relu_tet=1.3, quality_threshold=.8)
        actual = _tet_regularizers(xyz, cells, opt, .2, xyz.new_zeros(()))
        expected = (1.3 * (-compute_tetrahedron_signed_volume(xyz, cells)).relu().mean(),
                    .2 * (.8 - compute_rms_edge_ratio(xyz, cells)).relu().square().mean())
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(sum(actual), xyz),
                                   torch.autograd.grad(sum(expected), xyz))

    def test_loaded_axis_transform(self):
        torch.manual_seed(78)
        def make():
            return NVPSimplified(3, 4, 8, 6, device="cpu").double()
        reference, fast = make(), make()
        with torch.no_grad():
            for layer in reference.layers1:
                layer.map_st[0].mlp[-1].weight.normal_(std=.15)
                layer._axes = None
        fast.load_state_dict(reference.state_dict())
        self.assertTrue(all(layer._axes is not None for layer in fast.layers1))
        code = torch.randn(4, dtype=torch.double, requires_grad=True)
        xyz = torch.randn(11, 3, dtype=torch.double, requires_grad=True)
        def check(model):
            out = model(code, xyz)
            grads = torch.autograd.grad(out.square().sum(), (xyz, code, *model.layers1.parameters()))
            return out, grads, model.inverse(code, xyz)
        torch.testing.assert_close(check(fast), check(reference), atol=1e-10, rtol=1e-9)
