"""Run explicitly on the training GPU. This checks rendering, not a fit."""
from pathlib import Path
from statistics import median
import unittest
import torch
from gaussian_renderer.tetra_soft_occ_grid import render_occ_volume_from_tetrahedra as render
from occtetheart.benchmark_occupancy import study_command
from occtetheart.cuda_occupancy import product, load_kernel

BACKENDS = ("batched", "cuda_prod", "cuda_fused", "cuda_tile")


class Controls(unittest.TestCase):
    def test_arms(self):
        for prefix,method in (("", "occupancy"), ("", "projection_occ"), ("cuda_", "projection_occ")):
            commands=[]
            for variant, backend in zip(("", "prod_", "fused_", "tile_"), BACKENDS):
                cmd=study_command(Path("case"),Path("out"),dict(scale=.01,label_value=1),
                                  variant+prefix+"combined200",42,.001,.1,50,method)
                self.assertEqual(cmd[cmd.index("--occupancy-backend")+1],backend)
                for flag in ("--model-path","--occupancy-backend"):
                    cmd[cmd.index(flag)+1]="-"
                commands.append(cmd)
            self.assertEqual(commands[0],commands[1])
            self.assertEqual(commands[0],commands[2])
            self.assertEqual(commands[0],commands[3])
            for variant,backend in (("graph_", "cuda_fused"), ("both_", "cuda_tile")):
                cmd=study_command(Path("case"),Path("out"),dict(scale=.01,label_value=1),
                                  variant+prefix+"combined200",42,.001,.1,50,method)
                self.assertEqual(cmd[cmd.index("--occupancy-backend")+1],backend)
                cmd.remove("--graph-nvp")
                for flag in ("--model-path","--occupancy-backend"):
                    cmd[cmd.index(flag)+1]="-"
                self.assertEqual(cmd,commands[0])

    def test_analytic_derivative(self):
        torch.manual_seed(10)
        h=torch.randn(8,9,4,dtype=torch.double,requires_grad=True)
        for alpha in (16.,32.,100.):
            s=torch.sigmoid(alpha*(h+.025))
            p=s.prod(-1)
            state=(1-p).prod(0)
            actual=torch.autograd.grad(state.sum(),h)[0]
            with torch.no_grad():
                factor=torch.where(p==1,0.,-state/(1-p)*p*alpha)
                torch.testing.assert_close(factor[...,None]*(1-s),actual)


@unittest.skipUnless(torch.cuda.is_available(),"GPU required")
class OccupancyCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_kernel()

    def test_tiled_packing(self):
        # Include a culled cell between valid cells and a long candidate list.
        v=torch.tensor([[.1,.1,.1],[2.4,.2,.3],[.3,2.1,.4],[.2,.3,2.8]],
                       device="cuda")
        v=torch.cat((v,v+10,v+.5)).requires_grad_()
        cells=torch.arange(12,device="cuda").reshape(3,4).repeat(12,1)
        kw=dict(cells=cells,volume_shape_zyx=(5,6,7),voxel_spacing_xyz=(1.,1.,1.),
                block_size=(4,4,4),mode="prob_union",active_only=True,soft_boundary_width=0.)
        check_render(v,kw)
        for backend in ("cuda_fused","cuda_tile"):
            pkg=render(vertices=v,occupancy_backend=backend,**kw)
            self.assertEqual(pkg["stats"]["num_active_tetrahedra"],24)
            empty=render(vertices=v+20,occupancy_backend=backend,**kw)
            self.assertEqual(empty["render"].numel(),0)

    def test_zero_factors(self):
        x=torch.tensor([[1.,0.,0.,.25],[.3,.4,0.,1.],[.5,.8,.9,.5],[0.,1.,1.,1.]],
                       device="cuda",requires_grad=True)
        counts=torch.tensor([3,1],device="cuda")
        y=product(x,torch.zeros(4,3,device="cuda"),counts)
        ref=torch.stack((x[:3].prod(0),x[3]))
        torch.testing.assert_close(y,ref)
        w=torch.arange(8,device="cuda",dtype=x.dtype).view_as(y)-3
        torch.testing.assert_close(torch.autograd.grad(y,x,w),torch.autograd.grad(ref,x,w))

    def test_saturation(self):
        rows=torch.zeros(3,4,5,device="cuda")
        rows[:,:,4]=1.
        rows[0,:,3]=1.
        rows.requires_grad_()
        out=product(rows.reshape(3,20),torch.zeros(217,3,device="cuda"),
                    torch.tensor([3],device="cuda"),100.,0.,True)
        torch.testing.assert_close(out,torch.zeros_like(out))
        torch.testing.assert_close(torch.autograd.grad(out.sum(),rows)[0],torch.zeros_like(rows))

    def test_split_tiles(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            v=torch.tensor([[.41,.5,.6],[4.5,.6,.7],[.8,4.2,.91],[.7,.8,4.8],
                            [2.,2.,4.1],[3.,2.,1.]],device="cuda",requires_grad=True)
            cells=torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,2,5]],device="cuda")
            for batch,active in ((1,False),(2,True),(128,False)):
                for alpha in (16.,100.):
                    check_render(v,dict(cells=cells,volume_shape_zyx=(7,8,9),
                        voxel_spacing_xyz=(.7,.65,.8),alpha=alpha,halfspace_bias=.025,
                        soft_boundary_width=0.,block_size=(3,4,5),mode="prob_union",
                        block_pair_batch_size=batch,active_only=active))


def check_render(v,kw):
    for backend in BACKENDS:
        pkg=render(vertices=v,occupancy_backend=backend,**kw)
        y=pkg["render"]
        if backend=="batched":
            weights=torch.linspace(-1.,1.,y.numel(),device=v.device).reshape_as(y)
            ids=pkg["block_ids"]
        g=torch.autograd.grad(y,v,weights)[0]
        if backend=="batched":
            ref,grad=y.detach(),g
        else:
            torch.testing.assert_close(pkg["block_ids"],ids)
            torch.testing.assert_close(y,ref,rtol=2e-4,atol=2e-5)
            rel=(g-grad).norm()/grad.norm().clamp_min(1e-6)
            if not rel.isfinite() or rel>5e-4:
                raise AssertionError(f"{backend} relative vertex gradient error {rel.item()}")


def timings():
    from occtetheart.synthetic import benchmark_shape, BENCHMARK_CASES
    print("case,backend,M_pair_vox,forward_ms,backward_ms,peak_delta_MB",flush=True)
    for case in BENCHMARK_CASES:
        v,_,cells,shape,spacing,_=benchmark_shape(case)
        v=torch.as_tensor(v,device="cuda",dtype=torch.float32).requires_grad_()
        kw=dict(cells=torch.as_tensor(cells,device="cuda"),volume_shape_zyx=shape[::-1],
                voxel_spacing_xyz=torch.as_tensor(spacing*.01,device="cuda",dtype=v.dtype),
                grid_origin_xyz=torch.as_tensor(-.5*(torch.tensor(shape).numpy()-1)*spacing*.01,
                                                device="cuda",dtype=v.dtype),
                block_size=(6,6,6),block_pair_batch_size=16384,soft_boundary_width=0.,
                mode="prob_union",active_only=True)
        for a,b in ((16.,.05),(32.,.025),(100.,.005)):
            kw.update(alpha=a,halfspace_bias=b)
            check_render(v,kw)
        for backend in BACKENDS:
            times=[]
            for i in range(13):
                start,mid,end=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
                torch.cuda.reset_peak_memory_stats()
                base=torch.cuda.memory_allocated()
                start.record()
                pkg=render(vertices=v,occupancy_backend=backend,**kw)
                y=pkg["render"]
                mid.record()
                torch.autograd.grad(y,v,torch.ones_like(y))
                end.record()
                end.synchronize()
                if i>=3:
                    times.append((start.elapsed_time(mid),mid.elapsed_time(end),
                                  (torch.cuda.max_memory_allocated()-base)/2**20))
                pairs=pkg["stats"]["pair_voxels"]
                del y,pkg
            print(f"{case},{backend},{pairs/1e6:.3f},"+",".join(f"{median(col):.3f}" for col in zip(*times)),flush=True)


if __name__=="__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for occupancy validation")
    if not unittest.main(exit=False,verbosity=2).result.wasSuccessful():
        raise SystemExit(1)
    timings()
