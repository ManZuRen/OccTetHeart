"""Correspondence and source-vertex gradient checks; no fitting or target-mesh leakage."""
import time
import unittest
from pathlib import Path
from statistics import median

import numpy as np
import torch

from occtetheart.benchmark_occupancy import STUDY, CUDA_STUDY, study_command
from occtetheart.cuda_projection import pack_tree, CudaSurfaceProjector
from occtetheart.surface_projection import SurfaceProjector


def random_triangles(count):
    rng = np.random.default_rng(123)
    tri = rng.uniform(-1, 1, (count, 1, 3)) + rng.normal(0, .03, (count, 3, 3))
    return tri.reshape(-1, 3), np.arange(count*3).reshape(-1, 3)


class ProjectionControls(unittest.TestCase):
    def test_tree_layout(self):
        for count in (1, 31, 32, 33, 65, 129, 1025):
            p = SurfaceProjector(*random_triangles(count), [1]*3)
            boxes, leaves = pack_tree(p)
            ids = leaves[:,12].astype(int)
            np.testing.assert_array_equal(np.sort(ids[ids >= 0]), np.arange(count))
            size = len(leaves)
            self.assertEqual(size & (size-1), 0)
            for k, lane in np.argwhere(ids >= 0):
                np.testing.assert_array_equal(leaves[k,:9,lane].reshape(3,3), p.tri[ids[k,lane]])
                np.testing.assert_array_equal(leaves[k,9:12,lane], p.normals[ids[k,lane]])
            for node in range(1, size):
                np.testing.assert_array_less(boxes[node,:3]-1e-12, boxes[2*node:2*node+2,:3].min(0))
                np.testing.assert_array_less(boxes[2*node:2*node+2,3:].max(0), boxes[node,3:]+1e-12)

    def test_paired_commands(self):
        self.assertEqual(list(CUDA_STUDY.values()), list(STUDY.values()))
        for name in STUDY:
            kw = (42, .001, .1, 50, "projection_occ")
            a = study_command(Path("case"), Path("out"), dict(scale=.01,label_value=1), name, *kw)
            b = study_command(Path("case"), Path("out"), dict(scale=.01,label_value=1), "cuda_"+name, *kw)
            a[a.index("--model-path")+1] = b[b.index("--model-path")+1]
            i = b.index("--projection-backend")
            self.assertEqual(b[i+1], "cuda")
            del b[i:i+2]
            self.assertEqual(a,b)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
class CudaProjectionTests(unittest.TestCase):
    def compare_planes(self, cpu, gpu, points):
        ref = cpu.planes(points)
        out = gpu.planes(points)
        for actual, expected in zip(out, ref):
            torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)

    def test_random_tree_and_stream(self):
        rng = np.random.default_rng(12)
        for count in (1, 31, 32, 33, 65, 129, 1025):
            v,f = random_triangles(count)
            cpu = SurfaceProjector(v,f,[1]*3)
            gpu = CudaSurfaceProjector(v,f,[1]*3)
            # Exercise a partial last block, far queries, empty queries and a non-default stream.
            points = torch.as_tensor(rng.uniform(-2,2,(131,3)),device="cuda")
            self.compare_planes(cpu,gpu,points)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.compare_planes(cpu,gpu,points*1.1)
                self.assertEqual(gpu.planes(points[:0])[0].shape,(0,3))
            stream.synchronize()

    def test_shared_edge_tie(self):
        v = np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        f = np.array([[0,1,2],[0,3,1]])
        cpu = SurfaceProjector(v,f,[1]*3)
        gpu = CudaSurfaceProjector(v,f,[1]*3)
        self.compare_planes(cpu,gpu,torch.tensor([[.4,-.1,-.1],[0.,0.,0.]],device="cuda",dtype=torch.double))

    def test_shapes_and_timings(self):
        import meshio
        from occtetheart.synthetic import BENCHMARK_CASES, benchmark_shape
        from occtetheart.visualize import surface
        from occtetheart.volume_baseline import mask_surface
        def time_loss(projector, v, f):
            with torch.no_grad():
                for _ in range(3):
                    projector.loss(v,f)
                elapsed = []
                for _ in range(10):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    projector.loss(v,f)
                    torch.cuda.synchronize()
                    elapsed.append((time.perf_counter()-start)*1e3)
                return median(elapsed)
        print("\ncase,source_faces,target_faces,cpu_projection_ms,cuda_projection_ms,speedup",flush=True)
        for case in BENCHMARK_CASES:
            v,_,c,shape,spacing,labels = benchmark_shape(case)
            v,f = surface(meshio.Mesh(v,[("tetra",c)]))
            tv,tf = mask_surface(labels.T,dict(size_xyz=shape,spacing=spacing),.01)
            cpu = SurfaceProjector(tv,tf,spacing*.01)
            gpu = CudaSurfaceProjector(tv,tf,spacing*.01)
            faces = torch.as_tensor(f,device="cuda")
            vertices = torch.as_tensor(v,device="cuda",dtype=torch.float32).requires_grad_()
            centers = vertices[faces].detach().mean(1)
            self.compare_planes(cpu,gpu,centers.double())
            a = cpu.loss(vertices,faces)
            b = gpu.loss(vertices,faces)
            torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
            torch.testing.assert_close(torch.autograd.grad(a,vertices)[0],
                                       torch.autograd.grad(b,vertices)[0],rtol=1e-5,atol=1e-6)
            ta,tb = time_loss(cpu,vertices,faces),time_loss(gpu,vertices,faces)
            print(f"{case},{len(f)},{len(tf)},{ta:.4f},{tb:.4f},{ta/tb:.2f}",flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
