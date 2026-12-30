import unittest
from pathlib import Path
import numpy as np
import meshio

from occtetheart.benchmark_occupancy import fit_command
from occtetheart.synthetic import BENCHMARK_CASES, benchmark_shape, rasterize_tets
from occtetheart.surface_projection import phase_flags
from occtetheart.visualize import surface


class TestOccupancyBenchmark(unittest.TestCase):
    def test_loss_only_comparison(self):
        names=("projection","projection_occ","occupancy")
        commands=[fit_command(Path("case"),Path("out"),{"scale":.01,"label_value":1},
                              n,42,.001,.1,50) for n in names]
        def flags(cmd):
            return {cmd[i]:cmd[i+1] for i in range(len(cmd)-1)
                    if cmd[i] in ("--projection-weight","--projection-only-steps","--projection-until")}
        def common(cmd):
            cmd=list(cmd)
            for k in flags(cmd):
                i=cmd.index(k)
                del cmd[i:i+2]
            cmd[cmd.index("--model-path")+1]="same"
            return cmd
        self.assertEqual(common(commands[0]),common(commands[1]))
        self.assertEqual(common(commands[1]),common(commands[2]))
        for cmd,expected in zip(commands,((True,False),(True,True),(False,True))):
            f=flags(cmd)
            for i in (1,100,101,200,201,300):
                self.assertEqual(phase_flags(i,int(f.get("--projection-only-steps",0)),
                                            int(f.get("--projection-until",0)),
                                            float(f.get("--projection-weight",0))),expected)

    def test_shapes(self):
        for name in BENCHMARK_CASES:
            with self.subTest(name=name):
                v,t,c,shape,s,mask=benchmark_shape(name)
                self.assertTrue(np.all(np.linalg.det(v[c[:,1:]]-v[c[:,0,None]])>0))
                self.assertTrue(np.all(np.linalg.det(t[c[:,1:]]-t[c[:,0,None]])>0))
                self.assertTrue(np.array_equal(mask,rasterize_tets(t,c,shape,s*.01)))
                self.assertTrue(mask.any())
                for axis in range(3):
                    self.assertFalse(np.take(mask,[0,-1],axis=axis).any())
                for points in (v,t):
                    _,f=surface(meshio.Mesh(points,[("tetra",c)]))
                    edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
                    self.assertTrue(np.all(np.unique(edges,axis=0,return_counts=True)[1]==2))
                if name in ("tube","torus","thin_tube","tube_aniso"):
                    self.assertFalse(mask[tuple(np.array(shape)//2)])
                if name=="tube_aniso":
                    self.assertEqual(s[2],2*s[0])


if __name__=="__main__":
    unittest.main()
