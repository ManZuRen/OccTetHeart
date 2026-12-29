import unittest
import numpy as np
from occtetheart.synthetic import tube,rasterize_tets


class Synthetic(unittest.TestCase):
    def test_tube_nonaffine(self):
        v,t,c,shape,s,mask=tube()
        self.assertEqual(len(c),1152)
        self.assertEqual(len(v),336)
        self.assertTrue(np.array_equal(mask,rasterize_tets(t,c,shape,s*.01)))
        self.assertTrue(np.all(np.linalg.det(t[c[:,1:]]-t[c[:,0,None]])>0))
        h=np.c_[v,np.ones(len(v))]
        affine=h@np.linalg.lstsq(h,t,rcond=None)[0]
        self.assertGreater(np.sqrt(np.mean(np.sum((affine-t)**2,axis=1))),.01)
        self.assertFalse(mask[shape[0]//2,shape[1]//2,shape[2]//2])
