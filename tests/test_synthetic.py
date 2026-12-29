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

    def test_joint_schedule_is_monotonic_across_rebases(self):
        from argparse import Namespace
        from train_tet_soft_volume_rebase_nvp_global_clean import (
            _scheduled_quality_weight, _scheduled_train_render_args)
        a=Namespace(alpha=32.,alpha_final=160.,halfspace_bias=.05,halfspace_bias_final=.005,
                    sharpness_start_fraction=0.,sharpness_schedule="linear",rebase_every=100,
                    quality_schedule="linear",quality_ramp_start=.25)
        o=Namespace(lambda_quality=.1,lambda_quality_final=1.,lambda_quality_final_iter=20000)
        r=[_scheduled_train_render_args(a,i,300) for i in range(1,301)]
        q=[_scheduled_quality_weight(a,o,i,300) for i in range(1,301)]
        self.assertAlmostEqual(r[0].alpha,32.)
        self.assertAlmostEqual(r[-1].alpha,160.)
        self.assertTrue(np.all(np.diff([x.alpha for x in r])>=0))
        self.assertTrue(np.all(np.diff([x.halfspace_bias for x in r])<=0))
        self.assertTrue(np.all(np.diff(q)>=0))
        self.assertAlmostEqual(q[74],.1)
        self.assertAlmostEqual(q[-1],1.)
        self.assertGreater(q[100],q[99])
        self.assertGreater(q[200],q[199])
        a.quality_schedule="step"
        self.assertAlmostEqual(_scheduled_quality_weight(a,o,300,300),.1)
