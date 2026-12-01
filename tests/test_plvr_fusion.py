import unittest
import numpy as np
from neural.plvr_fusion import fuse_aligned


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.full((8, 8, 3), .4, np.float32)

    def test_exact_agreement(self):
        result = fuse_aligned(np.stack([self.ref]*3), np.ones((3,8,8)), self.ref)
        np.testing.assert_allclose(result['image'], self.ref, atol=1e-6)
        np.testing.assert_allclose(result['effective_samples'], 3)

    def test_robust_outlier(self):
        x = np.stack([self.ref]*4+[np.ones_like(self.ref)])
        result = fuse_aligned(x, np.ones((5,8,8)), self.ref)
        self.assertLess(float(np.abs(result['image']-self.ref).mean()), float(np.abs(x.mean(0)-self.ref).mean()))
        self.assertGreater(float(result['disagreement'].mean()), .1)

    def test_fallback_and_invalid(self):
        x = np.stack([self.ref, self.ref]); x[0,0,0] = np.nan
        w = np.ones((2,8,8)); w[:,1,1] = 0
        result = fuse_aligned(x,w,self.ref)
        self.assertEqual(result['support'][0,0],1)
        self.assertTrue(result['fallback_mask'][1,1])
        self.assertEqual(result['source_index'][1,1],-1)
        np.testing.assert_allclose(result['image'],self.ref,atol=1e-6)

    def test_small_weights(self):
        result = fuse_aligned(self.ref[None], np.full((1,8,8),1e-30), self.ref)
        np.testing.assert_allclose(result['image'], self.ref, atol=1e-6)
        np.testing.assert_allclose(result['effective_samples'], 1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fuse_aligned(np.stack([self.ref]*21),np.ones((21,8,8)),self.ref)
        with self.assertRaises(ValueError):
            fuse_aligned(self.ref[None],np.full((1,8,8),-1),self.ref)


if __name__ == '__main__':
    unittest.main()
