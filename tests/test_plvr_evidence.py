import unittest
import numpy as np
from neural.plvr_evidence import select_frames, fuse_tiled
from neural.plvr_fusion import fuse_aligned


class EvidenceTests(unittest.TestCase):
    def test_shot_boundaries_and_duplicates(self):
        frames = np.stack([np.full((3,4,3),v,np.uint8) for v in [1,2,3,3,4,5,6]])
        original = frames.copy()
        refs = select_frames(frames,np.arange(7),[0,1,1,1,1,2,1],2)
        self.assertEqual([r['frame_index'] for r in refs],[2,1,4])
        self.assertEqual(len({r['sha256'] for r in refs}),3)
        np.testing.assert_array_equal(frames,original)

    def test_limit_and_radius(self):
        frames = np.arange(25,dtype=np.uint8).reshape(25,1,1,1)
        self.assertEqual(len(select_frames(frames,np.arange(25),[0]*25,12)),20)
        self.assertEqual([r['frame_index'] for r in select_frames(frames,np.arange(25),[0]*25,12,radius_seconds=1)],[12,11,13])

    def test_invalid_timestamps(self):
        with self.assertRaises(ValueError):
            select_frames(np.zeros((2,1,1,3),np.uint8),[0,0],[1,1],0)

    def test_tiled_equivalence_and_source_map(self):
        rng = np.random.default_rng(42)
        x = rng.random((5,17,23,3),dtype=np.float32)
        w = rng.random((5,17,23),dtype=np.float32)
        w[:,0,0] = 0
        ref = x[0].copy()
        ids = np.array([4,8,10,12,16])
        a = fuse_aligned(x,w,ref)
        for tile in (1,7,128):
            b = fuse_tiled(x,w,ref,ids,tile=tile)
            for k in ('image','support','disagreement','effective_samples','fallback_mask'):
                np.testing.assert_allclose(a[k],b[k],atol=1e-6)
            np.testing.assert_array_equal(b['source_frame'],np.where(a['source_index']>=0,ids[np.maximum(a['source_index'],0)],-1))
            self.assertEqual(b['source_frame'][0,0],-1)

    def test_invalid_ids(self):
        x = np.zeros((2,1,1,3))
        for ids in ([1,1],[-1,1],[.5,2]):
            with self.assertRaises(ValueError):
                fuse_tiled(x,np.ones((2,1,1)),x[0],ids)


if __name__ == '__main__':
    unittest.main()
