import unittest

import numpy as np

from self_blend import degrade, face_mask, self_blend

MARKS = np.float32([[120,130],[200,130],[160,175],[130,215],[190,215]])


class SelfBlendTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.frames = rng.integers(0,256,(2,320,320,3),dtype=np.uint8)
        self.marks = np.stack([MARKS,MARKS+3])

    def test_edit_changes_the_face_and_is_repeatable(self):
        for seed in range(20):
            edit = self_blend(self.frames,self.marks,seed)
            self.assertEqual((edit.shape,edit.dtype),(self.frames.shape,np.uint8))
            self.assertTrue(np.array_equal(edit,self_blend(self.frames,self.marks,seed)))
            change = np.abs(edit.astype(int)-self.frames).mean((0,3))
            self.assertGreater(change[150:200,130:190].mean(),1)

    def test_missing_face_is_not_edited(self):
        self.marks[1] = 0
        self.assertIsNone(self_blend(self.frames,self.marks,0))

    def test_mask_covers_face_not_corners(self):
        for seed in range(50):
            mask = face_mask(MARKS,np.random.default_rng(seed))
            self.assertGreaterEqual(mask.max(),.4)
            self.assertLessEqual(mask.max(),1.0001)
            self.assertLess(mask[:10,:10].max(),.05)

    def test_degradation_is_repeatable_and_keeps_shape(self):
        for seed in range(30):
            x = degrade(self.frames,seed)
            self.assertEqual((x.shape,x.dtype),(self.frames.shape,np.uint8))
            self.assertTrue(np.array_equal(x,degrade(self.frames,seed)))


if __name__=="__main__":
    unittest.main()
