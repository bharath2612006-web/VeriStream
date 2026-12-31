import unittest

import numpy as np

import audio_features as f
import audio_media as m


def tone(n=f.SAMPLES):
    t = np.arange(n)/f.RATE
    return (.3*np.sin(2*np.pi*300*t)*(1+np.sin(2*np.pi*3*t))/2).astype(np.float32)


class MediaTest(unittest.TestCase):
    def test_many_seeds_give_valid_repeatable_clips(self):
        x, changed = tone(), 0
        for seed in range(60):
            y = m.media(x,seed)
            self.assertEqual((y.shape,y.dtype),(x.shape,np.float32))
            self.assertTrue(np.isfinite(y).all() and np.abs(y).max()<=1 and np.abs(y).max()>.01)
            changed += not np.allclose(x,y)
        self.assertEqual(changed,60)
        np.testing.assert_array_equal(m.media(x,7),m.media(x,7))

    def test_silence_and_short_clips(self):
        for x in (np.zeros(f.SAMPLES,np.float32),tone(2000)):
            for seed in range(20):
                y = m.media(x,seed)
                self.assertTrue(np.isfinite(y).all() and len(y)==len(x))

    def test_mix_reaches_the_ratio(self):
        x, y = tone(), np.random.default_rng(0).standard_normal(f.SAMPLES)
        self.assertAlmostEqual(10*np.log10((x**2).mean()/((m.mix(x,y,12)-x)**2).mean()),12,places=3)

    def test_opus_keeps_speech_in_place(self):
        x = tone()
        y = m.opus(x,64000)
        self.assertGreater(np.corrcoef(x,y)[0,1],.95)


if __name__=="__main__":
    unittest.main()
