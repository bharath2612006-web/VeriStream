import io
import unittest
import wave

import numpy as np

from audio_features import RATE, SAMPLES, augment, balance, codec, decode, half, window


def tone(seconds, rate=RATE, channels=1):
    x = .5*np.sin(2*np.pi*440*np.arange(int(seconds*rate))/rate)
    f = io.BytesIO()
    with wave.open(f,"wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.repeat((x*32767).astype("<i2"),channels).tobytes())
    return f.getvalue()


def peak(x):
    return np.fft.rfftfreq(len(x),1/RATE)[np.abs(np.fft.rfft(x)).argmax()]


class AudioFeaturesTest(unittest.TestCase):
    def test_decode_resamples_to_mono(self):
        x = decode(tone(1,44100,2))
        self.assertAlmostEqual(len(x)/RATE,1,places=2)
        self.assertAlmostEqual(peak(x),440,delta=3)

    def test_too_short_is_rejected(self):
        with self.assertRaises(ValueError):
            decode(tone(.05))

    def test_window_length(self):
        for n in (2000,SAMPLES,SAMPLES*3):
            self.assertEqual(len(window(np.arange(n,dtype=np.float32))),SAMPLES)

    def test_codecs_keep_length_and_pitch(self):
        x = decode(tone(4))[:SAMPLES]
        for name in ("libmp3lame","aac"):
            for rate in (16000,22050,44100):
                y = codec(x,name,rate,64000)
                self.assertEqual(len(y),len(x))
                self.assertAlmostEqual(peak(y),440,delta=3)

    def test_augment_is_repeatable_and_bounded(self):
        x = decode(tone(4))[:SAMPLES]
        for seed in range(12):
            y = augment(x,seed)
            self.assertTrue(np.array_equal(y,augment(x,seed)))
            self.assertEqual((y.dtype,len(y)),(np.float32,len(x)))
            self.assertTrue(np.isfinite(y).all() and np.abs(y).max()<=1)

    def test_balance_changes_tone_only(self):
        x = decode(tone(4))[:SAMPLES]
        x = x+.1*np.random.default_rng(0).standard_normal(SAMPLES).astype(np.float32)
        a, b = balance(x,1), balance(x,2)
        self.assertTrue(np.array_equal(a,balance(x,1)))
        self.assertFalse(np.allclose(a,b))
        self.assertEqual((a.dtype,len(a)),(np.float32,SAMPLES))
        self.assertTrue(np.abs(a).max()<=1)
        self.assertAlmostEqual(peak(a),440,delta=3)

    def test_speaker_halves_are_fixed(self):
        self.assertEqual({half(s) for s in ("a","b","c","d","e","f","g","h")},{"tune","test"})
        self.assertEqual(half("speaker"),half("speaker"))


if __name__=="__main__":
    unittest.main()
