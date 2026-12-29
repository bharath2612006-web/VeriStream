import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

import audio_detector as d


def cache(root, name, n, speakers, shift):
    rng = np.random.default_rng(len(name))
    y = np.arange(n)%2
    x = rng.standard_normal((n,25,1024)).astype(np.float16)
    x[y==1,5,:64] += shift
    np.save(root/f"{name}.npy",x)
    with (root/f"{name}.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,["path","label","speaker","system"])
        w.writeheader()
        w.writerows(dict(path=str(i),label=y[i],speaker=f"{name.removesuffix('-aug')}{i//2%speakers}",system="A01" if y[i] else "-") for i in range(n))
    (root/f"{name}.done").write_text(str(n))


class AudioDetectorTest(unittest.TestCase):
    def test_error_measures(self):
        real, fake = np.array([0.,1,2,3]), np.array([2.5,4,5,6])
        self.assertAlmostEqual(d.auc(real,fake),15/16)
        self.assertAlmostEqual(d.auc(np.ones(3),np.ones(5)),.5)
        self.assertAlmostEqual(d.eer(real,fake)[0],.25,delta=.13)
        self.assertEqual(d.eer(np.array([0.,1]),np.array([2.,3]))[0],0)

    def test_speaker_average_ignores_clip_counts(self):
        rows = [dict(speaker="a",label=0)]*9+[dict(speaker="b",label=0)]+[dict(speaker="a",label=1)]
        r = d.by_speaker(rows,[False]*9+[True,True])
        self.assertEqual((r["flagged_real"],r["caught"]),(.5,1))

    def test_held_out_clips_are_never_drawn(self):
        x = np.zeros((40,25,1024),np.float16)
        y, keep = np.arange(40)%2, np.arange(40)<20
        x[~keep] = np.nan
        for recipe,n in zip(d.RECIPES,(0,1,2),strict=True):
            wild = d.wild_sources(recipe,{v:x for v in d.VIEWS},y,np.full(40,"a"),keep)
            self.assertEqual(len(wild),n)
        steps, d.STEPS = d.STEPS, 5
        try:
            model = d.train(wild,1,"cpu")
        finally:
            d.STEPS = steps
        self.assertTrue(all(np.isfinite(v.numpy()).all() for v in model.state_dict().values()))

    def test_tune_freeze_and_single_test(self):
        steps, seeds, d.STEPS, d.SEEDS = d.STEPS, d.SEEDS, 60, (1,)
        try:
            with tempfile.TemporaryDirectory() as t:
                root, out = Path(t), Path(t)/"out"
                for name in ("train","train-aug","itw-tune","itw-tune-aug"):
                    cache(root,name,160,8,2)
                d.tune(root,out,"cpu")
                d.freeze(root,out,"asv+wild-aug","cpu")
                with self.assertRaises(ValueError):
                    d.freeze(root,out,"asv","cpu")
                cache(root,"itw-test",80,5,2)
                cache(root,"itw-test-aug",80,5,2)
                (root/"itw-test.done").write_text("16")
                with self.assertRaises(ValueError):
                    d.test(root,out,"cpu")
                (root/"itw-test.done").write_text("80")
                d.test(root,out,"cpu")
                report = d.json.loads((out/"test.json").read_text())
                for view in ("published","altered"):
                    self.assertGreater(report[view]["roc_auc"],.95)
                with self.assertRaises(ValueError):
                    d.test(root,out,"cpu")
        finally:
            d.STEPS, d.SEEDS = steps, seeds


if __name__=="__main__":
    unittest.main()
