import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import audio_detector as d
import audio_phase42 as p
from test_audio_detector import cache


class Phase42Test(unittest.TestCase):
    def test_cutoff_weighs_sets_equally(self):
        rows = lambda n:[dict(label=i%2,system="x") for i in range(n)]
        big, small = np.where(np.arange(1000)%2,5.,0.), np.where(np.arange(10)%2,2.,1.)
        cut = p.cutoff(dict(a=(rows(1000),big),b=(rows(10),small)))
        report = p.measure(dict(a=(rows(1000),big),b=(rows(10),small)),cut)
        self.assertEqual(report["mean_balanced"],1)

    def test_run_and_single_test(self):
        steps, seeds, d.STEPS, d.SEEDS = d.STEPS, d.SEEDS, 40, (1,)
        try:
            with tempfile.TemporaryDirectory() as t:
                root, out = Path(t), Path(t)/"out"
                for name in (*p.OLD,*p.MLAAD,*p.ASV5,*p.TUNE,*p.TEST):
                    cache(root,name,80,8,2)
                d.tune(root,root/"detector","cpu")
                d.freeze(root,root/"detector","asv+wild-aug","cpu")
                p.baseline(root,out,"cpu")
                p.tune(root,out,"cpu")
                self.assertEqual(set(json.loads((out/"tune.json").read_text())),set(p.RECIPES))
                p.freeze(root,out,"both","cpu")
                with self.assertRaises(ValueError):
                    p.freeze(root,out,"asv5","cpu")
                p.test(root,out,"cpu")
                self.assertGreater(json.loads((out/"test.json").read_text())["4.2"]["mean_balanced"],.9)
                with self.assertRaises(ValueError):
                    p.test(root,out,"cpu")
        finally:
            d.STEPS, d.SEEDS = steps, seeds


if __name__=="__main__":
    unittest.main()
