import io
import json
import unittest
import zipfile
from collections import Counter

import numpy as np
from phase37 import indices, summarize
from phase38 import augment, choose, metadata, schedule


class ProbeTests(unittest.TestCase):
    def test_pairing(self):
        from report_phase37 import compare
        rows = [dict(path=n, source="a", label=int(n!="a"), score=s, faces=8,
                     votes=0, width=100, sharpness=10)
                for n,s in zip("abcde",[.1,.2,.48,.7,.05])]
        report = compare(rows)
        self.assertEqual(report["mixed_outcomes"],1)
        self.assertEqual(report["matched_edits"],4)
        self.assertEqual(report["missed_but_higher"],1)
        self.assertEqual(report["higher_than_original"],3)

    def test_indices(self):
        for n in (240,300,301):
            ids = indices(n)
            self.assertEqual(ids[:8],[k*(n-1)//7 for k in range(8)])
            self.assertEqual(len(set(ids)),16)
            self.assertTrue(set(ids) <= set(range(n)))
        with self.assertRaises(ValueError):
            indices(8)

    def test_reversals(self):
        rows = [dict(label=y,score=a,combined=b,extra=b,base_votes=1,votes=2,width=100,sharpness=10)
                for y,a,b in [(1,.1,.48),(1,.48,.47),(0,.2,.5),(0,.6,.4)]]
        report = summarize(rows)
        for k in ("hit","miss","correct_real","false_alarm"):
            self.assertEqual(report[k]["combined_flips"],1)
        self.assertEqual(report["combined"]["fp"],1)
        self.assertEqual(report["miss"]["below_010"],0)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.data = {}
        for a,b in zip("abcde","fghij"):
            self.data[a*10+".mp4"] = dict(label="REAL")
            self.data[b*10+".mp4"] = dict(label="FAKE", original=a*10+".mp4")

    def test_families(self):
        self.data["z"*10+".mp4"] = dict(label="FAKE",original="a"*10+".mp4")
        selected = list(choose(self.data, {"z"*10+".mp4","b"*10+".mp4"}))
        self.assertEqual(len(selected),6)
        self.assertEqual(selected,list(choose(self.data, {"z"*10+".mp4","b"*10+".mp4"})))
        for name,split,family,y in selected:
            self.assertNotIn(family[0],"ab")
            self.assertIn((family,split,family,0),selected)
        self.assertEqual({s for _,s,_,_ in selected},{"train","val"})
        with self.assertRaises(ValueError):
            list(choose(self.data,set(self.data)))

    def test_metadata(self):
        for bad in (False,True):
            with zipfile.ZipFile(io.BytesIO(),"w") as z:
                prefix = "dfdc_train_part_1/"
                z.writestr(prefix+"metadata.json",json.dumps(self.data))
                for n in self.data:
                    z.writestr(prefix+n,b"sample")
                if bad:
                    z.writestr("../outside",b"x")
                    with self.assertRaises(ValueError):
                        metadata(z)
                else:
                    self.assertEqual(metadata(z),(self.data,prefix))

    def test_balanced(self):
        rows = [dict(source=s,label=y,split="train",path=str(i))
                for s in ("celeb","ffpp","dfdc") for y in (0,1) for i in range(1+y)]
        rows.append(dict(source="dfdc",label=1,split="val"))
        draws = list(schedule(rows))
        self.assertEqual(draws,list(schedule(rows)))
        self.assertEqual(set(Counter((r["source"],r["label"]) for r in draws).values()),{2})
        self.assertTrue(all(r["split"]=="train" for r in draws))
        self.assertEqual(len([r for r in draws if r["augment_seed"]!=""]),6)

    def test_clip_transform(self):
        frame = np.random.default_rng(3).integers(256,size=(320,320,3),dtype=np.uint8)
        clip = np.stack([frame,frame])
        result = augment(clip,9)
        self.assertEqual(result.shape,clip.shape)
        np.testing.assert_array_equal(result[0],result[1])
        np.testing.assert_array_equal(result,augment(clip,9))
        self.assertFalse(np.array_equal(result,clip))
