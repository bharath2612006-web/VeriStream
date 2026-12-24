import unittest
from collections import Counter
from phase313 import eligible, family_schedule


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.meta = {}
        self.rows = []
        for i in range(3):
            name = f"{i}.mp4"
            self.meta[name] = dict(label="REAL",split="train")
            for j in range(1+i*3):
                edit = f"{i}-{j}.mp4"
                self.meta[edit] = dict(label="FAKE",original=name,split="train")
            for label,path in [(0,name),(1,f"{i}-0.mp4")]:
                self.rows.append(dict(source="dfdc",family=name,path="dfdc/"+path,
                                      label=label,split="val" if i==2 else "train"))

    def test_exclude_validation_and_sample(self):
        extra = list(eligible(self.meta,self.rows,{"1-1.mp4"}))
        self.assertEqual(extra,[("1-2.mp4","1.mp4"),("1-3.mp4","1.mp4")])

    def test_blocked_source(self):
        with self.assertRaises(ValueError):
            list(eligible(self.meta,self.rows,{"0.mp4"}))

    def test_cross_split(self):
        self.rows[1]["split"]="val"
        with self.assertRaises(ValueError):
            list(eligible(self.meta,self.rows,set()))

    def test_schedule(self):
        for n,f in list(eligible(self.meta,self.rows,set())):
            self.rows.append(dict(source="dfdc",family=f,path="dfdc/"+n,label=1,split="train"))
        draws=list(family_schedule(self.rows))
        self.assertEqual(draws,list(family_schedule(self.rows)))
        self.assertTrue(all(r["split"]=="train" for r in draws))
        fake=[r for r in draws if r["label"]==1]
        self.assertEqual(len(fake)*2,len(draws))
        counts=Counter(r["family"] for r in fake)
        self.assertLessEqual(max(counts.values())-min(counts.values()),1)
        selected=[r["path"] for r in fake if r["family"]=="1.mp4"]
        self.assertEqual(len(selected),len(set(selected)))
