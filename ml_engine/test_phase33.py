import unittest
from collections import Counter
from phase33 import plan, quarantine, keys
from phase33_batches import batches


class Phase33Tests(unittest.TestCase):
    def test_both_identities_and_dev(self):
        test = {"Celeb-synthesis/id1_id3_0001.mp4"}
        dev = {"Celeb-real/id5_0000.mp4"}
        linked = {"Celeb-real/id3_0001.mp4","Celeb-synthesis/id7_id1_0001.mp4",
                  "Celeb-synthesis/id5_id8_0000.mp4"}
        splits = plan(test|dev|linked,test,dev)
        self.assertEqual({splits[p] for p in linked},{"related"})

    def test_groups(self):
        names = {"Celeb-real/id1_0002.mp4","Celeb-synthesis/id1_id2_0002.mp4",
                 "Celeb-real/id1_0003.mp4","YouTube-real/00123.mp4"}
        splits = plan(names,set(),set())
        self.assertEqual(Counter(splits.values()),{"val":2,"train":1,"anonymous":1})

    def test_bad_names(self):
        for p in ("../foo.mp4","Celeb-synthesis/id1_0001.mp4","Celeb-real/id1_id2_0002.mp4"):
            with self.assertRaises(ValueError):
                keys(p)

    def test_duplicates(self):
        split = dict(a="test",b="train",c="val")
        quarantine(split,dict(a="x",b="x",c="x"))
        self.assertEqual(split,dict(a="test",b="duplicate",c="duplicate"))

    def test_batches(self):
        rows = [dict(source=s,label=y,split="train",path=f"{s}-{y}-{i}")
                for s in ("ffpp","celeb") for y in (0,1) for i in range(13)]
        rows.append(dict(source="celeb",label=0,split="val",path="reserved"))
        result = list(batches(rows,1))
        self.assertEqual(result,list(batches(rows,1)))
        self.assertEqual({r["path"] for batch in result for r in batch},{r["path"] for r in rows[:-1]})
        for batch in result:
            self.assertEqual(len({r["path"] for r in batch}),16)
            self.assertEqual(sum(r["label"] for r in batch),8)
            self.assertEqual(sum(r["source"]=="celeb" for r in batch),4)
