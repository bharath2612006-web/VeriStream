import unittest
from itertools import islice, product
from string import ascii_lowercase
from phase36 import labels_for, summary


class DfdcTests(unittest.TestCase):
    def setUp(self):
        self.data = {"".join(n)+".mp4":{"label":"FAKE" if i<323 else "REAL"}
                     for i,n in enumerate(islice(product(ascii_lowercase,repeat=10),400))}
        self.members = list(self.data)+["metadata.json"]

    def test_labels(self):
        labels = labels_for(self.data,self.members)
        self.assertEqual(sum(labels.values()),323)
        self.assertEqual(labels[self.members[-2]],0)

    def test_malformed(self):
        with self.assertRaises(ValueError):
            labels_for(self.data,self.members[:-1])
        self.data[self.members[0]]["label"]="unknown"
        with self.assertRaises(ValueError):
            labels_for(self.data,self.members)

    def test_unsafe_path(self):
        self.data["../bad.mp4"] = self.data.pop(self.members[0])
        with self.assertRaises(ValueError):
            labels_for(self.data,list(self.data)+["metadata.json"])

    def test_paired_metrics(self):
        rows = [dict(label=1,old=.1,score=.48,face_frames=8),
                dict(label=0,old=.48,score=.2,face_frames=0)]
        result = summary(rows)
        self.assertEqual(result["phase34"]["accuracy"],1)
        self.assertEqual(result["phase22"]["accuracy"],0)
        self.assertEqual(result["recovered"],1)
        self.assertEqual(result["cleared_false_alarms"],1)
        self.assertEqual(result["face_coverage"],.5)
        self.assertEqual(result["reference_050"]["phase34"]["fn"],1)
