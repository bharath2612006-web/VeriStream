import unittest
from phase31 import COUNTS, parse_list, metrics


class CelebTests(unittest.TestCase):
    def setUp(self):
        self.lines = [f"{int(group.endswith('-real'))} {group}/{i}.mp4"
                      for group,count in COUNTS.items() for i in range(count)]

    def test_official_convention(self):
        labels = parse_list("\n".join(self.lines))
        self.assertEqual(sum(labels.values()),340)
        self.assertEqual(labels["YouTube-real/0.mp4"],0)
        self.assertEqual(labels["Celeb-synthesis/0.mp4"],1)

    def test_invalid_list(self):
        for first in ["1 ../0.mp4","0 YouTube-real/0.mp4",self.lines[1]]:
            with self.assertRaises(ValueError):
                parse_list("\n".join([first]+self.lines[1:]))
        with self.assertRaises(ValueError):
            parse_list("\n".join(self.lines[:-1]))

    def test_ties_and_cutoff(self):
        rows = [dict(label=i,score=.48) for i in (0,1)]
        m = metrics(rows,.48)
        self.assertEqual((m["tp"],m["fp"],m["roc_auc"]),(1,1,.5))
        self.assertEqual(metrics(rows,.5)["tn"],1)
