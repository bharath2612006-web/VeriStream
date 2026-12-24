import unittest
import torch
from phase32 import development, aggregate
from report_phase32 import compare, profile


class Diagnostics(unittest.TestCase):
    def test_exclude_either_identity(self):
        paths = ["Celeb-synthesis/id1_id9_0000.mp4","Celeb-synthesis/id9_id1_0000.mp4",
                 "Celeb-real/id10_0000.mp4","YouTube-real/123.mp4"]
        self.assertEqual(development(paths, ["Celeb-real/id1_0000.mp4"]), [paths[2]])

    def test_logit_pool(self):
        self.assertEqual(aggregate(torch.tensor([[0.,1.]]*7+[[0.,-7.]])),.5)

    def test_frame_count(self):
        r = dict(hits=8,original=.1,crop_px=90,sharpness=1,brightness=80)
        r.update({f"s{i}":.48 if i==0 else .1 for i in range(8)})
        self.assertEqual(profile([r])["positive_frame_histogram"][1],1)

    def test_paired_outcomes(self):
        rows = [dict(label=1,base=.2,wide=.48),dict(label=1,base=.6,wide=.1),
                dict(label=0,base=.1,wide=.7)]
        m = compare(rows,"wide")
        self.assertEqual((m["recovered_fakes"],m["lost_fakes"],m["fp"]),(1,1,1))
