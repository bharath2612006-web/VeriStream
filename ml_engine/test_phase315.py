import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torchvision.models import efficientnet_b0

import phase315
from test_phase314 import notebook


class TemporalEvaluationTests(unittest.TestCase):
    def test_matches_training_notebook(self):
        n = notebook()
        torch.manual_seed(1)
        trained = n["Temporal"](efficientnet_b0(weights=None,num_classes=2)).eval()
        torch.nn.init.normal_(trained.classifier[1].weight)
        ours = phase315.Temporal(efficientnet_b0(weights=None,num_classes=2)).eval()
        ours.load_state_dict(trained.state_dict())
        x = torch.randn(3,8,1280)
        with torch.no_grad():
            old,new = ours(x)
            self.assertTrue(torch.equal(new,trained(x)))
            self.assertTrue(torch.equal(old,trained.base.classifier(x).mean(1)))
            self.assertFalse(torch.equal(old,new))
            self.assertFalse(torch.allclose(new,ours(x.flip(1))[1]))

    def test_paired_changes(self):
        rows = [dict(label=y,phase39=a,bigru=b)
                for y,a,b in [(1,.1,.48),(1,.48,.47),(0,.1,.48),(0,.48,.1),(0,.6,.1)]]
        r = phase315.compare(rows)
        self.assertEqual([r[k] for k in ("recovered","new_misses","new_alarms","cleared_alarms")],[1,1,1,2])
        self.assertEqual((r["fixed"],r["broken"],r["mcnemar_p"]),(3,2,1.0))
        r = phase315.compare([dict(label=1,phase39=.1,bigru=.9)]*6+[dict(label=0,phase39=.1,bigru=.1)])
        self.assertAlmostEqual(r["mcnemar_p"],2/64)

    def test_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"bad.pt"
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                phase315.load(path)

    def test_merge_requires_all_clips(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            for key in phase315.COUNTS:
                (out/(key+".json")).write_text("{}")
                with (out/(key+".csv")).open("w",newline="") as f:
                    w = csv.writer(f)
                    w.writerows([("label","phase39","bigru"),(1,.9,.9),(0,.1,.1)])
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                phase315.merge(out)


if __name__=="__main__":
    unittest.main()
