import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import audio_detector as d
import audio_features as f
import audio_phase44 as r
import audio_phase45 as v
import audio_phase46 as p
from test_audio_phase44 import rows, tiny


class Phase46Test(unittest.TestCase):
    def test_mix(self):
        model = torch.nn.Linear(2,1)
        start = p.copy(model,{"weight"})
        trained = {"weight":start["weight"]+4}
        bias = model.bias.clone()
        p.mix(model,start,trained,.25)
        self.assertTrue(torch.allclose(model.weight,start["weight"]+1))
        self.assertTrue(torch.equal(model.bias,bias))

    def test_fit_scores_every_mix_and_saves_the_best(self):
        head = d.Detector(torch.zeros(3,16),torch.ones(3,16)).state_dict()
        plans = dict(gentle=(1e-3,1e-2,2,(1,2),(.5,1.)),full=(1e-3,1e-2,1,(1,),(.25,)))
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(r,STEPS=3,BATCH=8,workers=lambda:0), mock.patch.object(v,"rows",rows), \
             mock.patch.object(f,"encoder",tiny), mock.patch.object(p,"PLANS",plans):
            root, out = Path(t), Path(t)/"out"
            (root/"phase43").mkdir()
            (root/"phase44-kaggle").mkdir()
            torch.save(dict(models=[head]),root/"phase43/candidate-real.pt")
            (root/"phase43/tune.json").write_text(json.dumps({"4.2":dict(mean_flagged=.5)}))
            torch.save(dict(state=r.Listener(tiny(None),head).state_dict()),root/"phase44-kaggle/best-full.pt")
            v.pack(root,root,root/"up")
            p.fit(root/"up",root,out,"cpu")
            history = json.loads((out/"metrics.json").read_text())
            self.assertEqual([(x["plan"],x["epoch"],x["share"]) for x in history],
                             [("start",0,0.),("gentle",1,.5),("gentle",1,1.),("gentle",2,.5),("gentle",2,1.),("full",1,.25)])
            self.assertEqual(len(list(out.glob("scores-*.npz"))),6)
            saved = torch.load(out/"best-full.pt",weights_only=True)
            first = max(history,key=lambda x:x["score"])
            self.assertEqual((saved["recipe"],saved["epoch"],saved["share"],saved["cutoff"]),tuple(first[k] for k in ("plan","epoch","share","cutoff")))

    def test_notebook_matches_the_code(self):
        saved = json.loads(Path(p.__file__).with_name("Phase46-Kaggle.ipynb").read_text(encoding="utf8"))
        cells = p.cells()
        self.assertEqual([(c["cell_type"],"".join(c["source"])) for c in saved["cells"]],cells)
        text = "".join(t for _,t in cells)
        for part in ("/tmp/code/audio_phase46.py\",command","/kaggle/working/phase46","%%writefile /tmp/code/audio_phase46.py","av==19.0.2"):
            self.assertIn(part,text)
        self.assertEqual(len([t for _,t in cells if t.startswith("%%")]),len(p.MODULES))
        for kind,text in cells:
            if kind=="code" and not text.startswith("!"):
                ast.parse(text.split("\n",1)[1] if text.startswith("%%") else text)


if __name__=="__main__":
    unittest.main()
