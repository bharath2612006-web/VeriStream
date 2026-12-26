"""Phase 3.19 notebook contract on a tiny model with synthetic crops. No weights or datasets are needed."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent


def notebook():
    cells = json.loads((HERE/"Phase319-Kaggle.ipynb").read_text(encoding="utf8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"]=="code"]
    ns = {}
    for block in code[:-1]:
        exec(compile(block,"Phase319-Kaggle","exec"),ns)
    ns.update(DEVICE="cpu",EPOCHS=2,STEPS=2,MIX=dict(ffpp=1,celeb=1,dfdc=1))
    return ns, code


def rows():
    result = []
    for split in ("train","val"):
        for source,real,fake in (("ffpp","real/{}1.mp4","Face2Face/{}1_002.mp4"),("celeb","Celeb-real/id{}_0001.mp4","Celeb-synthesis/id{}_id9_0001.mp4"),
                                 ("dfdc","dfdc/{}a.mp4","dfdc/{}b.mp4")):
            for y,path in enumerate((real,fake)):
                result.append(dict(source=source,split=split,label=y,path=path.format(len(split)),family=split,index=len(result)))
    return result


class Phase319Test(unittest.TestCase):
    def setUp(self):
        self.n, self.code = notebook()
        self.rows = rows()
        self.cache = np.random.default_rng(0).integers(0,255,(len(self.rows),8,320,320,3),np.uint8)

    def model(self):
        torch.manual_seed(0)
        m = self.n["ClipDetector"](16,2,1)
        return m, m.tune_norms()

    def test_embedded_code_matches_repository(self):
        self.assertIn((HERE/"clip_detector.py").read_text().strip(),"\n".join(self.code))
        blend = (HERE/"self_blend.py").read_text()
        self.assertIn(blend[blend.index("def degrade("):].strip(),"\n".join(self.code))

    def test_edits_are_paired_with_their_source(self):
        for source,pool in self.n["pairs"](self.rows).items():
            self.assertEqual([(a["source"],a["label"],b["label"],a["split"]) for a,b in pool],[(source,0,1,"train")])

    def test_pair_halves_share_degradation(self):
        r = self.rows[0]
        images, y = self.n["pair_batch"](self.cache,[(r,r,3,5),(r,r,4,6)])
        self.assertEqual(y.tolist(),[0,0,1,1])
        self.assertTrue(np.array_equal(images[:2],images[2:]))

    def test_objective_prefers_separated_classes(self):
        y, logits = torch.tensor([0,0,1,1]), torch.zeros(4,2)
        apart = torch.tensor([[1.,0],[1,0],[-1,0],[-1,0]])
        mixed = torch.tensor([[1.,0],[-1,0],[1,0],[-1,0]])
        self.assertLess(self.n["objective"](apart,logits,y),self.n["objective"](mixed,logits,y))

    def test_resume_matches_uninterrupted_training(self):
        n = self.n
        with tempfile.TemporaryDirectory() as d:
            whole, split = Path(d)/"a", Path(d)/"b"
            m, names = self.model()
            frozen = m.patch_embedding.weight.clone()
            history = n["fit"](m,names,self.rows,self.cache,whole)
            self.assertTrue(torch.equal(frozen,m.patch_embedding.weight))
            m, names = self.model()
            # Zero patience stops after the baseline without changing the schedule.
            patience, n["PATIENCE"] = n["PATIENCE"], 0
            n["fit"](m,names,self.rows,self.cache,split)
            n["PATIENCE"] = patience
            m, names = self.model()
            again = n["fit"](m,names,self.rows,self.cache,split,n["restore"](split))
            self.assertEqual(len(again),3)
            self.assertAlmostEqual(history[-1]["loss"],again[-1]["loss"],places=5)
            saved = torch.load(split/"phase319-selected.pt",weights_only=True)
            self.assertEqual(set(saved["model"]),set(names))
            json.loads((split/"metrics.json").read_text())
            n["RUN"] = ("other",)
            with self.assertRaises(ValueError):
                n["restore"](split)


if __name__=="__main__":
    unittest.main()
