"""Phase 3.9 notebook contract and optional private CPU smoke test."""
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path


def notebook():
    path = Path(__file__).with_name("Phase314-Kaggle.ipynb")
    cells = json.loads(path.read_text(encoding="utf8"))["cells"]
    code = [compile("".join(c["source"]),path.name,"exec") for c in cells if c["cell_type"]=="code"]
    ns = {}
    for block in code[:-1]:
        exec(block,ns)
    ns["DEVICE"] = "cpu"
    return ns


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = notebook()

    def test_wrong_inputs(self):
        n = self.n
        with self.assertRaises(ValueError):
            n["load_rows"](b"other")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"bad.pt"
            n["atomic_save"]({"run":"other"},path)
            with self.assertRaises(ValueError):
                n["restore"](path)
            with self.assertRaises(ValueError):
                n["seed_model"](path)

    def test_expanded(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"phase313.csv").write_bytes(b"test")
            src = self.n["Source"](root,"phase313.csv","phase313-addon.zip")
            self.assertEqual(src.read("phase313.csv"),b"test")

    @unittest.skipUnless(os.getenv("VS_PHASE314_SMOKE"),"requires local private assets")
    def test_real_resume(self):
        n = self.n
        root = Path("artifacts/ffpp")
        sources = {}
        for key,folder,marker,archive in [
            ("ffpp","", "phase22.json","phase22-kaggle.zip"),
            ("celeb","phase33","phase33.csv","phase33-addon.zip"),
            ("dfdc","phase313","phase313.csv","phase313-addon.zip")]:
            src = n["Source"](root/folder,marker,archive)
            self.addCleanup(src.close)
            sources[key] = src
        rows = n["load_rows"](sources["dfdc"].read("phase313.csv"))
        batches = list(n["batches"](rows,1))
        self.assertEqual(len(batches),960)
        for batch in batches:
            self.assertTrue(all(r["split"]=="train" for r in batch))
            self.assertEqual(Counter((r["source"],r["label"]) for r in batch),
                             Counter({(s,y):3 for s in sources for y in (0,1)}))
        subset = [next(r for r in rows if (r["source"],r["label"],r["split"])==(s,y,split))
                  for split in ("train","val") for s in sources for y in (0,1)]
        subset = [dict(r,index=i) for i,r in enumerate(subset)]
        seed = root/"phase39-selected.pt"
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            initial = n["seed_model"](seed)
            cache = n["prepare"](sources,subset,work,initial)
            torch = n["torch"]
            self.assertTrue(torch.equal(initial(cache),initial.base.classifier(cache).mean(1)))
            try:
                out = work/"smoke"
                model = n["seed_model"](seed)
                modes = []
                model.gru.register_forward_pre_hook(lambda mod,args: modes.append((torch.is_grad_enabled(),mod.training,model.base.training)))
                history = n["fit"](model,subset,cache,out,None,stop_after=1,micro=1)
                self.assertIn((True,True,False),modes)
                self.assertIn((False,False,False),modes)
                state = n["restore"](n["resume_file"](work,out))
                self.assertEqual(state["epoch"],1)
                model = n["seed_model"](seed)
                second = n["fit"](model,subset,cache,out,state,stop_after=2,micro=1)
                self.assertEqual(second[:2],history)
                self.assertEqual(len(second),3)
                self.assertFalse(torch.equal(initial.gru.weight_ih_l0,model.gru.weight_ih_l0))
                self.assertTrue(torch.equal(initial.base.classifier[1].weight,model.base.classifier[1].weight))
                self.assertTrue(all(set(s)==set(sources)|{"loss"} for s in second))
                best = n["torch"].load(out/"phase314-selected.pt",map_location="cpu",weights_only=True)
                self.assertEqual(best["epoch"],min(range(3),key=lambda i:second[i]["loss"]))
                model.load_state_dict(best["model"])
            finally:
                del cache

