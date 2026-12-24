"""Execute notebook definitions and optionally exercise one real batch per epoch."""
import json
import os
import tempfile
import unittest
from pathlib import Path


def notebook():
    cells=json.loads(Path(__file__).with_name("Phase34-Kaggle.ipynb").read_text(encoding="utf8"))["cells"]
    codes=[compile("".join(c["source"]),"Phase34","exec") for c in cells if c["cell_type"]=="code"]
    scope={}
    for code in codes[:-1]:
        exec(code,scope)
    return scope


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns=notebook()

    def test_bad_manifest(self):
        with self.assertRaises(ValueError):
            self.ns["load_rows"](b"wrong")

    def test_resume_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"phase34-resume.pt"
            self.ns["atomic_save"]({"run":"other"},path)
            with self.assertRaises(ValueError):
                self.ns["restore"](path)

    def test_expanded_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/"phase33.csv").write_bytes(b"data")
            source=self.ns["Source"](root,"phase33.csv","missing.zip")
            self.assertEqual(source.read("phase33.csv"),b"data")

    @unittest.skipUnless(os.getenv("VS_GPU_SMOKE"),"requires local private assets and CUDA")
    def test_real_batch_and_resume(self):
        n=self.ns
        assets=Path("artifacts/ffpp")
        sources={"ffpp":n["Source"](assets,"phase22.json","phase22-kaggle.zip"),
                 "celeb":n["Source"](assets/"phase33","no-marker","phase33-addon.zip")}
        for source in sources.values():
            self.addCleanup(source.close)
        rows=n["load_rows"](sources["celeb"].read("phase33.csv"))
        self.assertEqual(len(list(n["batches"](rows,1))),480)
        sample=next(n["batches"](rows,1))
        for src in sources:
            for y in (0,1):
                sample.append(next(r for r in rows if r["split"]=="val" and r["source"]==src and r["label"]==y))
        sample=[dict(r,index=i) for i,r in enumerate(sample)]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            cache=n["prepare"](sources,sample,root)
            try:
                model=n["seed_model"](assets/"phase22-selected.pt")
                out=root/"smoke"
                h=n["fit"](model,sample,cache,out,None,stop_after=1,micro=1)
                saved=n["restore"](n["resume_file"](root,out))
                self.assertEqual(saved["epoch"],1)
                restored=n["seed_model"](assets/"phase22-selected.pt")
                h2=n["fit"](restored,sample,cache,out,saved,stop_after=2,micro=1)
                self.assertEqual(len(h2),3)
                self.assertEqual(h2[:2],h)
                best=n["torch"].load(out/"phase34-selected.pt",map_location="cpu",weights_only=True)
                self.assertEqual(best["epoch"],min(range(3),key=lambda i:h2[i]["loss"]))
                model.load_state_dict(best["model"])
            finally:
                del cache
