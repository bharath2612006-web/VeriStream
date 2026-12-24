import json
import unittest
from pathlib import Path
import numpy as np


class Phase22Tests(unittest.TestCase):
    def test_balanced_batches_and_resume(self):
        cells = json.loads(Path(__file__).with_name("VeriStream-Phase2.2.ipynb").read_text(encoding="utf8"))["cells"]
        code = ["".join(c["source"]) for c in cells[1:]]
        for cell in code:
            compile(cell, "notebook", "exec")
        methods = ["real", "deepfakes", "FaceSwap", "Face2Face", "NeuralTextures"]
        groups = {("train", m): [f"{m}/{i}" for i in range(720)] for m in methods}
        scope = dict(np=np, methods=methods, groups=groups)
        exec(code[2].split("def augment")[0], scope)
        batches = list(scope["batches"](1))
        self.assertEqual(len(batches), 360)
        self.assertTrue(all(sum(y for _,y in b)==8 for b in batches))
        self.assertEqual(len({p for b in batches for p,y in b if y}),2880)
        scope["history"] = [{"loss": x} for x in (0.6,0.5,0.55,0.56)]
        exec("def best_epoch()"+code[3].split("def best_epoch()")[1].split("    random.seed")[0],scope)
        self.assertEqual(scope["epoch"],4)
        self.assertEqual(scope["best_epoch"](),1)
