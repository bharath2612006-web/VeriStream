import json
import unittest
from pathlib import Path


def code(i):
    cells = json.loads(Path(__file__).with_name("Phase23-Kaggle.ipynb").read_text(encoding="utf8"))["cells"]
    return "".join(cells[i]["source"])


class EvaluationTests(unittest.TestCase):
    def test_metrics(self):
        ns = {}
        exec(code(6), ns)
        rows = [dict(label=y, score=s) for y,s in [(0,.1),(0,.48),(1,.48),(1,.9)]]
        result = ns["metrics"](rows,.48)
        self.assertEqual(result["roc_auc"],.875)
        self.assertEqual(result["balanced_accuracy"],.75)
        self.assertEqual(result["fp"],1)
        self.assertEqual(ns["metrics"](rows,.95)["precision"],None)

    def test_wrong_checkpoint(self):
        ns = {}
        exec("def check_checkpoint"+code(1).split("def check_checkpoint")[1],ns)
        with self.assertRaises(ValueError):
            ns["check_checkpoint"]({"epoch":6},{})

    def test_compile(self):
        for i in range(1,8):
            compile(code(i),"cell","exec")

