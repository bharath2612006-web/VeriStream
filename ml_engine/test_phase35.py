import tempfile
import unittest
from pathlib import Path

from phase35 import previous, report


class PairedTests(unittest.TestCase):
    def test_changes_and_boundary(self):
        rows = [dict(label=y,old=a,score=b) for y in (0,1)
                for a,b in ((.1,.48),(.48,.1),(.7,.7),(.1,.1))]
        result = report(rows)
        for name in ("recovered","new_misses","new_false_alarms","cleared_false_alarms"):
            self.assertEqual(result[name],1)
        self.assertEqual(result["current"]["tp"],2)
        self.assertEqual(result["reference"]["tp"],1)

    def test_reject_wrong_split_or_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"baseline.csv"
            path.write_text("path,label,score,prediction\na,1,0.48,0\n")
            with self.assertRaises(ValueError):
                previous(path,{"a":1})
            path.write_text("path,label,score,prediction\na,1,0.48,1\n")
            with self.assertRaises(ValueError):
                previous(path,{"b":1})
            self.assertEqual(previous(path,{"a":1}),{"a":.48})

    def test_reject_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"baseline.csv"
            path.write_text("path,label,score,prediction\na,1,0.8,1\na,1,0.8,1\n")
            with self.assertRaises(ValueError):
                previous(path,{"a":1})
