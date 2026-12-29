import unittest
from phase310 import compare, inputs


class ComparisonTests(unittest.TestCase):
    def test_cutoff_and_flips(self):
        rows = [dict(label=y,phase22=a,phase34=a,phase39=b)
                for y,a,b in [(1,.1,.48),(1,.48,.47),(0,.1,.48),(0,.48,.1)]]
        result = compare(rows)
        for key in ("recovered","new_misses","new_alarms","cleared_alarms"):
            self.assertEqual(result[key],1)
        self.assertEqual(result["phase39"]["tp"],1)
        self.assertEqual(result["phase39"]["fp"],1)

    def test_dfdc_family_and_labels(self):
        import json
        import io
        import zipfile
        from itertools import islice, product
        data = {"".join(k)+".mp4":{"label":"FAKE" if i<323 else "REAL"}
                for i,k in enumerate(islice(product("abcdef",repeat=10),400))}
        data["aaaaaaaaaa.mp4"]["original"] = "zzzzzzzzzz.mp4"
        with zipfile.ZipFile(io.BytesIO(),"w") as z:
            z.writestr("metadata.json",json.dumps(data))
            for name in data:
                z.writestr(name,b"test")
            with self.assertRaisesRegex(ValueError,"family overlap"):
                next(inputs("dfdc",z,[],{"zzzzzzzzzz.mp4"}))
            with self.assertRaisesRegex(ValueError,"Baseline mismatch"):
                next(inputs("dfdc",z,[],set()))

