import csv
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

import audio_detector as d
import audio_phase42 as p
import audio_phase43 as q
import audio_sources as s
from test_audio_detector import cache


def real_cache(root, name, n=40):
    """The genuine half of a made-up cache."""
    cache(root,name,2*n,8,2)
    x = np.load(root/f"{name}.npy")[::2]
    with (root/f"{name}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))[::2]
    np.save(root/f"{name}.npy",x)
    with (root/f"{name}.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,["path","label","speaker","system"])
        w.writeheader()
        w.writerows(rows)
    (root/f"{name}.done").write_text(str(n))


def pack(path, names, mode):
    path.parent.mkdir(exist_ok=True)
    with tarfile.open(path,mode) as f:
        for n,b in names.items():
            m = tarfile.TarInfo(n)
            m.size = len(b)
            f.addfile(m,io.BytesIO(b))


class Phase43Test(unittest.TestCase):
    def test_real_only_set_lowers_the_score_for_false_alarms(self):
        rows = lambda y:[dict(label=str(v),speaker="a") for v in y]
        mixed = rows([0,0,1,1]), np.array([0.,1,4,5])
        quiet = dict(m=mixed,r=(rows([0,0]),np.array([0.,1])))
        noisy = dict(m=mixed,r=(rows([0,0]),np.array([4.,4.5])))
        self.assertEqual(q.measure(quiet,3.)["score"],1)
        self.assertEqual(q.measure(noisy,3.)["score"],.75)
        self.assertGreater(q.cutoff(noisy),1)
        self.assertEqual(q.measure(noisy,q.cutoff(noisy,0.))["mean_flagged"],0)

    def test_named_readers_are_left_out(self):
        text = (";ID |SEX| SUBSET |MINUTES| NAME\n14 | F | train-clean-360 | 25.03 | Kristin LeMoine\n1 | F | test-clean | 8.0 | Elizabeth Klett\n"
                "2 | M | dev-clean | 8.0 | Elliott Miller\n3 | F | x | 8 | Mary Smith")
        self.assertEqual(s.libri_banned(text),{"1","2"})

    def test_extract_keeps_speakers_apart(self):
        with tempfile.TemporaryDirectory() as t:
            root, k = Path(t), 0
            for archives,_ in s.LIBRI.values():
                for a in archives:
                    k += 1
                    clips = {f"LibriSpeech/{a}/{100*k+i}/7/{100*k+i}-7-{j:04d}.flac":b"x" for i in range(3) for j in range(30)}
                    pack(root/f"librispeech/{a}.tar.gz",{"LibriSpeech/SPEAKERS.TXT":f"{100*k} | F | {a} | 8 | Judy Bieber\n".encode(),**clips},"w:gz")
            for v in "abcdef":
                pack(root/f"arctic/cmu_us_{v}_arctic.tar.bz2",{f"cmu_us_{v}_arctic/wav/arctic_a{j:04d}.wav":b"x" for j in range(70)},"w:bz2")
            s.extract(root)
            seen = set()
            for part in s.PARTS:
                for source,most in (("libri",s.LIBRI[part][1]),("arctic",s.ARCTIC_CLIPS[part])):
                    _, rows = s.clips(root,f"{source}-{part}")
                    count = {}
                    for r in rows:
                        count[r["speaker"]] = count.get(r["speaker"],0)+1
                    self.assertEqual(set(count.values()),{most})
                    self.assertFalse(seen&set(count))
                    seen |= set(count)
            self.assertEqual(len(seen),2*5+6)

    def test_run_and_single_test(self):
        steps, seeds, recipes = d.STEPS, d.SEEDS, q.RECIPES
        d.STEPS, d.SEEDS, q.RECIPES = 40, (1,), {"real":40}
        try:
            with tempfile.TemporaryDirectory() as t:
                root, out = Path(t), Path(t)/"out"
                for name in {*p.OLD,*p.MLAAD,*p.ASV5,*p.TUNE,*q.REUSED}:
                    cache(root,name,80,8,2)
                for name in {*q.REAL_TRAIN,*q.TUNE,*q.TEST}-{*p.TUNE}:
                    real_cache(root,name)
                (root/"phase42").mkdir()
                model = d.train([p.source(root,n) for n in p.RECIPES["both"]],1,"cpu")
                d.torch.save(dict(cutoff=0.,models=[model.state_dict()]),root/"phase42/detector.pt")
                q.tune(root,out,"cpu")
                self.assertEqual(d.STEPS,40)
                p.freeze(root,out,"real+4.2","cpu")
                self.assertEqual(len(p.restore(out/"detector.pt","cpu")[0]),2)
                q.test(root,out,"cpu")
                report = json.loads((out/"test.json").read_text())["4.3"]
                self.assertEqual(set(report["new"]),set(q.TEST))
                self.assertGreater(report["reused"]["mlaad-test"]["caught"],.7)
                with self.assertRaises(ValueError):
                    q.test(root,out,"cpu")
        finally:
            d.STEPS, d.SEEDS, q.RECIPES = steps, seeds, recipes


if __name__=="__main__":
    unittest.main()
