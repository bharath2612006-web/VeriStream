import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import audio_detector as d
import audio_features as f
import audio_fresh as a
import audio_phase42 as p
import audio_phase43 as q
import audio_phase44 as r
from test_audio_detector import cache
from test_audio_phase43 import real_cache
from test_audio_phase44 import tiny


def voice(seed, seconds=1.):
    return r.flac(np.random.default_rng(seed).normal(0,.1,int(f.RATE*seconds)).astype(np.float32))


def collections(root):
    """Small copies of both downloads."""
    for name in ("fake/el_0001_part_001","fake/po_0002_c_part_001","real/yt_0003_part_001","real/yt_0004_c_part_002"):
        path = root/f"commercial-voices/{name}.flac"
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(voice(len(name)))
    (root/"ml-itw/data").mkdir(parents=True)
    people = [("Musk","english","spoof",1),("Musk","english","bona-fide",1),("lula","portuguese","spoof",1),("lula","portuguese","bona-fide",1),("Trump","english","spoof",1),("rose","english","spoof",.05)]
    table = [dict(file=dict(bytes=voice(n,v[3]),path=f"{n}.wav"),speaker=v[0],language=v[1],platform="x",label=v[2]) for n,v in enumerate(people)]
    pq.write_table(pa.Table.from_pylist(table),root/"ml-itw/data/eval-0.parquet")


class FreshTest(unittest.TestCase):
    def test_collections_leave_out_shared_people(self):
        with tempfile.TemporaryDirectory() as t:
            collections(Path(t))
            rows = [v for v,_ in a.social(Path(t))]
            self.assertEqual([(v["speaker"],v["set"],v["label"]) for v in rows[:4]],[("Musk","social English",1),("Musk","social English",0),("lula","social other",1),("lula","social other",0)])
            self.assertNotIn("Trump",{v["speaker"] for v in rows})
            self.assertEqual({(v["system"],v["speaker"]) for v,_ in a.commercial(Path(t))},{("ElevenLabs",""),("Amazon Polly",""),("","video 0003"),("","video 0004")})
            scored, s, short = a.score(a.social(Path(t)),dict(x=lambda x:x[:,0]),"cpu")
            self.assertEqual((len(scored),len(s["x"]),short),(4,4,1))

    def test_interrupted_scoring_continues(self):
        clips = [(dict(n=n),voice(n)) for n in range(300)]
        first, partial = dict(x=lambda x:x[:,0]), None
        whole = a.score(clips,first,"cpu")
        with tempfile.TemporaryDirectory() as t:
            partial = Path(t)/"partial.npz"

            def broken():
                yield from clips[:280]
                raise KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                a.score(broken(),first,"cpu",partial=partial)
            seen = []
            rows, s, _ = a.score(clips,dict(x=lambda x:(seen.append(len(x)),x[:,0])[1]),"cpu",partial=partial)
        self.assertEqual((sum(seen),rows),(300-256,whole[0]))
        np.testing.assert_array_equal(s["x"],whole[1]["x"])

    def test_choice_follows_the_rule(self):
        with tempfile.TemporaryDirectory() as t:
            root, kaggle, out = Path(t), Path(t)/"kaggle", Path(t)/"out"
            for name in p.TUNE:
                cache(root,name,40,4,2)
            for name in set(q.TUNE)-set(p.TUNE):
                real_cache(root,name,20)
            for folder in ("phase42","phase43","kaggle"):
                (root/folder).mkdir()
            old = d.Detector(torch.zeros(25,1024),torch.ones(25,1024)).state_dict()
            for folder in ("phase42","phase43"):
                torch.save(dict(cutoff=0.,models=[old]),root/folder/"detector.pt")
            torch.save(dict(epoch=2),kaggle/"best-full.pt")
            np.savez(kaggle/"scores-full-2.npz",**{n:np.array([9*(int(v["label"])-.5) for v in d.load(root,n)[1]]) for n in q.TUNE})
            a.choose(root,kaggle,out,"cpu")
            self.assertEqual(json.loads((out/"choice.json").read_text())["recipe"],"full")
            with self.assertRaises(ValueError):
                a.choose(root,kaggle,out,"cpu")

    def test_single_test_run(self):
        head = d.Detector(torch.zeros(3,16),torch.ones(3,16)).state_dict()
        with tempfile.TemporaryDirectory() as t, mock.patch.object(f,"encoder",tiny):
            root, kaggle, out = Path(t), Path(t)/"kaggle", Path(t)/"out"
            collections(root)
            for folder in ("phase42","phase43","kaggle","out"):
                (root/folder).mkdir()
            for folder in ("phase42","phase43"):
                torch.save(dict(cutoff=0.,models=[head]),root/folder/"detector.pt")
            model = r.Listener(tiny(None),head)
            names = model.trainable()
            changed = {n:v.half() if n.startswith("encoder.") else v for n,v in model.state_dict().items() if n in names or n.startswith("head.")}
            torch.save(dict(epoch=1,state=changed),kaggle/"best-full.pt")
            digest = p.hashlib.sha256((kaggle/"best-full.pt").read_bytes()).hexdigest()
            p.save(out/"choice.json",dict(recipe="full",average=True,cutoff=0.,sha256=digest))
            a.test(root,root,kaggle,out,"cpu")
            result = json.loads((out/"test.json").read_text())
            self.assertEqual(set(result["4.4"]),{"commercial","commercial-aug","social English","social other","mean_balanced"})
            # Unchanged weights must give the same answer through both code paths.
            with np.load(out/"test-scores-social.npz") as z:
                self.assertLess(np.abs(z["4.4"]-z["4.2"]).max(),.01)
            with self.assertRaises(ValueError):
                a.test(root,root,kaggle,out,"cpu")
            (out/"test.json").unlink()
            (kaggle/"best-full.pt").write_bytes(b"other")
            with self.assertRaises(ValueError):
                a.test(root,root,kaggle,out,"cpu")


if __name__=="__main__":
    unittest.main()
