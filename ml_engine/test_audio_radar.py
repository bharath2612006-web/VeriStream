import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import audio_detector as d
import audio_features as f
import audio_phase42 as p
import audio_phase44 as r
import audio_phase45 as v
import audio_radar as a
from test_audio_fresh import voice
from test_audio_phase44 import rows, tiny


def weights(path, head, shift):
    model = r.Listener(tiny(None),head)
    names = model.trainable()
    state = {n:x.half() if n.startswith("encoder.") else x for n,x in model.state_dict().items() if n in names or n.startswith("head.")}
    last = [n for n in state if n.startswith("head.") and n.endswith("bias")][-1]
    torch.save(dict(epoch=1,state={**state,last:state[last]+shift}),path/"best-full.pt")


def clips(root, kind):
    items = []
    for n in range(8):
        path = f"{kind}{n}.flac"
        (root/path).write_bytes(voice(n))
        items.append(dict(path=path,label=1 if kind=="tool" else n%2,speaker=f"radar {'EN' if n<4 else 'ENSG'}",system="t"))
    return items


class RadarTest(unittest.TestCase):
    def test_tune_choose_and_single_test(self):
        torch.manual_seed(0)
        head = d.Detector(torch.zeros(3,16),torch.ones(3,16)).state_dict()
        with tempfile.TemporaryDirectory() as t, mock.patch.object(f,"encoder",tiny), mock.patch.object(v,"rows",rows):
            root, out = Path(t), Path(t)/"out"
            for name in ("phase42","phase43","phase44","phase44-kaggle","phase45-kaggle"):
                (root/name).mkdir()
            torch.save(dict(cutoff=0.,models=[head]),root/"phase42/detector.pt")
            torch.save(dict(models=[head]),root/"phase43/candidate-real.pt")
            (root/"phase43/tune.json").write_text(json.dumps({"4.2":dict(mean_flagged=.5)}))
            weights(root/"phase44-kaggle",head,0.)
            weights(root/"phase45-kaggle",head,1.)
            digest = p.hashlib.sha256((root/"phase44-kaggle/best-full.pt").read_bytes()).hexdigest()
            p.save(root/"phase44/choice.json",dict(cutoff=0.,sha256=digest))
            v.pack(root,root,root/"up")
            a.tune(root,root,root/"up",out,*a.NAMES,device="cpu")
            part, old = a.load(out/"tune-4.2-english-tune-aug.npz")
            # Unchanged weights give the same answer through both code paths, and the changed model differs.
            self.assertLess(np.abs(old-a.load(out/"tune-4.4-english-tune-aug.npz")[1]).max(),.01)
            self.assertGreater(np.abs(old-a.load(out/"tune-4.5-english-tune-aug.npz")[1]).min(),.5)
            # The altered clips are those the notebook scores.
            k = [n for n,x in enumerate(made(root/"up")) if x["set"]=="english-tune"]
            there = r.Clips(root/"up/clips.bin",made(root/"up"),[(n,i,True,False) for i,n in enumerate(k)])
            run = a.scorer("4.2",root,root,"cpu")
            with torch.inference_mode():
                self.assertLess(np.abs(np.concatenate([run(there[i][0][None]).numpy() for i in range(len(k))])-old).max(),1e-4)
            a.choose(root,out)
            with self.assertRaises(ValueError):
                a.choose(root,out)
            radar, tools = clips(root,"radar"), clips(root,"tool")
            with mock.patch.object(v,"radar_choice",lambda *_:radar), mock.patch.object(v,"full",lambda *_:tools):
                a.test(root,root,out,"cpu")
                result = json.loads((out/"test.json").read_text())
                self.assertEqual(set(result["4.5"]),{"radar EN","radar ENSG","mean_balanced","new tools"})
                with self.assertRaises(ValueError):
                    a.test(root,root,out,"cpu")
                (out/"test.json").unlink()
                (root/"phase44-kaggle/best-full.pt").write_bytes(b"other")
                with self.assertRaises(ValueError):
                    a.test(root,root,out,"cpu")


def made(folder):
    import csv
    with (folder/"clips.csv").open(newline="",encoding="utf8") as file:
        return list(csv.DictReader(file))


if __name__=="__main__":
    unittest.main()
