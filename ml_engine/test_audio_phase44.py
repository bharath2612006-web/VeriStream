import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

import audio_detector as d
import audio_features as f
import audio_phase44 as r


class Archive:
    """Made-up speech: fakes carry a high tone."""
    def read(self, path):
        name, n, label = path.split("/")
        rng = np.random.default_rng(int(n))
        t = np.arange(int(f.RATE*rng.uniform(.5,6)))/f.RATE
        return r.flac((rng.normal(0,.05,len(t))+.2*np.sin(2*np.pi*(3000 if label=="1" else 200)*t)).astype(np.float32))


def rows(_, name):
    real_only = name.startswith(("libri","arctic"))
    return Archive(), [dict(path=f"{name}/{n}/{0 if real_only else n%2}",label=0 if real_only else n%2,speaker=f"{name}:{n%3}",system="") for n in range(12)]


def tiny(_):
    torch.manual_seed(0)
    config = Wav2Vec2Config(hidden_size=16,num_hidden_layers=2,num_attention_heads=2,intermediate_size=32,conv_dim=(8,8),conv_stride=(20,16),conv_kernel=(20,16),
                            num_feat_extract_layers=2,num_conv_pos_embeddings=4,num_conv_pos_embedding_groups=2,do_stable_layer_norm=True,feat_extract_norm="layer",apply_spec_augment=False)
    return Wav2Vec2Model(config).eval().requires_grad_(False)


class Phase44Test(unittest.TestCase):
    def test_flac_round_trip_keeps_samples(self):
        x = np.random.default_rng(1).uniform(-.9,.9,20000).astype(np.float32)
        self.assertLess(np.abs(f.decode(r.flac(x))-x).max(),1e-4)

    def test_large_sets_are_balanced_and_small_ones_kept(self):
        items = [dict(path=str(n),label=int(n>=100),speaker="s",system="" if n<100 else f"A{n%4}") for n in range(400)]
        with mock.patch.object(r,"MOST",80):
            some = r.chosen(items)
            self.assertEqual(r.chosen(items[:150]),items[:150])
        self.assertEqual(sum(v["label"] for v in some),40)
        self.assertEqual({v["system"] for v in some if v["label"]},{"A0","A1","A2","A3"})

    def test_pack_and_fit(self):
        head = d.Detector(torch.zeros(3,16),torch.ones(3,16)).state_dict()
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(r,EPOCHS=1,STEPS=3,BATCH=8,workers=lambda:0), \
             mock.patch.object(f,"rows",rows), mock.patch.object(f,"encoder",tiny):
            root, out = Path(t), Path(t)/"out"
            (root/"phase43").mkdir()
            torch.save(dict(models=[head]),root/"phase43/candidate-real.pt")
            (root/"phase43/tune.json").write_text(json.dumps({"4.2":dict(mean_flagged=.5)}))
            r.pack(root,root,root/"up")
            table = (root/"up/clips.csv").read_text()
            self.assertNotIn("-test",table)
            r.fit(root/"up",root,out,"cpu")
            history = json.loads((out/"metrics.json").read_text())
            self.assertEqual({k:len(v) for k,v in history.items()},dict(full=2))
            state = torch.load(out/"best-full.pt",weights_only=True)["state"]
            self.assertTrue(any("attention" in n for n in state))
            self.assertFalse(any("feature_extractor" in n for n in state))
            with mock.patch.object(r,"fit",lambda *a:self.assertEqual((r.EPOCHS,r.STEPS,r.EVERY),(2,8,40))):
                r.rehearse()
            self.assertEqual((r.EPOCHS,r.STEPS,r.EVERY),(1,3,1))
            (root/"up/clips.bin").write_bytes(b"cut")
            with self.assertRaises(ValueError):
                r.fit(root/"up",root,out,"cpu")

    def test_batches_are_half_fake(self):
        made = [dict(v,set=name) for name in r.TRAIN for v in rows(None,name)[1]]
        items = r.draw(made,64,np.random.default_rng(1))
        self.assertEqual([made[n]["label"] for n,*_ in items],[0,1]*32)

    def test_notebook_matches_the_code(self):
        saved = json.loads(Path(r.__file__).with_name("Phase44-Kaggle.ipynb").read_text(encoding="utf8"))
        self.assertEqual([(c["cell_type"],"".join(c["source"])) for c in saved["cells"]],[(k,v) for k,v in r.cells()])
        for kind,text in r.cells():
            if kind=="code" and not text.startswith("!"):
                ast.parse(text.split("\n",1)[1] if text.startswith("%%") else text)


if __name__=="__main__":
    unittest.main()
