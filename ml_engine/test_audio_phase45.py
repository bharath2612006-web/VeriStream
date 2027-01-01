import ast
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import audio_detector as d
import audio_features as f
import audio_media as m
import audio_phase44 as r
import audio_phase45 as p
from test_audio_phase44 import rows, tiny


class Phase45Test(unittest.TestCase):
    def test_relatives_stay_together(self):
        self.assertEqual([p.brand(t) for t in ("IndexTTS-2.5","LuxTTS","tts_models_multilingual_multi-dataset_xtts_v2","Fish-S2-Pro")],["indextts","luxtts","xtts","fish"])
        for old in ("FishTTS","Kitten-TTS-Nano-0.1","Microsoft VibeVoice 1.5B"):
            self.assertEqual(p.tool_part(old,[old]),p.s.tool_part(old))
        self.assertEqual({p.tool_part(t,[]) for t in ("ElevenLabs-v3","ElevenLabs-Turbo-v2.5")},{p.tool_part("elevenlabs",[])})
        self.assertEqual(p.tool_part("Fish-S2-Pro",["FishTTS"]),p.s.tool_part("FishTTS"))

    def test_radar_choice_and_extract(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(p,"RADAR",dict(eval={"EN":3})):
            root = Path(t)/"radar2026"
            root.mkdir()
            names = [f"E{n:03}" for n in range(40)]
            (root/"lang_RADAR2026-eval.txt").write_text("".join(f"{c} {'JA' if n%4>1 else 'EN'}\n" for n,c in enumerate(names)))
            (root/"label_RADAR2026-eval.txt").write_text("".join(f"{c} {.05 if n<4 else 2} {'spoof' if n%2 else 'bonafide'} x\n" for n,c in enumerate(names)))
            with tarfile.open(root/"RADAR2026-eval.tar.gz","w:gz") as out:
                for c in names:
                    entry = tarfile.TarInfo(f"RADAR2026-eval/flac/{c}.flac")
                    entry.size = 4
                    out.addfile(entry,io.BytesIO(c.encode()))
            found = p.radar_choice(Path(t),"eval")
            self.assertEqual(sorted(v["label"] for v in found),[0]*3+[1]*3)
            numbers = [int(Path(v["path"]).stem[1:]) for v in found]
            self.assertTrue(all(n>=4 and n%4<2 for n in numbers))
            p.extract(Path(t))
            self.assertEqual(sorted(v.name for v in (root/"eval-clips").iterdir()),sorted(Path(v["path"]).name for v in found))

    def test_pack_and_fit(self):
        head = d.Detector(torch.zeros(3,16),torch.ones(3,16)).state_dict()
        before = r.TRAIN, r.Clips, r.Listener, r.RUN, f.rows
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(r,EPOCHS=1,STEPS=3,BATCH=8,workers=lambda:0), mock.patch.object(p,"rows",rows), mock.patch.object(f,"encoder",tiny):
            root, out = Path(t), Path(t)/"out"
            (root/"phase43").mkdir()
            (root/"phase44-kaggle").mkdir()
            torch.save(dict(models=[head]),root/"phase43/candidate-real.pt")
            (root/"phase43/tune.json").write_text(json.dumps({"4.2":dict(mean_flagged=.5)}))
            old = r.Listener(tiny(None),head)
            with torch.no_grad():
                old.head.load_state_dict({k:v+.25 if v.is_floating_point() else v for k,v in old.head.state_dict().items()})
            torch.save(dict(state=old.state_dict()),root/"phase44-kaggle/best-full.pt")
            p.pack(root,root,root/"up")
            table = (root/"up/clips.csv").read_text()
            for name in p.TRAIN+p.TUNE:
                self.assertIn(name+",",table)
            self.assertNotIn("-test",table)
            self.assertEqual(torch.load(root/"up/head.pt",weights_only=True)["most"],p.MOST)
            with p.settings(p.start(root/"up")):
                warm = r.Listener(tiny(None),head).state_dict()
            self.assertTrue(all(torch.equal(v,warm[k]) for k,v in old.state_dict().items()))
            with mock.patch.object(m,"media",wraps=m.media) as media:
                with p.settings(p.start(root/"up")):
                    r.fit(root/"up",root,out,"cpu")
            self.assertTrue(media.called)
            history = json.loads((out/"metrics.json").read_text())["full"]
            self.assertEqual(set(history[0]["sets"]),{n+v for n in p.TUNE for v in ("","-aug")})
            self.assertTrue((out/"best-full.pt").exists())
        self.assertEqual((r.TRAIN,r.Clips,r.Listener,r.RUN,f.rows),before)

    def test_notebook_matches_the_code(self):
        saved = json.loads(Path(p.__file__).with_name("Phase45-Kaggle.ipynb").read_text(encoding="utf8"))
        cells = p.cells()
        self.assertEqual([(c["cell_type"],"".join(c["source"])) for c in saved["cells"]],cells)
        text = "".join(t for _,t in cells)
        self.assertIn("/tmp/code/audio_phase45.py\",command",text)
        self.assertIn("/kaggle/working/phase45",text)
        for kind,text in cells:
            if kind=="code" and not text.startswith("!"):
                ast.parse(text.split("\n",1)[1] if text.startswith("%%") else text)


if __name__=="__main__":
    unittest.main()
