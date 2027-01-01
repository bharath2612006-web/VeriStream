"""Phase 4.5: continue training the Phase 4.4 model on more English voice tools and social-media-style audio.

python audio_phase45.py extract AUDIO           copy the chosen English RADAR 2026 clips out of the downloaded archives
python audio_phase45.py pack AUDIO CACHE OUT    write the private Kaggle upload: clips.bin, clips.csv, head.pt and start.pt
python audio_phase45.py notebook                write Phase45-Kaggle.ipynb from this file and the ones it uses
python audio_phase45.py rehearse INPUT XLSR OUT    a few steps of everything, to catch faults early
python audio_phase45.py fit INPUT XLSR OUT      run on Kaggle by the notebook

English only. Training, scoring and the notebook are those of Phase 4.4 with four changes: the start is the fine-tuned
Phase 4.4 model, the sets below are added, two thirds of the altered training clips use audio_media.py, and cutoffs may
flag at most MOST of the real tuning clips. RADAR 2026 development clips only tune and its evaluation clips only test.
"""
import hashlib
import shutil
import sys
import tarfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

import audio_features as f
import audio_media as m
import audio_phase44 as r
import audio_sources as s

MOST = .04
# MLAAD tools made by one company or built on one model. The first word found in a folder name decides.
BRANDS = (("chatterbox","resemble"),("fish","openaudio"),("indextts","index-tts"),("luxtts",),("xtts",),("orpheus","veena","maya"),("f5-tts","e2-tts"),("bark",),
          ("melotts","openvoice"),("tts_models_en",),("elevenlabs",),("openai",),("qwen",),("gemini",),("heygen",),("tada",),("auk",),("audio8",),("firered",),
          ("higgs",),("inflect",),("gpa-",),("lfm",),("llasa",),("moss-tts",),("neutts",),("soprano",),("voxcpm",),("zonos",),("dots.tts",),("kitten",),
          ("vibevoice",),("minimax",),("supertonic",),("voxtream",),("parler",),("kani",),("minicpm",),("megatts",),("mars",),("outetts",),("spark",))
RADAR = dict(dev={"EN":2000},eval={"EN":4000,"ENSG":2000})    # Clips of each label.
TRAIN = (*r.TRAIN,"full-train")
TUNE = ("english-tune","asv5-tune","libri-tune","arctic-tune","radar-tune")
MODULES = (*r.MODULES[:-1],"audio_media","audio_phase44","audio_phase45")
BASE_ROWS = f.rows


def brand(tool):
    name = tool.lower()
    return next((b[0] for b in BRANDS if any(w in name for w in b)),name)


def tool_part(tool, heard):
    """A relative of an earlier tool follows it, training first. Other brands: half train, a quarter tune and a quarter test."""
    parts = {s.tool_part(h) for h in heard if brand(h)==brand(tool)}
    return next((p for p in ("train","tune","test") if p in parts),("test","tune","train","train")[s.digest("phase45:"+brand(tool))%4])


def full(audio, part):
    """Fake clips of the English MLAAD tools that MLAAD-tiny lacks."""
    heard = [p.name for p in (audio/"mlaad-tiny/fake").glob("*/*")]
    return [dict(path=p.relative_to(audio).as_posix(),label=1,speaker="mlaad:"+p.parent.name,system=p.parent.name)
            for p in sorted((audio/"mlaad-full/fake/en").glob("*/*.wav")) if tool_part(p.parent.name,heard)==part]


def radar_choice(audio, side):
    """A fixed hash picks the same clips every time. Other languages are never read."""
    root = audio/"radar2026"
    language = dict(line.split() for line in (root/f"lang_RADAR2026-{side}.txt").read_text().splitlines())
    pools = {}
    for line in (root/f"label_RADAR2026-{side}.txt").read_text().splitlines():
        clip, seconds, label, *_ = line.split()
        if language[clip] in RADAR[side] and float(seconds)>=.1:
            pools.setdefault((language[clip],label),[]).append(clip)
    return [dict(path=f"radar2026/{side}-clips/{c}.flac",label=int(label=="spoof"),speaker="radar "+lang,system="radar" if label=="spoof" else "")
            for (lang,label),names in sorted(pools.items()) for c in sorted(sorted(names,key=lambda c:hashlib.sha256(("phase45:"+c).encode()).digest())[:RADAR[side][lang]])]


def extract(audio, *sides):
    for side in sides or RADAR:
        target = audio/f"radar2026/{side}-clips"
        target.mkdir(exist_ok=True)
        wanted = {Path(v["path"]).name for v in radar_choice(audio,side)}
        with tarfile.open(audio/f"radar2026/RADAR2026-{side}.tar.gz","r|gz") as t:
            for member in t:
                name = member.name.rsplit("/",1)[-1]
                if member.isfile() and name in wanted:
                    (target/name).write_bytes(t.extractfile(member).read())
                    wanted.remove(name)
        if wanted:
            raise ValueError(f"{len(wanted)} clips missing from {side}")
        print(side,"done",flush=True)


def rows(audio, name):
    if name=="full-train":
        return s.Folder(audio), full(audio,"train")
    if name=="english-tune":
        old = [dict(v,path="mlaad-tiny/"+v["path"]) for v in s.clips(audio,"mlaad-tune")[1]]
        return s.Folder(audio), old+full(audio,"tune")
    if name=="radar-tune":
        return s.Folder(audio), radar_choice(audio,"dev")
    return BASE_ROWS(audio,name)


class Clips(r.Clips):
    """Two thirds of the altered training clips get media changes, the others those of Phase 4.1. Tuning is unchanged."""
    def __getitem__(self, k):
        n, seed, altered, moving = self.items[k]
        if not (altered and moving and seed%3):
            return super().__getitem__(k)
        with open(self.path,"rb") as file:
            file.seek(int(self.rows[n]["offset"]))
            x = f.decode(file.read(int(self.rows[n]["size"])))
        x = f.window(x,np.random.default_rng([41,seed]))
        return torch.from_numpy(m.media(f.balance(x,[43,seed]) if seed%2 else x,[45,seed])), float(self.rows[n]["label"])


@contextmanager
def settings(start=None):
    """Runs the Phase 4.4 code with the choices of this phase, and puts everything back afterwards."""
    class Warm(r.Listener):
        def __init__(self, encoder, head):
            super().__init__(encoder,head)
            unknown = self.load_state_dict(start,strict=False).unexpected_keys
            if unknown:
                raise ValueError("Unknown weights: "+unknown[0])
    new = {(r,"TRAIN"):TRAIN,(r,"TUNE"):TUNE,(r,"MODULES"):MODULES,(r,"Clips"):Clips,(f,"rows"):rows}
    if start is not None:
        new[r,"Listener"] = Warm
    for name in ("INTRO","SETUP","RUN","TRAIN_ALL","OUTRO"):
        new[r,name] = getattr(r,name).replace("audio_phase44","audio_phase45").replace("phase44","phase45").replace("Phase 4.4","Phase 4.5")
    new[r,"INTRO"] = new[r,"INTRO"].replace("`clips.csv` and `head.pt`","`clips.csv`, `head.pt` and `start.pt`. Remove the Phase 4.4 dataset if it is attached")
    old = {k:getattr(*k) for k in new}
    for (module,name),v in new.items():
        setattr(module,name,v)
    try:
        yield
    finally:
        for (module,name),v in old.items():
            setattr(module,name,v)


def pack(audio, cache, out):
    with settings():
        r.pack(audio,cache,out)
    shutil.copyfile(cache/"phase44-kaggle/best-full.pt",out/"start.pt")
    torch.save(dict(torch.load(out/"head.pt",weights_only=True),most=MOST),out/"head.pt")


def start(folder):
    return torch.load(folder/"start.pt",map_location="cpu",weights_only=True)["state"]


def fit(folder, xlsr, out):
    with settings(start(folder)):
        r.fit(folder,xlsr,out)


def rehearse(folder, xlsr, out):
    with settings(start(folder)):
        r.rehearse(folder,xlsr,out)


PLAIN_CELLS = r.cells


def cells():
    with settings():
        return [(k,t.replace("audio_phase44.py","audio_phase45.py") if k=="markdown" else t) for k,t in PLAIN_CELLS()]


def notebook():
    r.cells = cells
    try:
        r.notebook(Path(__file__).with_name("Phase45-Kaggle.ipynb"))
    finally:
        r.cells = PLAIN_CELLS


if __name__=="__main__":
    command, *rest = sys.argv[1:]
    if command=="extract":
        extract(Path(rest[0]),*rest[1:])
    else:
        dict(pack=pack,notebook=notebook,rehearse=rehearse,fit=fit)[command](*map(Path,rest))
