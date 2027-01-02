"""Phase 4.6: choose between the audio detectors, then test them once on fresh English clips.

python audio_radar.py tune AUDIO CACHE PACKED OUT NAME...    score the packed tuning clips, NAME is 4.2, 4.4 or 4.6
python audio_radar.py choose CACHE OUT                       freeze one detector by the rule in the README
python audio_radar.py test AUDIO CACHE OUT                   RADAR 2026 English and the unheard MLAAD tools, once

CACHE holds phase42/, phase44/, phase44-kaggle/ and phase46-kaggle/. Each speech model is loaded alone, because two do
not fit well in 4 GB. Averages with Phase 4.2 are formed from the saved scores. Interrupted runs continue.
"""
import csv
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

import audio_features as f
import audio_fresh as a
import audio_phase42 as p
import audio_phase43 as q
import audio_phase44 as r
import audio_phase45 as v

FOLDER = {"4.4":"phase44-kaggle","4.6":"phase46-kaggle"}
NAMES = ("4.2",*FOLDER)
VIEWS = ("","-aug")
a.BATCH = 16    # One speech model at a time leaves room for more clips.


def scorer(name, audio, cache, device):
    """One detector without averaging."""
    if name!="4.2":
        model = a.tuned(audio,cache/FOLDER[name],"full",device)

        def run(x):
            with r.cast(device):
                return model(x).float()
        return run
    base, heads = f.encoder(audio).to(device), p.restore(cache/"phase42/detector.pt",device)[0]

    def old(x):
        x = (x-x.mean(1,keepdim=True))/(x.var(1,keepdim=True,unbiased=False)+1e-7).sqrt()
        y = torch.stack([h.mean(1) for h in base(x,output_hidden_states=True).hidden_states],1)
        return torch.stack([m(y) for m in heads]).mean(0)
    return old


def packed(folder, name):
    with (folder/"clips.csv").open(newline="",encoding="utf8") as file:
        rows = [x for x in csv.DictReader(file) if x["set"]==name]
    with (folder/"clips.bin").open("rb") as data:
        for x in rows:
            data.seek(int(x["offset"]))
            yield dict(path=x["path"],label=int(x["label"]),speaker=x["speaker"],system=x["system"]), data.read(int(x["size"]))


def tune(audio, cache, folder, out, *names, device):
    out.mkdir(parents=True,exist_ok=True)
    for name in names:
        run = None
        for part in v.TUNE:
            for view in VIEWS:
                target = out/f"tune-{name}-{part}{view}.npz"
                if target.exists():
                    continue
                run = run or scorer(name,audio,cache,device)
                print(name,part+view,flush=True)
                rows, s, short = a.score(packed(folder,part),{name:run},device,bool(view),out/"partial-tune.npz")
                if short:
                    raise ValueError("Short clip in the upload")
                np.savez(target,rows=json.dumps(rows),s=s[name])
                (out/"partial-tune.npz").unlink()
        del run
        gc.collect()
        torch.cuda.empty_cache()


def load(path):
    with np.load(path) as z:
        return json.loads(str(z["rows"])), z["s"]


def choose(cache, out):
    if (out/"choice.json").exists():
        raise ValueError("Already frozen")
    sets = [n+view for n in v.TUNE for view in VIEWS]
    raw = {name:{n:load(out/f"tune-{name}-{n}.npz") for n in sets} for name in NAMES}
    if any([x["path"] for x in raw[name][n][0]]!=[x["path"] for x in raw["4.2"][n][0]] for name in NAMES for n in sets):
        raise ValueError("The scores belong to different clips")
    mean = lambda name:{n:(rows,(s+raw["4.2"][n][1])/2) for n,(rows,s) in raw[name].items()}
    state = torch.load(cache/"phase42/detector.pt",map_location="cpu",weights_only=True)
    frozen = json.loads((cache/"phase44/choice.json").read_text())
    report = {"4.2":q.measure(raw["4.2"],state["cutoff"]),"4.4":q.measure(mean("4.4"),frozen["cutoff"])}
    # Phase 4.4 keeps its frozen cutoff above. Here it also competes under the rule of this phase.
    candidates = {"4.4+4.2":mean("4.4"),"4.6":raw["4.6"],"4.6+4.2":mean("4.6")}
    for name,scored in candidates.items():
        report[name] = q.measure(scored,q.cutoff(scored,v.MOST))
    for name,x in report.items():
        q.show(name,x)
    best = max(candidates,key=lambda n:report[n]["score"])
    model = best.removesuffix("+4.2")
    p.save(out/"tune.json",report)
    p.save(out/"choice.json",dict(name=best,model=model,average=best!=model,cutoff=report[best]["cutoff"],
                                 sha256=p.hashlib.sha256((cache/FOLDER[model]/"best-full.pt").read_bytes()).hexdigest()))
    print("frozen",best,report[best]["cutoff"])


def radar(audio):
    for x in v.radar_choice(audio,"eval"):
        yield dict(x,set=x["speaker"],platform=""), (audio/x["path"]).read_bytes()


def unheard(audio):
    for x in v.full(audio,"test"):
        yield dict(x,set="new tools",platform=""), (audio/x["path"]).read_bytes()


def test(audio, cache, out, device):
    if (out/"test.json").exists():
        raise ValueError("The fresh clips were already scored")
    choice, frozen = json.loads((out/"choice.json").read_text()), json.loads((cache/"phase44/choice.json").read_text())
    for name,c in ((choice["model"],choice),("4.4",frozen)):
        if p.hashlib.sha256((cache/FOLDER[name]/"best-full.pt").read_bytes()).hexdigest()!=c["sha256"]:
            raise ValueError("A frozen model changed")
    raw, rows = {}, {}
    for name in dict.fromkeys(("4.2","4.4",choice["model"])):
        run = scorer(name,audio,cache,device)
        for part,clips in (("radar",radar),("tools",unheard)):
            rows[part], s, short = a.score(clips(audio),{name:run},device,partial=out/f"test-{name}-{part}.npz")
            raw[name,part] = s[name]
            print(name,part,"too short",short,flush=True)
        del run
        gc.collect()
        torch.cuda.empty_cache()
    mean = lambda name,part:(raw[name,part]+raw["4.2",part])/2
    cuts = {"4.2":torch.load(cache/"phase42/detector.pt",map_location="cpu",weights_only=True)["cutoff"],"4.4":frozen["cutoff"],"4.6":choice["cutoff"]}
    scores = {"4.2":lambda part:raw["4.2",part],"4.4":lambda part:mean("4.4",part),
              "4.6":lambda part:mean(choice["model"],part) if choice["average"] else raw[choice["model"],part]}
    result = {}
    for name,get in scores.items():
        result[name] = a.report(rows["radar"],get("radar"),cuts[name])
        result[name]["mean_balanced"] = float(np.mean([x["balanced"] for x in result[name].values()]))
        s, tool = get("tools")>=cuts[name], np.array([x["system"] for x in rows["tools"]])
        result[name]["new tools"] = dict(fake=len(s),caught=float(s.mean()),by_tool={str(k):float(s[tool==k].mean()) for k in np.unique(tool)})
        print(name,"mean %.4f"%result[name]["mean_balanced"],*(f"| {k} caught {x['caught']:.3f} flagged {x['flagged_real']:.3f} eer {x['eer']:.3f}" for k,x in result[name].items() if k.startswith("radar")),
              "| new tools caught %.3f"%s.mean(),flush=True)
    p.save(out/"test.json",result)


if __name__=="__main__":
    command, *rest = sys.argv[1:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if command=="tune":
        tune(*map(Path,rest[:4]),*rest[4:],device=device)
    elif command=="choose":
        choose(*map(Path,rest))
    elif command=="test":
        test(*map(Path,rest),device)
