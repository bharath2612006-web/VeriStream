"""Phase 4.4: choose among the Kaggle models, then score every frozen audio detector once on two fresh collections.

python audio_fresh.py choose CACHE KAGGLE OUT    compare on the tuning sets and freeze one model and cutoff
python audio_fresh.py test AUDIO CACHE KAGGLE OUT

KAGGLE is the phase44 folder from the notebook. The rules were committed before any clip of either collection was scored:

commercial  Fakes from ElevenLabs, Amazon Polly, Hume, Speechify, Luvvoice and Kokoro, real speech from 14 YouTube videos.
social      ML-ITW, real and fake clips of public figures from seven social platforms. Three people who are also in the
            training speakers are left out. English and the other languages are two sets.

The primary measure is balanced accuracy at the frozen cutoff, averaged over commercial, social English and social other.
Each detector keeps its own cutoff. Nothing may be tuned on these clips.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import torch

import audio_detector as d
import audio_features as f
import audio_phase42 as p
import audio_phase43 as q
import audio_phase44 as r

SHARED = {"obama","trump","scarlettjohansson"}
TOOLS = dict(el="ElevenLabs",hg="Kokoro",hu="Hume",lv="Luvvoice",po="Amazon Polly",sp="Speechify")
LABELS = {"bona-fide":0,"spoof":1}
BATCH = 4    # Both speech models fit in 4 GB of graphics memory only with small batches.


def tuning(cache, kaggle, device):
    """Tuning scores of Phase 4.2 and of the best epoch of each Kaggle recipe, on the same clips."""
    models, state = p.restore(cache/"phase42/detector.pt",device)
    old = p.score_sets(cache,models,q.TUNE,device)
    result = {}
    for recipe in r.RECIPES:
        epoch = torch.load(kaggle/f"best-{recipe}.pt",map_location="cpu",weights_only=True)["epoch"]
        with np.load(kaggle/f"scores-{recipe}-{epoch}.npz") as z:
            new = {n:(old[n][0],z[n]) for n in q.TUNE}
        if any(len(s)!=len(rows) for rows,s in new.values()):
            raise ValueError("The Kaggle scores belong to another clip list")
        result[recipe] = new
        result[recipe+"+4.2"] = {n:(rows,(s+old[n][1])/2) for n,(rows,s) in new.items()}
    return old, state["cutoff"], result


def choose(cache, kaggle, out, device):
    """The Phase 4.3 rule: the best score that flags no more real speech than Phase 4.2."""
    if (out/"choice.json").exists():
        raise ValueError("Already frozen")
    old, cut, candidates = tuning(cache,kaggle,device)
    report = {"4.2":q.measure(old,cut)}
    models, state = p.restore(cache/"phase43/detector.pt",device)
    report["4.3"] = q.measure(p.score_sets(cache,models,q.TUNE,device),state["cutoff"])
    for name,scored in candidates.items():
        report[name] = q.measure(scored,q.cutoff(scored,report["4.2"]["mean_flagged"]))
    for name,v in report.items():
        q.show(name,v)
    best = max(candidates,key=lambda n:report[n]["score"])
    out.mkdir(parents=True,exist_ok=True)
    recipe = best.removesuffix("+4.2")
    p.save(out/"tune.json",report)
    p.save(out/"choice.json",dict(name=best,recipe=recipe,average=best!=recipe,cutoff=report[best]["cutoff"],
                                 sha256=p.hashlib.sha256((kaggle/f"best-{recipe}.pt").read_bytes()).hexdigest()))
    print("frozen",best,report[best]["cutoff"])


def commercial(audio):
    """Rows and audio one after another."""
    for path in sorted((audio/"commercial-voices").glob("*/*.flac")):
        fake, name = path.parent.name=="fake", path.name.split("_")
        yield dict(set="commercial",label=int(fake),speaker="" if fake else "video "+name[1],system=TOOLS[name[0]] if fake else "",platform=""), path.read_bytes()


def social(audio):
    import pyarrow.parquet as pq
    for path in sorted((audio/"ml-itw/data").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(64):
            for v in batch.to_pylist():
                if v["speaker"].lower() not in SHARED:
                    yield dict(set="social English" if v["language"]=="english" else "social other",label=LABELS[v["label"]],speaker=v["speaker"],
                               system=v["language"],platform=v["platform"]), v["file"]["bytes"]


def tuned(audio, kaggle, recipe, device):
    state = torch.load(kaggle/f"best-{recipe}.pt",map_location="cpu",weights_only=True)["state"]
    model = r.Listener(f.encoder(audio),{n.removeprefix("head."):v for n,v in state.items() if n.startswith("head.")})
    unknown = model.load_state_dict(state,strict=False).unexpected_keys
    if unknown:
        raise ValueError("Unknown weights: "+unknown[0])
    return model.to(device).eval()


def blocks(items, size):
    part = []
    for v in items:
        part.append(v)
        if len(part)==size:
            yield part
            part = []
    if part:
        yield part


@torch.inference_mode()
def score(clips, scorers, device, altered=False, partial=None):
    """Rows and one column of scores per scorer. Clips too short for the detector are counted, not scored.

    An interrupted run continues from the partial file. No error rate is computed before the end."""
    rows, columns, short, done, start = [], {n:[] for n in scorers}, 0, 0, time.time()
    if partial and partial.exists():
        with np.load(partial) as z:
            rows, short, done = json.loads(str(z["rows"])), int(z["short"]), int(z["done"])
            columns = {n:[z["score "+n]] for n in scorers}

    def prepare(v):
        n, (row,blob) = v
        try:
            x = f.window(f.decode(blob))
        except ValueError:
            return row, None
        return row, f.augment(f.balance(x,[43,n]),[42,n]) if altered else x
    with ThreadPoolExecutor(3) as pool:
        for part in blocks(islice(enumerate(clips),done,None),256):
            ready = [v for v in pool.map(prepare,part) if v[1] is not None]
            short += len(part)-len(ready)
            for a in range(0,len(ready),BATCH):
                x = torch.from_numpy(np.stack([v for _,v in ready[a:a+BATCH]])).to(device)
                for n,run in scorers.items():
                    columns[n].append(run(x).float().cpu().numpy())
            rows += [v for v,_ in ready]
            done += len(part)
            if partial:
                with open(f"{partial}.tmp","wb") as file:
                    np.savez(file,rows=json.dumps(rows),short=short,done=done,**{"score "+n:np.concatenate(v) for n,v in columns.items()})
                os.replace(f"{partial}.tmp",partial)
            print(len(rows),"clips",round(time.time()-start),"s",flush=True)
    result = {n:np.concatenate(v) for n,v in columns.items()}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Invalid scores")
    return rows, result, short


def rates(rows, s, cut, field):
    """Share flagged and clip count of each group, separately for real and fake clips."""
    y, g = np.array([v["label"] for v in rows]), np.array([v[field] for v in rows])
    return {name:{str(k):[float((s[(g==k)&(y==label)]>=cut).mean()),int(((g==k)&(y==label)).sum())] for k in np.unique(g[y==label])} for name,label in (("real",0),("fake",1))}


def report(rows, s, cut):
    """Error rates by set."""
    result, names = {}, np.array([v["set"] for v in rows])
    for n in np.unique(names):
        part, v = [x for x in rows if x["set"]==n], s[names==n]
        real, fake = q.split(part,v)
        caught, wrong = float((fake>=cut).mean()), float((real>=cut).mean())
        result[str(n)] = dict(real=len(real),fake=len(fake),caught=caught,flagged_real=wrong,balanced=(caught+1-wrong)/2,eer=d.eer(real,fake)[0],roc_auc=d.auc(real,fake),
                              **{field:rates(part,v,cut,field) for field in ("speaker","system","platform")})
    return result


def test(audio, cache, kaggle, out, device):
    if (out/"test.json").exists():
        raise ValueError("The fresh sets were already scored")
    choice = json.loads((out/"choice.json").read_text())
    if p.hashlib.sha256((kaggle/f"best-{choice['recipe']}.pt").read_bytes()).hexdigest()!=choice["sha256"]:
        raise ValueError("The frozen model changed")
    base, new = f.encoder(audio).to(device), tuned(audio,kaggle,choice["recipe"],device)
    heads, cuts = {}, {"4.4":choice["cutoff"]}
    for name,folder in (("4.2","phase42"),("4.3","phase43")):
        heads[name], state = p.restore(cache/folder/"detector.pt",device)
        cuts[name] = state["cutoff"]
    memory = {}

    def fixed(name):
        def run(x):
            # The two older detectors share one pass through the published speech model.
            if memory.get("x") is not x:
                y = (x-x.mean(1,keepdim=True))/(x.var(1,keepdim=True,unbiased=False)+1e-7).sqrt()
                memory.update(x=x,y=torch.stack([h.mean(1) for h in base(y,output_hidden_states=True).hidden_states],1))
            return torch.stack([m(memory["y"]) for m in heads[name]]).mean(0)
        return run

    def latest(x):
        with r.cast(device):
            s = new(x).float()
        return (s+fixed("4.2")(x))/2 if choice["average"] else s
    scorers, result = {"4.2":fixed("4.2"),"4.3":fixed("4.3"),"4.4":latest}, {n:{} for n in ("4.2","4.3","4.4")}
    for name,clips,altered in (("commercial",commercial,False),("commercial-aug",commercial,True),("social",social,False)):
        rows, s, short = score(clips(audio),scorers,device,altered,out/f"partial-{name}.npz")
        np.savez(out/f"test-scores-{name}.npz",**s)
        p.save(out/f"test-rows-{name}.json",rows)
        for n in scorers:
            result[n].update({k+("-aug" if altered else ""):dict(v,too_short=short) for k,v in report(rows,s[n],cuts[n]).items()})
    for n,v in result.items():
        v["mean_balanced"] = float(np.mean([v[k]["balanced"] for k in ("commercial","social English","social other")]))
        print(n,"mean %.4f"%v["mean_balanced"],*(f"| {k} caught {x['caught']:.3f} flagged {x['flagged_real']:.3f} auc {x['roc_auc']:.3f}" for k,x in v.items() if k!="mean_balanced"),flush=True)
    p.save(out/"test.json",result)


if __name__=="__main__":
    command, *rest = sys.argv[1:]
    dict(choose=choose,test=test)[command](*map(Path,rest),"cuda" if torch.cuda.is_available() else "cpu")
