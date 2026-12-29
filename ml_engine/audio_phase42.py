"""Phase 4.2: does training on many more speech tools help on tools the detector has never heard?

python audio_phase42.py baseline CACHE OUT   score the frozen Phase 4.1 detector on the tuning sets
python audio_phase42.py tune CACHE OUT       train each recipe and compare on the same sets
python audio_phase42.py freeze CACHE OUT RECIPE
python audio_phase42.py test CACHE OUT       score the unseen tools, speakers and language once, with Phase 4.1 beside it

CACHE holds the features and detector/detector.pt from Phase 4.1. The primary measure is balanced accuracy at the
frozen cutoff, averaged over the tuning or test sets, published and altered alike.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

import audio_detector as d

OLD = ("train","train-aug","itw-tune","itw-tune-aug")
MLAAD, ASV5 = ("mlaad-train","mlaad-train-aug"), ("asv5-train","asv5-train-aug")
RECIPES = {"mlaad":OLD+MLAAD,"asv5":OLD+ASV5,"both":OLD+MLAAD+ASV5}
TUNE = ("mlaad-tune","mlaad-tune-aug","asv5-tune","asv5-tune-aug")
TEST = ("mlaad-test","mlaad-test-aug","asv5-test","asv5-test-aug","mlaad-de")


def source(cache, name):
    """Training clips grouped by tool for fakes and by speaker for real speech."""
    x, rows = d.load(cache,name)
    return np.asarray(x), np.array([int(r["label"]) for r in rows]), np.array([r["system"].strip("-") or r["speaker"] for r in rows])


def restore(path, device):
    state = torch.load(path,map_location="cpu",weights_only=True)
    models = []
    for m in state["models"]:
        model = d.Detector(m["mean"],m["std"])
        model.load_state_dict(m)
        models.append(model.to(device).eval())
    return models, state


def score_sets(cache, models, names, device):
    result = {}
    for n in names:
        x, rows = d.load(cache,n)
        result[n] = rows, d.scores(models,x,device)
    return result


def measure(scored, cut):
    """Error rates by set, and by tool for fakes."""
    report = {}
    for n,(rows,s) in scored.items():
        y, flagged = np.array([int(r["label"]) for r in rows]), s>=cut
        tools = np.array([r["system"] for r in rows])
        caught, wrong = float(flagged[y==1].mean()), float(flagged[y==0].mean())
        report[n] = dict(real=int((y==0).sum()),fake=int((y==1).sum()),caught=caught,flagged_real=wrong,balanced=(caught+1-wrong)/2,
                         eer=d.eer(s[y==0],s[y==1])[0],roc_auc=d.auc(s[y==0],s[y==1]),
                         tools={str(t):float(flagged[(tools==t)&(y==1)].mean()) for t in np.unique(tools[y==1])})
    report["mean_balanced"] = float(np.mean([v["balanced"] for v in report.values()]))
    return report


def cutoff(scored):
    """The cutoff with the best mean balanced accuracy over the tuning sets. Every set counts equally."""
    cuts = np.unique(np.concatenate([s for _,s in scored.values()]))
    cuts = cuts[np.linspace(0,len(cuts)-1,min(4000,len(cuts))).astype(int)]
    total = np.zeros(len(cuts))
    for rows,s in scored.values():
        y = np.array([int(r["label"]) for r in rows])
        below = lambda v:np.searchsorted(np.sort(v),cuts)/len(v)
        total += below(s[y==0])+1-below(s[y==1])
    best = np.flatnonzero(total>=total.max()-1e-9)
    return float(cuts[best[len(best)//2]])


def show(name, report):
    print(name,"mean %.4f"%report["mean_balanced"],*(f"| {k} caught {v['caught']:.3f} flagged {v['flagged_real']:.3f} auc {v['roc_auc']:.4f}" for k,v in report.items() if k!="mean_balanced"),flush=True)


def save(path, value):
    path.write_text(json.dumps(value,indent=2))


def baseline(cache, out, device):
    models, state = restore(cache/"detector/detector.pt",device)
    out.mkdir(parents=True,exist_ok=True)
    scored = score_sets(cache,models,TUNE,device)
    # The second row lets Phase 4.1 choose its cutoff here too, so a better recipe has to beat more than a stale cutoff.
    report = {"frozen cutoff":measure(scored,state["cutoff"]),"own cutoff":measure(scored,cutoff(scored))}
    for k,v in report.items():
        show("4.1 "+k,v)
    save(out/"baseline.json",report)


def tune(cache, out, device):
    out.mkdir(parents=True,exist_ok=True)
    report = {}
    for recipe,names in RECIPES.items():
        sources = [source(cache,n) for n in names]
        models = [d.train(sources,seed,device) for seed in d.SEEDS]
        del sources
        scored = score_sets(cache,models,TUNE,device)
        cut = cutoff(scored)
        report[recipe] = dict(measure(scored,cut),cutoff=cut)
        show(recipe,{k:v for k,v in report[recipe].items() if k!="cutoff"})
        torch.save(dict(recipe=recipe,cutoff=cut,models=[{k:v.cpu() for k,v in m.state_dict().items()} for m in models]),out/f"candidate-{recipe}.pt")
        save(out/"tune.json",report)


def freeze(cache, out, recipe, device):
    """The tuning sets stay out of training, so the chosen candidate is final as it is."""
    if (out/"detector.pt").exists():
        raise ValueError("Already frozen")
    (out/"detector.pt").write_bytes((out/f"candidate-{recipe}.pt").read_bytes())
    print("frozen",recipe,hashlib.sha256((out/"detector.pt").read_bytes()).hexdigest())


def test(cache, out, device):
    if (out/"test.json").exists():
        raise ValueError("The test sets were already scored")
    report = {}
    for name,path in (("4.1",cache/"detector/detector.pt"),("4.2",out/"detector.pt")):
        models, state = restore(path,device)
        scored = score_sets(cache,models,TEST,device)
        np.savez(out/f"test-scores-{name}.npz",**{k:s for k,(_,s) in scored.items()})
        report[name] = measure(scored,state["cutoff"])
        show(name,report[name])
    save(out/"test.json",report)


if __name__=="__main__":
    command, cache, out, *rest = sys.argv[1:]
    dict(baseline=baseline,tune=tune,freeze=freeze,test=test)[command](Path(cache),Path(out),*rest,"cuda" if torch.cuda.is_available() else "cpu")
