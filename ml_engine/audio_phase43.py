"""Phase 4.3: fewer false alarms on real voices, without missing more fakes.

python audio_phase43.py tune CACHE OUT       compare recipes with Phase 4.2 on the tuning sets
python audio_phase43.py freeze CACHE OUT RECIPE
python audio_phase43.py test CACHE OUT       score unheard real speakers once, with Phase 4.2 beside it

The score is the mean share of fakes caught over the four fake tuning sets, plus one minus the mean share of real
clips flagged over all eight sets with real speech, halved. Every set counts equally. The first round (1500 and 4000 steps) caught more fakes but could also flag more real
speech, so the second round adds shorter training, averages every candidate with Phase 4.2 (+4.2), and only allows
cutoffs that flag no more real speech than Phase 4.2 does. The best allowed score is frozen. Only the real test speakers are
new: the fake test sets were used in Phase 4.2 and are reported as reused.
"""
import sys
from pathlib import Path

import numpy as np
import torch

import audio_detector as d
import audio_phase42 as p


def both(*names):
    return tuple(n+v for n in names for v in ("","-aug"))


REAL_TRAIN = both("libri-train","arctic-train")
SOURCES = p.RECIPES["both"]+REAL_TRAIN
# Training steps.
RECIPES = {"real":1500,"real-long":4000,"real-300":300,"real-700":700}
TUNE = (*p.TUNE,*both("libri-tune","arctic-tune"))
TEST = both("libri-test","arctic-test")
REUSED = (*p.TEST,*both("itw-test"))


def split(rows, s):
    y = np.array([int(r["label"]) for r in rows])
    return s[y==0], s[y==1]


def score(scored, cuts):
    """Mean caught, mean flagged and their combined score at each cutoff."""
    above = lambda v:1-np.searchsorted(np.sort(v),cuts)/len(v)
    pairs = [split(*v) for v in scored.values()]
    caught = np.mean([above(f) for _,f in pairs if len(f)],0)
    flagged = np.mean([above(r) for r,_ in pairs if len(r)],0)
    return caught, flagged, (caught+1-flagged)/2


def cutoff(scored, most=1.):
    """The best score among cutoffs whose mean share of flagged real clips is at most this."""
    cuts = np.unique(np.concatenate([s for _,s in scored.values()]))
    cuts = cuts[np.linspace(0,len(cuts)-1,min(4000,len(cuts))).astype(int)]
    cuts = np.append(cuts,cuts[-1]+1)
    _, flagged, total = score(scored,cuts)
    total = np.where(flagged<=most,total,-1)
    best = np.flatnonzero(total>=total.max()-1e-9)
    return float(cuts[best[len(best)//2]])


def measure_set(rows, s, cut):
    r, f = split(rows,s)
    speakers = np.array([x["speaker"] for x in rows if int(x["label"])==0])
    report = dict(real=len(r),fake=len(f),flagged_real=float((r>=cut).mean()),
                  by_speaker={str(k):float((r[speakers==k]>=cut).mean()) for k in np.unique(speakers)})
    if len(f):
        report.update(caught=float((f>=cut).mean()),roc_auc=d.auc(r,f))
    return report


def measure(scored, cut):
    caught, flagged, total = (float(v[0]) for v in score(scored,np.array([cut])))
    return dict(sets={n:measure_set(*v,cut) for n,v in scored.items()},cutoff=cut,mean_caught=caught,mean_flagged=flagged,score=total)


def line(sets):
    return " ".join(f"{n} {v.get('caught',float('nan')):.3f}/{v['flagged_real']:.4f}" for n,v in sets.items())


def show(name, r):
    print(f"{name} score {r['score']:.4f} caught {r['mean_caught']:.4f} flagged {r['mean_flagged']:.4f} |",line(r["sets"]),flush=True)


def tune(cache, out, device):
    out.mkdir(parents=True,exist_ok=True)
    models, state = p.restore(cache/"phase42/detector.pt",device)
    scored = p.score_sets(cache,models,TUNE,device)
    report = {"4.2":measure(scored,state["cutoff"])}
    show("4.2",report["4.2"])
    sources = None
    steps = d.STEPS
    try:
        for recipe,d.STEPS in RECIPES.items():
            path = out/f"candidate-{recipe}.pt"
            if path.exists():
                new = p.restore(path,device)[0]
            else:
                sources = sources or [p.source(cache,n) for n in SOURCES]
                new = [d.train(sources,seed,device) for seed in d.SEEDS]
            for name,members in ((recipe,new),(recipe+"+4.2",new+models)):
                scored = p.score_sets(cache,members,TUNE,device)
                report[name] = measure(scored,cutoff(scored,report["4.2"]["mean_flagged"]))
                show(name,report[name])
                torch.save(dict(recipe=name,cutoff=report[name]["cutoff"],models=[{k:v.cpu() for k,v in m.state_dict().items()} for m in members]),out/f"candidate-{name}.pt")
            p.save(out/"tune.json",report)
    finally:
        d.STEPS = steps


def test(cache, out, device):
    if (out/"test.json").exists():
        raise ValueError("The test speakers were already scored")
    report = {}
    for name,path in (("4.2",cache/"phase42/detector.pt"),("4.3",out/"detector.pt")):
        models, state = p.restore(path,device)
        report[name] = {}
        for kind,names in (("new",TEST),("reused",REUSED)):
            scored = p.score_sets(cache,models,names,device)
            np.savez(out/f"test-scores-{name}-{kind}.npz",**{k:s for k,(_,s) in scored.items()})
            sets = report[name][kind] = {n:measure_set(*v,state["cutoff"]) for n,v in scored.items()}
            print(name,kind,"|",line(sets),flush=True)
    p.save(out/"test.json",report)


if __name__=="__main__":
    command, cache, out, *rest = sys.argv[1:]
    dict(tune=tune,freeze=p.freeze,test=test)[command](Path(cache),Path(out),*rest,"cuda" if torch.cuda.is_available() else "cpu")
