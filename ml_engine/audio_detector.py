"""Phase 4.1: small synthetic speech classifier on cached XLS-R layer averages.

python audio_detector.py tune CACHE OUT     compare training recipes on the In-the-Wild tuning speakers
python audio_detector.py freeze CACHE OUT RECIPE    train the chosen recipe and fix its cutoff
python audio_detector.py test CACHE OUT     score the held-out speakers once

Recipes: asv (ASVspoof only), asv+wild (also the tuning speakers) and asv+wild-aug (also altered copies of
them). Every tuning score comes from a model that did not train on that speaker. Clips are scored as published
and altered, because tone balance alone separates much of In-the-Wild.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

SEEDS, FOLDS, STEPS, BATCH = (1,2,3), 4, 1500, 256
RECIPES = ("asv","asv+wild","asv+wild-aug")
VIEWS = ("","-aug")
NAMES = {"":"published","-aug":"altered"}


class Detector(nn.Module):
    """Learned mix of the 25 standardized layers, then one hidden layer. The output is one fake logit."""
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean",mean)
        self.register_buffer("std",std)
        self.mix = nn.Parameter(torch.zeros(mean.shape[0]))
        self.net = nn.Sequential(nn.Dropout(.3),nn.Linear(mean.shape[1],256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,1))

    def forward(self, x):
        x = ((x.float()-self.mean)/self.std).clamp(-8,8)
        return self.net((x*self.mix.softmax(0)[:,None]).sum(1)).squeeze(1)


def load(cache, name):
    """Features and clip rows. An unfinished cache is refused."""
    with (cache/f"{name}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if int((cache/f"{name}.done").read_text())!=len(rows):
        raise ValueError("Unfinished features: "+name)
    return np.load(cache/f"{name}.npy",mmap_mode="r"), rows


def eer(real, fake):
    """Equal error rate and the cutoff where it happens."""
    cuts = np.unique(np.concatenate([real,fake]))
    false = 1-np.searchsorted(np.sort(real),cuts)/len(real)
    missed = np.searchsorted(np.sort(fake),cuts)/len(fake)
    i = int(np.abs(false-missed).argmin())
    return float((false[i]+missed[i])/2), float(cuts[i])


def auc(real, fake):
    both = np.concatenate([real,fake])
    _, inverse, counts = np.unique(both,return_inverse=True,return_counts=True)
    ranks = (np.cumsum(counts)-(counts-1)/2)[inverse]
    return float((ranks[len(real):].sum()-len(fake)*(len(fake)+1)/2)/(len(real)*len(fake)))


def fold(speaker):
    return hashlib.sha256(("fold41:"+speaker).encode()).digest()[0]%FOLDS


def train(sources, seed, device):
    """sources: (features, labels, groups). Label -1 leaves a clip out. Each source and class has equal weight, and groups within it too."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    draws = []
    for x,y,g in sources:
        for label in (0,1):
            index = np.flatnonzero(y==label)
            if not len(index):
                continue
            _, inverse, counts = np.unique(g[index],return_inverse=True,return_counts=True)
            # Square root keeps one prolific speaker or system from dominating without overusing tiny groups.
            weight = 1/np.sqrt(counts[inverse])
            draws.append((x,index,weight/weight.sum(),label))
    sample = torch.cat([torch.from_numpy(np.asarray(x[np.sort(rng.choice(i,min(2000,len(i)),replace=False,p=p))],np.float32)) for x,i,p,_ in draws])
    model = Detector(sample.mean(0),sample.std(0).clamp_min(1e-4)).to(device).train()
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS)
    each = BATCH//len(draws)
    for _ in range(STEPS):
        x = torch.cat([torch.from_numpy(x[rng.choice(i,each,p=p)]) for x,i,p,_ in draws]).to(device)
        y = torch.tensor([label for *_,label in draws for _ in range(each)],dtype=torch.float32,device=device)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x),y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        rate.step()
    return model.eval()


@torch.inference_mode()
def scores(models, x, device):
    """Mean logit of the seeds."""
    parts = [torch.stack([m(torch.from_numpy(np.asarray(x[a:a+1024])).to(device)) for m in models]).mean(0).cpu() for a in range(0,len(x),1024)]
    return torch.cat(parts).numpy()


def arrays(rows, group):
    return np.array([int(r["label"]) for r in rows]), np.array([r[group] or r["speaker"] for r in rows])


def sources(cache, wild=()):
    """Clean and augmented ASVspoof training clips, grouped by attack system. wild adds In-the-Wild sources."""
    result = []
    for name in ("train","train-aug"):
        x, rows = load(cache,name)
        result.append((np.asarray(x),*arrays([dict(r,system=r["system"].strip("-")) for r in rows],"system")))
    return result+list(wild)


def wild_sources(recipe, views, y, g, keep):
    """The In-the-Wild sources of a recipe, limited to the clips in keep."""
    used = dict(zip(RECIPES,((),VIEWS[:1],VIEWS),strict=True))[recipe]
    return [(views[v],np.where(keep,y,-1),g) for v in used]


def both_views(cache, name):
    """Published and altered features of the same clips."""
    views, rows = {}, None
    for v in VIEWS:
        x, r = load(cache,name+v)
        if rows not in (None,r):
            raise ValueError("The altered clips do not match")
        views[v], rows = np.asarray(x), r
    return views, rows


def by_speaker(rows, flagged):
    """Mean over speakers of both error rates, so long recordings of one person do not decide the result."""
    rates = {0:[],1:[]}
    for s in sorted({r["speaker"] for r in rows}):
        for y in (0,1):
            v = [f for r,f in zip(rows,flagged,strict=True) if r["speaker"]==s and int(r["label"])==y]
            if v:
                rates[y].append(np.mean(v))
    return dict(flagged_real=float(np.mean(rates[0])),caught=float(np.mean(rates[1])))


def summary(rows, s, cut):
    y = np.array([int(r["label"]) for r in rows])
    flagged = s>=cut
    return dict(clips=len(rows),speakers=len({r["speaker"] for r in rows}),eer=eer(s[y==0],s[y==1])[0],roc_auc=auc(s[y==0],s[y==1]),cutoff=float(cut),
                accuracy=float((flagged==y).mean()),caught=float(flagged[y==1].mean()),flagged_real=float(flagged[y==0].mean()),
                per_speaker=by_speaker(rows,flagged))


def held_out_scores(cache, recipe, views, rows, device):
    """Tuning scores by view. Recipes with In-the-Wild clips leave out one fold of speakers at a time."""
    y, g = arrays(rows,"speaker")
    folds, base = np.array([fold(s) for s in g]), sources(cache)
    result = {v:np.zeros(len(rows),np.float32) for v in VIEWS}
    for k in range(FOLDS) if recipe!="asv" else [None]:
        keep = np.array([f!=k for f in folds])
        out = ~keep if k is not None else keep
        models = [train([*base,*wild_sources(recipe,views,y,g,keep)],s,device) for s in SEEDS]
        for v in VIEWS:
            result[v][out] = scores(models,views[v][out],device)
    return result


def cutoff(y, s):
    """Equal error point over the published and altered held-out scores together."""
    s, y = np.concatenate([s[v] for v in VIEWS]), np.tile(y,len(VIEWS))
    return eer(s[y==0],s[y==1])[1]


def tune(cache, out, device):
    views, rows = both_views(cache,"itw-tune")
    y = np.array([int(r["label"]) for r in rows])
    report = {}
    out.mkdir(parents=True,exist_ok=True)
    for recipe in RECIPES:
        s = held_out_scores(cache,recipe,views,rows,device)
        np.savez(out/f"tune-{recipe}.npz",**{"view"+v:s[v] for v in VIEWS})
        report[recipe] = {NAMES[v]:summary(rows,s[v],cutoff(y,s)) for v in VIEWS}
        print(recipe,json.dumps(report[recipe]),flush=True)
    (out/"tune.json").write_text(json.dumps(report,indent=2))


def freeze(cache, out, recipe, device):
    if (out/"detector.pt").exists():
        raise ValueError("Already frozen")
    views, rows = both_views(cache,"itw-tune")
    y, g = arrays(rows,"speaker")
    with np.load(out/f"tune-{recipe}.npz") as f:
        cut = cutoff(y,{v:f["view"+v] for v in VIEWS})
    wild = wild_sources(recipe,views,y,g,np.ones(len(y),bool))
    models = [train(sources(cache,wild),seed,device) for seed in SEEDS]
    torch.save(dict(recipe=recipe,cutoff=cut,seeds=SEEDS,models=[{k:v.cpu() for k,v in m.state_dict().items()} for m in models]),out/"detector.pt")
    print("frozen",recipe,cut,hashlib.sha256((out/"detector.pt").read_bytes()).hexdigest())


def test(cache, out, device):
    if (out/"test.json").exists():
        raise ValueError("The held-out speakers were already scored")
    state = torch.load(out/"detector.pt",map_location="cpu",weights_only=True)
    models = []
    for m in state["models"]:
        model = Detector(m["mean"],m["std"])
        model.load_state_dict(m)
        models.append(model.to(device).eval())
    views, rows = both_views(cache,"itw-test")
    y, names = arrays(rows,"speaker")
    index = {n:np.flatnonzero(names==n) for n in np.unique(names)}
    report = dict(recipe=state["recipe"])
    for v in VIEWS:
        s = scores(models,views[v],device)
        np.save(out/f"test-scores{v}.npy",s)
        r = report[NAMES[v]] = summary(rows,s,state["cutoff"])
        # Speakers are resampled whole.
        rng, draws = np.random.default_rng(41), []
        for _ in range(1000):
            i = np.concatenate([index[n] for n in rng.choice(list(index),len(index))])
            f = s[i]>=state["cutoff"]
            draws.append((f[y[i]==1].mean(),f[y[i]==0].mean(),(f==y[i]).mean()))
        for k,q in zip(("caught","flagged_real","accuracy"),np.quantile(draws,[.025,.975],axis=0).T,strict=True):
            r[k+"_95"] = q.tolist()
    (out/"test.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    command, cache, out, *rest = sys.argv[1:]
    dict(tune=tune,freeze=freeze,test=test)[command](Path(cache),Path(out),*rest,"cuda" if torch.cuda.is_available() else "cpu")
