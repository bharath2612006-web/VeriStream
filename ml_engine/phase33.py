"""Build private Phase 3.3 inputs alongside the existing Phase 2.2 archive."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import zipfile

from package_phase23 import manifest

CELEB_SHA = "b22f9d74d4b67bba698677fa2a05f84b26d8250258424a97c940ba94cb126fa2"
VALIDATION_NUMBERS = {"0002", "0007"}


def keys(name):
    match = re.fullmatch(r"Celeb-(real|synthesis)/(id[0-9]+)(?:_(id[0-9]+))?_([0-9]{4})[.]mp4",name)
    if not match or (match[1]=="real") != (match[3] is None):
        raise ValueError(name)
    return {(i,match[4]) for i in (match[2],match[3]) if i}


def plan(names, test, dev):
    if test & dev or not (test | dev) <= names:
        raise ValueError("Invalid protected lists")
    sources = {p:keys(p) for p in names if not re.fullmatch(r"YouTube-real/[0-9]+[.]mp4",p)}
    protected = set().union(*(sources.get(p,set()) for p in test | dev))
    splits = {}
    for path in sorted(names):
        if path in test:
            split = "test"
        elif path in dev:
            split = "diagnostic"
        elif path not in sources:
            split = "anonymous"
        elif sources[path] & protected:
            split = "related"
        else:
            split = "val" if path[-8:-4] in VALIDATION_NUMBERS else "train"
        splits[path] = split
    return splits


def quarantine(splits, hashes):
    groups = defaultdict(list)
    for key,digest in hashes.items():
        groups[digest].append(key)
    for group in groups.values():
        if len(group)>1:
            for key in group:
                if splits[key] in ("train","val"):
                    splits[key] = "duplicate"


def build(celeb, ff, assets, out):
    with celeb.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=CELEB_SHA:
            raise ValueError("Incorrect Celeb-DF archive")
    print("Verified Celeb-DF",flush=True)
    ff_test = set(manifest(ff,assets))
    with (ff/"phase2-manifest.csv").open() as f:
        original = {r["path"]:[r["split"],r["method"]] for r in csv.DictReader(f)}
    with (assets/"phase32/dev.csv").open() as f:
        dev = {r["path"] for r in csv.DictReader(f)}
    with zipfile.ZipFile(celeb) as z, zipfile.ZipFile(assets/"phase22-kaggle.zip") as old:
        names = {p for p in z.namelist() if p.endswith(".mp4")}
        test = {x.split()[1] for x in z.read("List_of_testing_videos.txt").decode().splitlines()}
        expected_dev = {p for p in names if p.startswith("Celeb-") and
                        all(i in {"id59","id60","id61"} for i,_ in keys(p))}
        if len(names)!=6529 or len(test)!=518 or len(dev)!=75 or dev!=expected_dev:
            raise ValueError("Unexpected dataset or diagnostic split")
        if json.loads(old.read("phase22.json"))!={p:v for p,v in original.items() if p not in ff_test}:
            raise ValueError("Incorrect FF++ archive")
        splits = {("celeb",p):s for p,s in plan(names,test,dev).items()}
        splits.update({("ffpp",p):s for p,(s,m) in original.items()})
        hashes = {}
        for archive,source in [(z,"celeb"),(old,"ffpp")]:
            for p in archive.namelist():
                if p.endswith(".mp4"):
                    hashes[source,p] = hashlib.sha256(archive.read(p)).hexdigest()
            print("Hashed",source,flush=True)
        for p in ff_test:
            hashes["ffpp",p] = hashlib.sha256((ff/p).read_bytes()).hexdigest()
        if hashes.keys()!=splits.keys():
            raise ValueError("Missing inputs")
        quarantine(splits,hashes)
        counts = Counter()
        rows = []
        for (source,p),split in sorted(splits.items()):
            label = int(p.split("/")[0] not in ("real","Celeb-real","YouTube-real"))
            counts[f"{source}/{split}/{label}"] += 1
            if split in ("train","val"):
                rows.append(dict(source=source,path=p,split=split,label=label,sha256=hashes[source,p]))
        if len({(r["source"],r["split"],r["label"]) for r in rows})!=8:
            raise ValueError("Missing class")
        out.mkdir(parents=True,exist_ok=False)
        with (out/"phase33.csv").open("x",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        dest = out/"phase33-addon.zip"
        with zipfile.ZipFile(dest,"x") as target:
            target.write(out/"phase33.csv","phase33.csv")
            for row in rows:
                if row["source"]=="celeb":
                    target.writestr(row["path"],z.read(row["path"]))
    with zipfile.ZipFile(dest) as check:
        if check.testzip() or set(check.namelist())!={"phase33.csv"}|{r["path"] for r in rows if r["source"]=="celeb"}:
            raise ValueError("Invalid add-on")
    with dest.open("rb") as f:
        report=dict(counts=dict(counts),rows=len(rows),bytes=dest.stat().st_size,
                    addon_sha256=hashlib.file_digest(f,"sha256").hexdigest(),
                    manifest_sha256=hashlib.sha256((out/"phase33.csv").read_bytes()).hexdigest())
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("celeb","ff","assets","out"):
        parser.add_argument(name,type=Path)
    build(**vars(parser.parse_args()))
