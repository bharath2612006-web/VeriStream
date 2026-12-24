"""Expand DFDC training edits without changing any evaluation split."""
import csv
import hashlib
import io
import json
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import av
from phase38 import digest, metadata, save, schedule, SAMPLE
from phase312 import FILES, read

TRAIN = "4a7d7ea87335cb58596ea5cc110c0b2c475ca7c585c984703cc98be98fc05b67"
PART = "e82dccbe130643127bf7718362eb541a20e38844f9a33568c6691758e14d3de0"


def eligible(meta, rows, blocked):
    families = set()
    held = set()
    used = set()
    for r in rows:
        if r["source"] != "dfdc":
            continue
        n = Path(r["path"]).name
        info = meta[n]
        family = info.get("original") or n
        if family != r["family"] or int(r["label"]) != int(info["label"]=="FAKE"):
            raise ValueError("Incorrect existing family or label")
        (families if r["split"]=="train" else held).add(family)
        used.add(n)
    if families & held or (families|held|used) & blocked:
        raise ValueError("DFDC source overlap")
    for name, info in sorted(meta.items()):
        if (name not in used and name not in blocked and info["label"]=="FAKE"
                and info.get("original") in families and info.get("split")=="train"):
            yield name, info["original"]


def family_schedule(rows, epoch=0):
    """Keep Phase 3.8 class quotas, rotate edits evenly across sources."""
    edits = defaultdict(list)
    for r in rows:
        if r["split"]=="train" and r["source"]=="dfdc" and int(r["label"])==1:
            edits[r["family"]].append(r)
    if not edits:
        raise ValueError("Missing DFDC edits")
    rng = random.Random(313+epoch)
    families = []
    queues = defaultdict(list)
    for draw in schedule(rows,epoch):
        if draw["source"]=="dfdc" and int(draw["label"])==1:
            if not families:
                families = sorted(edits)
                rng.shuffle(families)
            family = families.pop()
            if not queues[family]:
                queues[family] = edits[family].copy()
                rng.shuffle(queues[family])
            draw = dict(queues[family].pop(),augment_seed=draw["augment_seed"])
        yield draw


def build(part,sample,out):
    assets = Path("artifacts/ffpp")
    rows = read(assets/"phase38/phase38.csv",TRAIN)
    if digest(part)!=PART or digest(sample)!=SAMPLE:
        raise ValueError("Expected original part 01 and benchmark sample")
    with zipfile.ZipFile(sample) as z:
        m,_ = metadata(z)
        blocked = set(m)|{v.get("original") for v in m.values()}
    seen = {r["sha256"] for r in rows}
    for key,sha in FILES.items():
        for r in read(assets/"phase310-results"/(key+".csv"),sha):
            if r["sha256"] in seen:
                raise ValueError("Benchmark overlap")
            seen.add(r["sha256"])
    out.mkdir(exist_ok=False)
    package = out/"phase313-addon.zip"
    with zipfile.ZipFile(part) as z, zipfile.ZipFile(package,"x") as target:
        meta,prefix = metadata(z)
        additions = list(eligible(meta,rows,blocked))
        print("Eligible new edits",len(additions),flush=True)
        for name,family in additions:
            rows.append(dict(source="dfdc",path="dfdc/"+name,split="train",label="1",
                             sha256="",family=family))
        written = 0
        for r in rows:
            if r["source"]!="dfdc":
                continue
            data = z.read(prefix+Path(r["path"]).name)
            sha = hashlib.sha256(data).hexdigest()
            if r["sha256"]:
                if sha!=r["sha256"]:
                    raise ValueError("Changed base video")
            else:
                if sha in seen:
                    raise ValueError("Duplicate or benchmark overlap")
                seen.add(sha)
                r["sha256"] = sha
            with av.open(io.BytesIO(data),format="mov",options={"enable_drefs":"0","use_absolute_path":"0"}) as v:
                stream = v.streams.video[0]
                stream.thread_count = 1
                if stream.frames<8 or next(v.decode(stream)).width<=0:
                    raise ValueError(r["path"])
            target.writestr(r["path"],data)
            written += 1
            if written%200==0:
                print("Checked",written,flush=True)
        save(out/"phase313.csv",rows)
        target.write(out/"phase313.csv","phase313.csv")
    with zipfile.ZipFile(package) as z:
        if z.read("phase313.csv")!=(out/"phase313.csv").read_bytes():
            raise ValueError("Manifest mismatch")
        for r in rows:
            if r["source"]=="dfdc" and hashlib.sha256(z.read(r["path"])).hexdigest()!=r["sha256"]:
                raise ValueError("Repack mismatch")
    draws = list(family_schedule(rows))
    save(out/"epoch0.csv",draws)
    counts = Counter(r["family"] for r in draws if r["source"]=="dfdc" and int(r["label"])==1)
    report = dict(videos=len(rows),added=len(additions),packaged=written,bytes=package.stat().st_size,
                  splits=dict(Counter(r["split"] for r in rows)), draws=len(draws),
                  unique_edits_drawn=len({r["path"] for r in draws if r["source"]=="dfdc" and int(r["label"])==1}),
                  families=len(counts),family_draw_range=[min(counts.values()),max(counts.values())],
                  addon_sha256=digest(package),manifest_sha256=digest(out/"phase313.csv"))
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
