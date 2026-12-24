"""Prepare private mixed training inputs. Never train on the DFDC sample."""
import csv
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

TRAIN = "74f4235033694717d05f90022e7412decf2d6d4f43b12e15e930088d7b90d067"
SAMPLE = "ffe0ca18e0d1342612e56cb3d55addb069c9e0e32781ef104c7c698b23a387c4"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def metadata(archive):
    files = [p for p in archive.infolist() if not p.is_dir()]
    names = {p.filename for p in files}
    meta = [n for n in names if re.fullmatch(r"(?:dfdc_train_part_[0-9]+/)?metadata\.json", n)]
    if len(meta) != 1 or len(files) != len(names) or archive.getinfo(meta[0]).file_size > 8_000_000:
        raise ValueError("Expected one DFDC part with unique names")
    prefix = meta[0][:-len("metadata.json")]
    data = json.loads(archive.read(meta[0]))
    if names != {prefix+n for n in data} | set(meta):
        raise ValueError("Archive contents differ from metadata")
    for name, info in data.items():
        if not re.fullmatch(r"[a-z]{10}\.mp4",name) or info["label"] not in ("REAL","FAKE"):
            raise ValueError("Invalid DFDC record")
        if not 0 < archive.getinfo(prefix+name).file_size <= 128_000_000:
            raise ValueError("Unexpected video size")
    return data, prefix


def choose(data, blocked):
    families = defaultdict(list)
    for name, info in data.items():
        if info["label"] == "FAKE":
            origin = info.get("original")
            if origin in data and data[origin]["label"] == "REAL":
                families[origin].append(name)
    groups = sorted(p for p, edits in families.items() if not blocked.intersection([p,*edits]))
    rng = random.Random(38)
    rng.shuffle(groups)
    if len(groups) < 2:
        raise ValueError("Insufficient independent source groups")
    validation = max(1,round(len(groups)*.2))
    for i, real in enumerate(groups):
        split = "val" if i < validation else "train"
        yield real, split, real, 0
        yield rng.choice(sorted(families[real])), split, real, 1


def augment(frames, seed):
    """Apply one spatial degradation consistently across a training clip."""
    rng = random.Random(seed)
    size = rng.choice((128,192,256))
    quality = rng.choice((55,70,85))
    result = []
    for rgb in frames:
        small = cv2.resize(rgb,(size,size),interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg",small[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,quality])
        if not ok:
            raise ValueError("JPEG encoding failed")
        bgr = cv2.imdecode(encoded,cv2.IMREAD_COLOR)
        result.append(cv2.resize(bgr,(320,320))[:,:,::-1])
    return np.stack(result)


def schedule(rows, epoch=0):
    pools = defaultdict(list)
    for r in rows:
        if r["split"] == "train":
            pools[r["source"],int(r["label"])].append(r)
    sources = sorted({k[0] for k in pools})
    if not sources or len(pools) != 2*len(sources):
        raise ValueError("Missing class")
    rng = random.Random(38+epoch)
    queues = defaultdict(list)
    for step in range(max(map(len,pools.values()))):
        for source in sources:
            for y in (0,1):
                key = source,y
                if not queues[key]:
                    queues[key] = pools[key].copy()
                    rng.shuffle(queues[key])
                yield dict(queues[key].pop(), augment_seed=rng.randrange(2**31) if (step+epoch)%2 else "")

def save(path, rows):
    with path.open("x",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(folder, out, part=None):
    assets = Path("artifacts/ffpp")
    manifest = assets/"phase33/phase33.csv"
    sample = folder/"train_sample_videos.zip"
    if digest(manifest) != TRAIN or digest(sample) != SAMPLE:
        raise ValueError("Wrong base manifest or DFDC sample")
    with manifest.open() as f:
        rows = [dict(r, family="") for r in csv.DictReader(f)]
    with zipfile.ZipFile(sample) as z:
        test, prefix = metadata(z)
        blocked = set(test) | {v.get("original") for v in test.values()}
        seen = {hashlib.sha256(z.read(prefix+n)).hexdigest() for n in test}
    for source, file in [("celeb",assets/"phase33/phase33-addon.zip"),("ffpp",assets/"phase22-kaggle.zip")]:
        with zipfile.ZipFile(file) as z:
            for r in rows:
                if r["source"] == source:
                    sha = hashlib.sha256(z.read(r["path"])).hexdigest()
                    if sha != r["sha256"] or sha in seen:
                        raise ValueError(r["path"])
                    seen.add(sha)
        print("Verified",source,flush=True)
    out.mkdir(exist_ok=False)
    report = {}
    if part:
        with zipfile.ZipFile(part) as z:
            data, prefix = metadata(z)
            if len(data)>10000 or sum(i.file_size for i in z.infolist())>16_000_000_000:
                raise ValueError("Expected a single part")
            hashes = {}
            for n in sorted(data):
                blob = z.read(prefix+n)
                if blob[4:8] != b"ftyp":
                    raise ValueError(n)
                hashes[n] = hashlib.sha256(blob).hexdigest()
            counts = Counter(hashes.values())
            blocked.update(n for n,h in hashes.items() if h in seen or counts[h]>1)
            additions = []
            for name, split, family, label in choose(data,blocked):
                additions.append(dict(source="dfdc",path="dfdc/"+name,split=split,
                                      label=str(label),sha256=hashes[name],family=family))
            rows.extend(additions)
            report.update(part_sha256=digest(part), part_videos=len(data), blocked_names=len(blocked & set(data)),
                          families=len(additions)//2)
            with zipfile.ZipFile(out/"phase38-addon.zip","x") as target:
                for r in additions:
                    target.writestr(r["path"],z.read(prefix+r["path"].split("/")[1]))
                save(out/"phase38.csv",rows)
                target.write(out/"phase38.csv","phase38.csv")
        with zipfile.ZipFile(out/"phase38-addon.zip") as check:
            for r in additions:
                if hashlib.sha256(check.read(r["path"])).hexdigest() != r["sha256"]:
                    raise ValueError("Failed package verification")
            if check.read("phase38.csv") != (out/"phase38.csv").read_bytes():
                raise ValueError("Manifest mismatch")
        report["addon_sha256"] = digest(out/"phase38-addon.zip")
    else:
        save(out/"phase38.csv", rows)
    draws = list(schedule(rows))
    save(out/"epoch0.csv",draws)
    report.update(counts=dict(Counter("/".join((r["source"],r["split"],r["label"])) for r in rows)),
                  unique_videos=len(rows), epoch_draws=len(draws), manifest_sha256=digest(out/"phase38.csv"))
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == "__main__":
    build(*map(Path,sys.argv[1:]))
