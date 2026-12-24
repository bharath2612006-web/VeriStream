"""Summarize phase32.py outputs without fitting any thresholds."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
import sys

from phase31 import metrics


def read(folder, name, count):
    with (folder/name).open() as f:
        rows = list(csv.DictReader(f))
    if len(rows)!=count or len({r["path"] for r in rows})!=count:
        raise ValueError("Incomplete run")
    return [{k:float(v) if k!="path" else v for k,v in r.items()} for r in rows]


def profile(rows):
    votes = Counter(sum(r[f"s{i}"]>=.48 for i in range(8)) for r in rows)
    return dict(count=len(rows),all_faces=sum(r["hits"]==8 for r in rows),
                below_010=sum(r["original"]<.1 for r in rows),
                near_cutoff=sum(.4<=r["original"]<.48 for r in rows),
                positive_frame_histogram=[votes[i] for i in range(9)],
                medians={k:median(r[k] for r in rows) for k in
                         ["original","crop_px","sharpness","brightness"]})


def compare(rows,key):
    scores = [dict(label=r["label"],score=r[key]) for r in rows]
    result = metrics(scores,.48)
    result["recovered_fakes"] = sum(r["label"]==1 and r["base"]<.48<=r[key] for r in rows)
    result["lost_fakes"] = sum(r["label"]==1 and r[key]<.48<=r["base"] for r in rows)
    return result


def summarize(folder):
    dev = read(folder,"dev.csv",75)
    audit = read(folder,"audit.csv",518)
    result = dict(development={key:compare(dev,key) for key in ["base","dense","wide"]},
                  max_score_delta=max(abs(r["original"]-r["base"]) for r in audit))
    for group,y,p in [("miss",1,False),("hit",1,True),("false_alarm",0,True),("correct_real",0,False)]:
        result[group] = profile([r for r in audit if r["label"]==y and (r["original"]>=.48)==p])
    return result


if __name__=="__main__":
    folder=Path(sys.argv[1])
    output=json.dumps(summarize(folder),indent=2,allow_nan=False)
    (folder/"diagnostics.json").write_text(output)
    print(output)
