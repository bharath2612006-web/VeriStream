"""Summarize the frozen DFDC replay with paired and source-level diagnostics."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

T = .48


def compare(rows):
    real = {r["path"]:r["score"] for r in rows if not r["label"]}
    families = defaultdict(list)
    for r in rows:
        if r["label"]:
            families[r["source"]].append(r["score"])
    misses = [r for r in rows if r["label"] and r["score"] < T]
    paired = [(s,real[n]) for n,scores in families.items() if n in real for s in scores]
    distinct = [scores for scores in families.values() if len(scores)>1]
    result = dict(fake_sources=len(families), multiple_edits=len(distinct),
                  mixed_outcomes=sum(min(v)<T<=max(v) for v in distinct),
                  all_missed=sum(max(v)<T for v in families.values()),
                  matched_edits=len(paired), higher_than_original=sum(s>base for s,base in paired),
                  matched_misses=sum(s<T for s,base in paired),
                  missed_but_higher=sum(base<s<T for s,base in paired),
                  no_positive_frames=sum(r["votes"]==0 for r in misses),
                  all_faces=sum(r["faces"]==8 for r in misses))
    for field in ("width","sharpness"):
        ordered = sorted((r for r in rows if r["label"]), key=lambda r:r[field])
        result[field] = []
        for chunk in np.array_split(ordered,4):
            result[field].append(dict(low=chunk[0][field],high=chunk[-1][field],count=len(chunk),
                                      misses=sum(r["score"]<T for r in chunk)))
    return result


def main(root):
    with (root/"audit.csv").open() as f:
        raw = list(csv.DictReader(f))
    rows = [{k:v if k in ("path","source") else float(v) for k,v in r.items()} for r in raw]
    if len(set(r["path"] for r in rows))!=400 or len(rows)!=400 or sum(r["label"] for r in rows)!=323:
        raise ValueError("Incomplete audit")
    if any((r["replay"]>=T)!=(r["score"]>=T) for r in rows):
        raise ValueError("Check replay discrepancy")
    report = compare(rows)
    with (root/"misses.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(raw[0]))
        writer.writeheader()
        writer.writerows(r for r in raw if int(r["label"]) and float(r["score"])<T)
    (root/"diagnostics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
