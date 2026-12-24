"""Read-only analysis of Phase 3.10 predictions and Phase 3.7 crop measurements."""
import csv
import hashlib
import json
import sys
from pathlib import Path

FILES = {
    "dfdc": "cfa5bbd02824785b34f508d2fd042e8440154a8ba67cd06819983b1f834bb751",
    "celeb": "20e3aa935a6fd901767eeb71513d85789b15e6d7835b20e47961686a631280cc",
    "ffpp": "dbd54b1380d6aadbb700cdb41f77f17e3a82d053747fd2a02c5df6af91e57792",
}
AUDIT = "7664dad5a3d7674868ce1599d8ccc88eef71a36288548909e79eb7afac4d21e5"


def read(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected benchmark file {path}")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def enrich(r, dataset):
    score, label = float(r["phase39"]), int(r["label"])
    if not 0 <= score <= 1 or label not in (0,1) or int(r["prediction"]) != (score >= .48):
        raise ValueError("Invalid score or prediction")
    status = ("correct", "new", "recovered", "persistent")
    previous = (float(r["phase34"]) >= .48) != label
    wrong = (score >= .48) != label
    return dict(r, dataset=dataset, group=r["path"].split("/")[0] if dataset!="dfdc" else dataset,
                outcome=("miss" if label else "alarm") if wrong else "correct",
                change=status[2*previous+wrong], web_prediction=int(score >= .50))


def stats(rows):
    result = dict(videos=len(rows), web_changes=sum(int(r["prediction"])!=r["web_prediction"] for r in rows))
    for label, kind in [("1","miss"),("0","alarm")]:
        group = [r for r in rows if r["label"]==label]
        errors = [r for r in group if r["outcome"]==kind]
        result[kind] = dict(total=len(group), errors=len(errors),
            persistent=sum(r["change"]=="persistent" for r in errors),
            new=sum(r["change"]=="new" for r in errors),
            corrected=sum(r["change"]=="recovered" for r in group),
            all_faces=sum(int(r["face_frames"])==8 for r in errors),
            extreme=sum(float(r["phase39"]) < .1 if label=="1" else float(r["phase39"]) >= .9 for r in errors),
            near=sum(.38 <= float(r["phase39"]) < .58 for r in errors),
            web_errors=sum(r["web_prediction"] != int(label) for r in group))
    return result


def run(assets, out):
    audit = {r["path"]:r for r in read(assets/"phase37/audit.csv",AUDIT)}
    rows = []
    for key, digest in FILES.items():
        rows.extend(enrich(r,key) for r in read(assets/"phase310-results"/(key+".csv"),digest))
    if len({r["sha256"] for r in rows}) != 1618 or len(rows)!=1618:
        raise ValueError("Incomplete benchmark")
    report = {"overall":stats(rows)}
    for field in ("dataset","group"):
        report[field] = {k:stats([r for r in rows if r[field]==k]) for k in sorted({r[field] for r in rows})}
    edits = [r for r in rows if r["dataset"]=="dfdc" and r["label"]=="1"]
    for measure in ("width","sharpness"):
        ordered = sorted(edits,key=lambda r:float(audit[r["path"]][measure]))
        report[measure] = [stats(ordered[i:i+81])["miss"] for i in range(0,len(edits),81)]
    out.mkdir(exist_ok=False)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    for filename,selected in (("errors",[r for r in rows if r["outcome"]!="correct"]),
                              ("web-differences",[r for r in rows if int(r["prediction"])!=r["web_prediction"]])):
        with (out/(filename+".csv")).open("x",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
    print(report["overall"])
    for k,v in report["group"].items():
        print(k,v["miss"]["errors"],v["alarm"]["errors"],v["videos"])
    for k in ("width","sharpness"):
        print(k,[r["errors"] for r in report[k]])


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
