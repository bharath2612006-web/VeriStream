"""Prepare private Kaggle inputs from the local Phase 2 dataset."""
import csv
import json
import sys
import zipfile
from pathlib import Path


def package(root, assets, dest):
    with (root / "phase2-manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {}
    seen = set()
    for split, count in (("train",720),("val",140),("test",140)):
        pairs = json.loads((assets / "splits" / (split+".json")).read_text())
        ids = {i for pair in pairs for i in pair}
        if len(ids)!=count or seen & ids or not all(i.isdigit() for i in ids):
            raise ValueError(split)
        seen.update(ids)
        for a,b in pairs:
            for x,y in ((a,b),(b,a)):
                for m in ("real","deepfakes","FaceSwap","Face2Face","NeuralTextures"):
                    expected[f"{m}/{x if m=='real' else x+'_'+y}.mp4"]=(split,m)
    if len(rows)!=5000 or {r["path"]:(r["split"],r["method"]) for r in rows}!=expected:
        raise ValueError("Unexpected manifest")
    paths=sorted(p for p,(s,m) in expected.items() if s!="test")
    with zipfile.ZipFile(dest,"x",allowZip64=True) as z:
        z.write(assets/"yunet.onnx","yunet.onnx")
        z.writestr("phase22.json",json.dumps({p:expected[p] for p in paths}))
        for p in paths:
            z.write(root/p,p)
    with zipfile.ZipFile(dest) as z:
        if len(z.namelist())!=4302 or z.testzip() is not None:
            raise ValueError("Archive verification failed")
    print(dest, dest.stat().st_size, "bytes verified")


if __name__=="__main__":
    package(*map(Path,sys.argv[1:]))
