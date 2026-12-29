"""Build the private Phase 2.3 input from the same splits as Phase 2.2."""
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

METHODS = ("real", "deepfakes", "FaceSwap", "Face2Face", "NeuralTextures")


def manifest(root, assets):
    seen, expected = set(), {}
    for split, count in (("train", 720), ("val", 140), ("test", 140)):
        pairs = json.loads((assets / "splits" / f"{split}.json").read_text())
        ids = {i for pair in pairs for i in pair}
        if len(ids) != count or len(pairs)*2 != count or seen & ids:
            raise ValueError(split)
        seen.update(ids)
        for a, b in pairs:
            for x, y in ((a,b), (b,a)):
                if not (x.isdigit() and len(x) == 3):
                    raise ValueError(x)
                for m in METHODS:
                    expected[f"{m}/{x if m == 'real' else x+'_'+y}.mp4"] = (split, m)
    with (root / "phase2-manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 5000 or {r["path"]:(r["split"],r["method"]) for r in rows} != expected:
        raise ValueError("Unexpected split or method")
    test = sorted(p for p in expected if expected[p][0] == "test")
    with zipfile.ZipFile(assets / "phase22-kaggle.zip") as z:
        if {p for p in z.namelist() if p.endswith(".mp4")} != set(expected) - set(test):
            raise ValueError("Phase 2.2 inputs disagree with split")
    return test


def package(root, assets):
    paths = manifest(root, assets)
    hashes = {p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths}
    if len(set(hashes.values())) != 700:
        raise ValueError("Duplicate videos")
    dest = assets / "phase23-test.zip"
    with zipfile.ZipFile(dest, "x") as z:
        z.writestr("phase23.json", json.dumps(hashes, sort_keys=True))
        z.write(assets/"yunet.onnx", "yunet.onnx")
        for p in paths:
            z.write(root/p, p)
    with zipfile.ZipFile(dest) as z:
        if z.testzip() or len(z.namelist()) != 702:
            raise ValueError("Archive verification failed")
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    package(*map(Path, sys.argv[1:]))
