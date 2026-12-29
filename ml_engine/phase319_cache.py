"""Cache face crops, landmarks and crop statistics for the Phase 3.19 false alarm study.

python phase319_cache.py SHARD SHARDS   (paths below; no test video is read)
"""
import csv
import io
import random
import re
import sys
import zipfile
from pathlib import Path

import av
import cv2
import numpy as np
from av import VideoFrame

A = Path("artifacts/ffpp")
FF = Path("E:/Face forenscs")
CELEB = Path("E:/Datasets/Celeb-DF-v2.zip")
OUT = A/"phase319/cache"


def plan(rows, celeb_names, test):
    """Validation, unused genuine YouTube clips, then training clips (one edit per original)."""
    spare = sorted(n for n in celeb_names if re.fullmatch(r"YouTube-real/[0-9]+[.]mp4",n) and n not in test)
    items = [dict(source=r["source"],path=r["path"],split="val",label=int(r["label"])) for r in rows if r["split"]=="val"]
    items += [dict(source="celeb",path=n,split="spare",label=0) for n in spare]
    rng = random.Random(319)
    train = [r for r in rows if r["split"]=="train"]
    items += [dict(source=r["source"],path=r["path"],split="train",label=0) for r in train if r["label"]=="0"]
    for source,n in (("ffpp",720),("celeb",440),("dfdc",86)):
        pool = sorted((r["path"] for r in train if r["source"]==source and r["label"]=="1"))
        items += [dict(source=source,path=p,split="train",label=1) for p in rng.sample(pool,n)]
    return items


def face(detector, frame):
    """Same crop rule as face_crop.FaceCrop, also returning five landmarks in 320 px crop units."""
    w,h = frame.width,frame.height
    scale = min(1,640/max(w,h))
    size = (max(1,round(w*scale)),max(1,round(h*scale)))
    bgr = frame.reformat(width=size[0],height=size[1],format="bgr24").to_ndarray()
    detector.setInputSize(size)
    _,boxes = detector.detect(bgr)
    rgb = frame.to_ndarray(format="rgb24")
    marks, side, found = np.zeros((5,2),np.float32), min(w,h), 0
    if boxes is not None and len(boxes):
        b = max(boxes,key=lambda b:b[2]*b[3])
        x,y,bw,bh = map(float,b[:4])
        side = min(w,h,round(1.4*max(bw,bh)/scale))
        left = min(w-side,max(0,round((x+bw/2)/scale-side/2)))
        top = min(h-side,max(0,round((y+bh/2)/scale-side/2)))
        marks = (b[4:14].reshape(5,2)/scale-[left,top])*320/side
        rgb, found = rgb[top:top+side,left:left+side], 1
        frame = VideoFrame.from_ndarray(np.ascontiguousarray(rgb),format="rgb24")
    out = frame.reformat(width=320,height=320,format="rgb24").to_ndarray()
    return out,marks,side,found


def main(shard, shards):
    cv2.setNumThreads(1)
    with (A/"phase313/phase313.csv").open() as f:
        rows = list(csv.DictReader(f))
    celeb = zipfile.ZipFile(CELEB)
    test = {x.split()[1] for x in celeb.read("List_of_testing_videos.txt").decode().splitlines()}
    dfdc = zipfile.ZipFile(A/"phase313/phase313-addon.zip")
    items = plan(rows,celeb.namelist(),test)[shard::shards]
    if test & {r["path"] for r in items if r["source"]=="celeb"}:
        raise ValueError("Test clip selected")
    detector = cv2.FaceDetectorYN.create(str(A/"yunet.onnx"),"",(320,320),0.8)
    OUT.mkdir(parents=True,exist_ok=True)
    pixels = np.lib.format.open_memmap(OUT/f"x{shard}.npy","w+",np.uint8,(len(items),8,320,320,3))
    with (OUT/f"rows{shard}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,["source","path","split","label","ok","side","faces","sharp","luma","marks"])
        writer.writeheader()
        for i,r in enumerate(items):
            data = (FF/r["path"]) if r["source"]=="ffpp" else io.BytesIO((celeb if r["source"]=="celeb" else dfdc).read(r["path"]))
            with av.open(str(data) if isinstance(data,Path) else data) as c:
                stream = c.streams.video[0]
                stream.codec_context.thread_count = 2
                wanted = {k*(stream.frames-1)//7 for k in range(8)}
                got = [face(detector,x) for j,x in enumerate(c.decode(stream)) if j in wanted]
            ok = len(got)==8
            if ok:
                pixels[i] = np.stack([g[0] for g in got])
            gray = [cv2.cvtColor(g[0],cv2.COLOR_RGB2GRAY) for g in got] or [np.zeros((8,8),np.uint8)]
            writer.writerow(dict(r,ok=int(ok),side=np.median([g[2] for g in got]) if got else 0,faces=sum(g[3] for g in got),
                                 sharp=round(float(np.median([cv2.Laplacian(x,cv2.CV_64F).var() for x in gray])),2),
                                 luma=round(float(np.mean([x.mean() for x in gray])),2),
                                 marks=" ".join(f"{v:.1f}" for g in got for v in g[1].ravel())))
            if i%40==0:
                f.flush()
                print(shard,i,len(items),flush=True)
    pixels.flush()
    (OUT/f"done{shard}").touch()


if __name__=="__main__":
    main(int(sys.argv[1]),int(sys.argv[2]))
