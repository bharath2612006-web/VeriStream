"""Phase 4.1: cache XLS-R speech features for the audio detector.

python audio_features.py AUDIO OUT SET    SET: train, dev, itw-tune, itw-test or a set of audio_sources.py, or one with -aug

Every clip becomes the time average of all 25 hidden layers over four seconds of 16 kHz mono audio.
In-the-Wild speakers are divided by a fixed hash of the name. Score itw-test only with a frozen detector.
Altered clips (-aug) of every set but train also get a random tone balance, because tone balance alone separates much of
In-the-Wild.
"""
import csv
import hashlib
import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np

import audio_sources

RATE, SAMPLES, BATCH = 16000, 64000, 16
XLSR = "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0"
WILD = "release_in_the_wild/"


def half(speaker):
    """tune or test. All clips of one In-the-Wild speaker fall on the same side."""
    return "test" if hashlib.sha256(("phase41:"+speaker).encode()).digest()[0]%2 else "tune"


def decode(blob):
    """Any audio container to 16 kHz mono float samples."""
    with av.open(io.BytesIO(blob)) as f:
        resampler = av.AudioResampler("flt","mono",RATE)
        parts = [o.to_ndarray()[0] for frame in f.decode(audio=0) for o in resampler.resample(frame)]
        parts += [o.to_ndarray()[0] for o in resampler.resample(None)]
    x = np.concatenate(parts) if parts else np.zeros(0,np.float32)
    if len(x)<RATE//10:
        raise ValueError("Clip shorter than 0.1 seconds")
    return x.astype(np.float32)


def window(x, rng=None):
    """Four seconds from the middle, or a random place in training. Short clips repeat."""
    if len(x)<SAMPLES:
        return np.tile(x,SAMPLES//len(x)+1)[:SAMPLES]
    start = (len(x)-SAMPLES)//2 if rng is None else int(rng.integers(len(x)-SAMPLES+1))
    return x[start:start+SAMPLES]


def codec(x, name, rate, bitrate):
    """Round trip through a lossy codec, as after a phone call or an upload."""
    data = io.BytesIO()
    with av.open(data,"w",format=dict(libmp3lame="mp3",aac="adts")[name]) as f:
        stream = f.add_stream(name,rate=rate,layout="mono")
        stream.bit_rate = bitrate
        to = av.AudioResampler(stream.format.name if stream.format else "fltp","mono",rate,frame_size=stream.frame_size or 1024)
        frame = av.AudioFrame.from_ndarray(x[None].astype(np.float32),format="flt",layout="mono")
        frame.sample_rate = RATE
        for part in [*to.resample(frame),*to.resample(None)]:
            part.pts = None
            f.mux(stream.encode(part))
        f.mux(stream.encode(None))
    y = decode(data.getvalue())
    return np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)]


def augment(x, seed):
    """Recording and platform variation. The same distribution applies to genuine and synthetic speech."""
    rng = np.random.default_rng(seed)
    x = x/max(1e-4,np.abs(x).max())*rng.uniform(.2,.95)
    if rng.random()<.5:
        # Coloured noise at 10 to 35 dB signal-to-noise ratio.
        spectrum = np.fft.rfft(rng.standard_normal(len(x)))
        spectrum /= np.maximum(1,np.arange(len(spectrum)))**rng.uniform(0,.8)
        noise = np.fft.irfft(spectrum,len(x))
        x = x+noise*np.sqrt((x**2).mean()/max(1e-12,(noise**2).mean())/10**(rng.uniform(10,35)/10))
    if rng.random()<.5:
        # Limited bandwidth with a soft edge.
        spectrum, f = np.fft.rfft(x), np.fft.rfftfreq(len(x),1/RATE)
        low, high = rng.uniform(20,300), rng.uniform(3000,7500)
        x = np.fft.irfft(spectrum/(1+(low/np.maximum(f,1))**4)/(1+(f/high)**12),len(x))
    if rng.random()<.6:
        name = str(rng.choice(["libmp3lame","aac"]))
        x = codec(np.clip(x,-1,1).astype(np.float32),name,int(rng.choice([16000,22050,44100])),int(rng.choice([32000,48000,64000,128000])))
    return np.clip(x,-1,1).astype(np.float32)


def balance(x, seed):
    """Random smooth equalizer, about 6 dB either way over nine points, so average tone colour says little."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(len(x),1/RATE)
    gain = np.interp(np.log2(np.maximum(f,60)),np.linspace(np.log2(60),np.log2(RATE/2),9),rng.normal(0,6,9))
    y = np.fft.irfft(np.fft.rfft(x)*10**(gain/20),len(x))
    return (y/max(1,np.abs(y).max())).astype(np.float32)


def rows(audio, name):
    """Clip list with label 1 for synthetic speech, and the archive that holds it."""
    name = name.removesuffix("-aug")
    if name in audio_sources.SETS:
        return audio_sources.clips(audio,name)
    if name.startswith("itw-"):
        archive = zipfile.ZipFile(audio/"in-the-wild/release_in_the_wild.zip")
        with archive.open(WILD+"meta.csv") as f:
            items = [dict(path=WILD+r["file"],label=int(r["label"]=="spoof"),speaker=r["speaker"],system="")
                     for r in csv.DictReader(io.TextIOWrapper(f,"utf8")) if half(r["speaker"])==name[4:]]
        return archive, items
    part = dict(train=("train","trn"),dev=("dev","trl"))[name]
    archive = zipfile.ZipFile(audio/"asvspoof2019/LA.zip")
    text = archive.read(f"LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{part[0]}.{part[1]}.txt").decode()
    items = []
    for line in text.splitlines():
        speaker, clip, _, system, key = line.split()
        items.append(dict(path=f"LA/ASVspoof2019_LA_{part[0]}/flac/{clip}.flac",label=int(key=="spoof"),speaker=speaker,system=system))
    return archive, items


def encoder(audio):
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    path = audio/"xls-r-300m/pytorch_model.bin"
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=XLSR:
            raise ValueError("XLS-R checksum mismatch")
    config = Wav2Vec2Config.from_pretrained(audio/"xls-r-300m")
    config.apply_spec_augment = False
    model = Wav2Vec2Model(config)
    state = {k.removeprefix("wav2vec2."):v for k,v in torch.load(path,map_location="cpu",weights_only=True).items() if k.startswith("wav2vec2.")}
    # Older files name the two weight normalization tensors differently.
    names = {"weight_g":"parametrizations.weight.original0","weight_v":"parametrizations.weight.original1"}
    state = {".".join([*k.split(".")[:-1],names[k.split(".")[-1]]]) if k.split(".")[-1] in names else k:v for k,v in state.items()}
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def pooled(model, clips, device):
    """N,64000 samples to N,25,1024 time-averaged layers. Inputs are standardized as XLS-R expects."""
    import torch
    x = torch.from_numpy(np.stack(clips)).to(device)
    x = (x-x.mean(1,keepdim=True))/(x.var(1,keepdim=True,unbiased=False)+1e-7).sqrt()
    return torch.stack([h.mean(1) for h in model(x,output_hidden_states=True).hidden_states],1).float().cpu().numpy()


def main(audio, out, name):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    archive, items = rows(audio,name)
    out.mkdir(parents=True,exist_ok=True)
    target, mark = out/f"{name}.npy", out/f"{name}.done"
    with (out/f"{name}.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,["path","label","speaker","system"])
        w.writeheader()
        w.writerows(items)
    first = int(mark.read_text()) if mark.is_file() else 0
    shape = (len(items),25,1024)
    store = np.lib.format.open_memmap(target,"r+" if first else "w+",dtype=np.float16,shape=None if first else shape)
    if store.shape!=shape:
        raise ValueError("Cache belongs to another clip list")
    model, start = encoder(audio).to(device), time.time()
    first_set = name.startswith("train")
    train = name.removesuffix("-aug").endswith("train")

    def load(i, blob):
        x = window(decode(blob),np.random.default_rng([41,i]) if train else None)
        if not name.endswith("-aug"):
            return x
        return augment(x if first_set else balance(x,[43,i]),[42,i])
    with ThreadPoolExecutor(3) as pool, torch.inference_mode():
        batches = [range(a,min(a+BATCH,len(items))) for a in range(first,len(items),BATCH)]
        # Archive reads stay on this thread. Decoding runs one batch ahead.
        submit = lambda b:[pool.submit(load,i,archive.read(items[i]["path"])) for i in b]
        following = submit(batches[0]) if batches else None
        for n,b in enumerate(batches,1):
            current, following = following, submit(batches[n]) if n<len(batches) else None
            y = pooled(model,[c.result() for c in current],device)
            if not np.isfinite(y).all() or np.abs(y).max()>6e4:
                raise ValueError("Invalid features")
            store[b.start:b.stop] = y
            if n%50==0 or n==len(batches):
                store.flush()
                mark.write_text(str(b.stop))
                print(name,b.stop,len(items),round(time.time()-start),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
