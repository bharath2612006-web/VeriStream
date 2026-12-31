"""Phase 4.5: change clips the way social media and messaging apps do.

One clip passes through a chain of steps, each used at random: echo, background music, level changes, narrow bandwidth,
compression (MP3, AAC or Opus, sometimes twice) and short dropouts. Real and fake clips get the same distribution.
Echo and music are generated here, not recorded, so no extra data or licence is needed.
"""
import io

import av
import numpy as np

import audio_features as f


def mix(x, y, ratio):
    """Adds y at the given signal-to-noise ratio in dB."""
    return x+y*np.sqrt((x**2).mean()/max(1e-12,(y**2).mean())/10**(ratio/10))


def echo(x, rng):
    """A direct sound followed by decaying noise, as in a room."""
    n = int(f.RATE*rng.uniform(.1,.8))
    tail = rng.standard_normal(n)*10**(-3*np.arange(n)/n)
    tail *= np.sqrt(10**(-rng.uniform(3,15)/10)/(tail**2).sum())
    tail[0] = 1
    size = len(x)+n
    return np.fft.irfft(np.fft.rfft(x,size)*np.fft.rfft(tail,size),size)[:len(x)]


def music(n, rng):
    """Chords of decaying notes with overtones and a beat."""
    result, step = np.zeros(n), int(f.RATE*rng.uniform(.2,.6))
    base = 110*2**(rng.integers(12)/12)
    for a in range(0,n,step):
        t = np.arange(min(n-a,2*step))/f.RATE
        for note in rng.choice([0,2,4,7,9,12,16,19],3,replace=False):
            pitch = base*2**(note/12)
            result[a:a+len(t)] += sum(np.sin(2*np.pi*pitch*k*t+rng.uniform(0,6.3))/k for k in range(1,6))*np.exp(-t*rng.uniform(2,8))
        if rng.random()<.7:
            result[a:a+len(t)] += 2*rng.standard_normal(len(t))*np.exp(-t*60)
    return result


def opus(x, bitrate):
    data = io.BytesIO()
    with av.open(data,"w",format="ogg") as out:
        stream = out.add_stream("libopus",rate=48000,layout="mono")
        stream.bit_rate = bitrate
        to = av.AudioResampler("s16","mono",48000,frame_size=960)
        frame = av.AudioFrame.from_ndarray(np.round(np.clip(x,-1,1)*32767).astype(np.int16)[None],format="s16",layout="mono")
        frame.sample_rate = f.RATE
        for part in [*to.resample(frame),*to.resample(None)]:
            part.pts = None
            out.mux(stream.encode(part))
        out.mux(stream.encode(None))
    y = f.decode(data.getvalue())
    return np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)]


def compress(x, rng):
    x = np.clip(x,-1,1).astype(np.float32)
    kind = rng.choice(["opus","libmp3lame","aac"])
    if kind=="opus":
        return opus(x,int(rng.choice([16000,24000,32000,64000,96000])))
    return f.codec(x,str(kind),int(rng.choice([16000,22050,44100])),int(rng.choice([32000,48000,64000,128000])))


def media(x, seed):
    rng = np.random.default_rng(seed)
    x = np.asarray(x,np.float64)
    if rng.random()<.25:
        x = echo(x,rng)
    if rng.random()<.3:
        x = mix(x,music(len(x),rng),rng.uniform(5,25))
    if rng.random()<.2:
        x = mix(x,rng.standard_normal(len(x)),rng.uniform(10,35))
    if rng.random()<.2:
        # Dynamic range compression: loud parts are turned down.
        level = np.sqrt(np.convolve(x**2,np.ones(400)/400,"same"))+1e-4
        x = x*(level/level.max())**-rng.uniform(.2,.6)
    if rng.random()<.2:
        # Telephone bandwidth.
        spectrum, hz = np.fft.rfft(x), np.fft.rfftfreq(len(x),1/f.RATE)
        x = np.fft.irfft(spectrum*(hz<rng.uniform(3400,4000))*(hz>rng.uniform(0,300)),len(x))
    x = x/max(1e-4,np.abs(x).max())*rng.uniform(.2,1)
    for _ in range(int(rng.choice([0,1,2],p=[.3,.5,.2]))):
        x = compress(x,rng)
    if rng.random()<.1:
        # Lost packets.
        x = np.array(x)
        for a in rng.integers(len(x),size=rng.integers(1,8)):
            x[a:a+int(rng.uniform(.01,.04)*f.RATE)] = 0
    return np.clip(x,-1,1).astype(np.float32)
