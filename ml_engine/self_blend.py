"""Self-blended training edits and shared degradations for 320 px face crops.

A genuine crop is blended with a slightly altered copy of itself inside a face mask, after
Shiohara and Yamasaki, "Detecting Deepfakes with Self-Blended Images" (CVPR 2022). The edit keeps
the scene, camera and compression of the genuine clip, so only blending traces separate the classes.
The mask here comes from five YuNet landmarks, a simplification of the paper's 81-point hull.
"""
import cv2
import numpy as np


def face_mask(marks, rng, size=320):
    """Soft face mask from right eye, left eye, nose and mouth corners."""
    eyes, mouth = marks[:2].mean(0), marks[3:].mean(0)
    down = mouth-eyes
    span = max(np.linalg.norm(down),np.linalg.norm(marks[1]-marks[0]),8)
    angle = np.arctan2(down[1],down[0])-np.pi/2
    kind = rng.choice(["full","inner","lower"],p=[.6,.25,.15])
    centre, half = {"full":(eyes+.55*down,(1.05,1.45)),"inner":(eyes+.5*down,(.8,1.0)),
                    "lower":(eyes+.95*down,(.75,.55))}[kind]
    t = np.linspace(0,2*np.pi,48,endpoint=False)
    # Low-frequency wobble keeps the outline smooth but irregular.
    wobble = 1+sum(rng.uniform(-.06,.06)*np.cos(k*t+rng.uniform(0,2*np.pi)) for k in (2,3,4))
    scale = rng.uniform(.85,1.15)
    x, y = half[0]*span*wobble*scale*np.cos(t), half[1]*span*wobble*scale*np.sin(t)
    points = np.stack([centre[0]+x*np.cos(angle)-y*np.sin(angle),centre[1]+x*np.sin(angle)+y*np.cos(angle)],1)
    mask = np.zeros((size,size),np.float32)
    cv2.fillPoly(mask,[np.round(points).astype(np.int32)],1.0)
    sigma = span*rng.uniform(.04,.22)
    return cv2.GaussianBlur(mask,(0,0),sigma)*rng.choice([.5,.75,1,1,1])


def alter(rgb, rng):
    """Mild colour and resolution mismatch between the two copies."""
    x = rgb.astype(np.float32)*rng.uniform(.9,1.1)+rng.uniform(-12,12,3)
    x = np.clip(x+(rng.uniform(.88,1.12)-1)*(x-x.mean()),0,255).astype(np.uint8)
    hsv = cv2.cvtColor(x,cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[...,0] = (hsv[...,0]+rng.integers(-5,6))%180
    hsv[...,1] = np.clip(hsv[...,1]*rng.uniform(.8,1.2),0,255)
    x = cv2.cvtColor(hsv.astype(np.uint8),cv2.COLOR_HSV2RGB)
    if rng.random()<.5:
        n, small = x.shape[0], int(x.shape[0]/rng.uniform(1.3,3))
        return cv2.resize(cv2.resize(x,(small,small),interpolation=cv2.INTER_AREA),(n,n),interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(x,(0,0),rng.uniform(.8,2))
    return cv2.addWeighted(x,1+(a:=rng.uniform(.2,.7)),soft,-a,0)


def self_blend(frames, marks, seed):
    """Edited copy of a clip with one parameter draw. None when a face was missed in any frame."""
    if not np.all(np.abs(marks).sum((1,2))>0):
        return None
    source_side = np.random.default_rng(seed).random()<.5
    result = []
    for rgb,points in zip(frames,marks,strict=True):
        rng = np.random.default_rng(seed)
        rng.random()
        mask = face_mask(points,rng,rgb.shape[0])[...,None]
        changed = alter(rgb,rng)
        source, target = (changed,rgb) if source_side else (rgb,changed)
        zoom, shift = rng.uniform(.96,1.04), rng.uniform((-.03,-.015),(.03,.015))*rgb.shape[0]
        c = points.mean(0)
        warp = np.float32([[zoom,0,c[0]*(1-zoom)+shift[0]],[0,zoom,c[1]*(1-zoom)+shift[1]]])
        source = cv2.warpAffine(source,warp,rgb.shape[1::-1],flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        result.append(np.clip(source*mask+target*(1-mask),0,255).astype(np.uint8))
    return np.stack(result)


def degrade(frames, seed):
    """Clip-consistent camera and platform variation, applied to both classes alike."""
    rng = np.random.default_rng(seed)
    flip, plain = rng.random()<.5, rng.random()<.25
    size, quality = int(rng.uniform(96,320)), int(rng.uniform(40,96))
    use_size, use_jpeg, use_light, use_sharp, use_zoom = rng.random(5)<(.5,.5,.5,.25,.5)
    gain, bias, gamma, tint = rng.uniform(.75,1.25), rng.uniform(-20,20), rng.uniform(.75,1.3), rng.uniform(.93,1.07,3)
    amount, zoom, corner = rng.uniform(.2,1), rng.uniform(.8,1), rng.random(2)
    result = []
    for x in frames:
        n = x.shape[0]
        if flip:
            x = x[:,::-1]
        if not plain:
            if use_zoom:
                k = int(n*zoom)
                a, b = ((n-k)*corner).astype(int)
                x = cv2.resize(x[a:a+k,b:b+k],(n,n),interpolation=cv2.INTER_LINEAR)
            if use_light:
                x = np.clip(255*(np.clip(x*tint*gain+bias,0,255)/255)**gamma,0,255).astype(np.uint8)
            if use_sharp:
                x = np.ascontiguousarray(x)
                x = cv2.addWeighted(x,1+amount,cv2.GaussianBlur(x,(0,0),1.2),-amount,0)
            if use_size:
                x = cv2.resize(cv2.resize(x,(size,size),interpolation=cv2.INTER_AREA),(n,n),interpolation=cv2.INTER_LINEAR)
            if use_jpeg:
                ok, data = cv2.imencode(".jpg",x[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,quality])
                if not ok:
                    raise ValueError("JPEG encoding failed")
                x = cv2.imdecode(data,cv2.IMREAD_COLOR)[:,:,::-1]
        result.append(x)
    return np.ascontiguousarray(np.stack(result))
