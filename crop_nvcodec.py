#!/usr/bin/env python3
"""
GPU batch-cropper via PyNvCodec (no OpenCV!)
Dependencies: python3.9+, numpy, PyNvCodec
"""

import os, shutil
from glob import glob
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import PyNvCodec as nvc
import subprocess

# ─── CONFIG ─────────────────────────────────────────────────────────────
INPUT_DIR      = Path("videos")
OUTPUT_DIR     = Path("output/crop_nvcodec")
SAMPLE_FPS     = 1
TOLERANCE      = 5
EDGE_THRESH    = 10
MIN_CROP_RATIO = 0.10
DOWNSCALE      = 0.5
GPU_ID         = 0
MAX_WORKERS    = 4
# ──────────────────────────────────────────────────────────────────────────

def even(x): 
    return x + (x & 1)

def probe(path):
    dec = nvc.PyNvDecoder(str(path), GPU_ID)
    # returns (width, height, (fps_num, fps_den))
    return dec.Width(), dec.Height(), dec.Framerate()

def sample_frames(path, w, h):
    sw, sh = even(int(w*DOWNSCALE)), even(int(h*DOWNSCALE))
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-hwaccel", "cuda", "-i", str(path),
        "-vf", f"fps={SAMPLE_FPS},scale={sw}:{sh}",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    frame_bytes = sw*sh*3
    out = []
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        arr = np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)
        out.append(arr)
    proc.wait()
    return out

def to_gray(rgb):
    return (0.299*rgb[...,0] + 0.587*rgb[...,1] + 0.114*rgb[...,2]).astype(np.float32)

def convolve2d(img, kernel):
    k = kernel.shape[0]//2
    padded = np.pad(img, k, mode='edge')
    out = np.empty_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded[i:i+2*k+1, j:j+2*k+1]
            out[i,j] = np.sum(region * kernel)
    return out

# 3×3 Sobel kernels
Sx = np.array([[ 1, 0, -1],
               [ 2, 0, -2],
               [ 1, 0, -1]], dtype=np.float32)
Sy = np.array([[ 1,  2,  1],
               [ 0,  0,  0],
               [-1, -2, -1]], dtype=np.float32)

def detect_median(path, w, h):
    rects = []
    for small in sample_frames(path, w, h):
        sh, sw = small.shape[:2]
        border = np.vstack([small[0], small[-1],
                            small[:,0], small[:,-1]])
        med = np.median(border, axis=0).astype(np.int16)
        diff = np.abs(small.astype(np.int16) - med).sum(axis=2)
        coords = np.column_stack(np.where(diff > TOLERANCE))
        if coords.size:
            y0,x0 = coords.min(axis=0)
            y1,x1 = coords.max(axis=0)
            rects.append((x0,y0,x1-x0,y1-y0))
    if not rects:
        return None
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[0]+r[2] for r in rects)
    y1 = max(r[1]+r[3] for r in rects)
    scale = 1/DOWNSCALE
    return (int(x0*scale), int(y0*scale),
            int((x1-x0)*scale), int((y1-y0)*scale))

def detect_gradient(path, w, h):
    heat = None
    for small in sample_frames(path, w, h):
        gray = to_gray(small)
        gx = convolve2d(gray, Sx)
        gy = convolve2d(gray, Sy)
        edges = np.hypot(gx, gy)
        heat = edges if heat is None else heat + edges
    if heat is None:
        return None
    norm = ((heat - heat.min()) / (heat.ptp() + 1e-6) * 255).astype(np.uint8)
    mask = (norm > EDGE_THRESH)
    # fill small holes (≤100px) by flood‐fill
    from collections import deque
    visited = np.zeros_like(mask)
    h0,w0 = mask.shape
    def flood(i,j):
        q=deque([(i,j)]); cells=[]
        while q:
            y,x = q.popleft()
            if y<0 or y>=h0 or x<0 or x>=w0: continue
            if visited[y,x] or mask[y,x]: continue
            visited[y,x]=1; cells.append((y,x))
            for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
                q.append((y+dy,x+dx))
        return cells
    for iy in range(h0):
        for ix in range(w0):
            if not mask[iy,ix] and not visited[iy,ix]:
                cells = flood(iy,ix)
                if len(cells)<=100:
                    for yy,xx in cells:
                        mask[yy,xx] = True
    coords = np.column_stack(np.where(mask))
    if coords.size==0:
        return None
    y0,x0 = coords.min(axis=0)
    y1,x1 = coords.max(axis=0)
    scale = 1/DOWNSCALE
    return (int(x0*scale), int(y0*scale),
            int((x1-x0)*scale), int((y1-y0)*scale))

def crop_gpu(src, rect, dst, w, h, fr):
    x,y,ww,hh = rect
    x,y = max(0,x), max(0,y)
    ww,hh = min(ww, w-x), min(hh, h-y)
    dec = nvc.PyNvDecoder(str(src), GPU_ID)
    fmt = nvc.PixelFormat.NV12
    # use a fixed 5 Mbps bitrate
    enc = nvc.PyNvEncoder({
        'preset':'fast',
        'rc':'cbr',
        'bitrate':'5000000',
        'fps':f"{fr[0]}/{fr[1]}"},
        GPU_ID, fmt, width=ww, height=hh)
    map_x = np.arange(x, x+ww, dtype=np.float32).reshape(1,-1)
    map_y = np.arange(y, y+hh, dtype=np.float32).reshape(-1,1)
    resizer = nvc.PySurfaceRemapper(map_x, map_y, GPU_ID)
    with open(dst,'wb') as out:
        while True:
            surf = dec.DecodeSingleSurface()
            if surf.Empty(): break
            cropped = resizer.Execute(surf)
            pkt = enc.EncodeSingleSurface(cropped)
            if pkt.size: out.write(pkt)

def process_one(src):
    fname = Path(src).name
    dst   = OUTPUT_DIR / fname
    w,h,fr = probe(src)
    rect = detect_median(src,w,h); method='median'
    if not rect or (w-rect[2])/w<MIN_CROP_RATIO:
        r2 = detect_gradient(src,w,h)
        if r2 and (w-r2[2])/w>=MIN_CROP_RATIO:
            rect,method = r2,'gradient'
        else:
            rect=None
    if rect:
        crop_gpu(src,rect,dst,w,h,fr)
        return f"{fname}: crop[{method}] {rect}"
    else:
        shutil.copy2(src,dst)
        return f"{fname}: no-crop copied"

def main():
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    videos = sorted(glob(str(INPUT_DIR/"*.mp4")))
    with ProcessPoolExecutor(MAX_WORKERS) as pool:
        for msg in pool.map(process_one, videos):
            print(msg)

if __name__=="__main__":
    main()
