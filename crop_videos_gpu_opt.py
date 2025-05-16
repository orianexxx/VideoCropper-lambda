#!/usr/bin/env python3
"""
Ultra-fast CPU batch cropper (tuned)
──────────────────────────────────────
• Multi-process sampling & FFmpeg piping
• Lower sample FPS & resolution for analysis
• Use libx264 ultrafast preset for encoding
"""

import os, sys, time, shutil, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from glob import glob

import numpy as np
import cv2

# ── CONFIG ────────────────────────────────────────────────────────────────
INPUT_DIR    = Path("videos")
OUTPUT_DIR   = Path("output/cropped_ultrafast_cpu")
SAMPLE_FPS   = 0.5           # drop to 0.5 FPS for fewer frames
DOWNSCALE    = 0.25          # quarter resolution for analysis
TOLERANCE    = 5
EDGE_THRESH  = 10
MIN_RATIO    = 0.10          # require ≥10% trim
MAX_WORKERS  = os.cpu_count() or 4
FFMPEG       = "ffmpeg"
FFPROBE      = "ffprobe"
# ─────────────────────────────────────────────────────────────────────────────

def ffprobe_json(path):
    out = subprocess.check_output([
        FFPROBE, "-v", "error",
        "-print_format", "json",
        "-show_streams", "-show_format",
        str(path)
    ], text=True)
    return __import__("json").loads(out)

def video_info(path):
    meta = ffprobe_json(path)
    vs = next(s for s in meta["streams"] if s["codec_type"]=="video")
    return int(vs["width"]), int(vs["height"]), float(meta["format"]["duration"])

def even(x): return x + (x & 1)

def iter_sampled_frames(path, w, h):
    sw, sh = even(int(w*DOWNSCALE)), even(int(h*DOWNSCALE))
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error",
        "-i", str(path),
        "-vf", f"fps={SAMPLE_FPS},scale={sw}:{sh}",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo", "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=sw*sh*3)
    frame_bytes = sw*sh*3
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)
    finally:
        proc.stdout.close()
        proc.wait()

def detect_crop(path):
    w, h, _ = video_info(path)
    # median-border
    rects = []
    for small in iter_sampled_frames(path, w, h):
        edges = np.vstack([small[0], small[-1], small[:,0], small[:,-1]])
        med = np.median(edges, axis=0)
        diff = np.abs(small.astype(np.int16) - med.astype(np.int16)).sum(2)
        m = diff > TOLERANCE
        coords = np.column_stack(np.where(m))
        if coords.size:
            y0,x0 = coords.min(0)
            y1,x1 = coords.max(0)
            rects.append((x0,y0,x1-x0,y1-y0))
    if rects:
        x0 = min(r[0] for r in rects)
        y0 = min(r[1] for r in rects)
        w1 = max(r[0]+r[2] for r in rects)
        h1 = max(r[1]+r[3] for r in rects)
        r = (int(x0/DOWNSCALE), int(y0/DOWNSCALE),
             int((w1-x0)/DOWNSCALE), int((h1-y0)/DOWNSCALE))
    else:
        # gradient fallback
        heat = None
        for small in iter_sampled_frames(path, w, h):
            gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
            sx = cv2.Sobel(gray, cv2.CV_32F,1,0,3)
            sy = cv2.Sobel(gray, cv2.CV_32F,0,1,3)
            mag = cv2.magnitude(sx, sy)
            heat = mag if heat is None else heat + mag
        if heat is None:
            return None
        norm = cv2.normalize(heat, None, 0,255,cv2.NORM_MINMAX).astype(np.uint8)
        _, m = cv2.threshold(norm, EDGE_THRESH, 255, cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (15,15))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        cnts,_ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        x,y,w0,h0 = cv2.boundingRect(max(cnts, key=lambda c: cv2.contourArea(c)))
        r = (even(int(x/DOWNSCALE)), even(int(y/DOWNSCALE)),
             even(int(w0/DOWNSCALE)), even(int(h0/DOWNSCALE)))
    # check ratio
    x,y,ww,hh = r
    if (w-ww)/w < MIN_RATIO and (h-hh)/h < MIN_RATIO:
        return None
    return r

def crop_video(src):
    dst = OUTPUT_DIR / src.name
    rect = detect_crop(src)
    if rect:
        x,y,ww,hh = rect
        vf = f"crop={ww}:{hh}:{x}:{y}"
        cmd = [
            FFMPEG, "-hide_banner", "-loglevel", "error",
            "-i", str(src),
            "-vf", vf,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-c:a", "copy",
            str(dst)
        ]
        subprocess.run(cmd, check=True)
        return f"{src.name}: crop → {rect}"
    else:
        shutil.copy2(src, dst)
        return f"{src.name}: no-crop"

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vids = sorted(INPUT_DIR.glob("*.mp4"))
    start = time.time()
    print(f"Processing {len(vids)} videos with {MAX_WORKERS} workers…", file=sys.stderr)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for msg in ex.map(crop_video, vids):
            print(msg)
    print(f"✅ Finished in {time.time()-start:.1f}s")

if __name__=="__main__":
    main()
