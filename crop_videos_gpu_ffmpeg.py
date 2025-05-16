#!/usr/bin/env python3
"""
GPU‐accelerated batch cropper via FFmpeg
───────────────────────────────────────
 • CPU: detect per‐video crop rect via median, uniformity & gradient
 • GPU: ffmpeg hwaccel cuda + CUVID “-crop” decoder option + h264_nvenc
 • Parallel at the file level—no Python<->CUDA roundtrips
"""

import os
import sys
import time
import subprocess
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

# ── CONFIG ───────────────────────────────────────────────────────────────
INPUT_DIR    = Path("videos")
OUTPUT_DIR   = Path("output/gpu_ffmpeg")
MAX_WORKERS  = os.cpu_count() or 4

# detection params
SAMPLE_FPS   = 1          # fps to sample for detection
DOWNSCALE    = 0.5        # analyze at 50% resolution
TOLERANCE    = 5          # median‐border diff threshold
EDGE_THRESH  = 10         # Sobel gradient threshold
UNIFORM_FRAC = 0.10       # fraction of max variance to mark “content”
MIN_RATIO    = 0.10       # need ≥10% trim to actually crop

# **Use the system ffmpeg** (must be the one you tested manually)
FFMPEG = "/home/quantium/ffmpeg-npp-install/bin/ffmpeg"
GLOBAL_ARGS  = ["-y", "-nostdin", "-hide_banner", "-loglevel", "error"]
# ──────────────────────────────────────────────────────────────────────────

def even(x: int) -> int:
    return x + (x & 1)

def ffprobe_size(path: str) -> (int, int):
    out = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0", path
    ], text=True).split(',')
    return int(out[0]), int(out[1])

def iter_frames(path: str, w: int, h: int):
    """Yield downscaled RGB frames for detection."""
    sw, sh = even(int(w * DOWNSCALE)), even(int(h * DOWNSCALE))
    cmd = [FFMPEG, *GLOBAL_ARGS,
           "-i", path,
           "-vf", f"fps={SAMPLE_FPS},scale={sw}:{sh}",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=sw*sh*3)
    frame_bytes = sw * sh * 3
    try:
        while True:
            buf = p.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)
    finally:
        p.stdout.close()
        p.wait()

def detect_uniform_crop(path: str):
    """
    Detect padding by looking for low-variance bands at edges.
    Returns (x0, y0, w, h) in DOWNscaled coords or None.
    """
    w, h = ffprobe_size(path)
    row_var = np.zeros(h//2, dtype=np.float64)
    col_var = np.zeros(w//2, dtype=np.float64)
    count = 0

    for f in iter_frames(path, w, h):
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        rv = gray.var(axis=1)
        cv = gray.var(axis=0)
        row_var[:len(rv)] += rv
        col_var[:len(cv)] += cv
        count += 1

    if count == 0:
        return None

    row_var /= count
    col_var /= count

    thr_r = row_var.max() * UNIFORM_FRAC
    thr_c = col_var.max() * UNIFORM_FRAC

    ys = np.where(row_var > thr_r)[0]
    xs = np.where(col_var > thr_c)[0]
    if ys.size == 0 or xs.size == 0:
        return None

    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    return (x0, y0, x1 - x0, y1 - y0)

def detect_crop(path: str):
    """
    Composite detection:
      1) median‐border,
      2) uniformity,
      3) Sobel‐gradient.
    Returns (x, y, w, h) in full‐res coords, or None.
    """
    w, h = ffprobe_size(path)
    rects = []

    # 1) median‐border detection
    for f in iter_frames(path, w, h):
        edges = np.vstack([f[0], f[-1], f[:,0], f[:,-1]])
        med = np.median(edges, axis=0)
        diff = np.abs(f.astype(np.int16) - med.astype(np.int16)).sum(2)
        ys, xs = np.where(diff > TOLERANCE)
        if xs.size:
            x0, x1 = xs.min(), xs.max()
            y0, y1 = ys.min(), ys.max()
            rects.append((x0,y0,x1-x0,y1-y0))
    if rects:
        x0 = min(r[0] for r in rects)
        y0 = min(r[1] for r in rects)
        x1 = max(r[0]+r[2] for r in rects)
        y1 = max(r[1]+r[3] for r in rects)
        return (
            even(int(x0/DOWNSCALE)),
            even(int(y0/DOWNSCALE)),
            even(int((x1-x0)/DOWNSCALE)),
            even(int((y1-y0)/DOWNSCALE))
        )

    # 2) uniformity-based detection
    uni = detect_uniform_crop(path)
    if uni:
        x0,y0,cw,ch = uni
        return (
            even(int(x0/DOWNSCALE)),
            even(int(y0/DOWNSCALE)),
            even(int(cw/DOWNSCALE)),
            even(int(ch/DOWNSCALE))
        )

    # 3) Sobel‐gradient fallback
    heat = None
    for f in iter_frames(path, w, h):
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, 3)
        sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, 3)
        mag = cv2.magnitude(sx, sy)
        heat = mag if heat is None else heat + mag

    if heat is None:
        return None

    norm = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(norm, EDGE_THRESH, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15,15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    x,y,cw,ch = cv2.boundingRect(max(cnts, key=lambda c: cv2.contourArea(c)))
    return (
        even(int(x/DOWNSCALE)),
        even(int(y/DOWNSCALE)),
        even(int(cw/DOWNSCALE)),
        even(int(ch/DOWNSCALE))
    )

def process_one(path: Path):
    out = OUTPUT_DIR / path.name
    crop = detect_crop(str(path))
    if not crop:
        shutil.copy2(path, out)
        return f"{path.name}: no-crop → copied"

    x, y, cw, ch = crop
    iw, ih       = ffprobe_size(str(path))

    # build removal amounts for CUVID <top>x<bottom>x<left>x<right>
    top    = even(y)
    bottom = even(ih - y - ch)
    left   = even(x)
    right  = even(iw - x - cw)
    crop_str = f"{top}x{bottom}x{left}x{right}"

    cmd = [
        FFMPEG, *GLOBAL_ARGS,
        "-hwaccel", "cuda",
        "-hwaccel_device", "0",
        "-hwaccel_output_format", "cuda",
        "-c:v", "h264_cuvid",
        "-crop", crop_str,
        "-i", str(path),
        "-c:v", "h264_nvenc", "-preset", "p7", "-b:v", "5M",
        "-c:a", "copy", str(out)
    ]
    subprocess.run(cmd, check=True)
    return f"{path.name}: cropped {cw}x{ch}+{x}+{y} with NVENC"

def main():
    if not INPUT_DIR.exists():
        print("Input dir not found", file=sys.stderr)
        sys.exit(1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(INPUT_DIR.glob("*.mp4"))
    start = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for msg in ex.map(process_one, files):
            print(msg)
    print(f"✅ All done in {time.time()-start:.1f}s")

if __name__=="__main__":
    main()
