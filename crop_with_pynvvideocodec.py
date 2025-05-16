#!/usr/bin/env python3
import sys, os, time, subprocess, shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2
import PyNvVideoCodec as nvc   # use correct import for PyNvVideoCodec

# ── CPU-based crop detector (median + gradient) ───────────────────────────
SAMPLE_FPS    = 1
DOWNSCALE     = 0.5
TOLERANCE     = 5
EDGE_THRESH   = 10
MIN_CROP_RATIO= 0.10
FFMPEG, FFPROBE = "ffmpeg", "ffprobe"


def ffprobe_json(path):
    out = subprocess.check_output([
        FFPROBE, "-v","error","-print_format","json",
        "-show_streams","-show_format", path
    ], text=True)
    return __import__("json").loads(out)


def video_info(path):
    m = ffprobe_json(path)
    vs = next(s for s in m["streams"] if s["codec_type"]=="video")
    return int(vs["width"]), int(vs["height"])


def even(x): return x + (x & 1)


def iter_sampled_frames(path, w, h):
    sw,sh = even(int(w*DOWNSCALE)), even(int(h*DOWNSCALE))
    cmd = [
        FFMPEG, "-hide_banner","-loglevel","error",
        "-i", path,
        "-vf", f"fps={SAMPLE_FPS},scale={sw}:{sh}",
        "-pix_fmt","rgb24","-f","rawvideo","-"
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=sw*sh*3)
    frame_bytes = sw*sh*3
    try:
        while True:
            buf = p.stdout.read(frame_bytes)
            if len(buf) < frame_bytes: break
            yield np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)
    finally:
        p.stdout.close(); p.wait()


def detect_crop(path):
    w,h = video_info(path)
    rects = []
    # 1) Median-border
    for f in iter_sampled_frames(path, w, h):
        edges = np.vstack([f[0],f[-1],f[:,0],f[:,-1]])
        med = np.median(edges,axis=0)
        diff = np.abs(f.astype(np.int16)-med.astype(np.int16)).sum(2)
        coords = np.column_stack(np.where(diff > TOLERANCE))
        if coords.size:
            y0,x0 = coords.min(0); y1,x1 = coords.max(0)
            rects.append((x0,y0,x1-x0,y1-y0))
    if rects:
        x0 = min(r[0] for r in rects)
        y0 = min(r[1] for r in rects)
        x1 = max(r[0]+r[2] for r in rects)
        y1 = max(r[1]+r[3] for r in rects)
        rect = (
            even(int(x0/DOWNSCALE)), even(int(y0/DOWNSCALE)),
            even(int((x1-x0)/DOWNSCALE)), even(int((y1-y0)/DOWNSCALE))
        )
    else:
        # 2) Gradient fallback
        heat = None
        for f in iter_sampled_frames(path, w, h):
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            sx = cv2.Sobel(g, cv2.CV_32F,1,0,3)
            sy = cv2.Sobel(g, cv2.CV_32F,0,1,3)
            mag = cv2.magnitude(sx, sy)
            heat = mag if heat is None else heat + mag
        if heat is None:
            return None
        norm = cv2.normalize(heat,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
        _,mask = cv2.threshold(norm, EDGE_THRESH,255,cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_RECT,(15,15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        cnts,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        x,y,w0,h0 = cv2.boundingRect(max(cnts, key=lambda c: cv2.contourArea(c)))
        rect = (
            even(int(x/DOWNSCALE)), even(int(y/DOWNSCALE)),
            even(int(w0/DOWNSCALE)), even(int(h0/DOWNSCALE))
        )
    # ratio check
    x,y,ww,hh = rect
    if (w-ww)/w < MIN_CROP_RATIO and (h-hh)/h < MIN_CROP_RATIO:
        return None
    return rect

# Helper for ProcessPoolExecutor

def _worker(args):
    return process_file(*args)

# ── GPU pipeline via PyNvVideoCodec ───────────────────────────────────────

def process_file(src, out_dir, gpu_id=0):
    dst = Path(out_dir)/Path(src).name
    rect = detect_crop(src)
    dec = nvc.PyNvDecoder(src, gpu_id)
    w,h = dec.Width(), dec.Height()
    if rect:
        cw,ch = rect[2], rect[3]
    else:
        cw,ch = w,h
    enc = nvc.PyNvEncoder({
        "preset":"P7", "codec":"h264", "s":f"{cw}x{ch}", "bitrate":"5M"
    }, gpu_id)
    with open(str(dst), "wb") as f:
        while True:
            surf = dec.DecodeSingleSurface()
            if not surf.GpuMem(): break
            if rect:
                surf = surf.Crop(x=rect[0], y=rect[1], w=rect[2], h=rect[3], gpu_id=gpu_id)
            pkt = enc.EncodeSingleSurface(surf)
            if pkt.size:
                f.write(bytearray(pkt))
        while True:
            pkt = enc.FlushSingleSurface()
            if not pkt.size: break
            f.write(bytearray(pkt))
    return f"{Path(src).name}: " + ("cropped" if rect else "copied")


def main():
    if len(sys.argv)!=3:
        print("Usage: crop_with_pynvvideocodec.py IN_DIR OUT_DIR", file=sys.stderr)
        sys.exit(1)
    inp, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    vids = sorted([str(p) for p in Path(inp).glob("*.mp4")])
    args = [(v, out, 0) for v in vids]
    start = time.time()
    with ProcessPoolExecutor(max_workers=max(1, os.cpu_count()//2)) as ex:
        for msg in ex.map(_worker, args):
            print(msg)
    print(f"✅ All done in {time.time()-start:.1f}s")

if __name__=="__main__":
    main()
