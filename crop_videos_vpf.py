#!/usr/bin/env python3
import sys, os, json, uuid, time, shutil, subprocess, tempfile
from pathlib import Path
from glob import glob
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2
import PyNvCodec as nvc  # NVIDIA VPF’s Python bindings

# ── CPU‐based crop detector (median + gradient) ────────────────────────────
SAMPLE_FPS    = 1
DOWNSCALE     = 0.5
TOLERANCE     = 5
EDGE_THRESH   = 10
MIN_CROP_RATIO= 0.10
FFMPEG, FFPROBE = "ffmpeg", "ffprobe"

def ffprobe_json(path):
    out = subprocess.check_output([
        FFPROBE, "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", path
    ], text=True)
    return json.loads(out)

def video_info(path):
    m = ffprobe_json(path)
    vs = next(s for s in m["streams"] if s["codec_type"]=="video")
    return int(vs["width"]), int(vs["height"])

def even(x): return x + (x & 1)

def iter_sampled_frames(path, w, h):
    sw, sh = even(int(w*DOWNSCALE)), even(int(h*DOWNSCALE))
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error",
        "-i", path,
        "-vf", f"fps={SAMPLE_FPS},scale={sw}:{sh}",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo", "-"
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=sw*sh*3)
    frame_bytes = sw*sh*3
    try:
        while True:
            buf = p.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)
    finally:
        p.stdout.close()
        p.wait()

def detect_crop(path):
    w,h = video_info(path)
    # 1) median‐border
    rects = []
    for f in iter_sampled_frames(path, w, h):
        edges = np.vstack([f[0],f[-1],f[:,0],f[:,-1]])
        med = np.median(edges,axis=0)
        diff = np.abs(f.astype(np.int16) - med.astype(np.int16)).sum(2)
        mask = diff > TOLERANCE
        coords = np.column_stack(np.where(mask))
        if coords.size:
            y0,x0 = coords.min(0)
            y1,x1 = coords.max(0)
            rects.append((x0,y0, x1-x0, y1-y0))
    if rects:
        x0 = min(r[0] for r in rects)
        y0 = min(r[1] for r in rects)
        w1 = max(r[0]+r[2] for r in rects)
        h1 = max(r[1]+r[3] for r in rects)
        rect = (
            int(x0/DOWNSCALE), int(y0/DOWNSCALE),
            int((w1-x0)/DOWNSCALE), int((h1-y0)/DOWNSCALE)
        )
    else:
        # 2) gradient fallback
        heat = None
        for f in iter_sampled_frames(path, w, h):
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            sx = cv2.Sobel(g, cv2.CV_32F,1,0,3)
            sy = cv2.Sobel(g, cv2.CV_32F,0,1,3)
            mag = cv2.magnitude(sx, sy)
            heat = mag if heat is None else heat + mag
        if heat is None:
            return None
        norm = cv2.normalize(heat, None, 0,255, cv2.NORM_MINMAX).astype(np.uint8)
        _,mask = cv2.threshold(norm, EDGE_THRESH, 255, cv2.THRESH_BINARY)
        kern = cv2.getStructuringElement(cv2.MORPH_RECT,(15,15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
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

# ── VPF GPU pipeline per‐file ───────────────────────────────────────────────
def process_file(src, dst_dir, gpu_id=0):
    dst = Path(dst_dir)/Path(src).name
    rect = detect_crop(src)
    dec = nvc.PyNvDecoder(src, gpu_id)
    w,h = dec.Width(), dec.Height()
    # prepare the encoder
    if rect:
        cw,ch = rect[2], rect[3]
    else:
        cw,ch = w, h
    enc_cfg = {
        "preset":"P7",
        "tuning_info":"high_quality",
        "bitrate":"5M"
    }
    enc = nvc.PyNvEncoder(enc_cfg, cw, ch, dec.Format(), gpu_id)
    # open output file
    with open(str(dst), "wb") as f:
        # decode → crop → encode loop
        while True:
            surf = dec.DecodeSingleSurface()
            if surf.Empty():
                break
            if rect:
                try:
                    surf = surf.Crop(x=rect[0], y=rect[1],
                                     w=rect[2], h=rect[3],
                                     gpu_id=gpu_id)
                except Exception:
                    # fallback if VPF Crop is not available
                    pass
            packet = enc.EncodeSingleSurface(surf)
            if packet.size:
                f.write(bytes(packet))
        # flush
        while True:
            pkt = enc.FlushSingleSurface()
            if not pkt.size:
                break
            f.write(bytes(pkt))
    return f"{Path(src).name}: " + ("cropped" if rect else "copied")

# ── Main: parallel over all MP4s in input dir ──────────────────────────────
def main():
    if len(sys.argv) < 3:
        print("Usage: crop_with_vpf.py <input_dir> <output_dir>", file=sys.stderr)
        sys.exit(1)
    inp, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    vids = sorted(str(p) for p in inp.glob("*.mp4"))
    start = time.time()
    with ProcessPoolExecutor(max_workers= max(1, os.cpu_count()//2)) as ex:
        for msg in ex.map(lambda p: process_file(p, out, 0), vids):
            print(msg)
    print(f"✅ All done in {time.time()-start:.1f}s")

if __name__=="__main__":
    main()
