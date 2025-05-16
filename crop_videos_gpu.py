#!/usr/bin/env python3
"""
Ultra-fast batch cropper (GPU-only)
────────────────────────────────────
  • NVDEC → zero‐copy frames on GPU (OpenCV cudacodec)
  • GPU Sobel & heatmap (CUDA)
  • Optional CuPy for border median
  • NVENC crop & encode (h264_nvenc) with fastest preset
  • No CPU fallbacks—will error if NVDEC can’t open your source
  • Processes all .mp4 in INPUT_DIR → OUTPUT_DIR
"""

from __future__ import annotations
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Iterator, Optional, Tuple, List

import cv2
import numpy as np

# ── User config ─────────────────────────────────────────────────────────────
INPUT_DIR  = Path("videos")
OUTPUT_DIR = Path("output/cropped_videos_gpu")
# ─────────────────────────────────────────────────────────────────────────────

# Pipeline parameters (speed-optimized)
SAMPLE_FPS  = 0.5    # (unused in this version)
TOLERANCE   = 5
EDGE_THRESH = 10
DOWNSCALE   = 0.25   # analyze at quarter resolution
BATCH       = 32     # larger batch for Sobel accumulation
FFMPEG, FFPROBE = "ffmpeg", "ffprobe"
# ─────────────────────────────────────────────────────────────────────────────

# optional CuPy
try:
    import cupy as cp
    HAVE_CUPY = True
except ImportError:
    HAVE_CUPY = False

# require OpenCV built with cudacodec
if not hasattr(cv2, "cudacodec"):
    sys.exit("⛔ This script requires OpenCV built with cudacodec.")
cudacodec = cv2.cudacodec

# bind CUDA buffer classes
GpuMat  = getattr(cv2, "cuda_GpuMat",   None) or cv2.cuda.GpuMat
HostMem = getattr(cv2, "cuda_HostMem", None) or cv2.cuda.HostMem

# pre-allocate a single CUDA stream
stream = cv2.cuda_Stream()

# pre-allocate Sobel filters
if hasattr(cv2.cuda, "Sobel"):
    sobel_x = lambda gray: cv2.cuda.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = lambda gray: cv2.cuda.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
else:
    fx = cv2.cuda.createSobelFilter(cv2.CV_8U, cv2.CV_32F, 1, 0, 3)
    fy = cv2.cuda.createSobelFilter(cv2.CV_8U, cv2.CV_32F, 0, 1, 3)
    sobel_x = lambda gray: fx.apply(gray)
    sobel_y = lambda gray: fy.apply(gray)

def _to_gpu_mat(frame, stream=None) -> cv2.cuda.GpuMat:
    if hasattr(frame, "download"):
        return frame
    if isinstance(frame, cv2.UMat):
        frame = frame.get()
    gpu = GpuMat()
    if stream:
        gpu.upload(frame, stream=stream)
    else:
        gpu.upload(frame)
    return gpu

def _remux_to_annexb(src: str) -> str:
    dst = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.mp4")
    subprocess.check_call([
        FFMPEG, "-y", "-loglevel", "error", "-i", src,
        "-c:v", "copy", "-bsf:v", "h264_mp4toannexb",
        "-movflags", "+faststart", "-f", "mp4", dst
    ])
    return dst

def _even(x: int) -> int:
    return x + (x & 1)

def _ffprobe_json(path: str) -> dict:
    import json
    out = subprocess.check_output([
        FFPROBE, "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams", path
    ], text=True)
    return json.loads(out)

def _video_info(path: str) -> Tuple[int,int,float]:
    meta = _ffprobe_json(path)
    vs = next(s for s in meta["streams"] if s["codec_type"]=="video")
    return int(vs["width"]), int(vs["height"]), float(meta["format"]["duration"])

def _iter_gpu_frames(path: str, w0: int, h0: int) -> Iterator[cv2.cuda.GpuMat]:
    try:
        reader = cudacodec.createVideoReader(path)
    except cv2.error:
        reader = cudacodec.createVideoReader(_remux_to_annexb(path))
    tgt = (_even(int(w0 * DOWNSCALE)), _even(int(h0 * DOWNSCALE)))
    ok, raw = reader.nextFrame()
    while ok:
        gpu = _to_gpu_mat(raw)
        if gpu.size() != tgt:
            gpu = cv2.cuda.resize(gpu, tgt, stream=stream)
        yield gpu
        ok, raw = reader.nextFrame()

def _median_border_gpu(rgb_batch: cp.ndarray) -> cp.ndarray:
    rgb = rgb_batch[..., :3]
    B,H,W,_ = rgb.shape
    top,bot   = rgb[:,0,:,:], rgb[:,-1,:,:]
    left,right= rgb[:,:,0,:], rgb[:,:,-1,:]
    b0 = cp.concatenate([
        top.reshape(B,-1,3), bot.reshape(B,-1,3),
        left.reshape(B,-1,3), right.reshape(B,-1,3)
    ], axis=1)
    mb   = cp.median(b0, axis=1, keepdims=True)
    diff = (cp.abs(rgb.astype(cp.int16) - mb[:,None,:].astype(cp.int16))
              .sum(axis=-1))
    return diff > TOLERANCE

def _extract_bbox_from_heat(heat: np.ndarray, w0:int, h0:int):
    norm = cv2.normalize(heat, None, 0,255, cv2.NORM_MINMAX).astype(np.uint8)
    _,mask = cv2.threshold(norm, EDGE_THRESH, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15,15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    x,y,w,h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    s = 1.0 / DOWNSCALE
    w,h = map(_even, (int(w*s), int(h*s)))
    return int(x*s), int(y*s), w, h

def _analyse_gpu(frames: Iterator[cv2.cuda.GpuMat],
                 w0: int, h0: int) -> Optional[Tuple[int,int,int,int]]:
    heat = None
    batch: List[cv2.cuda.GpuMat] = []
    border_rect = None

    for f in frames:
        chans = cv2.cuda.split(f)
        if len(chans) > 3:
            f = cv2.cuda.merge(chans[:3])
        batch.append(f)
        if len(batch) < BATCH:
            continue

        if HAVE_CUPY:
            np_batch = [b.download() if hasattr(b, "download") else b
                        for b in batch]
            rgb  = cp.asarray(np.stack(np_batch, axis=0))
            mask = _median_border_gpu(rgb)
            coords = cp.argwhere(mask)
            if coords.size:
                y0 = int(cp.min(coords[:,1]).get())
                x0 = int(cp.min(coords[:,2]).get())
                y1 = int(cp.max(coords[:,1]).get())
                x1 = int(cp.max(coords[:,2]).get())
                border_rect = (x0, y0, x1-x0, y1-y0)

        acc = None
        for b in batch:
            g = _to_gpu_mat(b, stream=stream)
            gray = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY, stream=stream)
            gx,gy = sobel_x(gray), sobel_y(gray)
            mag,_ = cv2.cuda.cartToPolar(gx, gy, None, None, False, stream)
            acc = mag if acc is None else cv2.cuda.add(acc, mag, stream=stream)

        heat = acc if heat is None else cv2.cuda.add(heat, acc, stream=stream)
        batch.clear()

    if heat is None:
        return border_rect

    heat_np = heat.download(stream)
    stream.waitForCompletion()
    grad_rect = _extract_bbox_from_heat(heat_np, w0, h0)

    if border_rect:
        a1 = border_rect[2]*border_rect[3]
        a2 = (grad_rect or (0,0,0,0))[2]*(grad_rect or (0,0,0,0))[3]
        return border_rect if a1>a2 else grad_rect

    return grad_rect

def _analyse_file(src: str) -> Tuple[str,Optional[Tuple[int,int,int,int]]]:
    w0,h0,_ = _video_info(src)
    return src, _analyse_gpu(_iter_gpu_frames(src, w0, h0), w0, h0)

def _encode(src: str, dst: Path, rect, hw: str):
    if not rect:
        shutil.copy2(src, dst)
        return "copied"

    orig_w, orig_h, _ = _video_info(src)
    x,y,w,h = rect
    top    = y
    left   = x
    bottom = orig_h - y - h
    right  = orig_w - x - w
    crop_opt = f"{top}x{bottom}x{left}x{right}"

    cmd = [
        FFMPEG,
          "-y", "-loglevel", "error",
          "-hwaccel", "cuvid",
          "-c:v", "h264_cuvid",
          "-crop", crop_opt,
          "-i", src,
          "-c:v", "h264_nvenc",   # fastest preset
          "-preset", "p7", "-b:v", "5M",
          "-c:a", "copy",
          str(dst)
    ]
    subprocess.check_call(cmd)
    return f"cropped ({hw})"

def _detect_hw() -> Tuple[bool,str]:
    return (cv2.cuda.getCudaEnabledDeviceCount()>0, "cuda")

def main():
    use_gpu, hw = _detect_hw()
    if not use_gpu:
        sys.exit("⛔ No CUDA device found — this script is GPU-only.")
    print(f"🚀 HW decode: {hw} • CuPy: {HAVE_CUPY} • GPU kernels: True\n")

    if not INPUT_DIR.is_dir():
        sys.exit(f"⛔ INPUT_DIR '{INPUT_DIR}' does not exist")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    start = time.time()
    for mp4 in sorted(INPUT_DIR.glob("*.mp4")):
        out_file = OUTPUT_DIR / mp4.name
        print(f"Processing {mp4.name} → {out_file.name}")
        src, rect = _analyse_file(str(mp4))
        print("  crop rect:", rect or "no-crop")
        print("  result:", _encode(src, out_file, rect, hw), "\n")

    print(f"✅ All done in {time.time() - start:.1f}s")

if __name__ == "__main__":
    main()
