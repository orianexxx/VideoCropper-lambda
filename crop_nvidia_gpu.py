#!/usr/bin/env python3
import sys
import numpy as np
import PyNvCodec as nvc

if len(sys.argv) != 7:
    print("Usage: crop_gpu.py <in.mp4> <out.h264|.hevc> <w> <h> <x> <y>")
    sys.exit(1)

in_file, out_file = sys.argv[1], sys.argv[2]
crop_w, crop_h, crop_x, crop_y = map(int, sys.argv[3:7])
gpu_id = 0

# 1) HW‐accelerated decode
dec = nvc.PyNvDecoder(in_file, gpu_id)

# 2) Build your remap “maps” for a simple translate by (crop_x, crop_y)
#    map_x[y, x] = crop_x + x
#    map_y[y, x] = crop_y + y
xs   = np.arange(crop_x, crop_x + crop_w, dtype=np.float32)
ys   = np.arange(crop_y, crop_y + crop_h, dtype=np.float32)
map_x = np.tile(xs, (crop_h, 1))
map_y = np.tile(ys[:, None], (1, crop_w))

# 3) Instantiate the remapper once
remapper = nvc.PySurfaceRemaper(
    map_x,         # x lookup
    map_y,         # y lookup
    nvc.PixelFormat.NV12,  # format of your decoded surface
    gpu_id
)  # :contentReference[oaicite:0]{index=0}

# 4) HW‐accelerated encode (pick codec by extension)
codec = "h264" if out_file.endswith((".h264", ".mp4")) else "hevc"
enc = nvc.PyNvEncoder({
    "codec":   codec,
    "preset":  codec,
    "gpuID":   str(gpu_id),
    "width":   str(crop_w),
    "height":  str(crop_h),
    "bitrate": "5000000",
    "fps":     "30"
}, gpu_id)  # :contentReference[oaicite:1]{index=1}

# 5) Loop: decode → remap(crop) → encode → write
with open(out_file, "wb") as fout:
    while True:
        surf = dec.DecodeSingleSurface()
        if surf.Empty():
            break
        cropped = remapper.Execute(surf)
        packet = enc.EncodeSingleSurface(cropped)
        if packet.size:
            fout.write(packet)

    # flush any remaining packets
    while True:
        packet = enc.FlushSinglePacket()
        if not packet.size:
            break
        fout.write(packet)

print(f"Done: cropped to {crop_w}×{crop_h} at ({crop_x},{crop_y}) → {out_file}")
