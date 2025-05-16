import cv2

video_path = "videos/C__Cze2vOh5.mp4"
try:
    vr = cv2.cudacodec.createVideoReader(video_path)
    print("VideoReader created successfully")
except cv2.error as e:
    print(f"Failed to create CUDA VideoReader: {e}")
    exit(1)

# Try reading the first frame
has_frame, gpu_frame = vr.nextFrame()
if not has_frame:
    print("Failed to decode any frame from the video (GPU decode may not support this file).")
else:
    frame = gpu_frame.download()  # transfer GPU frame to system memory for inspection
    print(f"Read a frame of size {frame.shape} via GPU decoding.")
