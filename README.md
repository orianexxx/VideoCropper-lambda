# Video Cropper

A Python tool for automatically detecting and removing black borders/letterboxing from videos. Two implementations are provided:

- `crop_videos_fast.py`: CPU-based implementation
- `crop_videos_gpu.py`: GPU-accelerated implementation (when CUDA is available)

## Features

- Automatically detects black borders and letterboxing in videos
- Uses two detection methods:
  1. Median border analysis
  2. Gradient-based edge detection
- Supports batch processing of multiple videos
- Multi-threaded processing for faster execution
- GPU acceleration available (in GPU version)
- Preserves original video quality
- Maintains audio streams

## Requirements

### System Requirements

- Python 3.9 or higher
- FFmpeg 4.0 or higher
- For GPU version: CUDA-compatible GPU and OpenCV built with CUDA support

### Python Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Usage

1. Place your videos in the `../videos` directory (relative to the script location)
2. Run either script:

   ```bash
   # For CPU version
   python crop_videos_fast.py

   # For GPU version (if CUDA is available)
   python crop_videos_gpu.py
   ```

3. Cropped videos will be saved in:
   - `cropped_videos_fast/` (for CPU version)
   - `cropped_videos_gpu/` (for GPU version)

## Configuration

Both scripts can be configured by modifying the following variables at the top of the file:

- `INPUT_DIR`: Directory containing input videos
- `OUTPUT_DIR`: Directory for cropped videos
- `SAMPLE_FPS`: Frames per second to analyze (default: 1)
- `TOLERANCE`: Border detection threshold (default: 5)
- `EDGE_THRESH`: Edge detection threshold (default: 10)
- `MIN_CROP_RATIO`: Minimum crop ratio to apply (default: 0.10)
- `DOWNSCALE`: Resolution scaling for analysis (default: 0.5)
- `MAX_WORKERS`: Number of parallel workers (default: CPU count)

## How It Works

1. **Frame Sampling**: Videos are sampled at regular intervals (default: 1 FPS)
2. **Border Detection**: Two methods are used:
   - **Median Border Analysis**: Detects black borders by analyzing color differences
   - **Gradient Analysis**: Uses edge detection to find content boundaries
3. **Crop Decision**: The best crop region is selected based on the detection results
4. **Video Processing**: FFmpeg is used to crop the video while maintaining quality

## Performance

- The GPU version (`crop_videos_gpu.py`) is significantly faster when CUDA is available
- Both versions use multi-threading for parallel processing
- Processing speed depends on:
  - Video resolution
  - Video length
  - Available CPU cores
  - GPU availability (for GPU version)

## Notes

- The script will skip cropping if the detected crop region is too small
- Original videos are preserved
- Audio streams are copied without re-encoding
- Video quality is maintained using H.264 encoding with CRF 23
