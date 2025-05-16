// gpu_batch_crop_vpf.cpp
// C++17, NVIDIA VPF, OpenCV for detection

#include <opencv2/opencv.hpp>
#include <vpf/Decoder.h>
#include <vpf/Crop.h>
#include <vpf/Encoder.h>
#include <vpf/Transcoder.h>
#include <filesystem>
#include <future>
#include <chrono>
#include <iostream>

namespace fs = std::filesystem;

// ─── CONFIG ────────────────────────────────────────────────────────────────
const fs::path INPUT_DIR    = "videos";
const fs::path OUTPUT_DIR   = "output/cropped_videos_vpf";
const double    DOWNSCALE   = 0.5;
const int       SAMPLE_FPS  = 1;
const int       TOLERANCE   = 5;
const double    MIN_RATIO   = 0.10;
const int       EDGE_THRESH = 10;
const int       GPU_ID      = 0;
const int       MAX_WORKERS = 4;
// ────────────────────────────────────────────────────────────────────────────

struct Rect { int x,y,w,h; };

// very similar detection functions as before, but just output Rect
// ... implement detect_median() and detect_gradient() here, with the clamp logic ...

// clamp helper
static void clampRect(Rect &r, int W, int H) {
    if (r.x < 0) r.x = 0;
    if (r.y < 0) r.y = 0;
    r.w = std::max(1, std::min(r.w, W - r.x));
    r.h = std::max(1, std::min(r.h, H - r.y));
}

// runs VPF pipeline: decode→crop→encode
static void run_gpu_crop(const std::string &in, const std::string &out, const Rect &r) {
    // 1) GPU‐decode
    auto dec = std::make_shared<nv::Decoder>(GPU_ID, in.c_str(), /*rawOnDevice=*/true);

    // 2) NPP crop
    auto crop = std::make_shared<nv::Crop>(GPU_ID, r.w, r.h, r.x, r.y);

    // 3) GPU‐encode (keep same codec & fps)
    AVRational fps = dec->GetFrameRate();
    auto enc = std::make_shared<nv::Encoder>(GPU_ID,
                       dec->GetWidth(), dec->GetHeight(),
                       dec->GetCodec(), dec->GetBitRate(),
                       dec->GetGopSize(), fps.num, fps.den);

    // 4) Run them end‐to‐end
    nv::Transcoder pipeline({dec, crop, enc});
    pipeline.transcodeFile(in, out, GPU_ID);
}

// per‐file task
static std::string process_one(const fs::path &input) {
    try {
        // 1) probe via VPF metadata or ffprobe if you prefer
        int W = /*...*/; int H = /*...*/; double dur = /*...*/;
        // 2) detection (downsample CPU frames + median/gradient)
        Rect r{};
        bool ok = false;
        if (detect_median(input.string(), W, H, r)) { clampRect(r,W,H); ok=true; }
        else if (detect_gradient(input.string(), W, H, r)) { clampRect(r,W,H); ok=true; }
        // skip if too small
        if (ok && ((W - r.w)/(double)W < MIN_RATIO && (H - r.h)/(double)H < MIN_RATIO))
            ok = false;

        fs::path out = OUTPUT_DIR / input.filename();
        if (ok) {
            run_gpu_crop(input.string(), out.string(), r);
            return input.filename().string() + ": cropped";
        } else {
            fs::copy(input, out);
            return input.filename().string() + ": copied";
        }
    } catch (std::exception &e) {
        return input.filename().string() + ": ERROR " + e.what();
    }
}

int main() {
    fs::create_directories(OUTPUT_DIR);
    std::vector<fs::path> vids;
    for (auto &p: fs::directory_iterator(INPUT_DIR))
        if (p.path().extension()==".mp4") vids.push_back(p.path());

    std::cerr << "Processing " << vids.size()
              << " videos with " << MAX_WORKERS << " workers …\n";

    std::vector<std::future<std::string>> futs;
    for (auto &v : vids) {
        futs.push_back(std::async(std::launch::async, process_one, v));
        if (futs.size() == MAX_WORKERS) {
            for (auto &f : futs) std::cout << f.get() << "\n";
            futs.clear();
        }
    }
    for (auto &f : futs) std::cout << f.get() << "\n";

    return 0;
}
