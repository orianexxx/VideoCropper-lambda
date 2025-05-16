// gpu_batch_crop.cpp
// Fast batch-cropper in C++ using OpenCV, FFmpeg with CUDA, and std::async
// Dependencies: C++17, OpenCV, FFmpeg (with cuda support)

#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <future>
#include <chrono>

namespace fs = std::filesystem;

// ─── CONFIG ────────────────────────────────────────────────────────────────
const fs::path INPUT_DIR      = "videos";
const fs::path OUTPUT_DIR     = "output/cropped_videos_fast";
const int    SAMPLE_FPS       = 1;     // frames per second to inspect
const int    TOLERANCE        = 5;     // median-border diff threshold
const int    EDGE_THRESH      = 10;    // Sobel heat threshold
const double MIN_CROP_RATIO   = 0.10;  // need ≥10% trim to keep crop
const double DOWNSCALE        = 0.5;   // 50% resolution for analysis
const int    MAX_WORKERS      = 4;
const std::string FFMPEG      = "ffmpeg";
const std::string FFPROBE     = "ffprobe";
// ────────────────────────────────────────────────────────────────────────────

// Run a shell command, capture stdout
static std::string exec_capture(const std::string &cmd) {
    std::array<char, 256> buf;
    std::string out;
    FILE *pipe = popen(cmd.c_str(), "r");
    if (!pipe) return "";
    while (fgets(buf.data(), buf.size(), pipe))
        out += buf.data();
    pclose(pipe);
    return out;
}

// Query width, height, duration via ffprobe
static bool video_info(const fs::path &path, int &w, int &h, double &duration) {
    // Combine stream and format entries, one per line
    std::ostringstream cmd;
    cmd << FFPROBE
        << " -v error"
           " -select_streams v:0"
           " -show_entries stream=width,height:format=duration"
           " -of default=noprint_wrappers=1:nokey=1 "
        << path;
    std::string out = exec_capture(cmd.str());
    if (out.empty()) return false;
    std::istringstream iss(out);
    if (!(iss >> w >> h >> duration)) return false;
    return true;
}

// Ensure even dimension
static int even(int x) { return (x % 2 == 0 ? x : x + 1); }

// Grab downscaled RGB frames at SAMPLE_FPS via OpenCV
static std::vector<cv::Mat> iter_sampled_frames(const fs::path &path,
                                                int orig_w, int orig_h) {
    int sw = even(int(orig_w * DOWNSCALE));
    int sh = even(int(orig_h * DOWNSCALE));
    cv::VideoCapture cap(path.string());
    cap.set(cv::CAP_PROP_FPS, SAMPLE_FPS);
    cap.set(cv::CAP_PROP_FRAME_WIDTH,  sw);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, sh);
    std::vector<cv::Mat> frames;
    cv::Mat frame;
    while (cap.read(frame)) {
        cv::cvtColor(frame, frame, cv::COLOR_BGR2RGB);
        frames.push_back(frame);
    }
    return frames;
}

// Median-border based crop detection
static bool detect_median_crop(const fs::path &path,
                               int orig_w, int orig_h,
                               int &rx, int &ry, int &rw, int &rh) {
    auto frames = iter_sampled_frames(path, orig_w, orig_h);
    std::vector<cv::Rect> rects;
    for (auto &small : frames) {
        int sh = small.rows, sw = small.cols;
        std::vector<cv::Vec3f> border;
        // collect top/bottom rows and left/right cols
        for (int x = 0; x < sw; ++x) {
            border.push_back(small.at<cv::Vec3b>(0,   x));
            border.push_back(small.at<cv::Vec3b>(sh-1,x));
        }
        for (int y = 0; y < sh; ++y) {
            border.push_back(small.at<cv::Vec3b>(y,  0));
            border.push_back(small.at<cv::Vec3b>(y, sw-1));
        }
        // per-channel median
        cv::Vec3f med;
        for (int c = 0; c < 3; ++c) {
            std::vector<float> vals;
            for (auto &b : border) vals.push_back(b[c]);
            std::nth_element(vals.begin(), vals.begin()+vals.size()/2, vals.end());
            med[c] = vals[vals.size()/2];
        }
        // diff image
        cv::Mat diff(sh, sw, CV_32F);
        for (int y = 0; y < sh; ++y) for (int x = 0; x < sw; ++x) {
            auto pix = small.at<cv::Vec3b>(y,x);
            float d = std::abs(pix[0]-med[0])
                    + std::abs(pix[1]-med[1])
                    + std::abs(pix[2]-med[2]);
            diff.at<float>(y,x) = d;
        }
        cv::Mat mask = diff > TOLERANCE;
        std::vector<cv::Point> pts;
        cv::findNonZero(mask, pts);
        if (!pts.empty())
            rects.push_back(cv::boundingRect(pts));
    }
    if (rects.empty()) return false;
    int x0=INT_MAX, y0=INT_MAX, x1=0, y1=0;
    for (auto &r : rects) {
        x0 = std::min(x0, r.x);
        y0 = std::min(y0, r.y);
        x1 = std::max(x1, r.x + r.width);
        y1 = std::max(y1, r.y + r.height);
    }
    double scale = 1.0 / DOWNSCALE;
    rx = int(x0 * scale);
    ry = int(y0 * scale);
    rw = int((x1 - x0) * scale);
    rh = int((y1 - y0) * scale);
    return true;
}

// Gradient-heat based crop detection
static bool detect_gradient_crop(const fs::path &path,
                                 int orig_w, int orig_h,
                                 int &rx, int &ry, int &rw, int &rh) {
    cv::Mat heat;
    auto frames = iter_sampled_frames(path, orig_w, orig_h);
    for (auto &small : frames) {
        cv::Mat gray, sx, sy, edges;
        cv::cvtColor(small, gray, cv::COLOR_RGB2GRAY);
        cv::Sobel(gray, sx, CV_32F, 1, 0, 3);
        cv::Sobel(gray, sy, CV_32F, 0, 1, 3);
        cv::magnitude(sx, sy, edges);
        if (heat.empty()) heat = edges;
        else heat += edges;
    }
    if (heat.empty()) return false;
    cv::Mat norm, mask;
    cv::normalize(heat, norm, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::threshold(norm, mask, EDGE_THRESH, 255, cv::THRESH_BINARY);
    cv::Mat kern = cv::getStructuringElement(cv::MORPH_RECT, {15,15});
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kern);
    std::vector<std::vector<cv::Point>> cnts;
    cv::findContours(mask, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (cnts.empty()) return false;
    auto &c = *std::max_element(cnts.begin(), cnts.end(),
                                [](auto &a, auto &b){
                                    return cv::contourArea(a) < cv::contourArea(b);
                                });
    auto r = cv::boundingRect(c);
    double scale = 1.0 / DOWNSCALE;
    rx = int(r.x * scale);
    ry = int(r.y * scale);
    rw = int(r.width * scale);
    rh = int(r.height * scale);
    return true;
}

// crop-area must trim ≥ MIN_CROP_RATIO fraction
static bool should_crop(int ow, int oh, int cw, int ch) {
    return ((ow - cw) / double(ow) >= MIN_CROP_RATIO) ||
           ((oh - ch) / double(oh) >= MIN_CROP_RATIO);
}

// GPU-accelerated crop via FFmpeg
static void crop_video(const fs::path &src, int x, int y, int w, int h,
                       const fs::path &dst) {
    std::ostringstream cmd;
    cmd << FFMPEG
        << " -hide_banner -loglevel error"
        << " -hwaccel cuda -hwaccel_output_format cuda -i " << src
        << " -vf \"hwdownload,format=nv12,crop=" 
        << w<<":"<<h<<":"<<x<<":"<<y 
        << ",hwupload_cuda\""
        << " -c:v h264_nvenc -preset fast -b:v 5M"
        << " -c:a copy " << dst;
    std::system(cmd.str().c_str());
}

// Process one file: detect, then crop or copy
static std::string process_video(const fs::path &in) {
    try {
        int w,h; double dur;
        if (!video_info(in, w, h, dur))
            return in.filename().string() + ": ffprobe failed";

        int rx,ry,rw,rh; bool ok = false;
        std::string method;
        if (detect_median_crop(in, w,h, rx,ry,rw,rh) &&
            should_crop(w,h,rw,rh)) {
            method = "median"; ok = true;
        } else if (detect_gradient_crop(in, w,h, rx,ry,rw,rh) &&
                   should_crop(w,h,rw,rh)) {
            method = "gradient"; ok = true;
        }

        fs::path out = OUTPUT_DIR / in.filename();
        if (ok) {
            crop_video(in, rx,ry,rw,rh, out);
            std::ostringstream o;
            o << in.filename().string()
              << ": crop["<<method<<"] ("
              << rx<<","<<ry<<" "<<rw<<"x"<<rh<<")";
            return o.str();
        } else {
            fs::copy(in, out);
            return in.filename().string() + ": no-crop copied";
        }
    }
    catch (const std::exception &e) {
        return in.filename().string() + ": FAILED – " + e.what();
    }
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    fs::create_directories(OUTPUT_DIR);

    std::vector<fs::path> videos;
    for (auto &p : fs::directory_iterator(INPUT_DIR))
        if (p.path().extension()==".mp4")
            videos.push_back(p.path());

    std::cerr << "Processing " << videos.size()
              << " videos with " << MAX_WORKERS << " workers…\n";

    // batch futures
    std::vector<std::future<std::string>> futures;
    for (size_t i = 0; i < videos.size(); ++i) {
        futures.push_back(
            std::async(std::launch::async, process_video, videos[i])
        );
        if (futures.size() == MAX_WORKERS) {
            // wait and print all
            for (auto &f : futures)
                std::cout << f.get() << "\n";
            futures.clear();
        }
    }
    // remaining
    for (auto &f : futures)
        std::cout << f.get() << "\n";

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cerr << "✅ All done in " << secs << " seconds.\n";
    return 0;
}
