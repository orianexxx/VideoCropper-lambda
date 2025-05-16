// gpu_crop.cpp
#include <iostream>
#include <memory>
#include <vector>
#include <vpf/Transcoder.h>
#include <vpf/Decoder.h>
#include <vpf/Crop.h>
#include <vpf/Encoder.h>

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "Usage: gpu_crop <in.mp4> <out.mp4> <w> <h> <x> <y>\n";
        return 1;
    }
    std::string inFile  = argv[1];
    std::string outFile = argv[2];
    int w = std::stoi(argv[3]);
    int h = std::stoi(argv[4]);
    int x = std::stoi(argv[5]);
    int y = std::stoi(argv[6]);
    int gpuId = 0;
    int bitrate = 5000000;  // 5Mbps

    // 1) Decoder (HW decode on GPU)
    auto dec = std::make_shared<nv::Decoder>(
        gpuId, inFile.c_str(), /*rawOnDevice=*/true);

    // 2) Crop (NPP ROI-copy on GPU)
    auto crop = std::make_shared<nv::Crop>(
        gpuId, w, h, x, y);

    // 3) Encoder (HW encode on GPU)
    auto enc = std::make_shared<nv::Encoder>(
        gpuId, w, h, bitrate);

    // 4) Chain them and run
    std::vector<std::shared_ptr<nv::Module>> pipeline = { dec, crop, enc };
    nv::Transcoder transcoder(pipeline);
    bool ok = transcoder.transcodeFile(inFile, outFile, gpuId);
    if (!ok) {
        std::cerr << "Transcoding failed\n";
        return 2;
    }

    std::cout << "Cropped " << inFile
              << " → " << outFile
              << " [" << w << "×" << h
              << " at (" << x << "," << y << ")]\n";
    return 0;
}
