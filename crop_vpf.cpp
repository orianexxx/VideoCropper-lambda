#include <NvDecoder.h>
#include <NvEncoder.h>
#include <CUVIDInterop.hpp>   // wrapper around cuvid context
#include <nvUtils/FFmpegFilter.h> // helper to build GPU filterchains

#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  if (argc != 7) {
    std::cerr << "Usage: " << argv[0]
              << " <in.mp4> <out.mp4> <w> <h> <x> <y>\n";
    return 1;
  }

  std::string inFile  = argv[1];
  std::string outFile = argv[2];
  int W = std::atoi(argv[3]),
      H = std::atoi(argv[4]),
      X = std::atoi(argv[5]),
      Y = std::atoi(argv[6]);

  // 1) Create CUDA context & decoder
  CUcontext cuCtx = vpf::CreateCudaContext(0);
  vpf::NvDecoder dec(cuCtx, inFile.c_str(), /*useDeviceFrame=*/true);

  // 2) Build a GPU filter graph: crop→format(nv12)
  std::string ffFilt = "crop=" + std::to_string(W)  + ":" +
                                 std::to_string(H)  + ":" +
                                 std::to_string(X)  + ":" +
                                 std::to_string(Y)  + ",format=nv12";
  nvUtils::FFmpegFilter filter(cuCtx, dec.GetWidth(), dec.GetHeight(),
                              ffFilt.c_str());

  // 3) Create an NVENC encoder matching decoder’s props
  vpf::NvEncoderCuda enc(cuCtx,
                         W, H,
                         dec.GetCreateParams());

  enc.SetCodec(vpf::NV_ENC_H264);
  enc.SetBitrate(5000000);
  enc.SetPreset(vpf::NV_ENC_PRESET_FAST);

  // 4) Open output file
  FILE* out = std::fopen(outFile.c_str(), "wb");
  if (!out) { perror("fopen"); return 1; }

  // 5) Process loop
  const uint8_t* rawFrame = nullptr;
  int rawBytes = 0;
  while (dec.Decode(&rawFrame, &rawBytes)) {
    // push into filter
    filter.Push(rawFrame);

    // pull all filtered frames
    std::vector<CUdeviceptr> frames;
    filter.Pull(frames);

    for (auto f : frames) {
      // encode GPU frame
      std::vector<std::vector<uint8_t>> packets;
      enc.Encode(f, packets);

      // write NALUs
      for (auto &pkt : packets)
        std::fwrite(pkt.data(), 1, pkt.size(), out);
    }
  }

  // flush encoder
  std::vector<std::vector<uint8_t>> finalPkts;
  enc.Flush(finalPkts);
  for (auto &pkt : finalPkts)
    std::fwrite(pkt.data(), 1, pkt.size(), out);

  std::fclose(out);
  std::cout << "Cropped to " << W<<"x"<<H<<" @("<<X<<","<<Y<<")\n";
  return 0;
}
