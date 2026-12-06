#pragma once

#include "dsp_fft.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mr {

enum class ModelType {
    GTCRN = 0,          // 16 kHz Mono, ultra-low latency (~50 ms)
    KimVocal2_FP16 = 1, // 44.1 kHz Stereo MDX-Net FP16
    KimVocal2_FP32 = 2, // 44.1 kHz Stereo MDX-Net FP32
    VocFT = 3,          // 44.1 kHz Stereo UVR-MDX-NET-Voc_FT
};

enum class ExecutionBackend {
    AutoDmlThenCpu = 0,
    CpuOnly = 1,
};

struct EngineConfig {
    ModelType model = ModelType::GTCRN;
    ExecutionBackend backend = ExecutionBackend::AutoDmlThenCpu;
    std::string model_dir;
    uint32_t mdx_chunk_ms = 2500; // Configurable MDX-Net chunk delay (1500 - 5500 ms)
    int num_threads = 0;          // 0 = auto
};

/**
 * Streaming ONNX separation engine supporting both GTCRN (16 kHz mono, 16 ms hop)
 * and MDX-Net (Kim_Vocal_2 / Voc_FT, 44.1 kHz stereo, configurable sliding-window hop).
 */
class OnnxSeparatorEngine {
public:
    OnnxSeparatorEngine();
    ~OnnxSeparatorEngine();

    bool initialize(const EngineConfig &cfg, std::string &error_out);
    void reset();

    bool is_ready() const;
    uint32_t model_sample_rate() const;
    uint32_t algorithmic_latency_ms() const;
    std::string active_provider() const;
    std::string loaded_model_filename() const;

    /**
     * Feed planar stereo audio at the model's native sample rate.
     * Emits separated vocal samples into out_l / out_r whenever enough frames are accumulated.
     */
    void process_block(const float *in_l, const float *in_r, size_t frames,
                       std::vector<float> &out_l, std::vector<float> &out_r);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mr
