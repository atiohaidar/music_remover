#include "onnx_engine.hpp"

#include <onnxruntime_cxx_api.h>
#if defined(_WIN32) && defined(MR_ENABLE_DIRECTML)
#include <dml_provider_factory.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <numeric>

namespace fs = std::filesystem;

namespace mr {

namespace {

constexpr int kGtcrnNfft = 512;
constexpr int kGtcrnHop = 256;
constexpr int kGtcrnBins = 257;
constexpr uint32_t kGtcrnSampleRate = 16000;

constexpr int kMdxNfft = 7680;
constexpr int kMdxHop = 1024;
constexpr int kMdxDimF = 3072;
constexpr int kMdxDimT = 256;
constexpr int kMdxContextSamples = (kMdxDimT - 1) * kMdxHop; // 261120 (~5.92s)
constexpr int kMdxPadLen = kMdxNfft / 2;                     // 3840
constexpr uint32_t kMdxSampleRate = 44100;

const char *model_filename_for(ModelType type) {
    switch (type) {
    case ModelType::GTCRN:
        return "gtcrn_simple.onnx";
    case ModelType::KimVocal2_FP16:
        return "Kim_Vocal_2_fp16.onnx";
    case ModelType::KimVocal2_FP32:
        return "Kim_Vocal_2.onnx";
    case ModelType::VocFT:
        return "UVR-MDX-NET-Voc_FT.onnx";
    }
    return "gtcrn_simple.onnx";
}

float mdx_compensate_for(ModelType type) {
    switch (type) {
    case ModelType::VocFT:
        return 1.021f;
    case ModelType::KimVocal2_FP16:
    case ModelType::KimVocal2_FP32:
        return 1.009f;
    default:
        return 1.0f;
    }
}

} // namespace

struct OnnxSeparatorEngine::Impl {
    EngineConfig cfg{};
    bool ready = false;
    std::string active_provider = "None";
    std::string loaded_filename;

    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "obs-music-remover"};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::unique_ptr<Ort::Session> session;
    std::string mdx_input_name;
    std::string mdx_output_name;

    // FFT helpers
    FFT512 fft512;
    FFT7680 fft7680;

    // GTCRN state
    std::array<float, kGtcrnNfft> sqrt_hann{};
    std::vector<float> gtcrn_accum;
    std::array<float, kGtcrnHop> gtcrn_in_prev{};
    std::array<float, kGtcrnHop> gtcrn_out_prev{};
    std::vector<float> conv_cache;
    std::vector<float> tra_cache;
    std::vector<float> inter_cache;

    // MDX-Net state
    std::array<float, kMdxNfft> mdx_hann{};
    std::vector<float> mdx_context_l;
    std::vector<float> mdx_context_r;
    std::vector<float> mdx_accum_l;
    std::vector<float> mdx_accum_r;
    std::vector<float> mdx_prev_tail_l;
    std::vector<float> mdx_prev_tail_r;
    bool mdx_has_prev_tail = false;
    size_t mdx_chunk_size = 110250;
    size_t mdx_overlap = 16537;
    size_t mdx_hop_size = 93713;
    std::vector<float> mdx_fade_in;
    std::vector<float> mdx_fade_out;
    float mdx_compensate = 1.009f;

    // Reusable MDX scratch buffers
    std::vector<float> mdx_padded_l;
    std::vector<float> mdx_padded_r;
    std::vector<float> mdx_tensor_in;
    std::vector<float> mdx_ola_l;
    std::vector<float> mdx_ola_r;
    std::vector<float> mdx_win_sum;

    Impl() {
        for (int i = 0; i < kGtcrnNfft; ++i) {
            sqrt_hann[i] = std::sqrt(0.5f * (1.0f - std::cos(static_cast<float>(2.0 * kPi * i / kGtcrnNfft))));
        }
        for (int i = 0; i < kMdxNfft; ++i) {
            mdx_hann[i] = 0.5f * (1.0f - std::cos(static_cast<float>(2.0 * kPi * i / kMdxNfft)));
        }
    }

    void reset_state() {
        gtcrn_accum.clear();
        gtcrn_in_prev.fill(0.0f);
        gtcrn_out_prev.fill(0.0f);
        conv_cache.assign(2 * 1 * 16 * 16 * 33, 0.0f);
        tra_cache.assign(2 * 3 * 1 * 1 * 16, 0.0f);
        inter_cache.assign(2 * 1 * 33 * 16, 0.0f);

        mdx_context_l.assign(kMdxContextSamples, 0.0f);
        mdx_context_r.assign(kMdxContextSamples, 0.0f);
        mdx_accum_l.clear();
        mdx_accum_r.clear();
        mdx_prev_tail_l.clear();
        mdx_prev_tail_r.clear();
        mdx_has_prev_tail = false;
    }

    void configure_mdx_chunking(uint32_t chunk_ms) {
        uint32_t clamped_ms = std::clamp<uint32_t>(chunk_ms, 1200, 5500);
        mdx_chunk_size = std::clamp<size_t>(
            static_cast<size_t>((static_cast<double>(clamped_ms) / 1000.0) * kMdxSampleRate),
            8192, static_cast<size_t>(kMdxContextSamples));
        mdx_overlap = static_cast<size_t>(mdx_chunk_size * 0.15);
        if (mdx_overlap >= mdx_chunk_size / 2) {
            mdx_overlap = mdx_chunk_size / 4;
        }
        mdx_hop_size = mdx_chunk_size - mdx_overlap;

        mdx_fade_in.resize(mdx_overlap);
        mdx_fade_out.resize(mdx_overlap);
        for (size_t i = 0; i < mdx_overlap; ++i) {
            double t = (mdx_overlap > 1)
                           ? (static_cast<double>(i) / static_cast<double>(mdx_overlap - 1)) * (kPi * 0.5)
                           : (kPi * 0.5);
            float s = static_cast<float>(std::sin(t));
            float c = static_cast<float>(std::cos(t));
            mdx_fade_in[i] = s * s;
            mdx_fade_out[i] = c * c;
        }

        mdx_padded_l.assign(kMdxContextSamples + kMdxNfft, 0.0f);
        mdx_padded_r.assign(kMdxContextSamples + kMdxNfft, 0.0f);
        mdx_tensor_in.assign(static_cast<size_t>(4) * kMdxDimF * kMdxDimT, 0.0f);
        mdx_ola_l.assign(kMdxContextSamples + kMdxNfft, 0.0f);
        mdx_ola_r.assign(kMdxContextSamples + kMdxNfft, 0.0f);
        mdx_win_sum.assign(kMdxContextSamples + kMdxNfft, 0.0f);
    }

    void process_gtcrn_frame(const float *hop_samples, float *out_hop) {
        const auto &br = fft512.bit_rev();
        std::array<float, kGtcrnNfft> frame{};
        std::memcpy(frame.data(), gtcrn_in_prev.data(), kGtcrnHop * sizeof(float));
        std::memcpy(frame.data() + kGtcrnHop, hop_samples, kGtcrnHop * sizeof(float));
        std::memcpy(gtcrn_in_prev.data(), hop_samples, kGtcrnHop * sizeof(float));

        std::array<float, kGtcrnNfft> fft_re{};
        std::array<float, kGtcrnNfft> fft_im{};
        for (int i = 0; i < kGtcrnNfft; ++i) {
            int r = br[i];
            fft_re[i] = frame[r] * sqrt_hann[r];
            fft_im[i] = 0.0f;
        }
        fft512.transform_in_place(fft_re.data(), fft_im.data(), false);

        std::array<float, kGtcrnBins * 2> mix_data{};
        for (int k = 0; k < kGtcrnBins; ++k) {
            mix_data[2 * k] = fft_re[k];
            mix_data[2 * k + 1] = fft_im[k];
        }

        const int64_t mix_shape[4] = {1, kGtcrnBins, 1, 2};
        const int64_t conv_shape[5] = {2, 1, 16, 16, 33};
        const int64_t tra_shape[5] = {2, 3, 1, 1, 16};
        const int64_t inter_shape[4] = {2, 1, 33, 16};

        std::array<Ort::Value, 4> inputs = {
            Ort::Value::CreateTensor<float>(mem_info, mix_data.data(), mix_data.size(), mix_shape, 4),
            Ort::Value::CreateTensor<float>(mem_info, conv_cache.data(), conv_cache.size(), conv_shape, 5),
            Ort::Value::CreateTensor<float>(mem_info, tra_cache.data(), tra_cache.size(), tra_shape, 5),
            Ort::Value::CreateTensor<float>(mem_info, inter_cache.data(), inter_cache.size(), inter_shape, 4),
        };

        static const char *input_names[4] = {"mix", "conv_cache", "tra_cache", "inter_cache"};
        static const char *output_names[4] = {"enh", "conv_cache_out", "tra_cache_out", "inter_cache_out"};

        auto outputs = session->Run(Ort::RunOptions{nullptr},
                                    input_names, inputs.data(), 4,
                                    output_names, 4);

        const float *enh = outputs[0].GetTensorData<float>();
        const float *new_conv = outputs[1].GetTensorData<float>();
        const float *new_tra = outputs[2].GetTensorData<float>();
        const float *new_inter = outputs[3].GetTensorData<float>();

        std::memcpy(conv_cache.data(), new_conv, conv_cache.size() * sizeof(float));
        std::memcpy(tra_cache.data(), new_tra, tra_cache.size() * sizeof(float));
        std::memcpy(inter_cache.data(), new_inter, inter_cache.size() * sizeof(float));

        std::array<float, kGtcrnNfft> spec_re{};
        std::array<float, kGtcrnNfft> spec_im{};
        for (int k = 0; k < kGtcrnBins; ++k) {
            spec_re[k] = enh[2 * k];
            spec_im[k] = enh[2 * k + 1];
        }
        for (int k = 1; k < kGtcrnNfft / 2; ++k) {
            spec_re[kGtcrnNfft - k] = spec_re[k];
            spec_im[kGtcrnNfft - k] = -spec_im[k];
        }
        for (int i = 0; i < kGtcrnNfft; ++i) {
            int r = br[i];
            fft_re[i] = spec_re[r];
            fft_im[i] = spec_im[r];
        }
        fft512.transform_in_place(fft_re.data(), fft_im.data(), true);

        for (int i = 0; i < kGtcrnHop; ++i) {
            out_hop[i] = gtcrn_out_prev[i] + fft_re[i] * sqrt_hann[i];
            gtcrn_out_prev[i] = fft_re[kGtcrnHop + i] * sqrt_hann[kGtcrnHop + i];
        }
    }

    void process_mdx_context(std::vector<float> &chunk_out_l, std::vector<float> &chunk_out_r) {
        std::fill(mdx_padded_l.begin(), mdx_padded_l.end(), 0.0f);
        std::fill(mdx_padded_r.begin(), mdx_padded_r.end(), 0.0f);
        std::memcpy(mdx_padded_l.data() + kMdxPadLen, mdx_context_l.data(), kMdxContextSamples * sizeof(float));
        std::memcpy(mdx_padded_r.data() + kMdxPadLen, mdx_context_r.data(), kMdxContextSamples * sizeof(float));

        std::array<float, kMdxNfft> win_frame{};
        std::array<float, kMdxNfft> out_re{};
        std::array<float, kMdxNfft> out_im{};

        constexpr size_t plane_size = static_cast<size_t>(kMdxDimF) * kMdxDimT;

        // STFT Left -> planes 0, 1
        for (int f = 0; f < kMdxDimT; ++f) {
            int start = f * kMdxHop;
            for (int i = 0; i < kMdxNfft; ++i) {
                win_frame[i] = mdx_padded_l[start + i] * mdx_hann[i];
            }
            fft7680.transform(win_frame.data(), nullptr, out_re.data(), out_im.data(), false);
            for (int k = 0; k < kMdxDimF; ++k) {
                size_t idx = static_cast<size_t>(k) * kMdxDimT + f;
                mdx_tensor_in[idx] = out_re[k];
                mdx_tensor_in[plane_size + idx] = out_im[k];
            }
        }

        // STFT Right -> planes 2, 3
        for (int f = 0; f < kMdxDimT; ++f) {
            int start = f * kMdxHop;
            for (int i = 0; i < kMdxNfft; ++i) {
                win_frame[i] = mdx_padded_r[start + i] * mdx_hann[i];
            }
            fft7680.transform(win_frame.data(), nullptr, out_re.data(), out_im.data(), false);
            for (int k = 0; k < kMdxDimF; ++k) {
                size_t idx = static_cast<size_t>(k) * kMdxDimT + f;
                mdx_tensor_in[2 * plane_size + idx] = out_re[k];
                mdx_tensor_in[3 * plane_size + idx] = out_im[k];
            }
        }

        const int64_t in_shape[4] = {1, 4, kMdxDimF, kMdxDimT};
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem_info, mdx_tensor_in.data(), mdx_tensor_in.size(), in_shape, 4);

        const char *in_names[1] = {mdx_input_name.c_str()};
        const char *out_names[1] = {mdx_output_name.c_str()};

        auto outputs = session->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);
        const float *out_data = outputs[0].GetTensorData<float>();

        std::fill(mdx_ola_l.begin(), mdx_ola_l.end(), 0.0f);
        std::fill(mdx_ola_r.begin(), mdx_ola_r.end(), 0.0f);
        std::fill(mdx_win_sum.begin(), mdx_win_sum.end(), 0.0f);

        std::array<float, kMdxNfft> spec_re{};
        std::array<float, kMdxNfft> spec_im{};
        std::array<float, kMdxNfft> time_re{};

        // Only need iSTFT frames covering the tail `mdx_chunk_size` (plus window margin),
        // which saves substantial CPU time when chunk_size < context_samples!
        const int tail_start_sample = std::max(0, kMdxContextSamples - static_cast<int>(mdx_chunk_size));
        const int first_frame = std::max(0, (tail_start_sample - kMdxPadLen) / kMdxHop);

        for (int f = first_frame; f < kMdxDimT; ++f) {
            int start = f * kMdxHop;

            // Left
            spec_re.fill(0.0f);
            spec_im.fill(0.0f);
            for (int k = 0; k < kMdxDimF; ++k) {
                size_t idx = static_cast<size_t>(k) * kMdxDimT + f;
                float re = out_data[idx];
                float im = out_data[plane_size + idx];
                spec_re[k] = re;
                spec_im[k] = im;
                if (k > 0) {
                    spec_re[kMdxNfft - k] = re;
                    spec_im[kMdxNfft - k] = -im;
                }
            }
            fft7680.transform(spec_re.data(), spec_im.data(), time_re.data(), nullptr, true);
            for (int i = 0; i < kMdxNfft; ++i) {
                float w = mdx_hann[i];
                mdx_ola_l[start + i] += time_re[i] * w;
                mdx_win_sum[start + i] += w * w;
            }

            // Right
            spec_re.fill(0.0f);
            spec_im.fill(0.0f);
            for (int k = 0; k < kMdxDimF; ++k) {
                size_t idx = static_cast<size_t>(k) * kMdxDimT + f;
                float re = out_data[2 * plane_size + idx];
                float im = out_data[3 * plane_size + idx];
                spec_re[k] = re;
                spec_im[k] = im;
                if (k > 0) {
                    spec_re[kMdxNfft - k] = re;
                    spec_im[kMdxNfft - k] = -im;
                }
            }
            fft7680.transform(spec_re.data(), spec_im.data(), time_re.data(), nullptr, true);
            for (int i = 0; i < kMdxNfft; ++i) {
                mdx_ola_r[start + i] += time_re[i] * mdx_hann[i];
            }
        }

        chunk_out_l.resize(mdx_chunk_size);
        chunk_out_r.resize(mdx_chunk_size);
        for (size_t i = 0; i < mdx_chunk_size; ++i) {
            size_t stft_pos = static_cast<size_t>(kMdxPadLen + tail_start_sample) + i;
            float denom = mdx_win_sum[stft_pos] > 1e-8f ? mdx_win_sum[stft_pos] : 1.0f;
            chunk_out_l[i] = std::clamp((mdx_ola_l[stft_pos] / denom) * mdx_compensate, -0.99f, 0.99f);
            chunk_out_r[i] = std::clamp((mdx_ola_r[stft_pos] / denom) * mdx_compensate, -0.99f, 0.99f);
        }
    }
};

OnnxSeparatorEngine::OnnxSeparatorEngine() : impl_(std::make_unique<Impl>()) {}
OnnxSeparatorEngine::~OnnxSeparatorEngine() = default;

bool OnnxSeparatorEngine::initialize(const EngineConfig &cfg, std::string &error_out) {
    impl_->ready = false;
    impl_->session.reset();
    impl_->cfg = cfg;
    impl_->loaded_filename = model_filename_for(cfg.model);
    impl_->mdx_compensate = mdx_compensate_for(cfg.model);

    fs::path model_path = fs::path(cfg.model_dir) / impl_->loaded_filename;
    if (!fs::exists(model_path)) {
        error_out = "Model file not found: " + model_path.string();
        return false;
    }

    auto try_create_session = [&](bool use_dml) -> bool {
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (cfg.num_threads > 0) {
            opts.SetIntraOpNumThreads(cfg.num_threads);
        }

        if (use_dml) {
#if defined(_WIN32) && defined(MR_ENABLE_DIRECTML)
            opts.DisableMemPattern();
            opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            OrtStatus *dml_status = OrtSessionOptionsAppendExecutionProvider_DML(opts, 0);
            if (dml_status != nullptr) {
                Ort::GetApi().ReleaseStatus(dml_status);
                return false;
            }
#else
            return false;
#endif
        } else {
            opts.EnableCpuMemArena();
            opts.EnableMemPattern();
        }

        try {
#ifdef _WIN32
            std::wstring wpath = model_path.wstring();
            impl_->session = std::make_unique<Ort::Session>(impl_->env, wpath.c_str(), opts);
#else
            std::string spath = model_path.string();
            impl_->session = std::make_unique<Ort::Session>(impl_->env, spath.c_str(), opts);
#endif
            impl_->active_provider = use_dml ? "DirectML (GPU)" : "CPU";
            return true;
        } catch (const Ort::Exception &e) {
            error_out = e.what();
            impl_->session.reset();
            return false;
        }
    };

    bool ok = false;
    if (cfg.backend == ExecutionBackend::AutoDmlThenCpu && cfg.model != ModelType::GTCRN) {
        // DirectML shines for heavy MDX-Net; GTCRN is tiny (523 KB) and faster on CPU without GPU transfer overhead
        ok = try_create_session(true);
    }
    if (!ok) {
        ok = try_create_session(false);
    }
    if (!ok) {
        return false;
    }

    if (cfg.model != ModelType::GTCRN) {
        Ort::AllocatorWithDefaultOptions alloc;
        auto in_name = impl_->session->GetInputNameAllocated(0, alloc);
        auto out_name = impl_->session->GetOutputNameAllocated(0, alloc);
        impl_->mdx_input_name = in_name.get();
        impl_->mdx_output_name = out_name.get();
        impl_->configure_mdx_chunking(cfg.mdx_chunk_ms);
    }

    impl_->reset_state();
    impl_->ready = true;
    return true;
}

void OnnxSeparatorEngine::reset() {
    impl_->reset_state();
}

bool OnnxSeparatorEngine::is_ready() const {
    return impl_->ready;
}

uint32_t OnnxSeparatorEngine::model_sample_rate() const {
    return (impl_->cfg.model == ModelType::GTCRN) ? kGtcrnSampleRate : kMdxSampleRate;
}

uint32_t OnnxSeparatorEngine::algorithmic_latency_ms() const {
    if (impl_->cfg.model == ModelType::GTCRN) {
        return 48; // 512-sample STFT window + scheduling margin
    }
    return static_cast<uint32_t>((static_cast<double>(impl_->mdx_hop_size) / kMdxSampleRate) * 1000.0);
}

std::string OnnxSeparatorEngine::active_provider() const {
    return impl_->active_provider;
}

std::string OnnxSeparatorEngine::loaded_model_filename() const {
    return impl_->loaded_filename;
}

void OnnxSeparatorEngine::process_block(const float *in_l, const float *in_r, size_t frames,
                                        std::vector<float> &out_l, std::vector<float> &out_r) {
    out_l.clear();
    out_r.clear();
    if (!impl_->ready || frames == 0) {
        return;
    }

    if (impl_->cfg.model == ModelType::GTCRN) {
        impl_->gtcrn_accum.reserve(impl_->gtcrn_accum.size() + frames);
        for (size_t i = 0; i < frames; ++i) {
            float l = in_l ? in_l[i] : 0.0f;
            float r = in_r ? in_r[i] : l;
            impl_->gtcrn_accum.push_back(0.5f * (l + r));
        }

        size_t offset = 0;
        std::array<float, kGtcrnHop> hop_out{};
        while (impl_->gtcrn_accum.size() - offset >= kGtcrnHop) {
            impl_->process_gtcrn_frame(impl_->gtcrn_accum.data() + offset, hop_out.data());
            out_l.insert(out_l.end(), hop_out.begin(), hop_out.end());
            out_r.insert(out_r.end(), hop_out.begin(), hop_out.end());
            offset += kGtcrnHop;
        }
        if (offset > 0) {
            impl_->gtcrn_accum.erase(impl_->gtcrn_accum.begin(),
                                     impl_->gtcrn_accum.begin() + static_cast<std::ptrdiff_t>(offset));
        }
        return;
    }

    // MDX-Net stereo sliding-window processing
    impl_->mdx_accum_l.reserve(impl_->mdx_accum_l.size() + frames);
    impl_->mdx_accum_r.reserve(impl_->mdx_accum_r.size() + frames);
    for (size_t i = 0; i < frames; ++i) {
        float l = in_l ? in_l[i] : 0.0f;
        float r = in_r ? in_r[i] : l;
        impl_->mdx_accum_l.push_back(l);
        impl_->mdx_accum_r.push_back(r);
    }

    std::vector<float> chunk_l;
    std::vector<float> chunk_r;
    const size_t hop = impl_->mdx_hop_size;
    const size_t ov = impl_->mdx_overlap;

    while (impl_->mdx_accum_l.size() >= hop) {
        // Shift rolling context left by hop and append new hop
        if (hop >= static_cast<size_t>(kMdxContextSamples)) {
            std::memcpy(impl_->mdx_context_l.data(),
                        impl_->mdx_accum_l.data() + (hop - kMdxContextSamples),
                        kMdxContextSamples * sizeof(float));
            std::memcpy(impl_->mdx_context_r.data(),
                        impl_->mdx_accum_r.data() + (hop - kMdxContextSamples),
                        kMdxContextSamples * sizeof(float));
        } else {
            size_t keep = static_cast<size_t>(kMdxContextSamples) - hop;
            std::memmove(impl_->mdx_context_l.data(), impl_->mdx_context_l.data() + hop, keep * sizeof(float));
            std::memmove(impl_->mdx_context_r.data(), impl_->mdx_context_r.data() + hop, keep * sizeof(float));
            std::memcpy(impl_->mdx_context_l.data() + keep, impl_->mdx_accum_l.data(), hop * sizeof(float));
            std::memcpy(impl_->mdx_context_r.data() + keep, impl_->mdx_accum_r.data(), hop * sizeof(float));
        }

        impl_->mdx_accum_l.erase(impl_->mdx_accum_l.begin(),
                                 impl_->mdx_accum_l.begin() + static_cast<std::ptrdiff_t>(hop));
        impl_->mdx_accum_r.erase(impl_->mdx_accum_r.begin(),
                                 impl_->mdx_accum_r.begin() + static_cast<std::ptrdiff_t>(hop));

        impl_->process_mdx_context(chunk_l, chunk_r);

        // Raised-cosine crossfade head with previous tail, emit `hop` samples
        size_t base = out_l.size();
        out_l.resize(base + hop);
        out_r.resize(base + hop);

        if (ov > 0 && impl_->mdx_has_prev_tail) {
            for (size_t i = 0; i < ov; ++i) {
                out_l[base + i] = impl_->mdx_prev_tail_l[i] * impl_->mdx_fade_out[i] +
                                  chunk_l[i] * impl_->mdx_fade_in[i];
                out_r[base + i] = impl_->mdx_prev_tail_r[i] * impl_->mdx_fade_out[i] +
                                  chunk_r[i] * impl_->mdx_fade_in[i];
            }
            for (size_t i = ov; i < hop; ++i) {
                out_l[base + i] = chunk_l[i];
                out_r[base + i] = chunk_r[i];
            }
        } else {
            std::memcpy(out_l.data() + base, chunk_l.data(), hop * sizeof(float));
            std::memcpy(out_r.data() + base, chunk_r.data(), hop * sizeof(float));
        }

        if (ov > 0) {
            impl_->mdx_prev_tail_l.assign(chunk_l.begin() + static_cast<std::ptrdiff_t>(hop), chunk_l.end());
            impl_->mdx_prev_tail_r.assign(chunk_r.begin() + static_cast<std::ptrdiff_t>(hop), chunk_r.end());
            impl_->mdx_has_prev_tail = true;
        }
    }
}

} // namespace mr
