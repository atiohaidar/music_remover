#include "dsp_fft.hpp"
#include "onnx_engine.hpp"
#include "sync_registry.hpp"

#include <obs-module.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char *PROP_MODEL = "model";
constexpr const char *PROP_BACKEND = "backend";
constexpr const char *PROP_STRENGTH = "strength";
constexpr const char *PROP_TARGET_DELAY_MS = "target_delay_ms";
constexpr const char *PROP_MDX_CHUNK_MS = "mdx_chunk_ms";
constexpr const char *PROP_SYNC_GROUP = "sync_group";
constexpr const char *PROP_MODEL_DIR = "model_dir";
constexpr const char *PROP_BYPASS = "bypass";

struct AudioFilterData {
    obs_source_t *context = nullptr;

    // User settings
    mr::ModelType model_type = mr::ModelType::GTCRN;
    mr::ExecutionBackend backend = mr::ExecutionBackend::AutoDmlThenCpu;
    std::atomic<float> strength{1.0f};
    std::atomic<bool> bypass{false};
    uint32_t mdx_chunk_ms = 2500;
    uint32_t target_delay_ms = 60;
    std::string sync_group = "default";
    std::string model_dir;

    // OBS audio stream info
    uint32_t obs_sample_rate = 48000;

    // Threading & decoupling
    std::mutex in_mu;
    std::condition_variable in_cv;
    mr::AudioRingBuffer in_ring{48000 * 8};

    std::mutex out_mu;
    mr::AudioRingBuffer out_ring{48000 * 12};

    // Dry delay line (accessed only on OBS audio thread)
    mr::AudioRingBuffer dry_ring{48000 * 12};
    size_t active_delay_frames = 0;

    std::atomic<bool> running{false};
    std::atomic<bool> reload_requested{false};
    std::mutex cfg_mu;
    std::thread worker_thread;

    // Scratch buffers for audio thread
    std::vector<float> wet_l;
    std::vector<float> wet_r;
    std::vector<float> dry_l;
    std::vector<float> dry_r;

    uint32_t compute_effective_delay_ms() const {
        if (bypass.load()) {
            return 0;
        }
        if (model_type == mr::ModelType::GTCRN) {
            return std::clamp<uint32_t>(target_delay_ms, 50, 8000);
        }
        // For MDX-Net, ensure deterministic buffer is at least chunk_ms + 400ms compute headroom
        uint32_t min_safe_ms = mdx_chunk_ms + 400;
        return std::clamp<uint32_t>(std::max(target_delay_ms, min_safe_ms), min_safe_ms, 8000);
    }

    void reset_delay_lines_locked(uint32_t effective_ms) {
        size_t delay_frames = static_cast<size_t>((static_cast<double>(effective_ms) / 1000.0) * obs_sample_rate);
        active_delay_frames = delay_frames;

        out_ring.resize(std::max<size_t>(delay_frames * 2 + obs_sample_rate * 2, obs_sample_rate * 4));
        out_ring.push_silence(delay_frames);

        dry_ring.resize(std::max<size_t>(delay_frames * 2 + obs_sample_rate * 2, obs_sample_rate * 4));
        dry_ring.push_silence(delay_frames);
    }
};

std::string default_models_dir() {
    char *data_path = obs_module_file("models");
    if (data_path) {
        std::string result(data_path);
        bfree(data_path);
        return result;
    }
    return "models";
}

void worker_loop(AudioFilterData *f) {
    mr::OnnxSeparatorEngine engine;
    mr::LinearResampler down_l, down_r;
    mr::LinearResampler up_l, up_r;

    std::vector<float> obs_l, obs_r;
    std::vector<float> mod_in_l, mod_in_r;
    std::vector<float> mod_out_l, mod_out_r;
    std::vector<float> out_obs_l, out_obs_r;

    while (f->running.load()) {
        if (f->reload_requested.exchange(false)) {
            mr::EngineConfig cfg;
            uint32_t sr = 48000;
            uint32_t eff_delay_ms = 60;
            std::string group;
            {
                std::lock_guard<std::mutex> lock(f->cfg_mu);
                cfg.model = f->model_type;
                cfg.backend = f->backend;
                cfg.model_dir = f->model_dir.empty() ? default_models_dir() : f->model_dir;
                cfg.mdx_chunk_ms = f->mdx_chunk_ms;
                sr = f->obs_sample_rate;
                eff_delay_ms = f->compute_effective_delay_ms();
                group = f->sync_group;
            }

            std::string err;
            if (engine.initialize(cfg, err)) {
                blog(LOG_INFO,
                     "[obs-music-remover] Loaded %s on %s (model_sr=%u Hz, locked_delay=%u ms, sync_group='%s')",
                     engine.loaded_model_filename().c_str(),
                     engine.active_provider().c_str(),
                     engine.model_sample_rate(),
                     eff_delay_ms,
                     group.c_str());

                down_l.configure(sr, engine.model_sample_rate());
                down_r.configure(sr, engine.model_sample_rate());
                up_l.configure(engine.model_sample_rate(), sr);
                up_r.configure(engine.model_sample_rate(), sr);

                {
                    std::lock_guard<std::mutex> in_lock(f->in_mu);
                    f->in_ring.clear();
                }
                {
                    std::lock_guard<std::mutex> out_lock(f->out_mu);
                    f->reset_delay_lines_locked(eff_delay_ms);
                }
                mr::SyncRegistry::instance().publish_delay_ms(group, eff_delay_ms);
            } else {
                blog(LOG_WARNING, "[obs-music-remover] Failed to load model: %s", err.c_str());
                mr::SyncRegistry::instance().publish_delay_ms(group, 0);
            }
        }

        size_t avail = 0;
        {
            std::unique_lock<std::mutex> lock(f->in_mu);
            f->in_cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                return !f->running.load() || f->reload_requested.load() || f->in_ring.size() >= 512;
            });
            if (!f->running.load()) break;
            if (f->reload_requested.load()) continue;
            avail = f->in_ring.size();
            if (avail == 0) continue;

            size_t take = std::min<size_t>(avail, 4096);
            obs_l.resize(take);
            obs_r.resize(take);
            f->in_ring.pop(obs_l.data(), obs_r.data(), take);
        }

        if (!engine.is_ready()) {
            // Passthrough if model failed to load
            std::lock_guard<std::mutex> out_lock(f->out_mu);
            f->out_ring.push(obs_l.data(), obs_r.data(), obs_l.size());
            continue;
        }

        down_l.process(obs_l.data(), obs_l.size(), mod_in_l);
        down_r.process(obs_r.data(), obs_r.size(), mod_in_r);

        size_t n_mod = std::min(mod_in_l.size(), mod_in_r.size());
        engine.process_block(mod_in_l.data(), mod_in_r.data(), n_mod, mod_out_l, mod_out_r);

        if (!mod_out_l.empty()) {
            up_l.process(mod_out_l.data(), mod_out_l.size(), out_obs_l);
            up_r.process(mod_out_r.data(), mod_out_r.size(), out_obs_r);

            size_t n_out = std::min(out_obs_l.size(), out_obs_r.size());
            std::lock_guard<std::mutex> out_lock(f->out_mu);
            f->out_ring.push(out_obs_l.data(), out_obs_r.data(), n_out);
        }
    }
}

const char *audio_filter_get_name(void *) {
    return "Music Remover (Audio)";
}

void audio_filter_defaults(obs_data_t *settings) {
    obs_data_set_default_int(settings, PROP_MODEL, static_cast<int>(mr::ModelType::GTCRN));
    obs_data_set_default_int(settings, PROP_BACKEND, static_cast<int>(mr::ExecutionBackend::AutoDmlThenCpu));
    obs_data_set_default_double(settings, PROP_STRENGTH, 100.0);
    obs_data_set_default_int(settings, PROP_MDX_CHUNK_MS, 2500);
    obs_data_set_default_int(settings, PROP_TARGET_DELAY_MS, 60);
    obs_data_set_default_string(settings, PROP_SYNC_GROUP, "default");
    obs_data_set_default_string(settings, PROP_MODEL_DIR, "");
    obs_data_set_default_bool(settings, PROP_BYPASS, false);
}

void audio_filter_update(void *data, obs_data_t *settings) {
    auto *f = static_cast<AudioFilterData *>(data);

    auto new_model = static_cast<mr::ModelType>(obs_data_get_int(settings, PROP_MODEL));
    auto new_backend = static_cast<mr::ExecutionBackend>(obs_data_get_int(settings, PROP_BACKEND));
    float new_strength = static_cast<float>(obs_data_get_double(settings, PROP_STRENGTH) / 100.0);
    uint32_t new_chunk_ms = static_cast<uint32_t>(obs_data_get_int(settings, PROP_MDX_CHUNK_MS));
    uint32_t new_delay_ms = static_cast<uint32_t>(obs_data_get_int(settings, PROP_TARGET_DELAY_MS));
    const char *group_cstr = obs_data_get_string(settings, PROP_SYNC_GROUP);
    const char *dir_cstr = obs_data_get_string(settings, PROP_MODEL_DIR);
    bool new_bypass = obs_data_get_bool(settings, PROP_BYPASS);

    f->strength.store(std::clamp(new_strength, 0.0f, 1.0f));
    bool prev_bypass = f->bypass.exchange(new_bypass);

    bool need_reload = false;
    {
        std::lock_guard<std::mutex> lock(f->cfg_mu);
        std::string new_group = (group_cstr && group_cstr[0]) ? group_cstr : "default";
        std::string new_dir = dir_cstr ? dir_cstr : "";

        if (new_model != f->model_type || new_backend != f->backend ||
            new_chunk_ms != f->mdx_chunk_ms || new_delay_ms != f->target_delay_ms ||
            new_dir != f->model_dir || new_group != f->sync_group || prev_bypass != new_bypass) {
            if (new_group != f->sync_group) {
                mr::SyncRegistry::instance().remove_group(f->sync_group);
            }
            f->model_type = new_model;
            f->backend = new_backend;
            f->mdx_chunk_ms = new_chunk_ms;
            f->target_delay_ms = new_delay_ms;
            f->sync_group = new_group;
            f->model_dir = new_dir;
            need_reload = true;
        }
    }

    if (need_reload) {
        f->reload_requested.store(true);
        f->in_cv.notify_one();
    }
}

void *audio_filter_create(obs_data_t *settings, obs_source_t *source) {
    auto *f = new AudioFilterData();
    f->context = source;

    struct obs_audio_info oai{};
    if (obs_get_audio_info(&oai) && oai.samples_per_sec > 0) {
        f->obs_sample_rate = oai.samples_per_sec;
    }

    audio_filter_update(f, settings);
    f->reload_requested.store(true);
    f->running.store(true);
    f->worker_thread = std::thread(worker_loop, f);
    return f;
}

void audio_filter_destroy(void *data) {
    auto *f = static_cast<AudioFilterData *>(data);
    if (!f) return;

    f->running.store(false);
    f->in_cv.notify_all();
    if (f->worker_thread.joinable()) {
        f->worker_thread.join();
    }
    mr::SyncRegistry::instance().remove_group(f->sync_group);
    delete f;
}

struct obs_audio_data *audio_filter_process(void *data, struct obs_audio_data *audio) {
    auto *f = static_cast<AudioFilterData *>(data);
    if (!f || !audio || audio->frames == 0 || f->bypass.load()) {
        return audio;
    }

    const size_t frames = audio->frames;
    float *ch0 = reinterpret_cast<float *>(audio->data[0]);
    float *ch1 = reinterpret_cast<float *>(audio->data[1]);
    if (!ch0) return audio;

    // 1. Feed worker thread input queue
    {
        std::lock_guard<std::mutex> lock(f->in_mu);
        f->in_ring.push(ch0, ch1 ? ch1 : ch0, frames);
    }
    f->in_cv.notify_one();

    // 2. Pull deterministic delayed wet & aligned dry samples
    f->wet_l.resize(frames);
    f->wet_r.resize(frames);
    f->dry_l.resize(frames);
    f->dry_r.resize(frames);

    {
        std::lock_guard<std::mutex> lock(f->out_mu);
        f->dry_ring.push(ch0, ch1 ? ch1 : ch0, frames);
        f->dry_ring.pop(f->dry_l.data(), f->dry_r.data(), frames);
        f->out_ring.pop(f->wet_l.data(), f->wet_r.data(), frames);
    }

    // 3. Mix dry & wet in-place
    const float alpha = f->strength.load();
    const float dry_gain = 1.0f - alpha;
    for (size_t i = 0; i < frames; ++i) {
        ch0[i] = f->dry_l[i] * dry_gain + f->wet_l[i] * alpha;
        if (ch1) {
            ch1[i] = f->dry_r[i] * dry_gain + f->wet_r[i] * alpha;
        }
    }

    return audio;
}

obs_properties_t *audio_filter_properties(void *data) {
    obs_properties_t *props = obs_properties_create();

    obs_property_t *model_list = obs_properties_add_list(
        props, PROP_MODEL, "Model Pemisah Musik", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(model_list, "GTCRN (Low-Latency ~50ms, 16 kHz Mono)",
                              static_cast<int>(mr::ModelType::GTCRN));
    obs_property_list_add_int(model_list, "Kim Vocal 2 FP16 (44.1 kHz Stereo)",
                              static_cast<int>(mr::ModelType::KimVocal2_FP16));
    obs_property_list_add_int(model_list, "Kim Vocal 2 FP32 (44.1 kHz Stereo)",
                              static_cast<int>(mr::ModelType::KimVocal2_FP32));
    obs_property_list_add_int(model_list, "UVR-MDX-NET Voc_FT (44.1 kHz Stereo)",
                              static_cast<int>(mr::ModelType::VocFT));

    obs_property_t *backend_list = obs_properties_add_list(
        props, PROP_BACKEND, "Execution Provider", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(backend_list, "Auto (DirectML GPU -> CPU)",
                              static_cast<int>(mr::ExecutionBackend::AutoDmlThenCpu));
    obs_property_list_add_int(backend_list, "CPU Only (Multi-thread)",
                              static_cast<int>(mr::ExecutionBackend::CpuOnly));

    obs_properties_add_float_slider(props, PROP_STRENGTH, "Filter Strength (%)", 0.0, 100.0, 1.0);

    obs_properties_add_int_slider(
        props, PROP_MDX_CHUNK_MS, "MDX-Net Chunk Window (ms)", 1500, 5500, 100);

    obs_properties_add_int_slider(
        props, PROP_TARGET_DELAY_MS, "Target Deterministic Delay (ms)", 50, 8000, 50);

    obs_properties_add_text(
        props, PROP_SYNC_GROUP, "Sync Group ID (untuk Auto-Sync Video & Mic)", OBS_TEXT_DEFAULT);

    obs_properties_add_path(
        props, PROP_MODEL_DIR, "Folder Model ONNX (opsional, kosong = default plugin)",
        OBS_PATH_DIRECTORY, nullptr, nullptr);

    obs_properties_add_bool(props, PROP_BYPASS, "Bypass Filter (0 ms delay)");

    if (data) {
        auto *f = static_cast<AudioFilterData *>(data);
        uint32_t eff = f->compute_effective_delay_ms();
        std::string info = "Delay aktif yang di-broadcast ke Auto-Sync Video/Mic: " +
                           std::to_string(eff) + " ms (Group: " + f->sync_group + ")";
        obs_properties_add_text(props, "sync_status_info", info.c_str(), OBS_TEXT_INFO);
    }

    return props;
}

} // namespace

struct obs_source_info music_remover_audio_filter_info = {
    /* .id = */ "music_remover_audio_filter",
    /* .type = */ OBS_SOURCE_TYPE_FILTER,
    /* .output_flags = */ OBS_SOURCE_AUDIO,
    /* .get_name = */ audio_filter_get_name,
    /* .create = */ audio_filter_create,
    /* .destroy = */ audio_filter_destroy,
    /* .get_width = */ nullptr,
    /* .get_height = */ nullptr,
    /* .get_defaults = */ audio_filter_defaults,
    /* .get_properties = */ audio_filter_properties,
    /* .update = */ audio_filter_update,
    /* .activate = */ nullptr,
    /* .deactivate = */ nullptr,
    /* .show = */ nullptr,
    /* .hide = */ nullptr,
    /* .video_tick = */ nullptr,
    /* .video_render = */ nullptr,
    /* .filter_video = */ nullptr,
    /* .filter_audio = */ audio_filter_process,
};
