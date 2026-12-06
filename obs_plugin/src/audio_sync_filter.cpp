#include "dsp_fft.hpp"
#include "sync_registry.hpp"

#include <obs-module.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace {

constexpr const char *PROP_AUTO_FOLLOW = "auto_follow";
constexpr const char *PROP_SYNC_GROUP = "sync_group";
constexpr const char *PROP_OFFSET_MS = "offset_ms";
constexpr const char *PROP_MANUAL_DELAY_MS = "manual_delay_ms";

struct AudioSyncFilterData {
    obs_source_t *context = nullptr;

    bool auto_follow = true;
    std::string sync_group = "default";
    int32_t offset_ms = 0;
    uint32_t manual_delay_ms = 2500;

    uint32_t sample_rate = 48000;
    uint32_t applied_delay_ms = 0;
    mr::AudioRingBuffer delay_ring{48000 * 10};
    std::vector<float> tmp_l;
    std::vector<float> tmp_r;

    uint32_t current_delay_ms() const {
        int64_t base = auto_follow
                           ? static_cast<int64_t>(mr::SyncRegistry::instance().get_delay_ms(sync_group))
                           : static_cast<int64_t>(manual_delay_ms);
        int64_t total = base + static_cast<int64_t>(offset_ms);
        return static_cast<uint32_t>(std::clamp<int64_t>(total, 0, 8000));
    }

    void reconfigure_delay(uint32_t new_delay_ms) {
        applied_delay_ms = new_delay_ms;
        size_t delay_frames = static_cast<size_t>((static_cast<double>(new_delay_ms) / 1000.0) * sample_rate);
        delay_ring.resize(std::max<size_t>(delay_frames * 2 + sample_rate, sample_rate * 2));
        delay_ring.push_silence(delay_frames);
    }
};

const char *audio_sync_get_name(void *) {
    return "Music Remover Auto-Sync (Audio / Mic)";
}

void audio_sync_defaults(obs_data_t *settings) {
    obs_data_set_default_bool(settings, PROP_AUTO_FOLLOW, true);
    obs_data_set_default_string(settings, PROP_SYNC_GROUP, "default");
    obs_data_set_default_int(settings, PROP_OFFSET_MS, 0);
    obs_data_set_default_int(settings, PROP_MANUAL_DELAY_MS, 2500);
}

void audio_sync_update(void *data, obs_data_t *settings) {
    auto *f = static_cast<AudioSyncFilterData *>(data);
    f->auto_follow = obs_data_get_bool(settings, PROP_AUTO_FOLLOW);
    const char *grp = obs_data_get_string(settings, PROP_SYNC_GROUP);
    f->sync_group = (grp && grp[0]) ? grp : "default";
    f->offset_ms = static_cast<int32_t>(obs_data_get_int(settings, PROP_OFFSET_MS));
    f->manual_delay_ms = static_cast<uint32_t>(obs_data_get_int(settings, PROP_MANUAL_DELAY_MS));
}

void *audio_sync_create(obs_data_t *settings, obs_source_t *source) {
    auto *f = new AudioSyncFilterData();
    f->context = source;
    struct obs_audio_info oai{};
    if (obs_get_audio_info(&oai) && oai.samples_per_sec > 0) {
        f->sample_rate = oai.samples_per_sec;
    }
    audio_sync_update(f, settings);
    f->reconfigure_delay(f->current_delay_ms());
    return f;
}

void audio_sync_destroy(void *data) {
    delete static_cast<AudioSyncFilterData *>(data);
}

struct obs_audio_data *audio_sync_process(void *data, struct obs_audio_data *audio) {
    auto *f = static_cast<AudioSyncFilterData *>(data);
    if (!f || !audio || audio->frames == 0) {
        return audio;
    }

    uint32_t target_ms = f->current_delay_ms();
    if (target_ms != f->applied_delay_ms) {
        f->reconfigure_delay(target_ms);
    }
    if (target_ms == 0) {
        return audio;
    }

    const size_t frames = audio->frames;
    float *ch0 = reinterpret_cast<float *>(audio->data[0]);
    float *ch1 = reinterpret_cast<float *>(audio->data[1]);
    if (!ch0) return audio;

    f->tmp_l.resize(frames);
    f->tmp_r.resize(frames);

    f->delay_ring.push(ch0, ch1 ? ch1 : ch0, frames);
    f->delay_ring.pop(f->tmp_l.data(), f->tmp_r.data(), frames);

    for (size_t i = 0; i < frames; ++i) {
        ch0[i] = f->tmp_l[i];
        if (ch1) ch1[i] = f->tmp_r[i];
    }
    return audio;
}

obs_properties_t *audio_sync_properties(void *data) {
    obs_properties_t *props = obs_properties_create();
    obs_properties_add_bool(props, PROP_AUTO_FOLLOW, "Otomatis Ikuti Delay dari Music Remover (Audio)");
    obs_properties_add_text(props, PROP_SYNC_GROUP, "Sync Group ID", OBS_TEXT_DEFAULT);
    obs_properties_add_int_slider(props, PROP_OFFSET_MS, "Fine-Tune Offset (ms)", -300, 300, 10);
    obs_properties_add_int_slider(props, PROP_MANUAL_DELAY_MS, "Manual Delay (jika Auto mati, ms)", 0, 8000, 50);

    if (data) {
        auto *f = static_cast<AudioSyncFilterData *>(data);
        std::string status = "Delay audio/mic aktif saat ini: " + std::to_string(f->current_delay_ms()) + " ms";
        obs_properties_add_text(props, "audio_sync_status", status.c_str(), OBS_TEXT_INFO);
    }
    return props;
}

} // namespace

struct obs_source_info music_remover_audio_sync_filter_info = {
    /* .id = */ "music_remover_audio_sync_filter",
    /* .type = */ OBS_SOURCE_TYPE_FILTER,
    /* .output_flags = */ OBS_SOURCE_AUDIO,
    /* .get_name = */ audio_sync_get_name,
    /* .create = */ audio_sync_create,
    /* .destroy = */ audio_sync_destroy,
    /* .get_width = */ nullptr,
    /* .get_height = */ nullptr,
    /* .get_defaults = */ audio_sync_defaults,
    /* .get_properties = */ audio_sync_properties,
    /* .update = */ audio_sync_update,
    /* .activate = */ nullptr,
    /* .deactivate = */ nullptr,
    /* .show = */ nullptr,
    /* .hide = */ nullptr,
    /* .video_tick = */ nullptr,
    /* .video_render = */ nullptr,
    /* .filter_video = */ nullptr,
    /* .filter_audio = */ audio_sync_process,
};
