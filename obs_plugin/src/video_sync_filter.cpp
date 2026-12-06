#include "sync_registry.hpp"

#include <graphics/graphics.h>
#include <graphics/vec4.h>
#include <obs-module.h>
#include <util/platform.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <string>

namespace {

constexpr const char *PROP_AUTO_FOLLOW = "auto_follow";
constexpr const char *PROP_SYNC_GROUP = "sync_group";
constexpr const char *PROP_OFFSET_MS = "offset_ms";
constexpr const char *PROP_MANUAL_DELAY_MS = "manual_delay_ms";

constexpr size_t kMaxBufferedFrames = 480; // Up to ~8 seconds @ 60 fps

struct DelayedFrame {
    gs_texrender_t *tex = nullptr;
    uint64_t ts_ns = 0;
    uint32_t cx = 0;
    uint32_t cy = 0;
};

struct VideoSyncFilterData {
    obs_source_t *context = nullptr;

    bool auto_follow = true;
    std::string sync_group = "default";
    int32_t offset_ms = 0;
    uint32_t manual_delay_ms = 2500;

    std::deque<DelayedFrame> queue;
    std::deque<gs_texrender_t *> pool;
    DelayedFrame last_rendered{};

    uint32_t current_delay_ms() const {
        int64_t base = auto_follow
                           ? static_cast<int64_t>(mr::SyncRegistry::instance().get_delay_ms(sync_group))
                           : static_cast<int64_t>(manual_delay_ms);
        int64_t total = base + static_cast<int64_t>(offset_ms);
        return static_cast<uint32_t>(std::clamp<int64_t>(total, 0, 8000));
    }

    gs_texrender_t *acquire_tex() {
        if (!pool.empty()) {
            gs_texrender_t *t = pool.front();
            pool.pop_front();
            gs_texrender_reset(t);
            return t;
        }
        return gs_texrender_create(GS_RGBA, GS_ZS_NONE);
    }

    void release_tex(gs_texrender_t *t) {
        if (!t) return;
        if (pool.size() < 64) {
            pool.push_back(t);
        } else {
            gs_texrender_destroy(t);
        }
    }

    void clear_all_textures() {
        if (last_rendered.tex) {
            gs_texrender_destroy(last_rendered.tex);
            last_rendered = {};
        }
        for (auto &f : queue) {
            if (f.tex) gs_texrender_destroy(f.tex);
        }
        queue.clear();
        for (auto *t : pool) {
            if (t) gs_texrender_destroy(t);
        }
        pool.clear();
    }
};

const char *video_sync_get_name(void *) {
    return "Music Remover Auto-Sync (Video)";
}

void video_sync_defaults(obs_data_t *settings) {
    obs_data_set_default_bool(settings, PROP_AUTO_FOLLOW, true);
    obs_data_set_default_string(settings, PROP_SYNC_GROUP, "default");
    obs_data_set_default_int(settings, PROP_OFFSET_MS, 0);
    obs_data_set_default_int(settings, PROP_MANUAL_DELAY_MS, 2500);
}

void video_sync_update(void *data, obs_data_t *settings) {
    auto *f = static_cast<VideoSyncFilterData *>(data);
    f->auto_follow = obs_data_get_bool(settings, PROP_AUTO_FOLLOW);
    const char *grp = obs_data_get_string(settings, PROP_SYNC_GROUP);
    f->sync_group = (grp && grp[0]) ? grp : "default";
    f->offset_ms = static_cast<int32_t>(obs_data_get_int(settings, PROP_OFFSET_MS));
    f->manual_delay_ms = static_cast<uint32_t>(obs_data_get_int(settings, PROP_MANUAL_DELAY_MS));
}

void *video_sync_create(obs_data_t *settings, obs_source_t *source) {
    auto *f = new VideoSyncFilterData();
    f->context = source;
    video_sync_update(f, settings);
    return f;
}

void video_sync_destroy(void *data) {
    auto *f = static_cast<VideoSyncFilterData *>(data);
    if (!f) return;
    obs_enter_graphics();
    f->clear_all_textures();
    obs_leave_graphics();
    delete f;
}

void video_sync_render(void *data, gs_effect_t *effect) {
    auto *f = static_cast<VideoSyncFilterData *>(data);
    obs_source_t *target = obs_filter_get_target(f->context);
    obs_source_t *parent = obs_filter_get_parent(f->context);
    if (!target || !parent) {
        obs_source_skip_video_filter(f->context);
        return;
    }

    uint32_t delay_ms = f->current_delay_ms();
    if (delay_ms == 0) {
        obs_source_skip_video_filter(f->context);
        return;
    }

    uint32_t cx = obs_source_get_base_width(target);
    uint32_t cy = obs_source_get_base_height(target);
    if (cx == 0 || cy == 0) {
        obs_source_skip_video_filter(f->context);
        return;
    }

    uint64_t now_ns = os_gettime_ns();
    uint64_t delay_ns = static_cast<uint64_t>(delay_ms) * 1000000ULL;

    // 1. Capture current source frame into GPU texrender
    gs_texrender_t *tex = f->acquire_tex();
    if (tex && gs_texrender_begin(tex, cx, cy)) {
        struct vec4 clear_color{};
        vec4_zero(&clear_color);
        gs_clear(GS_CLEAR_COLOR, &clear_color, 0.0f, 0);
        gs_ortho(0.0f, static_cast<float>(cx), 0.0f, static_cast<float>(cy), -100.0f, 100.0f);

        uint32_t parent_flags = obs_source_get_output_flags(target);
        bool custom_draw = (parent_flags & OBS_SOURCE_CUSTOM_DRAW) != 0;
        bool async = (parent_flags & OBS_SOURCE_ASYNC) != 0;

        if (target == parent && !custom_draw && !async) {
            obs_source_default_render(target);
        } else {
            obs_source_video_render(target);
        }
        gs_texrender_end(tex);

        f->queue.push_back({tex, now_ns, cx, cy});
    } else if (tex) {
        f->release_tex(tex);
    }

    // Cap buffer size to prevent unbounded VRAM usage
    while (f->queue.size() > kMaxBufferedFrames) {
        f->release_tex(f->queue.front().tex);
        f->queue.pop_front();
    }

    // 2. Pop the newest frame that is at least `delay_ns` old
    while (!f->queue.empty() && (now_ns - f->queue.front().ts_ns) >= delay_ns) {
        if (f->last_rendered.tex) {
            f->release_tex(f->last_rendered.tex);
        }
        f->last_rendered = f->queue.front();
        f->queue.pop_front();
    }

    // 3. Draw delayed frame (or oldest available during initial warm-up)
    const DelayedFrame *to_draw = f->last_rendered.tex
                                      ? &f->last_rendered
                                      : (!f->queue.empty() ? &f->queue.front() : nullptr);
    if (!to_draw || !to_draw->tex) {
        obs_source_skip_video_filter(f->context);
        return;
    }

    gs_texture_t *out_tex = gs_texrender_get_texture(to_draw->tex);
    if (!out_tex) {
        obs_source_skip_video_filter(f->context);
        return;
    }

    gs_effect_t *draw_effect = effect ? effect : obs_get_base_effect(OBS_EFFECT_DEFAULT);
    gs_eparam_t *image = gs_effect_get_param_by_name(draw_effect, "image");
    gs_effect_set_texture(image, out_tex);

    while (gs_effect_loop(draw_effect, "Draw")) {
        gs_draw_sprite(out_tex, 0, to_draw->cx, to_draw->cy);
    }
}

obs_properties_t *video_sync_properties(void *data) {
    obs_properties_t *props = obs_properties_create();
    obs_properties_add_bool(props, PROP_AUTO_FOLLOW, "Otomatis Ikuti Delay dari Music Remover (Audio)");
    obs_properties_add_text(props, PROP_SYNC_GROUP, "Sync Group ID", OBS_TEXT_DEFAULT);
    obs_properties_add_int_slider(props, PROP_OFFSET_MS, "Fine-Tune Offset (ms)", -300, 300, 10);
    obs_properties_add_int_slider(props, PROP_MANUAL_DELAY_MS, "Manual Delay (jika Auto mati, ms)", 0, 8000, 50);

    if (data) {
        auto *f = static_cast<VideoSyncFilterData *>(data);
        std::string status = "Delay video aktif saat ini: " + std::to_string(f->current_delay_ms()) + " ms";
        obs_properties_add_text(props, "video_sync_status", status.c_str(), OBS_TEXT_INFO);
    }
    return props;
}

} // namespace

struct obs_source_info music_remover_video_sync_filter_info = {
    /* .id = */ "music_remover_video_sync_filter",
    /* .type = */ OBS_SOURCE_TYPE_FILTER,
    /* .output_flags = */ OBS_SOURCE_VIDEO,
    /* .get_name = */ video_sync_get_name,
    /* .create = */ video_sync_create,
    /* .destroy = */ video_sync_destroy,
    /* .get_width = */ nullptr,
    /* .get_height = */ nullptr,
    /* .get_defaults = */ video_sync_defaults,
    /* .get_properties = */ video_sync_properties,
    /* .update = */ video_sync_update,
    /* .activate = */ nullptr,
    /* .deactivate = */ nullptr,
    /* .show = */ nullptr,
    /* .hide = */ nullptr,
    /* .video_tick = */ nullptr,
    /* .video_render = */ video_sync_render,
};
