#include <obs-module.h>

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-music-remover", "en-US")

extern struct obs_source_info music_remover_audio_filter_info;
extern struct obs_source_info music_remover_video_sync_filter_info;
extern struct obs_source_info music_remover_audio_sync_filter_info;

MODULE_EXPORT const char *obs_module_description(void) {
    return "Real-time ONNX Music Remover (GTCRN / MDX-Net Kim Vocal 2) with Auto-Sync Video & Audio Delay Filters";
}

bool obs_module_load(void) {
    obs_register_source(&music_remover_audio_filter_info);
    obs_register_source(&music_remover_video_sync_filter_info);
    obs_register_source(&music_remover_audio_sync_filter_info);
    blog(LOG_INFO, "[obs-music-remover] Plugin loaded (3 filters registered: Audio Music Remover, Auto-Sync Video, Auto-Sync Audio/Mic)");
    return true;
}

void obs_module_unload(void) {
    blog(LOG_INFO, "[obs-music-remover] Plugin unloaded");
}
