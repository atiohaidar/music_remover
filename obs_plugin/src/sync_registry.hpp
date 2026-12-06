#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace mr {

/**
 * Thread-safe registry shared across all filter instances inside obs-music-remover.dll.
 *
 * The Audio Music Remover filter publishes its active deterministic delay (in milliseconds)
 * under a named Sync Group (e.g., "default"). Companion Video Sync and Audio/Mic Sync
 * filters read this delay lock-free/safely to keep video and other audio sources 100% in sync.
 */
class SyncRegistry {
public:
    static SyncRegistry &instance() {
        static SyncRegistry inst;
        return inst;
    }

    void publish_delay_ms(const std::string &group, uint32_t delay_ms) {
        std::lock_guard<std::mutex> lock(mu_);
        groups_[group.empty() ? "default" : group] = delay_ms;
    }

    uint32_t get_delay_ms(const std::string &group) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = groups_.find(group.empty() ? "default" : group);
        if (it == groups_.end()) {
            return 0;
        }
        return it->second;
    }

    void remove_group(const std::string &group) {
        std::lock_guard<std::mutex> lock(mu_);
        groups_.erase(group.empty() ? "default" : group);
    }

private:
    SyncRegistry() = default;
    mutable std::mutex mu_;
    std::unordered_map<std::string, uint32_t> groups_;
};

} // namespace mr
