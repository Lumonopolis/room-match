#include "plugin_ara.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "ARA_Library/Utilities/ARASamplePositionConversion.h"

namespace room_match {

RoomMatchAraAudioSource::~RoomMatchAraAudioSource() {
    active_snap_.store(nullptr, std::memory_order_release);
    retired_snaps_.clear();
    current_owned_.reset();
}

void RoomMatchAraAudioSource::publish_snapshot(std::unique_ptr<AraAudioSnapshot> snap) {
    const AraAudioSnapshot* raw_ptr = snap.get();
    active_snap_.store(raw_ptr, std::memory_order_seq_cst);
    if (current_owned_) {
        retired_snaps_.push_back(std::move(current_owned_));
    }
    current_owned_ = std::move(snap);
}

void RoomMatchAraAudioSource::reclaim_retired_when_quiescent() {
    retired_snaps_.clear();
}

void RoomMatchAraAudioSource::clear_cache() {
    active_snap_.store(nullptr, std::memory_order_release);
    raw_ch_.clear();
    retired_snaps_.clear();
    current_owned_.reset();
}

void RoomMatchAraAudioSource::set_raw_for_test(std::vector<std::vector<float>> raw, int sr) {
    sr_ = std::max(8000, sr);
    raw_ch_ = std::move(raw);
    auto snap = std::make_unique<AraAudioSnapshot>();
    snap->sr = sr_;
    snap->channels = raw_ch_;
    publish_snapshot(std::move(snap));
}

bool RoomMatchAraAudioSource::load_from_host() {
    if (!isSampleAccessEnabled()) return false;

    const auto count = getSampleCount();
    const auto ch_count = getChannelCount();
    sr_ = static_cast<int>(std::llround(getSampleRate()));
    if (count <= 0 || ch_count <= 0 || sr_ < 8000) return false;

    const ARA::ARASampleCount max_samples = static_cast<ARA::ARASampleCount>(sr_) * 120;
    const ARA::ARASampleCount n_read = std::min(count, max_samples);

    ARA::PlugIn::HostAudioReader reader(this);
    raw_ch_.assign(static_cast<size_t>(ch_count), std::vector<float>(static_cast<size_t>(n_read), 0.0f));
    std::vector<void*> ptrs(static_cast<size_t>(ch_count));

    constexpr ARA::ARASampleCount kChunk = 8192;
    ARA::ARASamplePosition pos = 0;
    while (pos < n_read) {
        ARA::ARASampleCount chunk = std::min(kChunk, n_read - pos);
        for (ARA::ARAChannelCount c = 0; c < ch_count; ++c) {
            ptrs[static_cast<size_t>(c)] = raw_ch_[static_cast<size_t>(c)].data() + pos;
        }
        if (!reader.readAudioSamples(pos, chunk, ptrs.data())) break;
        pos += chunk;
    }
    auto snap = std::make_unique<AraAudioSnapshot>();
    snap->sr = sr_;
    snap->channels = raw_ch_;
    publish_snapshot(std::move(snap));
    return true;
}

void RoomMatchAraAudioSource::render_with_profile(const RoomProfile& profile,
                                                  const PluginParams& params,
                                                  uint32_t seed) {
    if (!has_raw()) return;
    if (!profile.valid || params.bypass >= 0.5) {
        auto snap = std::make_unique<AraAudioSnapshot>();
        snap->sr = sr_;
        snap->channels = raw_ch_;
        publish_snapshot(std::move(snap));
        return;
    }
    const size_t n_ch = raw_ch_.size();
    const size_t n_s = raw_ch_[0].size();
    if (n_s < static_cast<size_t>(0.1 * sr_)) {
        auto snap = std::make_unique<AraAudioSnapshot>();
        snap->sr = sr_;
        snap->channels = raw_ch_;
        publish_snapshot(std::move(snap));
        return;
    }

    auto snap = std::make_unique<AraAudioSnapshot>();
    snap->sr = sr_;
    snap->channels.assign(n_ch, std::vector<float>(n_s, 0.0f));

    MatchOptions opts;
    opts.eq_strength = params.eq;
    opts.reverb_strength = params.reverb;
    opts.room_tone_strength = params.room_tone;
    opts.rt60_scale = params.rt60_scale;
    opts.drr_offset_db = params.drr_trim;
    opts.deroom_strength = params.deroom;
    opts.deroom_auto = true;
    opts.cached_profile = &profile;
    opts.room_tone_duration_s = std::max(static_cast<double>(n_s) / static_cast<double>(sr_), 1.0);

    std::vector<double> dummy_ref;
    std::vector<double> adr_d(n_s);
    for (size_t c = 0; c < n_ch; ++c) {
        opts.seed = seed + static_cast<uint32_t>(c * 101);
        for (size_t i = 0; i < n_s; ++i) adr_d[i] = static_cast<double>(raw_ch_[c][i]);
        auto res = match_adr(dummy_ref, adr_d, sr_, opts);
        const auto& src_vec = (params.wet_only >= 0.5) ? res.wet_reverb_only : res.matched_audio;
        if (src_vec.size() == n_s) {
            for (size_t i = 0; i < n_s; ++i) snap->channels[c][i] = static_cast<float>(src_vec[i]);
        } else {
            snap->channels[c] = raw_ch_[c];
        }
    }
    // Lock-free atomic pointer swap: live playback switches cleanly with zero audio dropout!
    publish_snapshot(std::move(snap));
}

// --- PlaybackRenderer ---
void RoomMatchAraPlaybackRenderer::enable_rendering(double sample_rate, int channel_count,
                                                    uint32_t max_frames) noexcept {
    sample_rate_ = sample_rate;
    channel_count_ = std::max(1, channel_count);
    max_frames_ = max_frames;
}

void RoomMatchAraPlaybackRenderer::disable_rendering() noexcept {}

void RoomMatchAraPlaybackRenderer::render_playback_regions(float* const* outputs,
                                                           int out_channels,
                                                           int64_t sample_position,
                                                           int64_t samples_to_render,
                                                           bool is_playing) noexcept {
    const int n_out = std::max(0, std::min(out_channels, channel_count_));
    for (int c = 0; c < n_out; ++c) {
        if (outputs && outputs[c]) {
            std::memset(outputs[c], 0, sizeof(float) * static_cast<size_t>(samples_to_render));
        }
    }
    if (!is_playing || n_out <= 0 || !outputs) return;

    auto* dc = getDocumentController<RoomMatchAraDocumentController>();
    if (!dc || !dc->renderer_enter()) return;

    const int64_t sample_end = sample_position + samples_to_render;
    for (const auto* region : getPlaybackRegions()) {
        const auto* mod = region->getAudioModification();
        if (!mod || mod->isDeactivatedForUndoHistory()) continue;
        const auto* src = mod->getAudioSource<const RoomMatchAraAudioSource>();
        if (!src || src->isDeactivatedForUndoHistory() || !src->isSampleAccessEnabled()) {
            continue;
        }
        const auto* snap = src->active_snapshot();
        if (!snap || snap->channels.empty() || snap->channels[0].empty()) continue;
        if (std::abs(static_cast<double>(snap->sr) - sample_rate_) > 1.0) continue;

        const int64_t reg_start = region->getStartInPlaybackSamples(sample_rate_);
        const int64_t reg_end = region->getEndInPlaybackSamples(sample_rate_);
        if (sample_end <= reg_start || reg_end <= sample_position) continue;

        int64_t s0 = std::max(reg_start, sample_position);
        int64_t s1 = std::min(reg_end, sample_end);
        const int64_t offset = region->getStartInAudioModificationSamples() - reg_start;

        const int64_t avail0 = std::max<int64_t>(0, region->getStartInAudioModificationSamples());
        const int64_t avail1 = std::min<int64_t>(static_cast<int64_t>(snap->channels[0].size()),
                                                 region->getEndInAudioModificationSamples());
        s0 = std::max(s0, avail0 - offset);
        s1 = std::min(s1, avail1 - offset);
        if (s1 <= s0) continue;

        const auto& chs = snap->channels;
        const int src_ch = static_cast<int>(chs.size());
        for (int64_t pos = s0; pos < s1; ++pos) {
            const size_t bi = static_cast<size_t>(pos - sample_position);
            const size_t si = static_cast<size_t>(pos + offset);
            if (src_ch == n_out) {
                for (int c = 0; c < n_out; ++c) {
                    if (outputs[c]) outputs[c][bi] += chs[static_cast<size_t>(c)][si];
                }
            } else if (src_ch == 1) {
                float v = chs[0][si];
                for (int c = 0; c < n_out; ++c) {
                    if (outputs[c]) outputs[c][bi] += v;
                }
            } else {
                float mono = 0.0f;
                for (int c = 0; c < src_ch; ++c) mono += chs[static_cast<size_t>(c)][si];
                mono /= static_cast<float>(src_ch);
                for (int c = 0; c < n_out; ++c) {
                    if (outputs[c]) outputs[c][bi] += mono;
                }
            }
        }
    }
    dc->renderer_leave();
}

// --- DocumentController ---
struct RoomMatchAraFactoryConfig : public ARA::PlugIn::FactoryConfig {
    const char* getFactoryID() const noexcept override { return "com.lumonopolis.room-match.ara"; }
    const char* getPlugInName() const noexcept override { return "Room Match"; }
    const char* getManufacturerName() const noexcept override { return "Lumonopolis"; }
    const char* getInformationURL() const noexcept override { return "https://github.com/Lumonopolis/room-match"; }
    const char* getVersion() const noexcept override { return "0.4.0"; }
    const char* getDocumentArchiveID() const noexcept override { return "com.lumonopolis.room-match.archive.v1"; }
    ARA::ARASize getAnalyzeableContentTypesCount() const noexcept override { return 0; }
    const ARA::ARAContentType* getAnalyzeableContentTypes() const noexcept override { return nullptr; }
    ARA::ARAPlaybackTransformationFlags getSupportedPlaybackTransformationFlags() const noexcept override {
        return ARA::kARAPlaybackTransformationNoChanges;
    }
};

const ARA::ARAFactory* RoomMatchAraDocumentController::get_ara_factory() noexcept {
    return ARA::PlugIn::PlugInEntry::getPlugInEntry<RoomMatchAraFactoryConfig,
                                                    RoomMatchAraDocumentController>()
        ->getFactory();
}

bool RoomMatchAraDocumentController::renderer_enter() noexcept {
    // Strictly seq_cst Dekker pair with pause_renderers_for_structural_edit & reprocess_all_sources!
    active_renderers_.fetch_add(1, std::memory_order_seq_cst);
    if (!renderers_allowed_.load(std::memory_order_seq_cst)) {
        active_renderers_.fetch_sub(1, std::memory_order_seq_cst);
        return false;
    }
    return true;
}

void RoomMatchAraDocumentController::renderer_leave() noexcept {
    active_renderers_.fetch_sub(1, std::memory_order_seq_cst);
}

void RoomMatchAraDocumentController::pause_renderers_for_structural_edit() noexcept {
    edit_mutex_.lock();
    if (++structural_edit_depth_ == 1) {
        renderers_allowed_.store(false, std::memory_order_seq_cst);
        while (active_renderers_.load(std::memory_order_seq_cst) > 0) {
            std::this_thread::yield();
        }
    }
}

void RoomMatchAraDocumentController::resume_renderers_after_structural_edit() noexcept {
    if (--structural_edit_depth_ <= 0) {
        structural_edit_depth_ = 0;
        renderers_allowed_.store(true, std::memory_order_seq_cst);
    }
    edit_mutex_.unlock();
}

void RoomMatchAraDocumentController::willBeginEditing() noexcept {
    pause_renderers_for_structural_edit();
}

void RoomMatchAraDocumentController::didEndEditing() noexcept {
    resume_renderers_after_structural_edit();
}

bool RoomMatchAraDocumentController::doRestoreObjectsFromArchive(
    ARA::PlugIn::HostArchiveReader*, const ARA::PlugIn::RestoreObjectsFilter*) noexcept {
    return true;
}

bool RoomMatchAraDocumentController::doStoreObjectsToArchive(
    ARA::PlugIn::HostArchiveWriter*, const ARA::PlugIn::StoreObjectsFilter*) noexcept {
    return true;
}

ARA::PlugIn::AudioSource* RoomMatchAraDocumentController::doCreateAudioSource(
    ARA::PlugIn::Document* document, ARA::ARAAudioSourceHostRef hostRef) noexcept {
    std::lock_guard<std::recursive_mutex> lk(edit_mutex_);
    auto* src = new RoomMatchAraAudioSource(document, hostRef);
    sources_.push_back(src);
    return src;
}

void RoomMatchAraDocumentController::didEnableAudioSourceSamplesAccess(
    ARA::PlugIn::AudioSource* audioSource, bool enable) noexcept {
    std::lock_guard<std::recursive_mutex> lk(edit_mutex_);
    auto* src = static_cast<RoomMatchAraAudioSource*>(audioSource);
    if (enable && src->load_from_host()) {
        if (active_profile_.valid) {
            src->render_with_profile(active_profile_, active_params_, active_seed_);
        }
    } else {
        pause_renderers_for_structural_edit();
        src->clear_cache();
        resume_renderers_after_structural_edit();
    }
}

void RoomMatchAraDocumentController::willDestroyAudioSource(
    ARA::PlugIn::AudioSource* audioSource) noexcept {
    auto* src = static_cast<RoomMatchAraAudioSource*>(audioSource);
    pause_renderers_for_structural_edit();
    sources_.erase(std::remove(sources_.begin(), sources_.end(), src), sources_.end());
    src->clear_cache();
    resume_renderers_after_structural_edit();
}

ARA::PlugIn::PlaybackRenderer* RoomMatchAraDocumentController::doCreatePlaybackRenderer() noexcept {
    return new RoomMatchAraPlaybackRenderer(this);
}

void RoomMatchAraDocumentController::set_target_profile(const RoomProfile& profile,
                                                        const PluginParams& params,
                                                        uint32_t seed) {
    std::lock_guard<std::recursive_mutex> lk(edit_mutex_);
    active_profile_ = profile;
    active_params_ = params;
    active_seed_ = seed;
    reprocess_all_sources();
}

void RoomMatchAraDocumentController::reprocess_all_sources() {
    // Runs under edit_mutex_ WITHOUT pausing renderers: playback continues smoothly via atomic snapshot swap!
    std::lock_guard<std::recursive_mutex> lk(edit_mutex_);
    for (auto* src : sources_) {
        if (src && src->has_raw()) {
            src->render_with_profile(active_profile_, active_params_, active_seed_);
            if (active_renderers_.load(std::memory_order_seq_cst) == 0) {
                src->reclaim_retired_when_quiescent();
            }
        }
    }
}

}  // namespace room_match
