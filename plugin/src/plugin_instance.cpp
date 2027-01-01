#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <clap/clap.h>
#include <clapwrapper/auv2.h>
#include "ARA_API/ARACLAP.h"

#include "plugin_ara.hpp"
#include "plugin_entry.h"
#include "plugin_gui.hpp"
#include "plugin_state.hpp"
#include "room_match_dsp.hpp"

namespace room_match {

namespace {

constexpr const char* kPluginId = "com.lumonopolis.room-match";
constexpr const char* kPluginName = "Room Match";
constexpr const char* kPluginVendor = "Lumonopolis";
constexpr const char* kPluginUrl = "https://github.com/Lumonopolis/room-match";
constexpr const char* kPluginVersion = "0.4.0";

const char* const kPluginFeatures[] = {
    CLAP_PLUGIN_FEATURE_AUDIO_EFFECT,
    CLAP_PLUGIN_FEATURE_REVERB,
    CLAP_PLUGIN_FEATURE_RESTORATION,
    CLAP_PLUGIN_FEATURE_MIXING,
    CLAP_PLUGIN_FEATURE_STEREO,
    CLAP_PLUGIN_FEATURE_ARA_SUPPORTED,
    nullptr,
};

const clap_plugin_descriptor_t kDescriptor = {
    CLAP_VERSION_INIT,
    kPluginId,
    kPluginName,
    kPluginVendor,
    kPluginUrl,
    kPluginUrl,
    kPluginUrl,
    kPluginVersion,
    "Blind ADR and dialogue room acoustics, minimum-phase EQ, De-Room, and living room-tone matcher",
    kPluginFeatures,
};

struct ReadyEngine {
    std::shared_ptr<const DspSnapshot> snap;
    PartitionedConvolver conv[2];
    size_t bed_pos = 0;
    ReadyEngine* retired_next = nullptr;

    explicit ReadyEngine(std::shared_ptr<const DspSnapshot> s) : snap(std::move(s)) {
        if (snap && !snap->combined_ir.empty()) {
            conv[0].load_ir(snap->combined_ir);
            conv[1].load_ir(snap->combined_ir);
        } else {
            std::vector<double> unit = {1.0};
            conv[0].load_ir(unit);
            conv[1].load_ir(unit);
        }
    }
};

// Explicit lock-free single-producer / single-consumer capture state machine
enum CapState : int {
    kCapIdle = 0,
    kCapCapturing = 1,
    kCapAnalyzing = 2,
};

struct RoomMatchPlugin : public PluginUiBridge {
    clap_plugin_t clap_plug{};
    const clap_host_t* host = nullptr;
    const clap_host_params_t* host_params = nullptr;
    const clap_host_latency_t* host_latency = nullptr;
    const clap_host_tail_t* host_tail = nullptr;

    std::atomic<double> sample_rate{48000.0};
    uint32_t max_frames = 512;
    std::atomic<bool> active{false};

    // Parameters (atomic shadow for lock-free audio thread reads)
    std::atomic<double> param_vals[kNumParams];
    std::atomic<bool> ui_param_dirty[kNumParams];
    std::atomic<bool> need_rebuild{false};
    std::atomic<bool> need_refit_eq{false};

    // Audio-thread-owned active & crossfade engines (NEVER touched off-thread while active)
    ReadyEngine* active_engine = nullptr;
    ReadyEngine* fade_engine = nullptr;
    size_t fade_pos = 0;
    size_t fade_len = 0;
    std::atomic<ReadyEngine*> pending_engine{nullptr};
    // Unbounded lock-free Treiber stack for audio-thread engine retirement (zero leaks!)
    std::atomic<ReadyEngine*> retired_head{nullptr};

    // Real-time online RLS-WPE + phase-matched dry delay line + smooth stage crossfade
    OnlineDereverbWpe online_wpe[2];
    std::vector<double> wpe_dry_delay[2];
    size_t wpe_delay_pos[2] = {0, 0};
    double wpe_mix_cur = 0.0;
    double wpe_stage_xfade = 0.0;  // 0.0 = zero-latency raw path, 1.0 = phase-aligned WPE stage
    std::atomic<double> source_deroom_gate{0.0};  // 0 on dry ADR -> zero-latency bypass!

    // Lock-free SPSC capture buffers: audio thread is SOLE transitioner into/out of kCapCapturing!
    std::vector<double> ref_cap_buf;
    std::atomic<size_t> ref_cap_written{0};
    std::atomic<int> ref_cap_state{kCapIdle};
    std::atomic<bool> ref_cap_start_req{false};
    std::atomic<bool> ref_cap_stop_req{false};

    std::vector<double> adr_cap_buf;
    std::atomic<size_t> adr_cap_written{0};
    std::atomic<int> adr_cap_state{kCapIdle};
    std::atomic<bool> adr_cap_start_req{false};
    std::atomic<bool> adr_eq_fitted{false};

    // Pending async Ref WAV load path (dispatched off Cocoa UI thread onto worker!)
    std::string pending_ref_wav_path;

    // Non-RT synchronization: serializes plug_activate/deactivate against worker_thread (NEVER touched in plug_process!)
    std::mutex worker_pause_mutex;

    // Worker/state protected members
    mutable std::mutex state_mutex;
    RoomProfile base_profile;
    std::vector<double> captured_adr_mono;
    std::vector<double> fitted_eq_fir;
    std::vector<double> fitted_eq_freqs;
    std::vector<double> fitted_eq_delta;
    double fitted_speech_gain = 1.0;
    double fitted_bed_mix_scale = 1.0;
    double bed_duration_s = 12.0;
    uint32_t seed = 1337;
    uint64_t generation = 0;
    std::shared_ptr<const DspSnapshot> latest_snap;
    std::string status_text = "Ready — click Learn SC / Learn In or load Ref WAV";

    // Worker thread for non-RT DSP analysis & IR synthesis
    std::thread worker_thread;
    std::mutex worker_mutex;
    std::condition_variable worker_cv;
    std::atomic<bool> worker_stop{false};
    std::atomic<bool> worker_wake{false};
    std::atomic<bool> host_meta_dirty{false};

    // ARA2 & GUI
    ARA::PlugIn::PlugInExtension ara_extension;
    NativeGuiHandle* gui = nullptr;

    RoomMatchPlugin(const clap_host_t* h) : host(h) {
        PluginParams defaults;
        for (uint32_t i = 0; i < kNumParams; ++i) {
            param_vals[i].store(defaults.get(i), std::memory_order_relaxed);
            ui_param_dirty[i].store(false, std::memory_order_relaxed);
        }
        latest_snap = std::make_shared<DspSnapshot>();
        active_engine = new ReadyEngine(latest_snap);
        online_wpe[0].prepare(48000);
        online_wpe[1].prepare(48000);

        worker_thread = std::thread([this]() { worker_loop(); });
    }

    ~RoomMatchPlugin() override {
        worker_stop.store(true, std::memory_order_release);
        worker_wake.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(worker_mutex);
        }
        worker_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();

#ifdef __APPLE__
        if (gui) {
            destroy_native_gui(gui);
            gui = nullptr;
        }
#endif
        reclaim_retired();
        delete pending_engine.exchange(nullptr);
        delete fade_engine;
        delete active_engine;
    }

    PluginParams get_params_snapshot() const override {
        PluginParams p;
        for (uint32_t i = 0; i < kNumParams; ++i) {
            p.set(i, param_vals[i].load(std::memory_order_relaxed));
        }
        return p;
    }

    std::shared_ptr<const DspSnapshot> get_dsp_snapshot() const override {
        std::lock_guard<std::mutex> lk(state_mutex);
        return latest_snap;
    }

    std::string ui_status_text() const override {
        std::lock_guard<std::mutex> lk(state_mutex);
        return status_text;
    }

    void ui_set_param(uint32_t id, double val) override {
        if (id >= kNumParams) return;
        PluginParams tmp;
        tmp.set(id, val);
        double clamped = tmp.get(id);
        double prev = param_vals[id].exchange(clamped, std::memory_order_relaxed);
        ui_param_dirty[id].store(true, std::memory_order_release);
        if (id == kParamLearn) {
            int nm = static_cast<int>(std::llround(clamped));
            int pm = static_cast<int>(std::llround(prev));
            if (nm > 0) {
                ref_cap_stop_req.store(false, std::memory_order_release);
                ref_cap_start_req.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> lk(state_mutex);
                status_text = (nm == 1) ? "Listening to Sidechain (play 3-5s location ref)..."
                                        : "Listening to Main In (play 3-5s location ref)...";
            } else if (pm > 0 && nm == 0) {
                ref_cap_start_req.store(false, std::memory_order_release);
                ref_cap_stop_req.store(true, std::memory_order_release);
            }
        } else if (id == kParamRt60Scale || id == kParamDrrTrim || id == kParamDeRoom) {
            need_refit_eq.store(true, std::memory_order_release);
            request_worker_rebuild();
        } else if (id != kParamBypass) {
            request_worker_rebuild();
        }
        if (host_params && host_params->request_flush) {
            host_params->request_flush(host);
        }
    }

    bool ui_load_ref_wav(const std::string& path) override {
        if (path.empty()) return false;
        {
            std::lock_guard<std::mutex> lk(state_mutex);
            pending_ref_wav_path = path;
            status_text = "Loading Ref WAV...";
        }
        request_worker_rebuild();
        return true;
    }

    // Strictly lock-free wakeup safe to call from real-time audio thread (plug_process)
    void request_worker_rebuild_rt() noexcept {
        need_rebuild.store(true, std::memory_order_release);
        worker_wake.store(true, std::memory_order_release);
    }

    // Immediate wakeup for non-RT UI/main threads
    void request_worker_rebuild() {
        request_worker_rebuild_rt();
        worker_cv.notify_one();
    }

    // Strictly wait-free Treiber-stack push from real-time audio thread (unbounded, zero leaks)
    void retire_from_audio_thread(ReadyEngine* eng) noexcept {
        if (!eng) return;
        ReadyEngine* old_head = retired_head.load(std::memory_order_relaxed);
        do {
            eng->retired_next = old_head;
        } while (!retired_head.compare_exchange_weak(old_head, eng, std::memory_order_release,
                                                     std::memory_order_relaxed));
        worker_wake.store(true, std::memory_order_release);
    }

    void reclaim_retired() {
        ReadyEngine* list = retired_head.exchange(nullptr, std::memory_order_acq_rel);
        while (list) {
            ReadyEngine* next = list->retired_next;
            delete list;
            list = next;
        }
    }

    void refit_eq_from_captured_adr(int sr) {
        RoomProfile base_p;
        std::vector<double> adr_copy;
        uint32_t cur_seed = 1337;
        {
            std::lock_guard<std::mutex> lk(state_mutex);
            if (!base_profile.valid || captured_adr_mono.size() < static_cast<size_t>(0.5 * sr)) return;
            base_p = base_profile;
            adr_copy = captured_adr_mono;
            cur_seed = seed;
        }
        PluginParams p = get_params_snapshot();
        auto dr = dereverb_wpe(adr_copy, sr, p.deroom, true);
        double auto_gate = std::max(0.0, std::min(1.0, (25.5 - dr.source_wpe_db) / 6.0));
        source_deroom_gate.store(auto_gate > 0.02 ? auto_gate : 0.0, std::memory_order_release);

        RoomProfile eff = base_p;
        if (p.rt60_scale != 1.0 || p.drr_trim != 0.0) {
            for (double& v : eff.rt60_vals) v = std::max(0.08, std::min(3.6, v * p.rt60_scale));
            eff.rt60_speech_mean = std::max(0.08, std::min(3.6, eff.rt60_speech_mean * p.rt60_scale));
            eff.drr_db = std::max(-10.0, std::min(18.0, eff.drr_db + p.drr_trim));
        }
        auto ir = synthesize_room_ir(eff, sr, cur_seed);
        auto adr_wet = fft_convolve(dr.audio, ir, dr.audio.size());
        // Always fit canonical 100% EQ delta so Match EQ slider scales continuously from 0..150%!
        auto eq = fit_minimum_phase_eq(eff, adr_wet, sr, 1.0);
        auto eq_scaled = (std::abs(p.eq - 1.0) < 1e-6)
                             ? eq.eq_fir
                             : synthesize_eq_fir_from_delta(eq.eq_freqs, eq.eq_delta_db, sr, p.eq);
        auto adr_eq_wet = fft_convolve(adr_wet, eq_scaled, dr.audio.size());
        auto adr_eq = fft_convolve(dr.audio, eq_scaled, dr.audio.size());
        double adr_rms = active_speech_rms(adr_eq_wet, sr, 0.0);
        double gain = std::max(0.05, std::min(20.0, eff.speech_rms / std::max(adr_rms, 1e-8)));
        double target_amb_rms = eff.ambient_rms * std::max(0.0, std::min(2.0, p.room_tone));
        double bed_scale = 1.0;
        size_t flen = std::max<size_t>(64, static_cast<size_t>(std::llround(0.020 * sr)));
        size_t n_fp = adr_eq.size() / flen;
        if (n_fp >= 8 && target_amb_rms > 1e-8 && !ir.empty()) {
            double dir_scale = gain * ir[0];
            std::vector<double> fp_s(n_fp);
            for (size_t f = 0; f < n_fp; ++f) {
                double s = 0.0;
                const double* px = adr_eq.data() + f * flen;
                for (size_t i = 0; i < flen; ++i) {
                    double v = px[i] * dir_scale;
                    s += v * v;
                }
                fp_s[f] = s / static_cast<double>(flen);
            }
            std::sort(fp_s.begin(), fp_s.end());
            double idx90 = 0.90 * static_cast<double>(n_fp - 1);
            size_t lo90 = static_cast<size_t>(std::floor(idx90));
            size_t hi90 = std::min(n_fp - 1, lo90 + 1);
            double sp_p = fp_s[lo90] * (1.0 - (idx90 - lo90)) + fp_s[hi90] * (idx90 - lo90);
            size_t k_low = std::max<size_t>(2, static_cast<size_t>(std::llround(0.04 * static_cast<double>(n_fp))));
            double p_low_src = 0.0;
            for (size_t i = 0; i < k_low; ++i) p_low_src += fp_s[i];
            p_low_src /= static_cast<double>(k_low);
            bool is_stat = fp_s[k_low - 1] <= 4.0 * std::max(fp_s[0], 1e-18);
            if (is_stat && p_low_src < 0.04 * sp_p &&
                (eff.ambient_snr_db < 26.0 || p_low_src > 0.004 * sp_p)) {
                double p_tgt = target_amb_rms * target_amb_rms;
                bed_scale = std::max(0.35, std::sqrt(std::max(0.0, p_tgt - p_low_src) / std::max(p_tgt, 1e-18)));
            }
        }
        {
            std::lock_guard<std::mutex> lk(state_mutex);
            fitted_eq_fir = std::move(eq.eq_fir);
            fitted_eq_freqs = std::move(eq.eq_freqs);
            fitted_eq_delta = std::move(eq.eq_delta_db);
            fitted_speech_gain = gain;
            fitted_bed_mix_scale = bed_scale;
            char msg[128];
            std::snprintf(msg, sizeof(msg), "Matched EQ + Level (%.1fdB) | Source WPE %.1fdB",
                          20.0 * std::log10(std::max(gain, 1e-6)), dr.source_wpe_db);
            status_text = msg;
        }
        adr_eq_fitted.store(true, std::memory_order_release);
    }

    void rebuild_and_publish(bool install_immediately_no_fade) {
        reclaim_retired();
        RoomProfile prof;
        std::vector<double> eq_fir, eq_freqs, eq_delta;
        double sp_gain = 1.0;
        double bed_scale = 1.0;
        double bed_dur = 12.0;
        uint32_t cur_seed = 1337;
        uint64_t gen = 0;
        {
            std::lock_guard<std::mutex> lk(state_mutex);
            prof = base_profile;
            eq_fir = fitted_eq_fir;
            eq_freqs = fitted_eq_freqs;
            eq_delta = fitted_eq_delta;
            sp_gain = fitted_speech_gain;
            bed_scale = fitted_bed_mix_scale;
            bed_dur = bed_duration_s;
            cur_seed = seed;
            gen = ++generation;
        }
        PluginParams p = get_params_snapshot();
        int sr = static_cast<int>(std::llround(sample_rate.load(std::memory_order_acquire)));

        const std::vector<double>* eq_ptr = eq_fir.empty() ? nullptr : &eq_fir;
        const std::vector<double>* eq_f_ptr = eq_freqs.empty() ? nullptr : &eq_freqs;
        const std::vector<double>* eq_d_ptr = eq_delta.empty() ? nullptr : &eq_delta;
        auto snap = build_dsp_snapshot(prof, eq_ptr, eq_f_ptr, eq_d_ptr, sp_gain, p, sr, cur_seed, gen, bed_dur, bed_scale);

        {
            std::lock_guard<std::mutex> lk(state_mutex);
            latest_snap = snap;
        }

        if (auto* dc = ara_extension.getDocumentController<RoomMatchAraDocumentController>()) {
            dc->set_target_profile(prof, p, cur_seed);
        }

        auto* next_eng = new ReadyEngine(snap);
        if (install_immediately_no_fade && !active.load(std::memory_order_acquire)) {
            delete pending_engine.exchange(nullptr);
            delete fade_engine;
            fade_engine = nullptr;
            delete active_engine;
            active_engine = next_eng;
        } else {
            ReadyEngine* prev_unclaimed = pending_engine.exchange(next_eng, std::memory_order_acq_rel);
            delete prev_unclaimed;
        }
        host_meta_dirty.store(true, std::memory_order_release);
        if (host && host->request_callback) host->request_callback(host);
    }

    void worker_loop() {
        while (true) {
            {
                std::unique_lock<std::mutex> lk(worker_mutex);
                worker_cv.wait_for(lk, std::chrono::milliseconds(12), [this]() {
                    return worker_stop.load(std::memory_order_acquire) ||
                           worker_wake.load(std::memory_order_acquire);
                });
                if (worker_stop.load(std::memory_order_acquire)) break;
                worker_wake.store(false, std::memory_order_release);
            }
            // Serialize against plug_activate / plug_deactivate (never touches audio thread!)
            std::lock_guard<std::mutex> pause_lk(worker_pause_mutex);
            if (worker_stop.load(std::memory_order_acquire)) break;
            reclaim_retired();

            int sr = static_cast<int>(std::llround(sample_rate.load(std::memory_order_acquire)));

            // 0. Check pending async Ref WAV load from UI
            std::string wav_path;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                if (!pending_ref_wav_path.empty()) {
                    wav_path = std::move(pending_ref_wav_path);
                    pending_ref_wav_path.clear();
                }
            }
            if (!wav_path.empty()) {
                std::vector<double> wav;
                int wav_sr = 0;
                if (!load_wav_mono(wav_path, wav, wav_sr) || wav.size() < static_cast<size_t>(0.4 * wav_sr)) {
                    std::lock_guard<std::mutex> lk(state_mutex);
                    status_text = "Failed to load Ref WAV (need >=0.4s PCM/float WAV)";
                } else {
                    if (wav_sr != sr) wav = resample_sinc(wav, wav_sr, sr);
                    if (wav.size() > static_cast<size_t>(sr * 10)) wav.resize(static_cast<size_t>(sr * 10));
                    RoomProfile prof = estimate_room_profile(wav, sr);
                    if (prof.valid) {
                        {
                            std::lock_guard<std::mutex> lk(state_mutex);
                            base_profile = prof;
                            captured_adr_mono.clear();
                            fitted_eq_fir.clear();
                            fitted_eq_freqs.clear();
                            fitted_eq_delta.clear();
                            fitted_speech_gain = 1.0;
                            fitted_bed_mix_scale = 1.0;
                            char msg[128];
                            std::snprintf(msg, sizeof(msg), "Loaded Ref WAV: RT60 %.2fs, DRR %+.1fdB",
                                          prof.rt60_speech_mean, prof.drr_db);
                            status_text = msg;
                        }
                        adr_eq_fitted.store(false, std::memory_order_release);
                        adr_cap_start_req.store(true, std::memory_order_release);
                        need_rebuild.store(true, std::memory_order_release);
                    }
                }
            }

            // 1. Check if a captured Location Reference buffer is in kCapAnalyzing (exclusive ownership!)
            if (ref_cap_state.load(std::memory_order_acquire) == kCapAnalyzing) {
                size_t n = std::min(ref_cap_written.load(std::memory_order_acquire), ref_cap_buf.size());
                std::vector<double> ref_copy;
                if (n >= static_cast<size_t>(0.45 * sr)) {
                    ref_copy.assign(ref_cap_buf.begin(), ref_cap_buf.begin() + static_cast<std::ptrdiff_t>(n));
                }
                ref_cap_written.store(0, std::memory_order_release);
                ref_cap_state.store(kCapIdle, std::memory_order_release);

                if (!ref_copy.empty()) {
                    RoomProfile prof = estimate_room_profile(ref_copy, sr);
                    if (prof.valid) {
                        {
                            std::lock_guard<std::mutex> lk(state_mutex);
                            base_profile = prof;
                            captured_adr_mono.clear();
                            fitted_eq_fir.clear();
                            fitted_eq_freqs.clear();
                            fitted_eq_delta.clear();
                            fitted_speech_gain = 1.0;
                            fitted_bed_mix_scale = 1.0;
                            char msg[128];
                            std::snprintf(msg, sizeof(msg), "Learned Room: RT60 %.2fs, DRR %+.1fdB, C50 %+.1fdB",
                                          prof.rt60_speech_mean, prof.drr_db, prof.c50_db);
                            status_text = msg;
                        }
                        param_vals[kParamLearn].store(0.0, std::memory_order_relaxed);
                        ui_param_dirty[kParamLearn].store(true, std::memory_order_release);
                        adr_eq_fitted.store(false, std::memory_order_release);
                        adr_cap_start_req.store(true, std::memory_order_release);
                        need_rebuild.store(true, std::memory_order_release);
                    }
                }
            }

            // 2. Check if captured ADR dialogue is in kCapAnalyzing (exclusive ownership!)
            if (adr_cap_state.load(std::memory_order_acquire) == kCapAnalyzing) {
                size_t n = std::min(adr_cap_written.load(std::memory_order_acquire), adr_cap_buf.size());
                std::vector<double> adr_copy;
                if (n >= static_cast<size_t>(0.8 * sr)) {
                    adr_copy.assign(adr_cap_buf.begin(), adr_cap_buf.begin() + static_cast<std::ptrdiff_t>(n));
                }
                adr_cap_written.store(0, std::memory_order_release);
                adr_cap_state.store(kCapIdle, std::memory_order_release);

                if (!adr_copy.empty()) {
                    {
                        std::lock_guard<std::mutex> lk(state_mutex);
                        captured_adr_mono = std::move(adr_copy);
                    }
                    refit_eq_from_captured_adr(sr);
                    need_rebuild.store(true, std::memory_order_release);
                }
            }

            // 3. Re-fit EQ when RT60 Scale / DRR Trim / De-Room changed and captured ADR is available
            if (need_refit_eq.exchange(false, std::memory_order_acq_rel)) {
                refit_eq_from_captured_adr(sr);
                need_rebuild.store(true, std::memory_order_release);
            }

            // 4. Rebuild snapshot & swap into audio engine
            if (need_rebuild.exchange(false, std::memory_order_acq_rel)) {
                rebuild_and_publish(false);
            }
        }
    }

    void handle_events(const clap_input_events_t* in_events, const clap_output_events_t* out_events) noexcept {
        if (in_events && in_events->size && in_events->get) {
            uint32_t n = in_events->size(in_events);
            for (uint32_t i = 0; i < n; ++i) {
                const clap_event_header_t* hdr = in_events->get(in_events, i);
                if (!hdr || hdr->space_id != CLAP_CORE_EVENT_SPACE_ID) continue;
                if (hdr->type == CLAP_EVENT_PARAM_VALUE) {
                    const auto* ev = reinterpret_cast<const clap_event_param_value_t*>(hdr);
                    if (ev->param_id < kNumParams) {
                        PluginParams tmp;
                        tmp.set(ev->param_id, ev->value);
                        double nv = tmp.get(ev->param_id);
                        double old_v = param_vals[ev->param_id].exchange(nv, std::memory_order_relaxed);
                        if (std::abs(old_v - nv) > 1e-9) {
                            if (ev->param_id == kParamLearn) {
                                int nm = static_cast<int>(std::llround(nv));
                                int pm = static_cast<int>(std::llround(old_v));
                                if (nm > 0 && pm == 0) {
                                    ref_cap_stop_req.store(false, std::memory_order_relaxed);
                                    ref_cap_start_req.store(true, std::memory_order_release);
                                } else if (nm == 0 && pm > 0) {
                                    ref_cap_start_req.store(false, std::memory_order_relaxed);
                                    ref_cap_stop_req.store(true, std::memory_order_release);
                                }
                            } else if (ev->param_id == kParamRt60Scale || ev->param_id == kParamDrrTrim ||
                                       ev->param_id == kParamDeRoom) {
                                need_refit_eq.store(true, std::memory_order_release);
                                request_worker_rebuild_rt();
                            } else if (ev->param_id != kParamBypass) {
                                request_worker_rebuild_rt();
                            }
                        }
                    }
                }
            }
        }
        // Flush any UI-initiated parameter edits back to host automation
        if (out_events && out_events->try_push) {
            for (uint32_t id = 0; id < kNumParams; ++id) {
                if (ui_param_dirty[id].exchange(false, std::memory_order_acq_rel)) {
                    clap_event_param_value_t ev{};
                    ev.header.size = sizeof(ev);
                    ev.header.time = 0;
                    ev.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
                    ev.header.type = CLAP_EVENT_PARAM_VALUE;
                    ev.header.flags = 0;
                    ev.param_id = id;
                    ev.cookie = nullptr;
                    ev.note_id = -1;
                    ev.port_index = -1;
                    ev.channel = -1;
                    ev.key = -1;
                    ev.value = param_vals[id].load(std::memory_order_relaxed);
                    out_events->try_push(out_events, &ev.header);
                }
            }
        }
    }
};

// --- CLAP Audio Ports (Bus 0: Stereo Main, Bus 1: Stereo Sidechain) ---
uint32_t ports_count(const clap_plugin_t*, bool is_input) {
    return is_input ? 2 : 1;
}

bool ports_get(const clap_plugin_t*, uint32_t index, bool is_input, clap_audio_port_info_t* info) {
    if (!info) return false;
    std::memset(info, 0, sizeof(*info));
    if (is_input && index == 0) {
        info->id = 0;
        std::snprintf(info->name, sizeof(info->name), "Main In");
        info->flags = CLAP_AUDIO_PORT_IS_MAIN;
        info->channel_count = 2;
        info->port_type = CLAP_PORT_STEREO;
        info->in_place_pair = 0;
        return true;
    }
    if (is_input && index == 1) {
        info->id = 1;
        std::snprintf(info->name, sizeof(info->name), "Location Ref (Sidechain)");
        info->flags = 0;
        info->channel_count = 2;
        info->port_type = CLAP_PORT_STEREO;
        info->in_place_pair = CLAP_INVALID_ID;
        return true;
    }
    if (!is_input && index == 0) {
        info->id = 0;
        std::snprintf(info->name, sizeof(info->name), "Main Out");
        info->flags = CLAP_AUDIO_PORT_IS_MAIN;
        info->channel_count = 2;
        info->port_type = CLAP_PORT_STEREO;
        info->in_place_pair = 0;
        return true;
    }
    return false;
}

const clap_plugin_audio_ports_t kAudioPortsExt = {ports_count, ports_get};

// --- CLAP Params ---
uint32_t params_count(const clap_plugin_t*) { return kNumParams; }

bool params_get_info(const clap_plugin_t*, uint32_t idx, clap_param_info_t* info) {
    if (!info || idx >= kNumParams) return false;
    std::memset(info, 0, sizeof(*info));
    info->id = idx;
    info->flags = CLAP_PARAM_IS_AUTOMATABLE;
    switch (idx) {
        case kParamLearn:
            std::snprintf(info->name, sizeof(info->name), "Learn Ref");
            info->flags |= CLAP_PARAM_IS_STEPPED;
            info->min_value = 0.0; info->max_value = 2.0; info->default_value = 0.0;
            break;
        case kParamDeRoom:
            std::snprintf(info->name, sizeof(info->name), "De-Room");
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 1.0;
            break;
        case kParamEq:
            std::snprintf(info->name, sizeof(info->name), "Match EQ");
            info->min_value = 0.0; info->max_value = 1.5; info->default_value = 1.0;
            break;
        case kParamReverb:
            std::snprintf(info->name, sizeof(info->name), "Reverb");
            info->min_value = 0.0; info->max_value = 1.5; info->default_value = 1.0;
            break;
        case kParamRoomTone:
            std::snprintf(info->name, sizeof(info->name), "Room Tone");
            info->min_value = 0.0; info->max_value = 2.0; info->default_value = 1.0;
            break;
        case kParamRt60Scale:
            std::snprintf(info->name, sizeof(info->name), "RT60 Scale");
            info->min_value = 0.5; info->max_value = 2.0; info->default_value = 1.0;
            break;
        case kParamDrrTrim:
            std::snprintf(info->name, sizeof(info->name), "DRR Trim");
            info->min_value = -6.0; info->max_value = 6.0; info->default_value = 0.0;
            break;
        case kParamWetOnly:
            std::snprintf(info->name, sizeof(info->name), "Wet Only");
            info->flags |= CLAP_PARAM_IS_STEPPED;
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.0;
            break;
        case kParamMatchLevel:
            std::snprintf(info->name, sizeof(info->name), "Match Level");
            info->flags |= CLAP_PARAM_IS_STEPPED;
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 1.0;
            break;
        case kParamBypass:
            std::snprintf(info->name, sizeof(info->name), "Bypass");
            info->flags |= CLAP_PARAM_IS_STEPPED | CLAP_PARAM_IS_BYPASS;
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.0;
            break;
        default:
            return false;
    }
    return true;
}

bool params_get_value(const clap_plugin_t* plug, clap_id id, double* out) {
    if (!plug || !out || id >= kNumParams) return false;
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    *out = self->param_vals[id].load(std::memory_order_relaxed);
    return true;
}

bool params_value_to_text(const clap_plugin_t*, clap_id id, double val, char* buf, uint32_t sz) {
    if (!buf || sz == 0) return false;
    switch (id) {
        case kParamLearn: {
            int m = static_cast<int>(std::llround(val));
            std::snprintf(buf, sz, "%s", m == 1 ? "Sidechain" : (m == 2 ? "Main" : "Off"));
            return true;
        }
        case kParamDeRoom:
        case kParamEq:
        case kParamReverb:
        case kParamRoomTone:
            std::snprintf(buf, sz, "%.0f%%", val * 100.0);
            return true;
        case kParamRt60Scale:
            std::snprintf(buf, sz, "%.2fx", val);
            return true;
        case kParamDrrTrim:
            std::snprintf(buf, sz, "%+.1f dB", val);
            return true;
        case kParamWetOnly:
        case kParamBypass:
            std::snprintf(buf, sz, "%s", val >= 0.5 ? "On" : "Off");
            return true;
        case kParamMatchLevel:
            std::snprintf(buf, sz, "%s", val >= 0.5 ? "Auto" : "Off");
            return true;
        default:
            return false;
    }
}

bool params_text_to_value(const clap_plugin_t*, clap_id id, const char* txt, double* out) {
    if (!txt || !out) return false;
    double v = std::atof(txt);
    if (id == kParamDeRoom || id == kParamEq || id == kParamReverb || id == kParamRoomTone) {
        if (std::strchr(txt, '%') || v > 2.5) v *= 0.01;
    }
    PluginParams tmp;
    tmp.set(id, v);
    *out = tmp.get(id);
    return true;
}

void params_flush(const clap_plugin_t* plug, const clap_input_events_t* in, const clap_output_events_t* out) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    self->handle_events(in, out);
}

const clap_plugin_params_t kParamsExt = {
    params_count, params_get_info, params_get_value,
    params_value_to_text, params_text_to_value, params_flush,
};

// --- CLAP State ("RMM2") ---
template <typename T>
void append_pod(std::vector<uint8_t>& b, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}

template <typename T>
bool extract_pod(const uint8_t* d, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, d + off, sizeof(T));
    off += sizeof(T);
    return true;
}

void append_dvec(std::vector<uint8_t>& b, const std::vector<double>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    append_pod(b, n);
    for (double x : v) append_pod(b, x);
}

bool extract_dvec(const uint8_t* d, size_t len, size_t& off, std::vector<double>& v, size_t max_n = 32768) {
    uint32_t n = 0;
    if (!extract_pod(d, len, off, n) || n > max_n) return false;
    v.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (!extract_pod(d, len, off, v[i]) || !std::isfinite(v[i])) return false;
    }
    return true;
}

bool state_save(const clap_plugin_t* plug, const clap_ostream_t* stream) {
    if (!plug || !stream || !stream->write) return false;
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'R', 'M', 'M', '4'});
    uint32_t ver = 4;
    append_pod(buf, ver);
    PluginParams p = self->get_params_snapshot();
    for (uint32_t i = 0; i < kNumParams; ++i) append_pod(buf, p.get(i));
    {
        std::lock_guard<std::mutex> lk(self->state_mutex);
        append_pod(buf, self->seed);
        append_pod(buf, self->bed_duration_s);
        append_pod(buf, self->fitted_speech_gain);
        double dg = self->source_deroom_gate.load(std::memory_order_relaxed);
        append_pod(buf, dg);
        serialize_profile(self->base_profile, buf);
        append_dvec(buf, self->fitted_eq_fir);
        append_dvec(buf, self->fitted_eq_freqs);
        append_dvec(buf, self->fitted_eq_delta);
        append_pod(buf, self->fitted_bed_mix_scale);
    }
    size_t written = 0;
    while (written < buf.size()) {
        int64_t r = stream->write(stream, buf.data() + written, buf.size() - written);
        if (r <= 0) return false;
        written += static_cast<size_t>(r);
    }
    return true;
}

bool state_load(const clap_plugin_t* plug, const clap_istream_t* stream) {
    if (!plug || !stream || !stream->read) return false;
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    std::vector<uint8_t> buf;
    uint8_t tmp[4096];
    while (true) {
        int64_t r = stream->read(stream, tmp, sizeof(tmp));
        if (r < 0) return false;
        if (r == 0) break;
        buf.insert(buf.end(), tmp, tmp + r);
        if (buf.size() > 4 * 1024 * 1024) return false;
    }
    if (buf.size() < 8) return false;
    bool is_rmm4 = (std::memcmp(buf.data(), "RMM4", 4) == 0);
    bool is_rmm3 = (std::memcmp(buf.data(), "RMM3", 4) == 0);
    bool is_rmm2 = (std::memcmp(buf.data(), "RMM2", 4) == 0);
    if (!is_rmm4 && !is_rmm3 && !is_rmm2) return false;
    size_t off = 4;
    uint32_t ver = 0;
    if (!extract_pod(buf.data(), buf.size(), off, ver)) return false;
    if ((is_rmm4 && ver != 4) || (is_rmm3 && ver != 3) || (is_rmm2 && ver != 2)) return false;
    PluginParams p;
    for (uint32_t i = 0; i < kNumParams; ++i) {
        double v = 0.0;
        if (!extract_pod(buf.data(), buf.size(), off, v) || !std::isfinite(v)) return false;
        p.set(i, v);
    }
    uint32_t seed_v = 1337;
    double bed_dur = 12.0, sp_gain = 1.0, dg = 0.0, bscale = 1.0;
    RoomProfile prof;
    std::vector<double> eq_fir, eq_freqs, eq_delta;
    if (!extract_pod(buf.data(), buf.size(), off, seed_v)) return false;
    if (!extract_pod(buf.data(), buf.size(), off, bed_dur) || !std::isfinite(bed_dur)) return false;
    if (!extract_pod(buf.data(), buf.size(), off, sp_gain) || !std::isfinite(sp_gain) || sp_gain <= 0.0) return false;
    if (!extract_pod(buf.data(), buf.size(), off, dg) || !std::isfinite(dg)) return false;
    if (!deserialize_profile(buf.data(), buf.size(), off, prof, is_rmm3 || is_rmm4)) return false;
    if (!extract_dvec(buf.data(), buf.size(), off, eq_fir, 8192)) return false;
    if (!extract_dvec(buf.data(), buf.size(), off, eq_freqs, 128)) return false;
    if (!extract_dvec(buf.data(), buf.size(), off, eq_delta, 128)) return false;
    if (eq_freqs.size() != eq_delta.size()) return false;
    if (is_rmm4) {
        if (!extract_pod(buf.data(), buf.size(), off, bscale) || !std::isfinite(bscale)) return false;
        bscale = std::max(0.35, std::min(1.0, bscale));
    }

    sp_gain = std::max(0.01, std::min(100.0, sp_gain));
    dg = std::max(0.0, std::min(1.0, dg));
    bed_dur = std::max(1.0, std::min(60.0, bed_dur));

    std::lock_guard<std::mutex> pause_lk(self->worker_pause_mutex);
    for (uint32_t i = 0; i < kNumParams; ++i) {
        self->param_vals[i].store(p.get(i), std::memory_order_relaxed);
    }
    self->source_deroom_gate.store(dg, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(self->state_mutex);
        self->seed = seed_v;
        self->bed_duration_s = bed_dur;
        self->fitted_speech_gain = sp_gain;
        self->fitted_bed_mix_scale = bscale;
        self->base_profile = prof;
        self->captured_adr_mono.clear();
        self->fitted_eq_fir = std::move(eq_fir);
        self->fitted_eq_freqs = std::move(eq_freqs);
        self->fitted_eq_delta = std::move(eq_delta);
        self->adr_eq_fitted.store(!self->fitted_eq_fir.empty(), std::memory_order_release);
        if (prof.valid) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "Restored Room: RT60 %.2fs, DRR %+.1fdB",
                          prof.rt60_speech_mean, prof.drr_db);
            self->status_text = msg;
        }
    }
    self->rebuild_and_publish(true);
    return true;
}

const clap_plugin_state_t kStateExt = {state_save, state_load};

// --- CLAP Latency & Tail ---
uint32_t latency_get(const clap_plugin_t* plug) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    if (self->ara_extension.getPlaybackRenderer<RoomMatchAraPlaybackRenderer>()) return 0;
    double dg = self->source_deroom_gate.load(std::memory_order_relaxed);
    return (dg > 0.02) ? static_cast<uint32_t>(self->online_wpe[0].latency_samples()) : 0;
}
const clap_plugin_latency_t kLatencyExt = {latency_get};

uint32_t tail_get(const clap_plugin_t* plug) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    auto snap = self->get_dsp_snapshot();
    return (snap && snap->has_profile) ? static_cast<uint32_t>(snap->combined_ir.size()) : 0;
}
const clap_plugin_tail_t kTailExt = {tail_get};

// --- CLAP GUI (macOS Cocoa) ---
#ifdef __APPLE__
bool gui_is_api_supported(const clap_plugin_t*, const char* api, bool is_floating) {
    return !is_floating && api && std::strcmp(api, CLAP_WINDOW_API_COCOA) == 0;
}
bool gui_get_preferred_api(const clap_plugin_t*, const char** api, bool* is_floating) {
    *api = CLAP_WINDOW_API_COCOA;
    *is_floating = false;
    return true;
}
bool gui_create(const clap_plugin_t* plug, const char* api, bool is_floating) {
    if (!gui_is_api_supported(plug, api, is_floating)) return false;
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    if (!self->gui) self->gui = create_native_gui(self);
    return self->gui != nullptr;
}
void gui_destroy(const clap_plugin_t* plug) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    if (self->gui) { destroy_native_gui(self->gui); self->gui = nullptr; }
}
bool gui_set_scale(const clap_plugin_t*, double) { return false; }
bool gui_get_size(const clap_plugin_t* plug, uint32_t* w, uint32_t* h) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    return native_gui_get_size(self->gui, w, h);
}
bool gui_can_resize(const clap_plugin_t*) { return false; }
bool gui_get_resize_hints(const clap_plugin_t*, clap_gui_resize_hints_t*) { return false; }
bool gui_adjust_size(const clap_plugin_t*, uint32_t*, uint32_t*) { return false; }
bool gui_set_size(const clap_plugin_t*, uint32_t, uint32_t) { return false; }
bool gui_set_parent(const clap_plugin_t* plug, const clap_window_t* win) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    return native_gui_set_parent(self->gui, win);
}
bool gui_set_transient(const clap_plugin_t*, const clap_window_t*) { return false; }
void gui_suggest_title(const clap_plugin_t*, const char*) {}
bool gui_show(const clap_plugin_t* plug) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    return native_gui_show(self->gui);
}
bool gui_hide(const clap_plugin_t* plug) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    return native_gui_hide(self->gui);
}

const clap_plugin_gui_t kGuiExt = {
    gui_is_api_supported, gui_get_preferred_api, gui_create, gui_destroy,
    gui_set_scale, gui_get_size, gui_can_resize, gui_get_resize_hints,
    gui_adjust_size, gui_set_size, gui_set_parent, gui_set_transient,
    gui_suggest_title, gui_show, gui_hide,
};
#endif

// --- ARA2 Plugin Extension ---
const ARA::ARAFactory* ara_get_factory(const clap_plugin_t*) {
    return RoomMatchAraDocumentController::get_ara_factory();
}

const ARA::ARAPlugInExtensionInstance* ara_bind_dc(const clap_plugin_t* plug,
                                                   ARA::ARADocumentControllerRef dc_ref,
                                                   ARA::ARAPlugInInstanceRoleFlags known,
                                                   ARA::ARAPlugInInstanceRoleFlags assigned) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    const auto* inst = self->ara_extension.bindToARA(dc_ref, known, assigned);
    if (auto* dc = self->ara_extension.getDocumentController<RoomMatchAraDocumentController>()) {
        RoomProfile prof;
        uint32_t s = 1337;
        {
            std::lock_guard<std::mutex> lk(self->state_mutex);
            prof = self->base_profile;
            s = self->seed;
        }
        if (prof.valid) dc->set_target_profile(prof, self->get_params_snapshot(), s);
    }
    return inst;
}

const clap_ara_plugin_extension_t kAraPlugExt = {ara_get_factory, ara_bind_dc};

// --- Core CLAP Lifecycle ---
bool plug_init(const clap_plugin_t* plug) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    if (self->host && self->host->get_extension) {
        self->host_params = static_cast<const clap_host_params_t*>(self->host->get_extension(self->host, CLAP_EXT_PARAMS));
        self->host_latency = static_cast<const clap_host_latency_t*>(self->host->get_extension(self->host, CLAP_EXT_LATENCY));
        self->host_tail = static_cast<const clap_host_tail_t*>(self->host->get_extension(self->host, CLAP_EXT_TAIL));
    }
    return true;
}

void plug_destroy(const clap_plugin_t* plug) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    delete self;
}

bool plug_activate(const clap_plugin_t* plug, double sr, uint32_t, uint32_t max_frames) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    std::lock_guard<std::mutex> pause_lk(self->worker_pause_mutex);

    self->active.store(false, std::memory_order_release);
    double safe_sr = std::max(8000.0, std::min(384000.0, std::isfinite(sr) ? sr : 48000.0));
    self->sample_rate.store(safe_sr, std::memory_order_release);
    self->max_frames = max_frames;
    int isr = static_cast<int>(std::llround(safe_sr));

    self->ref_cap_state.store(kCapIdle, std::memory_order_release);
    self->ref_cap_written.store(0, std::memory_order_release);
    self->ref_cap_start_req.store(false, std::memory_order_release);
    self->ref_cap_stop_req.store(false, std::memory_order_release);
    self->ref_cap_buf.assign(static_cast<size_t>(isr * 5), 0.0);

    self->adr_cap_state.store(kCapIdle, std::memory_order_release);
    self->adr_cap_written.store(0, std::memory_order_release);
    self->adr_cap_start_req.store(false, std::memory_order_release);
    self->adr_cap_buf.assign(static_cast<size_t>(isr * 4), 0.0);

    self->online_wpe[0].prepare(isr);
    self->online_wpe[1].prepare(isr);
    size_t d_len = static_cast<size_t>(std::max(1, self->online_wpe[0].latency_samples()));
    self->wpe_dry_delay[0].assign(d_len, 0.0);
    self->wpe_dry_delay[1].assign(d_len, 0.0);
    self->wpe_delay_pos[0] = 0;
    self->wpe_delay_pos[1] = 0;
    double dg0 = self->source_deroom_gate.load(std::memory_order_relaxed);
    self->wpe_stage_xfade = (dg0 > 0.02) ? 1.0 : 0.0;
    self->wpe_mix_cur = (dg0 > 0.02) ? (dg0 * self->param_vals[kParamDeRoom].load(std::memory_order_relaxed)) : 0.0;

    // Rebuild engine cleanly for the host's exact sample rate (zero-fade initial install)
    self->rebuild_and_publish(true);
    self->active.store(true, std::memory_order_release);

    if (auto* pr = self->ara_extension.getPlaybackRenderer<RoomMatchAraPlaybackRenderer>()) {
        pr->enable_rendering(safe_sr, 2, max_frames);
    }
    return true;
}

void plug_deactivate(const clap_plugin_t* plug) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    std::lock_guard<std::mutex> pause_lk(self->worker_pause_mutex);
    self->active.store(false, std::memory_order_release);
    if (auto* pr = self->ara_extension.getPlaybackRenderer<RoomMatchAraPlaybackRenderer>()) {
        pr->disable_rendering();
    }
}

bool plug_start_processing(const clap_plugin_t*) { return true; }
void plug_stop_processing(const clap_plugin_t*) {}

void plug_reset(const clap_plugin_t* plug) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    if (self->active_engine) {
        self->active_engine->conv[0].reset();
        self->active_engine->conv[1].reset();
        self->active_engine->bed_pos = 0;
    }
    if (self->fade_engine) {
        self->fade_engine->conv[0].reset();
        self->fade_engine->conv[1].reset();
        self->fade_engine->bed_pos = 0;
    }
    self->online_wpe[0].reset();
    self->online_wpe[1].reset();
    std::fill(self->wpe_dry_delay[0].begin(), self->wpe_dry_delay[0].end(), 0.0);
    std::fill(self->wpe_dry_delay[1].begin(), self->wpe_dry_delay[1].end(), 0.0);
    self->wpe_delay_pos[0] = 0;
    self->wpe_delay_pos[1] = 0;
    double dg0 = self->source_deroom_gate.load(std::memory_order_relaxed);
    self->wpe_stage_xfade = (dg0 > 0.02) ? 1.0 : 0.0;
    self->wpe_mix_cur = (dg0 > 0.02) ? (dg0 * self->param_vals[kParamDeRoom].load(std::memory_order_relaxed)) : 0.0;
}

clap_process_status plug_process(const clap_plugin_t* plug, const clap_process_t* proc) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    self->handle_events(proc->in_events, proc->out_events);

    const uint32_t n_frames = proc->frames_count;
    if (n_frames == 0 || proc->audio_outputs_count == 0 || !proc->audio_outputs[0].data32) {
        return CLAP_PROCESS_CONTINUE;
    }

    float* const* out_ptrs = proc->audio_outputs[0].data32;
    const uint32_t out_ch = std::min<uint32_t>(2, proc->audio_outputs[0].channel_count);
    const double cur_sr = self->sample_rate.load(std::memory_order_relaxed);

    // 0. ARA2 PlaybackRenderer path (passes actual out_ch — zero mono-bus OOB!)
    if (auto* pr = self->ara_extension.getPlaybackRenderer<RoomMatchAraPlaybackRenderer>()) {
        bool playing = proc->transport && (proc->transport->flags & CLAP_TRANSPORT_IS_PLAYING);
        int64_t song_pos = 0;
        if (proc->transport && (proc->transport->flags & CLAP_TRANSPORT_HAS_SECONDS_TIMELINE)) {
            double sec = static_cast<double>(proc->transport->song_pos_seconds) / static_cast<double>(CLAP_SECTIME_FACTOR);
            song_pos = static_cast<int64_t>(std::llround(sec * cur_sr));
        }
        pr->render_playback_regions(out_ptrs, static_cast<int>(out_ch), song_pos,
                                    static_cast<int64_t>(n_frames), playing);
        return CLAP_PROCESS_CONTINUE;
    }

    // 1. Standard zero-latency real-time insert path
    float* const* in_ptrs = (proc->audio_inputs_count > 0) ? proc->audio_inputs[0].data32 : nullptr;
    const uint32_t in_ch = (proc->audio_inputs_count > 0) ? std::min<uint32_t>(2, proc->audio_inputs[0].channel_count) : 0;
    float* const* sc_ptrs = (proc->audio_inputs_count > 1) ? proc->audio_inputs[1].data32 : nullptr;
    const uint32_t sc_ch = (proc->audio_inputs_count > 1) ? std::min<uint32_t>(2, proc->audio_inputs[1].channel_count) : 0;

    // Atomic engine swap (zero allocations/locks!)
    ReadyEngine* incoming = self->pending_engine.exchange(nullptr, std::memory_order_acq_rel);
    if (incoming) {
        if (self->fade_engine) {
            self->retire_from_audio_thread(self->fade_engine);
            self->fade_engine = nullptr;
        }
        self->fade_engine = self->active_engine;
        self->active_engine = incoming;
        if (self->fade_engine && self->fade_engine->snap && self->fade_engine->snap->has_profile) {
            self->fade_len = std::max<size_t>(64, static_cast<size_t>(std::llround(0.020 * cur_sr)));
            self->fade_pos = 0;
        } else {
            self->retire_from_audio_thread(self->fade_engine);
            self->fade_engine = nullptr;
            self->fade_len = 0;
        }
    }

    // Strictly audio-thread-owned SPSC state transitions for Sidechain / Main Reference Capture!
    if (self->ref_cap_start_req.load(std::memory_order_acquire) &&
        self->ref_cap_state.load(std::memory_order_acquire) == kCapIdle) {
        self->ref_cap_start_req.store(false, std::memory_order_relaxed);
        self->ref_cap_written.store(0, std::memory_order_relaxed);
        self->ref_cap_state.store(kCapCapturing, std::memory_order_release);
    }
    if (self->ref_cap_stop_req.load(std::memory_order_acquire)) {
        self->ref_cap_stop_req.store(false, std::memory_order_relaxed);
        if (self->ref_cap_state.load(std::memory_order_acquire) == kCapCapturing) {
            self->ref_cap_state.store(kCapAnalyzing, std::memory_order_release);
            self->request_worker_rebuild_rt();
        }
    }
    const int learn_m = static_cast<int>(std::llround(self->param_vals[kParamLearn].load(std::memory_order_relaxed)));
    if (learn_m > 0 && self->ref_cap_state.load(std::memory_order_acquire) == kCapCapturing &&
        !self->ref_cap_buf.empty()) {
        float* const* src_p = (learn_m == 1) ? sc_ptrs : in_ptrs;
        uint32_t src_c = (learn_m == 1) ? sc_ch : in_ch;
        if (src_p && src_c > 0 && src_p[0]) {
            size_t w = self->ref_cap_written.load(std::memory_order_relaxed);
            size_t cap = self->ref_cap_buf.size();
            for (uint32_t i = 0; i < n_frames && w < cap; ++i) {
                double m = src_c >= 2 && src_p[1] ? 0.5 * (src_p[0][i] + src_p[1][i]) : src_p[0][i];
                self->ref_cap_buf[w++] = std::isfinite(m) ? m : 0.0;
            }
            self->ref_cap_written.store(w, std::memory_order_release);
            if (w >= cap) {
                self->ref_cap_state.store(kCapAnalyzing, std::memory_order_release);
                self->request_worker_rebuild_rt();
            }
        }
    }

    // Strictly audio-thread-owned SPSC ADR auto-capture for exact minimum-phase EQ & De-Room auto-gate
    if (self->adr_cap_start_req.load(std::memory_order_acquire) &&
        self->adr_cap_state.load(std::memory_order_acquire) == kCapIdle) {
        self->adr_cap_start_req.store(false, std::memory_order_relaxed);
        self->adr_cap_written.store(0, std::memory_order_relaxed);
        self->adr_cap_state.store(kCapCapturing, std::memory_order_release);
    }
    const bool has_prof = self->active_engine && self->active_engine->snap && self->active_engine->snap->has_profile;
    if (has_prof && !self->adr_eq_fitted.load(std::memory_order_relaxed) &&
        self->adr_cap_state.load(std::memory_order_acquire) == kCapCapturing &&
        in_ptrs && in_ch > 0 && in_ptrs[0]) {
        double blk_e = 0.0;
        for (uint32_t i = 0; i < n_frames; ++i) blk_e += in_ptrs[0][i] * in_ptrs[0][i];
        if (blk_e > 1e-7 * n_frames) {
            size_t w = self->adr_cap_written.load(std::memory_order_relaxed);
            size_t cap = self->adr_cap_buf.size();
            for (uint32_t i = 0; i < n_frames && w < cap; ++i) {
                double m = in_ch >= 2 && in_ptrs[1] ? 0.5 * (in_ptrs[0][i] + in_ptrs[1][i]) : in_ptrs[0][i];
                self->adr_cap_buf[w++] = std::isfinite(m) ? m : 0.0;
            }
            self->adr_cap_written.store(w, std::memory_order_release);
            if (w >= static_cast<size_t>(std::llround(2.5 * cur_sr))) {
                self->adr_cap_state.store(kCapAnalyzing, std::memory_order_release);
                self->request_worker_rebuild_rt();
            }
        }
    }

    // Bypass or unlearned pass-through
    const bool bypassed = self->param_vals[kParamBypass].load(std::memory_order_relaxed) >= 0.5;
    if (bypassed || !has_prof) {
        for (uint32_t c = 0; c < out_ch; ++c) {
            if (!out_ptrs[c]) continue;
            if (in_ptrs && in_ch > 0 && in_ptrs[std::min(c, in_ch - 1)]) {
                const float* src = in_ptrs[std::min(c, in_ch - 1)];
                if (out_ptrs[c] != src) std::memcpy(out_ptrs[c], src, sizeof(float) * n_frames);
            } else {
                std::memset(out_ptrs[c], 0, sizeof(float) * n_frames);
            }
        }
        return CLAP_PROCESS_CONTINUE;
    }

    // Phase-aligned causal RLS-WPE De-Room with smooth 20 ms stage crossfade (0 latency on dry ADR!)
    const double src_gate = self->source_deroom_gate.load(std::memory_order_relaxed);
    const double stage_tgt = (src_gate > 0.02) ? 1.0 : 0.0;
    const bool run_wpe_stage = (stage_tgt > 0.0) || (self->wpe_stage_xfade > 1e-6);
    const double wpe_mix_tgt = (stage_tgt > 0.0)
                                   ? (src_gate * self->param_vals[kParamDeRoom].load(std::memory_order_relaxed))
                                   : 0.0;
    const double mix_step = 1.0 / std::max(64.0, 0.020 * cur_sr);

    auto* eng = self->active_engine;
    const auto& bed = eng->snap->room_tone_bed;
    const size_t bed_n = bed.size();
    const bool has_fade = (self->fade_engine != nullptr && self->fade_pos < self->fade_len);

    double raw_buf[2][256];
    double ch_buf[2][256];
    double dry_del_buf[2][256];
    uint32_t pos = 0;
    while (pos < n_frames) {
        uint32_t blk = std::min<uint32_t>(256, n_frames - pos);
        for (uint32_t c = 0; c < out_ch; ++c) {
            const float* src = (in_ptrs && in_ch > 0) ? in_ptrs[std::min(c, in_ch - 1)] : nullptr;
            for (uint32_t i = 0; i < blk; ++i) {
                double s = src ? static_cast<double>(src[pos + i]) : 0.0;
                double v = std::isfinite(s) ? s : 0.0;
                raw_buf[c][i] = v;
                ch_buf[c][i] = v;
            }
            if (!self->wpe_dry_delay[c].empty()) {
                auto& dline = self->wpe_dry_delay[c];
                const size_t dlen = dline.size();
                size_t dpos = self->wpe_delay_pos[c];
                for (uint32_t i = 0; i < blk; ++i) {
                    dry_del_buf[c][i] = dline[dpos];
                    dline[dpos] = ch_buf[c][i];
                    if (++dpos == dlen) dpos = 0;
                }
                self->wpe_delay_pos[c] = dpos;
            }
            if (run_wpe_stage) {
                self->online_wpe[c].process_block(ch_buf[c], blk, 1.0);
            }
        }

        for (uint32_t i = 0; i < blk; ++i) {
            if (run_wpe_stage) {
                double dm = wpe_mix_tgt - self->wpe_mix_cur;
                if (std::abs(dm) <= mix_step) self->wpe_mix_cur = wpe_mix_tgt;
                else self->wpe_mix_cur += (dm > 0.0 ? mix_step : -mix_step);

                double ds = stage_tgt - self->wpe_stage_xfade;
                if (std::abs(ds) <= mix_step) self->wpe_stage_xfade = stage_tgt;
                else self->wpe_stage_xfade += (ds > 0.0 ? mix_step : -mix_step);

                double wm = self->wpe_mix_cur;
                double om = 1.0 - wm;
                double sx = self->wpe_stage_xfade;
                for (uint32_t c = 0; c < out_ch; ++c) {
                    double wpe_blended = om * dry_del_buf[c][i] + wm * ch_buf[c][i];
                    ch_buf[c][i] = (sx >= 1.0 - 1e-6)
                                       ? wpe_blended
                                       : ((1.0 - sx) * raw_buf[c][i] + sx * wpe_blended);
                }
            } else {
                self->wpe_mix_cur = 0.0;
            }

            double bed_s = (bed_n > 0) ? bed[eng->bed_pos] : 0.0;
            if (bed_n > 0) eng->bed_pos = (eng->bed_pos + 1 == bed_n) ? 0 : eng->bed_pos + 1;

            double old_bed_s = 0.0;
            if (has_fade) {
                const auto& ob = self->fade_engine->snap->room_tone_bed;
                if (!ob.empty()) {
                    old_bed_s = ob[self->fade_engine->bed_pos];
                    self->fade_engine->bed_pos = (self->fade_engine->bed_pos + 1 == ob.size()) ? 0 : self->fade_engine->bed_pos + 1;
                }
            }

            double g_new = 1.0, g_old = 0.0;
            if (has_fade && self->fade_pos < self->fade_len) {
                double ang = 0.5 * kPi * static_cast<double>(self->fade_pos) / static_cast<double>(self->fade_len);
                g_new = std::sin(ang);
                g_old = std::cos(ang);
                ++self->fade_pos;
            }

            for (uint32_t c = 0; c < out_ch; ++c) {
                double y_new = eng->conv[c].process_sample(ch_buf[c][i]) + bed_s;
                double y = y_new;
                if (has_fade && g_old > 0.0) {
                    double y_old = self->fade_engine->conv[c].process_sample(ch_buf[c][i]) + old_bed_s;
                    y = y_new * g_new + y_old * g_old;
                }
                if (out_ptrs[c]) out_ptrs[c][pos + i] = static_cast<float>(std::max(-0.98, std::min(0.98, y)));
            }
        }
        pos += blk;
    }

    if (self->fade_engine && self->fade_pos >= self->fade_len) {
        self->retire_from_audio_thread(self->fade_engine);
        self->fade_engine = nullptr;
        self->fade_len = 0;
    }
    return CLAP_PROCESS_CONTINUE;
}

const void* plug_get_extension(const clap_plugin_t*, const char* id) {
    if (!id) return nullptr;
    if (std::strcmp(id, CLAP_EXT_AUDIO_PORTS) == 0) return &kAudioPortsExt;
    if (std::strcmp(id, CLAP_EXT_PARAMS) == 0) return &kParamsExt;
    if (std::strcmp(id, CLAP_EXT_STATE) == 0) return &kStateExt;
    if (std::strcmp(id, CLAP_EXT_LATENCY) == 0) return &kLatencyExt;
    if (std::strcmp(id, CLAP_EXT_TAIL) == 0) return &kTailExt;
    if (std::strcmp(id, CLAP_EXT_ARA_PLUGINEXTENSION) == 0 ||
        std::strcmp(id, CLAP_EXT_ARA_PLUGINEXTENSION_COMPAT) == 0) {
        return &kAraPlugExt;
    }
#ifdef __APPLE__
    if (std::strcmp(id, CLAP_EXT_GUI) == 0) return &kGuiExt;
#endif
    return nullptr;
}

void plug_on_main_thread(const clap_plugin_t* plug) {
    auto* self = static_cast<RoomMatchPlugin*>(plug->plugin_data);
    if (self->host_meta_dirty.exchange(false, std::memory_order_acq_rel)) {
        if (self->host_latency && self->host_latency->changed) self->host_latency->changed(self->host);
        if (self->host_tail && self->host_tail->changed) self->host_tail->changed(self->host);
    }
}

// --- CLAP Plugin Factory ---
uint32_t factory_count(const clap_plugin_factory_t*) { return 1; }
const clap_plugin_descriptor_t* factory_get_desc(const clap_plugin_factory_t*, uint32_t idx) {
    return idx == 0 ? &kDescriptor : nullptr;
}
const clap_plugin_t* factory_create(const clap_plugin_factory_t*, const clap_host_t* host, const char* id) {
    if (!id || std::strcmp(id, kPluginId) != 0) return nullptr;
    auto* self = new RoomMatchPlugin(host);
    self->clap_plug.desc = &kDescriptor;
    self->clap_plug.plugin_data = self;
    self->clap_plug.init = plug_init;
    self->clap_plug.destroy = plug_destroy;
    self->clap_plug.activate = plug_activate;
    self->clap_plug.deactivate = plug_deactivate;
    self->clap_plug.start_processing = plug_start_processing;
    self->clap_plug.stop_processing = plug_stop_processing;
    self->clap_plug.reset = plug_reset;
    self->clap_plug.process = plug_process;
    self->clap_plug.get_extension = plug_get_extension;
    self->clap_plug.on_main_thread = plug_on_main_thread;
    return &self->clap_plug;
}

const clap_plugin_factory_t kPluginFactory = {factory_count, factory_get_desc, factory_create};

// --- ARA2 Factory ---
uint32_t ara_factory_count(const clap_ara_factory_t*) { return 1; }
const ARA::ARAFactory* ara_factory_get(const clap_ara_factory_t*, uint32_t idx) {
    return idx == 0 ? RoomMatchAraDocumentController::get_ara_factory() : nullptr;
}
const char* ara_factory_plugin_id(const clap_ara_factory_t*, uint32_t idx) {
    return idx == 0 ? kPluginId : nullptr;
}
const clap_ara_factory_t kAraFactory = {ara_factory_count, ara_factory_get, ara_factory_plugin_id};

// --- AUv2 Factory Info ---
bool auv2_get_info(const clap_plugin_factory_as_auv2_t*, uint32_t idx, clap_plugin_info_as_auv2_t* info) {
    if (idx != 0 || !info) return false;
    std::memcpy(info->au_type, "aufx", 5);
    std::memcpy(info->au_subt, "RmMt", 5);
    return true;
}
const clap_plugin_factory_as_auv2_t kAuv2FactoryInfo = {"Lumo", "Lumonopolis", auv2_get_info};

}  // namespace
}  // namespace room_match

extern "C" {

bool room_match_entry_init(const char*) { return true; }
void room_match_entry_deinit(void) {}

const void* room_match_entry_get_factory(const char* factory_id) {
    if (!factory_id) return nullptr;
    if (std::strcmp(factory_id, CLAP_PLUGIN_FACTORY_ID) == 0) return &room_match::kPluginFactory;
    if (std::strcmp(factory_id, CLAP_PLUGIN_FACTORY_INFO_AUV2) == 0) return &room_match::kAuv2FactoryInfo;
    if (std::strcmp(factory_id, CLAP_EXT_ARA_FACTORY) == 0 ||
        std::strcmp(factory_id, CLAP_EXT_ARA_FACTORY_COMPAT) == 0) {
        return &room_match::kAraFactory;
    }
    return nullptr;
}

}  // extern "C"
