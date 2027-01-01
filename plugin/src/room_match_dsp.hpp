#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "dsp_fft.hpp"

namespace room_match {

struct EarlyTap {
    double delay_ms = 0.0;
    double gain = 0.0;
};

struct RoomProfile {
    int sample_rate = 48000;
    std::vector<double> rt60_freqs;
    std::vector<double> rt60_vals;
    double rt60_speech_mean = 0.42;
    double drr_db = 4.0;
    double c50_db = 10.0;
    double early_to_late_db = 0.0;
    double ambient_rms = 0.001;
    double ambient_rms_db = -60.0;
    double speech_rms = 0.08;
    double ambient_snr_db = 38.0;
    std::vector<double> ltas_freqs;
    std::vector<double> ltas_db;
    std::vector<double> ambient_freqs;
    std::vector<double> ambient_psd;
    int n_decay_segments = 0;
    std::vector<double> early_hom_16k;
    std::vector<EarlyTap> early_taps;
    std::vector<double> modal_freqs;
    std::vector<double> modal_db;
    std::array<double, 3> ambient_mod_db{0.65, 0.45, 0.55};
    double ref_active_s = 3.5;
    double cue_wpe48_db = 18.0;
    double cue_env_cv = 1.5;
    double cue_log_std = 6.0;
    double cue_rip_u_db = 0.0;
    bool valid = false;
};

struct DereverbResult {
    std::vector<double> audio;
    double effective_strength = 0.0;
    double source_wpe_db = 40.0;
};

struct EqResult {
    std::vector<double> eq_fir;
    std::vector<double> eq_freqs;
    std::vector<double> eq_delta_db;
};

struct MatchOptions {
    double eq_strength = 1.0;
    double reverb_strength = 1.0;
    double room_tone_strength = 1.0;
    double rt60_scale = 1.0;
    double drr_offset_db = 0.0;
    double room_tone_duration_s = 0.0;  // 0 => auto max(adr_dur, 1.0)
    uint32_t seed = 1337;
    double deroom_strength = 1.0;
    bool deroom_auto = true;
    const RoomProfile* cached_profile = nullptr;
};

struct MatchResult {
    std::vector<double> matched_audio;
    std::vector<double> wet_reverb_only;
    std::vector<double> room_ir;
    std::vector<double> eq_fir;
    std::vector<double> eq_freqs;
    std::vector<double> eq_delta_db;
    std::vector<double> room_tone_bed;
    RoomProfile profile;
    int sample_rate = 48000;
    double solve_time_ms = 0.0;
    double deroom_applied = 0.0;
    double source_wpe_db = 40.0;
    double speech_gain = 1.0;
    double bed_mix_scale = 1.0;
    double src_noise_floor_p = 0.0;
};

// Core DSP functions (exact deterministic port of Python/TS room-match v6)
std::vector<double> resample_sinc(const std::vector<double>& x, int orig_sr, int target_sr);
double active_speech_rms(const std::vector<double>& audio, int sr, double ambient_rms = 0.0);
void compute_third_octave_ltas(const std::vector<double>& audio, int sr,
                               const std::vector<double>* ambient_psd,
                               const std::vector<uint8_t>* speech_mask,
                               std::vector<double>& out_freqs, std::vector<double>& out_db);
RoomProfile estimate_room_profile(const std::vector<double>& ref_audio, int sr);
DereverbResult dereverb_wpe(const std::vector<double>& audio, int sr,
                            double strength = 1.0, bool auto_gate = true);
std::vector<double> synthesize_room_ir(const RoomProfile& profile, int sr, uint32_t seed = 1337);
EqResult fit_minimum_phase_eq(const RoomProfile& ref_profile,
                              const std::vector<double>& adr_after_ir, int sr,
                              double eq_strength = 1.0, double max_gain_db = 18.0);
double scale_eq_delta_db(double eq_delta_db, double scale, double max_gain_db = 18.0);
std::vector<double> synthesize_eq_fir_from_delta(const std::vector<double>& eq_freqs,
                                                 const std::vector<double>& eq_delta_db,
                                                 int sr, double scale = 1.0,
                                                 double max_gain_db = 18.0);
std::vector<double> synthesize_room_tone(const std::vector<double>& ambient_psd,
                                         const std::vector<double>& ambient_freqs,
                                         double ambient_rms, double duration_s, int sr,
                                         uint32_t seed = 42,
                                         std::array<double, 3> mod_depths = {0.65, 0.45, 0.55});
MatchResult match_adr(const std::vector<double>& ref_audio,
                      const std::vector<double>& adr_audio, int sr,
                      const MatchOptions& opts = {});

// Real-time causal RLS-WPE dereverberator (zero audio-thread allocations once prepared).
class OnlineDereverbWpe {
public:
    void prepare(int sr);
    void reset();
    // Processes one channel block in-place (strength in [0, 1]).
    void process_block(double* data, size_t n, double strength);
    int latency_samples() const { return static_cast<int>(n_fft_ - hop_); }

private:
    void process_frame(double strength);

    int sr_ = 48000;
    size_t n_fft_ = 1024;
    size_t hop_ = 256;
    size_t n_bins_ = 513;
    size_t delay_ = 2;
    size_t taps_ = 6;
    size_t k_lo_ = 2;
    size_t k_hi_ = 160;
    RealFftPlan plan_;
    std::vector<double> win_, z_re_, z_im_, frame_in_, frame_out_, spec_re_, spec_im_;
    std::vector<double> in_fifo_, out_ola_;
    size_t fifo_pos_ = 0;

    // Per-bin RLS state: inverse covariance P [taps x taps] (complex Hermitian) + filter g [taps] + delay line
    size_t n_active_bins_ = 0;
    std::vector<double> hist_re_, hist_im_;  // [n_active_bins * (delay + taps)]
    size_t hist_head_ = 0;
    size_t hist_len_ = 8;
    std::vector<double> p_re_, p_im_;        // [n_active_bins * taps * taps]
    std::vector<double> g_re_, g_im_;        // [n_active_bins * taps]
    std::vector<double> smooth_pow_;         // [n_active_bins]
    // Scratch buffers for rank-1 Sherman-Morrison update (zero allocation in process)
    std::vector<double> yl_re_, yl_im_, py_re_, py_im_, k_re_, k_im_;
};

// Minimal binary serializer for RoomProfile (used by clap_plugin_state & offline .rpp renders)
void serialize_profile(const RoomProfile& p, std::vector<uint8_t>& out);
bool deserialize_profile(const uint8_t* data, size_t len, size_t& offset, RoomProfile& out,
                         bool has_ref_active_s = true);

// Minimal PCM WAV reader/writer for CLI parity test & "Load Ref WAV" button
bool load_wav_mono(const std::string& path, std::vector<double>& samples, int& sr);
bool save_wav_24(const std::string& path, const std::vector<double>& samples, int sr);

}  // namespace room_match
