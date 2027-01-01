#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "room_match_dsp.hpp"

namespace room_match {

enum ParamId : uint32_t {
    kParamLearn = 0,       // 0=Off, 1=Sidechain, 2=Main
    kParamDeRoom = 1,      // 0..100%
    kParamEq = 2,          // 0..150%
    kParamReverb = 3,      // 0..150%
    kParamRoomTone = 4,    // 0..200%
    kParamRt60Scale = 5,   // 0.5..2.0x
    kParamDrrTrim = 6,     // -6..+6 dB
    kParamWetOnly = 7,     // 0=Off, 1=On
    kParamMatchLevel = 8,  // 0=Off, 1=Auto
    kParamBypass = 9,      // 0=Off, 1=On
    kNumParams = 10
};

struct PluginParams {
    double learn_mode = 0.0;
    double deroom = 1.0;
    double eq = 1.0;
    double reverb = 1.0;
    double room_tone = 1.0;
    double rt60_scale = 1.0;
    double drr_trim = 0.0;
    double wet_only = 0.0;
    double match_level = 1.0;
    double bypass = 0.0;

    double get(uint32_t id) const {
        switch (id) {
            case kParamLearn: return learn_mode;
            case kParamDeRoom: return deroom;
            case kParamEq: return eq;
            case kParamReverb: return reverb;
            case kParamRoomTone: return room_tone;
            case kParamRt60Scale: return rt60_scale;
            case kParamDrrTrim: return drr_trim;
            case kParamWetOnly: return wet_only;
            case kParamMatchLevel: return match_level;
            case kParamBypass: return bypass;
            default: return 0.0;
        }
    }

    void set(uint32_t id, double v) {
        auto cl = [](double x, double lo, double hi, double def) {
            if (!std::isfinite(x)) return def;
            return x < lo ? lo : (x > hi ? hi : x);
        };
        switch (id) {
            case kParamLearn: learn_mode = std::round(cl(v, 0.0, 2.0, 0.0)); break;
            case kParamDeRoom: deroom = cl(v, 0.0, 1.0, 1.0); break;
            case kParamEq: eq = cl(v, 0.0, 1.5, 1.0); break;
            case kParamReverb: reverb = cl(v, 0.0, 1.5, 1.0); break;
            case kParamRoomTone: room_tone = cl(v, 0.0, 2.0, 1.0); break;
            case kParamRt60Scale: rt60_scale = cl(v, 0.5, 2.0, 1.0); break;
            case kParamDrrTrim: drr_trim = cl(v, -6.0, 6.0, 0.0); break;
            case kParamWetOnly: wet_only = (std::isfinite(v) && v >= 0.5) ? 1.0 : 0.0; break;
            case kParamMatchLevel: match_level = (!std::isfinite(v) || v >= 0.5) ? 1.0 : 0.0; break;
            case kParamBypass: bypass = (std::isfinite(v) && v >= 0.5) ? 1.0 : 0.0; break;
            default: break;
        }
    }
};

// Immutable pre-baked DSP snapshot swapped lock-free into the audio thread.
struct DspSnapshot {
    uint64_t generation = 0;
    int sample_rate = 48000;
    RoomProfile profile;
    std::vector<double> combined_ir;     // conv(room_ir, eq_fir) or wet-only kernel
    std::vector<double> room_ir;
    std::vector<double> eq_fir;
    std::vector<double> eq_freqs;
    std::vector<double> eq_delta_db;
    std::vector<double> room_tone_bed;   // seamless circular living room-tone bed
    double speech_gain = 1.0;
    double bed_mix_scale = 1.0;
    bool has_profile = false;
    bool has_eq = false;
    bool wet_only = false;
    double room_tone_gain = 1.0;
};

// Helper to build a DspSnapshot from a learned profile + optional reference ADR LTAS/gain.
inline std::shared_ptr<DspSnapshot> build_dsp_snapshot(
    const RoomProfile& base_profile,
    const std::vector<double>* fitted_eq_fir,
    const std::vector<double>* fitted_eq_freqs,
    const std::vector<double>* fitted_eq_delta,
    double fitted_speech_gain,
    const PluginParams& params,
    int sr,
    uint32_t seed,
    uint64_t generation,
    double bed_duration_s = 12.0,
    double fitted_src_noise_p = 0.0) {
    auto snap = std::make_shared<DspSnapshot>();
    snap->generation = generation;
    snap->sample_rate = sr;
    snap->wet_only = params.wet_only >= 0.5;
    snap->room_tone_gain = params.room_tone;

    if (!base_profile.valid) {
        snap->has_profile = false;
        snap->combined_ir = {1.0};
        snap->room_ir = {1.0};
        snap->eq_fir = {1.0};
        return snap;
    }

    RoomProfile eff = base_profile;
    if (params.rt60_scale != 1.0 || params.drr_trim != 0.0) {
        for (double& v : eff.rt60_vals) {
            v = std::max(0.08, std::min(3.6, v * params.rt60_scale));
        }
        eff.rt60_speech_mean = std::max(0.08, std::min(3.6, eff.rt60_speech_mean * params.rt60_scale));
        eff.drr_db = std::max(-10.0, std::min(18.0, eff.drr_db + params.drr_trim));
    }
    snap->profile = eff;
    snap->has_profile = true;

    auto ir = synthesize_room_ir(eff, sr, seed);
    if (params.reverb != 1.0) {
        double rm = std::max(0.0, std::min(1.5, params.reverb));
        double ne = ir[0] * ir[0];
        for (size_t i = 1; i < ir.size(); ++i) {
            ir[i] *= rm;
            ne += ir[i] * ir[i];
        }
        double inv = 1.0 / std::sqrt(ne + 1e-15);
        for (double& v : ir) v *= inv;
    }
    snap->room_ir = ir;

    std::vector<double> eq_fir = {1.0};
    if (params.eq > 1e-4) {
        if (fitted_eq_freqs && fitted_eq_delta && !fitted_eq_freqs->empty() &&
            fitted_eq_freqs->size() == fitted_eq_delta->size()) {
            if (fitted_eq_fir && !fitted_eq_fir->empty() && std::abs(params.eq - 1.0) < 1e-6) {
                eq_fir = *fitted_eq_fir;
                snap->eq_delta_db = *fitted_eq_delta;
            } else {
                eq_fir = synthesize_eq_fir_from_delta(*fitted_eq_freqs, *fitted_eq_delta, sr, params.eq);
                snap->eq_delta_db.resize(fitted_eq_delta->size());
                for (size_t i = 0; i < fitted_eq_delta->size(); ++i) {
                    snap->eq_delta_db[i] = scale_eq_delta_db((*fitted_eq_delta)[i], params.eq);
                }
            }
            snap->eq_freqs = *fitted_eq_freqs;
            snap->has_eq = true;
        } else if (fitted_eq_fir && !fitted_eq_fir->empty()) {
            eq_fir = *fitted_eq_fir;
            snap->has_eq = true;
        }
    }
    snap->eq_fir = eq_fir;

    double g = (params.match_level >= 0.5 && fitted_speech_gain > 0.0) ? fitted_speech_gain : 1.0;
    snap->speech_gain = g;

    // Combined kernel: either conv(ir, eq_fir) or wet-only conv(ir - d0*delta, eq_fir)
    std::vector<double> ir_for_conv = ir;
    if (snap->wet_only && !ir_for_conv.empty()) ir_for_conv[0] = 0.0;
    size_t conv_len = ir_for_conv.size() + eq_fir.size() - 1;
    snap->combined_ir = fft_convolve(ir_for_conv, eq_fir, conv_len);
    for (double& v : snap->combined_ir) v *= g;

    double amb_target = eff.ambient_rms * std::max(0.0, std::min(2.0, params.room_tone));
    if (amb_target > 1e-8 && !snap->wet_only) {
        snap->room_tone_bed = synthesize_room_tone(
            eff.ambient_psd, eff.ambient_freqs, amb_target, bed_duration_s, sr,
            seed + 17, eff.ambient_mod_db);
        double bscale = 1.0;
        if (fitted_src_noise_p > 0.0 && !ir.empty()) {
            double dir_scale = g * ir[0];
            double p_low_src = dir_scale * dir_scale * fitted_src_noise_p;
            double p_tgt = amb_target * amb_target;
            bscale = std::max(0.35, std::min(1.0,
                std::sqrt(std::max(0.0, p_tgt - p_low_src) / std::max(p_tgt, 1e-18))));
        }
        snap->bed_mix_scale = bscale;
        if (bscale < 1.0) {
            for (double& v : snap->room_tone_bed) v *= bscale;
        }
    }
    return snap;
}

// Forward-declared GUI bridge interface implemented by RoomMatchPluginInstance
struct PluginUiBridge {
    virtual ~PluginUiBridge() = default;
    virtual PluginParams get_params_snapshot() const = 0;
    virtual std::shared_ptr<const DspSnapshot> get_dsp_snapshot() const = 0;
    virtual void ui_set_param(uint32_t id, double val) = 0;
    virtual bool ui_load_ref_wav(const std::string& path) = 0;
    virtual std::string ui_status_text() const = 0;
};

}  // namespace room_match
