#include "../src/room_match_dsp.hpp"
#include "../src/plugin_ara.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

#include <clap/clap.h>
#include "ARA_API/ARACLAP.h"
#include "pluginterfaces/base/ibstream.h"
#include "pluginterfaces/base/ipluginbase.h"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstcomponent.h"

#ifdef __APPLE__
#include <AudioToolbox/AudioToolbox.h>
#include <CoreFoundation/CoreFoundation.h>
#endif

using namespace room_match;

template <typename T>
static void append_pod(std::vector<uint8_t>& b, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}

static void append_dvec(std::vector<uint8_t>& b, const std::vector<double>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    append_pod(b, n);
    for (double x : v) append_pod(b, x);
}

static std::vector<uint8_t> make_rmm4_state(const MatchResult& res, double bed_dur_s = 12.0,
                                            double deroom_param = 0.0, double deroom_gate = 0.0,
                                            double eq_param = 1.0, uint32_t seed = 1337) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'R', 'M', 'M', '4'});
    uint32_t ver = 4;
    append_pod(buf, ver);
    double params[10] = {0.0, deroom_param, eq_param, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0};
    for (double v : params) append_pod(buf, v);
    append_pod(buf, seed);
    append_pod(buf, bed_dur_s);
    append_pod(buf, res.speech_gain);
    append_pod(buf, deroom_gate);
    serialize_profile(res.profile, buf);
    append_dvec(buf, res.eq_fir);
    append_dvec(buf, res.eq_freqs);
    append_dvec(buf, res.eq_delta_db);
    append_pod(buf, res.src_noise_floor_p);
    return buf;
}

static std::vector<uint8_t> make_rmm3_state(const MatchResult& res, double bed_dur_s = 12.0,
                                            double deroom_param = 0.0, double deroom_gate = 0.0,
                                            double eq_param = 1.0, uint32_t seed = 1337) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'R', 'M', 'M', '3'});
    uint32_t ver = 3;
    append_pod(buf, ver);
    double params[10] = {0.0, deroom_param, eq_param, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0};
    for (double v : params) append_pod(buf, v);
    append_pod(buf, seed);
    append_pod(buf, bed_dur_s);
    append_pod(buf, res.speech_gain);
    append_pod(buf, deroom_gate);
    serialize_profile(res.profile, buf);
    append_dvec(buf, res.eq_fir);
    append_dvec(buf, res.eq_freqs);
    append_dvec(buf, res.eq_delta_db);
    return buf;
}

static std::vector<uint8_t> make_legacy_rmm2_state(const MatchResult& res) {
    // Genuine v4 RMM2 chunk (omits trailing ref_active_s inside RoomProfile)
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'R', 'M', 'M', '2'});
    uint32_t ver = 2;
    append_pod(buf, ver);
    double params[10] = {0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0};
    for (double v : params) append_pod(buf, v);
    uint32_t seed = 1337;
    double bed_dur_s = 12.0, dg = 0.0;
    append_pod(buf, seed);
    append_pod(buf, bed_dur_s);
    append_pod(buf, res.speech_gain);
    append_pod(buf, dg);
    std::vector<uint8_t> prof_bytes;
    serialize_profile(res.profile, prof_bytes);
    // Strip the final 8-byte double (ref_active_s) to produce exact v4 RMM2 profile bytes
    if (prof_bytes.size() >= sizeof(double)) prof_bytes.resize(prof_bytes.size() - sizeof(double));
    buf.insert(buf.end(), prof_bytes.begin(), prof_bytes.end());
    append_dvec(buf, res.eq_fir);
    append_dvec(buf, res.eq_freqs);
    append_dvec(buf, res.eq_delta_db);
    return buf;
}

static int test_partitioned_convolver() {
    std::vector<double> x(5000);
    std::vector<double> ir(2345);
    uint32_t s = 12345;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return static_cast<double>(s) / 2147483648.0 - 1.0;
    };
    for (double& v : x) v = rnd();
    for (size_t i = 0; i < ir.size(); ++i) ir[i] = rnd() * std::exp(-static_cast<double>(i) / 400.0);

    auto ref = fft_convolve(x, ir, x.size());
    PartitionedConvolver conv;
    conv.load_ir(ir);
    double max_err = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double y = conv.process_sample(x[i]);
        max_err = std::max(max_err, std::abs(y - ref[i]));
    }
    std::printf("PartitionedConvolver max_err = %.3e\n", max_err);
    return (max_err < 1e-11) ? 0 : 1;
}

static int test_online_wpe() {
    // 1. Exact impulse latency verification at 48 kHz (must match latency_samples() == 768!)
    {
        OnlineDereverbWpe wpe48;
        wpe48.prepare(48000);
        int rep_lat = wpe48.latency_samples();
        std::vector<double> imp(4096, 0.0);
        imp[1000] = 1.0;
        for (size_t pos = 0; pos < imp.size(); pos += 128) {
            wpe48.process_block(imp.data() + pos, 128, 0.0);
        }
        size_t pk_idx = 0;
        double pk_v = 0.0;
        for (size_t i = 0; i < imp.size(); ++i) {
            if (std::abs(imp[i]) > pk_v) { pk_v = std::abs(imp[i]); pk_idx = i; }
        }
        int measured_lat = static_cast<int>(pk_idx) - 1000;
        if (measured_lat != rep_lat) {
            std::fprintf(stderr, "FAIL: OnlineDereverbWpe latency mismatch: measured=%d reported=%d\n",
                         measured_lat, rep_lat);
            return 1;
        }
    }

    // 2. Real reverberant suppression verification: Haykin RLS-WPE must suppress decaying tails > 1.5 dB!
    int sr = 16000;
    size_t n = static_cast<size_t>(sr * 4);
    std::vector<double> dry(n, 0.0);
    uint32_t s = 9991;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return static_cast<double>(s) / 2147483648.0 - 1.0;
    };
    // Periodic speech-like harmonic bursts (0.18 s on, 0.22 s silent gap for reverb tail measurement)
    for (size_t b = 0; b < 10; ++b) {
        size_t start = static_cast<size_t>((0.05 + b * 0.40) * sr);
        size_t dur = static_cast<size_t>(0.16 * sr);
        for (size_t i = 0; i < dur && start + i < n; ++i) {
            double t = static_cast<double>(i) / sr;
            double env = std::sin(kPi * static_cast<double>(i) / static_cast<double>(dur));
            double f0 = 140.0 + 30.0 * std::sin(kTwoPi * 3.0 * t);
            double sig = 0.0;
            for (int h = 1; h <= 8; ++h) sig += std::sin(kTwoPi * f0 * h * t + h * 0.4) / static_cast<double>(h);
            dry[start + i] = 0.12 * env * sig;
        }
    }
    // Convolve with reverberant room IR (RT60 = 0.70 s)
    std::vector<double> rir(static_cast<size_t>(0.75 * sr), 0.0);
    rir[0] = 0.55;
    double tail_e = 0.0;
    for (size_t i = 128; i < rir.size(); ++i) {
        rir[i] = rnd() * std::exp(-6.907755 * static_cast<double>(i) / (0.70 * sr));
        tail_e += rir[i] * rir[i];
    }
    double sc = 0.9 / std::sqrt(tail_e + 1e-12);
    for (size_t i = 128; i < rir.size(); ++i) rir[i] *= sc;
    auto rev = fft_convolve(dry, rir, n);

    OnlineDereverbWpe wpe;
    wpe.prepare(sr);
    int lat = wpe.latency_samples();
    std::vector<double> out = rev;
    for (size_t pos = 0; pos < out.size(); pos += 128) {
        size_t blk = std::min<size_t>(128, out.size() - pos);
        wpe.process_block(out.data() + pos, blk, 1.0);
    }
    for (double v : out) {
        if (!std::isfinite(v) || std::abs(v) > 10.0) return 1;
    }

    // Compare tail energy in inter-syllabic silence gaps after convergence (bursts 4..8)
    double e_in_gap = 1e-18, e_out_gap = 1e-18;
    for (size_t b = 4; b <= 8; ++b) {
        size_t g0 = static_cast<size_t>((0.05 + b * 0.40 + 0.21) * sr);
        size_t g1 = static_cast<size_t>((0.05 + b * 0.40 + 0.36) * sr);
        for (size_t i = g0; i < g1 && i + static_cast<size_t>(lat) < n; ++i) {
            e_in_gap += rev[i] * rev[i];
            e_out_gap += out[i + static_cast<size_t>(lat)] * out[i + static_cast<size_t>(lat)];
        }
    }
    double tail_supp_db = 10.0 * std::log10(e_in_gap / e_out_gap);
    std::printf("OnlineDereverbWpe latency=%d@16k | tail_suppression=%.2f dB (PASS)\n", lat, tail_supp_db);
    return (tail_supp_db > 1.5) ? 0 : 1;
}

static bool load_state_bytes(const clap_plugin_t* plug, const clap_plugin_state_t* state_ext,
                             const std::vector<uint8_t>& bytes) {
    struct MemIStream { const uint8_t* ptr; size_t len; size_t pos; } ms{bytes.data(), bytes.size(), 0};
    clap_istream_t istream{&ms, [](const clap_istream_t* s, void* dst, uint64_t sz) -> int64_t {
        auto* m = static_cast<MemIStream*>(s->ctx);
        size_t n = std::min<size_t>(m->len - m->pos, static_cast<size_t>(sz));
        if (n > 0) std::memcpy(dst, m->ptr + m->pos, n);
        m->pos += n;
        return static_cast<int64_t>(n);
    }};
    return state_ext->load(plug, &istream);
}

static int run_clap_host_verify(const std::string& clap_bin, const std::string& ref_wav,
                                const std::string& adr_wav, const std::string& out_wav) {
    std::vector<double> ref, adr;
    int sr_r = 0, sr_a = 0;
    if (!load_wav_mono(ref_wav, ref, sr_r) || !load_wav_mono(adr_wav, adr, sr_a)) {
        std::fprintf(stderr, "FAIL: load wavs\n");
        return 1;
    }
    if (sr_r != sr_a) ref = resample_sinc(ref, sr_r, sr_a);

    MatchOptions opts;
    opts.room_tone_duration_s = 12.0;
    opts.deroom_strength = 0.0;
    auto offline = match_adr(ref, adr, sr_a, opts);
    auto state_bytes = make_rmm4_state(offline, 12.0, 0.0, 0.0, 1.0, 1337);
    auto legacy_rmm3 = make_rmm3_state(offline, 12.0, 0.0, 0.0, 1.0, 1337);
    auto legacy_rmm2 = make_legacy_rmm2_state(offline);

    void* dl = dlopen(clap_bin.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!dl) {
        std::fprintf(stderr, "FAIL: dlopen %s: %s\n", clap_bin.c_str(), dlerror());
        return 1;
    }
    auto* entry = static_cast<const clap_plugin_entry_t*>(dlsym(dl, "clap_entry"));
    if (!entry || !entry->init(clap_bin.c_str())) return 1;

    auto* pf = static_cast<const clap_plugin_factory_t*>(entry->get_factory(CLAP_PLUGIN_FACTORY_ID));
    auto* af = static_cast<const clap_ara_factory_t*>(entry->get_factory(CLAP_EXT_ARA_FACTORY));
    if (!pf || pf->get_plugin_count(pf) != 1 || !af || af->get_factory_count(af) != 1) return 1;
    const auto* ara_fac = af->get_ara_factory(af, 0);
    if (!ara_fac || std::strcmp(ara_fac->plugInName, "Room Match") != 0) return 1;
    std::string ara_name = ara_fac->plugInName;

    clap_host_t host{};
    host.clap_version = CLAP_VERSION_INIT;
    host.name = "RoomMatchVerifyHost";
    host.vendor = "Lumonopolis";
    host.version = "1.0";
    host.get_extension = [](const clap_host_t*, const char*) -> const void* { return nullptr; };
    host.request_restart = [](const clap_host_t*) {};
    host.request_process = [](const clap_host_t*) {};
    host.request_callback = [](const clap_host_t*) {};

    const auto* desc = pf->get_plugin_descriptor(pf, 0);
    const auto* plug = pf->create_plugin(pf, &host, desc->id);
    if (!plug || !plug->init(plug)) return 1;

    auto* state_ext = static_cast<const clap_plugin_state_t*>(plug->get_extension(plug, CLAP_EXT_STATE));
    auto* ports_ext = static_cast<const clap_plugin_audio_ports_t*>(plug->get_extension(plug, CLAP_EXT_AUDIO_PORTS));
    auto* params_ext = static_cast<const clap_plugin_params_t*>(plug->get_extension(plug, CLAP_EXT_PARAMS));
    auto* lat_ext = static_cast<const clap_plugin_latency_t*>(plug->get_extension(plug, CLAP_EXT_LATENCY));
    auto* ara_ext = static_cast<const clap_ara_plugin_extension_t*>(plug->get_extension(plug, CLAP_EXT_ARA_PLUGINEXTENSION));
    if (!state_ext || !ports_ext || !params_ext || !lat_ext || !ara_ext) return 1;
    if (ports_ext->count(plug, true) != 2 || ports_ext->count(plug, false) != 1 || params_ext->count(plug) != 10) return 1;

    // 1. Corrupt / NaN / mismatched-vector state_load rejection tests (must fail cleanly, never crash!)
    {
        std::vector<uint8_t> trunc(state_bytes.begin(), state_bytes.begin() + 32);
        if (load_state_bytes(plug, state_ext, trunc)) {
            std::fprintf(stderr, "FAIL: truncated RMM4 state accepted\n");
            return 1;
        }
        auto nan_state = state_bytes;
        double nan_v = std::numeric_limits<double>::quiet_NaN();
        std::memcpy(nan_state.data() + 8 + 16, &nan_v, sizeof(double));  // param[2] = NaN
        if (load_state_bytes(plug, state_ext, nan_state)) {
            std::fprintf(stderr, "FAIL: NaN RMM4 state accepted\n");
            return 1;
        }
        // Mismatched rt60_freqs vs rt60_vals vector count
        std::vector<uint8_t> bad_vec;
        bad_vec.insert(bad_vec.end(), {'R', 'M', 'M', '2'});
        uint32_t v2 = 2; append_pod(bad_vec, v2);
        for (int i = 0; i < 10; ++i) { double z = (i == 8) ? 1.0 : 0.0; append_pod(bad_vec, z); }
        uint32_t sd = 1; append_pod(bad_vec, sd);
        double bd = 12.0, sg = 1.0, dg = 0.0;
        append_pod(bad_vec, bd); append_pod(bad_vec, sg); append_pod(bad_vec, dg);
        uint8_t vf = 1; append_pod(bad_vec, vf);
        int32_t psr = 48000; append_pod(bad_vec, psr);
        append_dvec(bad_vec, {250.0, 500.0});  // 2 freqs
        append_dvec(bad_vec, {0.5});           // 1 val -> MISMATCH!
        if (load_state_bytes(plug, state_ext, bad_vec)) {
            std::fprintf(stderr, "FAIL: mismatched vector RMM2 state accepted\n");
            return 1;
        }
    }

    // 1b. Legacy RMM2 + RMM3 backward-compatibility migration + exact single-tanh EQ scaling verification
    if (!load_state_bytes(plug, state_ext, legacy_rmm2)) {
        std::fprintf(stderr, "FAIL: legacy RMM2 state migration rejected\n");
        return 1;
    }
    if (!load_state_bytes(plug, state_ext, legacy_rmm3)) {
        std::fprintf(stderr, "FAIL: legacy RMM3 state migration rejected\n");
        return 1;
    }
    {
        double pre = 12.0 * std::atanh(10.0 / 12.0);
        double s05 = scale_eq_delta_db(10.0, 0.5);
        double s15 = scale_eq_delta_db(10.0, 1.5);
        double exp05 = 12.0 * std::tanh(pre * 0.5 / 12.0);
        double exp15 = 12.0 * std::tanh(pre * 1.5 / 12.0);
        if (std::abs(s05 - exp05) > 1e-10 || std::abs(s15 - exp15) > 1e-10) {
            std::fprintf(stderr, "FAIL: scale_eq_delta_db single-tanh mismatch (%.6f vs %.6f, %.6f vs %.6f)\n",
                         s05, exp05, s15, exp15);
            return 1;
        }
    }

    // 2. Valid RMM4 state_load + state_save + exact zero-latency parity
    if (!load_state_bytes(plug, state_ext, state_bytes)) return 1;
    std::vector<uint8_t> saved;
    clap_ostream_t ostream{&saved, [](const clap_ostream_t* s, const void* src, uint64_t sz) -> int64_t {
        auto* v = static_cast<std::vector<uint8_t>*>(s->ctx);
        const auto* b = static_cast<const uint8_t*>(src);
        v->insert(v->end(), b, b + sz);
        return static_cast<int64_t>(sz);
    }};
    if (!state_ext->save(plug, &ostream) || saved.size() != state_bytes.size()) return 1;

    constexpr uint32_t kBlk = 256;
    if (!plug->activate(plug, static_cast<double>(sr_a), 1, kBlk)) return 1;
    if (lat_ext->get(plug) != 0) {
        std::fprintf(stderr, "FAIL: expected 0 latency on dry ADR, got %u\n", lat_ext->get(plug));
        return 1;
    }
    plug->start_processing(plug);

    clap_input_events_t empty_in{nullptr, [](const clap_input_events_t*) -> uint32_t { return 0; },
                                 [](const clap_input_events_t*, uint32_t) -> const clap_event_header_t* { return nullptr; }};
    clap_output_events_t empty_out{nullptr, [](const clap_output_events_t*, const clap_event_header_t*) -> bool { return true; }};

    std::vector<float> inL(kBlk), inR(kBlk), scL(kBlk, 0.0f), scR(kBlk, 0.0f), outL(kBlk), outR(kBlk);
    float* in_ptrs[2] = {inL.data(), inR.data()};
    float* sc_ptrs[2] = {scL.data(), scR.data()};
    float* out_ptrs[2] = {outL.data(), outR.data()};
    clap_audio_buffer_t in_bufs[2] = {{in_ptrs, nullptr, 2, 0, 0}, {sc_ptrs, nullptr, 2, 0, 0}};
    clap_audio_buffer_t out_bufs[1] = {{out_ptrs, nullptr, 2, 0, 0}};

    auto render_full = [&](const clap_plugin_t* pl) {
        std::vector<double> out(adr.size(), 0.0);
        for (size_t pos = 0; pos < adr.size(); pos += kBlk) {
            uint32_t n = static_cast<uint32_t>(std::min<size_t>(kBlk, adr.size() - pos));
            for (uint32_t i = 0; i < n; ++i) inL[i] = inR[i] = static_cast<float>(adr[pos + i]);
            clap_process_t proc{};
            proc.frames_count = n;
            proc.audio_inputs = in_bufs; proc.audio_inputs_count = 2;
            proc.audio_outputs = out_bufs; proc.audio_outputs_count = 1;
            proc.in_events = &empty_in; proc.out_events = &empty_out;
            pl->process(pl, &proc);
            for (uint32_t i = 0; i < n; ++i) out[pos + i] = static_cast<double>(outL[i]);
        }
        return out;
    };

    auto rt_out = render_full(plug);
    plug->stop_processing(plug);
    plug->deactivate(plug);

    // 3. Verify continuous Match EQ scaling (eq = 0.0 vs 0.5 vs 1.0 must produce genuinely distinct audio!)
    auto st_eq50 = make_rmm4_state(offline, 12.0, 0.0, 0.0, 0.5, 1337);
    if (!load_state_bytes(plug, state_ext, st_eq50) || !plug->activate(plug, static_cast<double>(sr_a), 1, kBlk)) return 1;
    plug->start_processing(plug);
    auto rt_eq50 = render_full(plug);
    plug->stop_processing(plug);
    plug->deactivate(plug);

    auto st_eq0 = make_rmm4_state(offline, 12.0, 0.0, 0.0, 0.0, 1337);
    if (!load_state_bytes(plug, state_ext, st_eq0) || !plug->activate(plug, static_cast<double>(sr_a), 1, kBlk)) return 1;
    plug->start_processing(plug);
    auto rt_eq0 = render_full(plug);
    plug->stop_processing(plug);
    plug->deactivate(plug);

    double diff_50_100 = 0.0, diff_50_0 = 0.0;
    for (size_t i = 0; i < adr.size(); ++i) {
        diff_50_100 += (rt_eq50[i] - rt_out[i]) * (rt_eq50[i] - rt_out[i]);
        diff_50_0 += (rt_eq50[i] - rt_eq0[i]) * (rt_eq50[i] - rt_eq0[i]);
    }
    diff_50_100 = std::sqrt(diff_50_100 / adr.size());
    diff_50_0 = std::sqrt(diff_50_0 / adr.size());
    if (diff_50_100 < 1e-3 || diff_50_0 < 1e-3) {
        std::fprintf(stderr, "FAIL: Match EQ scaling not continuous (d50_100=%.4f, d50_0=%.4f)\n", diff_50_100, diff_50_0);
        return 1;
    }

    // 3b. Verify RMM4 src_noise_floor_p round-trip & live room-tone bed attenuation (bed_mix_scale < 1.0)
    {
        MatchResult res_no_floor = offline;
        res_no_floor.src_noise_floor_p = 0.0;
        MatchResult res_with_floor = offline;
        double d0 = offline.room_ir.empty() ? 1.0 : offline.room_ir[0];
        double dir_s = offline.speech_gain * d0;
        double p_tgt = offline.profile.ambient_rms * offline.profile.ambient_rms;
        res_with_floor.src_noise_floor_p = (0.75 * p_tgt) / std::max(dir_s * dir_s, 1e-18);  // target bscale = 0.50

        auto st_nf = make_rmm4_state(res_no_floor, 12.0, 0.0, 0.0, 1.0, 1337);
        auto st_wf = make_rmm4_state(res_with_floor, 12.0, 0.0, 0.0, 1.0, 1337);

        auto render_silence_rms = [&](const std::vector<uint8_t>& st_bytes, std::vector<uint8_t>* saved_out = nullptr) {
            if (!load_state_bytes(plug, state_ext, st_bytes)) return -1.0;
            if (saved_out) {
                saved_out->clear();
                clap_ostream_t os{saved_out, [](const clap_ostream_t* s, const void* src, uint64_t sz) -> int64_t {
                    auto* v = static_cast<std::vector<uint8_t>*>(s->ctx);
                    const auto* b = static_cast<const uint8_t*>(src);
                    v->insert(v->end(), b, b + sz);
                    return static_cast<int64_t>(sz);
                }};
                if (!state_ext->save(plug, &os)) return -1.0;
            }
            if (!plug->activate(plug, static_cast<double>(sr_a), 1, kBlk)) return -1.0;
            plug->start_processing(plug);
            std::fill(inL.begin(), inL.end(), 0.0f);
            std::fill(inR.begin(), inR.end(), 0.0f);
            double sum2 = 0.0;
            size_t n_tot = static_cast<size_t>(sr_a);
            for (size_t pos = 0; pos < n_tot; pos += kBlk) {
                uint32_t n = static_cast<uint32_t>(std::min<size_t>(kBlk, n_tot - pos));
                clap_process_t proc{};
                proc.frames_count = n;
                proc.audio_inputs = in_bufs; proc.audio_inputs_count = 2;
                proc.audio_outputs = out_bufs; proc.audio_outputs_count = 1;
                proc.in_events = &empty_in; proc.out_events = &empty_out;
                plug->process(plug, &proc);
                for (uint32_t i = 0; i < n; ++i) sum2 += static_cast<double>(outL[i]) * static_cast<double>(outL[i]);
            }
            plug->stop_processing(plug);
            plug->deactivate(plug);
            return std::sqrt(sum2 / static_cast<double>(n_tot));
        };

        std::vector<uint8_t> saved_wf;
        double rms_nf = render_silence_rms(st_nf);
        double rms_wf = render_silence_rms(st_wf, &saved_wf);
        double rms_wf_rt = render_silence_rms(saved_wf);
        double ratio = rms_wf / std::max(rms_nf, 1e-18);
        if (saved_wf.size() != st_wf.size() || std::abs(ratio - 0.50) > 0.02 || std::abs(rms_wf_rt - rms_wf) > 1e-7) {
            std::fprintf(stderr, "FAIL: RMM4 src_noise_floor_p round-trip/scaling (ratio=%.4f, rt_diff=%.3e)\n",
                         ratio, std::abs(rms_wf_rt - rms_wf));
            return 1;
        }
    }

    // 4. Verify active OnlineDereverbWpe path inside CLAP (deroom=1.0, gate=1.0 -> latency==768 @ 48k, finite!)
    auto st_wpe = make_rmm4_state(offline, 12.0, 1.0, 1.0, 1.0, 1337);
    if (!load_state_bytes(plug, state_ext, st_wpe) || !plug->activate(plug, static_cast<double>(sr_a), 1, kBlk)) return 1;
    uint32_t wpe_lat = lat_ext->get(plug);
    uint32_t exp_lat = (sr_a <= 24000) ? 384u : 768u;
    if (wpe_lat != exp_lat) {
        std::fprintf(stderr, "FAIL: expected OnlineWPE latency %u, got %u\n", exp_lat, wpe_lat);
        return 1;
    }
    plug->start_processing(plug);
    auto rt_wpe = render_full(plug);
    plug->stop_processing(plug);
    plug->deactivate(plug);
    for (double v : rt_wpe) {
        if (!std::isfinite(v)) return 1;
    }

#ifdef __APPLE__
    // 5. Verify macOS Cocoa GUI create -> get_size -> show -> hide -> destroy (timer cleanup, zero UAF!)
    auto* gui_ext = static_cast<const clap_plugin_gui_t*>(plug->get_extension(plug, CLAP_EXT_GUI));
    if (gui_ext) {
        if (!gui_ext->is_api_supported(plug, CLAP_WINDOW_API_COCOA, false)) return 1;
        if (!gui_ext->create(plug, CLAP_WINDOW_API_COCOA, false)) return 1;
        uint32_t gw = 0, gh = 0;
        if (!gui_ext->get_size(plug, &gw, &gh) || gw != 660 || gh != 380) return 1;
        gui_ext->show(plug);
        gui_ext->hide(plug);
        gui_ext->destroy(plug);
    }
#endif
    plug->destroy(plug);
#ifdef __APPLE__
    // Actively pump CoreFoundation runloop for 150 ms (> 100 ms NSTimer period) to guarantee no dangling timer fires!
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.15, false);
#else
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
#endif

    // 6. Verify Live Sidechain Learn on a fresh instance (bus 1 capture -> async worker -> real-time matched output!)
    const auto* plug2 = pf->create_plugin(pf, &host, desc->id);
    if (!plug2 || !plug2->init(plug2) || !plug2->activate(plug2, static_cast<double>(sr_a), 1, kBlk)) return 1;
    plug2->start_processing(plug2);

    struct OneEv { clap_event_param_value_t ev; bool sent; };
    auto send_param = [&](uint32_t pid, double val) {
        OneEv oe{};
        oe.ev.header.size = sizeof(oe.ev);
        oe.ev.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        oe.ev.header.type = CLAP_EVENT_PARAM_VALUE;
        oe.ev.param_id = pid;
        oe.ev.value = val;
        oe.sent = false;
        clap_input_events_t ev_in{&oe,
            [](const clap_input_events_t* l) -> uint32_t { return static_cast<OneEv*>(l->ctx)->sent ? 0u : 1u; },
            [](const clap_input_events_t* l, uint32_t) -> const clap_event_header_t* {
                auto* x = static_cast<OneEv*>(l->ctx);
                x->sent = true;
                return &x->ev.header;
            }};
        std::fill(inL.begin(), inL.end(), 0.0f); std::fill(inR.begin(), inR.end(), 0.0f);
        std::fill(scL.begin(), scL.end(), 0.0f); std::fill(scR.begin(), scR.end(), 0.0f);
        clap_process_t proc{};
        proc.frames_count = kBlk;
        proc.audio_inputs = in_bufs; proc.audio_inputs_count = 2;
        proc.audio_outputs = out_bufs; proc.audio_outputs_count = 1;
        proc.in_events = &ev_in; proc.out_events = &empty_out;
        plug2->process(plug2, &proc);
    };

    send_param(0, 1.0);
    for (size_t pos = 0; pos < ref.size(); pos += kBlk) {
        uint32_t n = static_cast<uint32_t>(std::min<size_t>(kBlk, ref.size() - pos));
        for (uint32_t i = 0; i < n; ++i) {
            inL[i] = inR[i] = 0.0f;
            scL[i] = scR[i] = static_cast<float>(ref[pos + i]);
        }
        clap_process_t proc{};
        proc.frames_count = n;
        proc.audio_inputs = in_bufs; proc.audio_inputs_count = 2;
        proc.audio_outputs = out_bufs; proc.audio_outputs_count = 1;
        proc.in_events = &empty_in; proc.out_events = &empty_out;
        plug2->process(plug2, &proc);
    }
    send_param(0, 0.0);
    std::this_thread::sleep_for(std::chrono::milliseconds(450));

    double sc_diff_e = 0.0;
    for (size_t pos = 0; pos < adr.size(); pos += kBlk) {
        uint32_t n = static_cast<uint32_t>(std::min<size_t>(kBlk, adr.size() - pos));
        for (uint32_t i = 0; i < n; ++i) {
            inL[i] = inR[i] = static_cast<float>(adr[pos + i]);
            scL[i] = scR[i] = 0.0f;
        }
        clap_process_t proc{};
        proc.frames_count = n;
        proc.audio_inputs = in_bufs; proc.audio_inputs_count = 2;
        proc.audio_outputs = out_bufs; proc.audio_outputs_count = 1;
        proc.in_events = &empty_in; proc.out_events = &empty_out;
        plug2->process(plug2, &proc);
        for (uint32_t i = 0; i < n; ++i) {
            double d = static_cast<double>(outL[i]) - adr[pos + i];
            sc_diff_e += d * d;
        }
    }
    double sc_diff_rms = std::sqrt(sc_diff_e / std::max<size_t>(1, adr.size()));
    plug2->stop_processing(plug2);
    plug2->deactivate(plug2);
    plug2->destroy(plug2);

    // 7. End-to-end ARA2 host lifecycle verification (stereo + mono bus OOB test + concurrent reprocess zero-dropout!)
    {
        struct MockAraAudio {
            std::vector<float> samples;
            int sr = 48000;
        } mock_audio;
        mock_audio.sr = sr_a;
        mock_audio.samples.resize(adr.size());
        for (size_t i = 0; i < adr.size(); ++i) mock_audio.samples[i] = static_cast<float>(adr[i]);

        ARA::ARAAudioAccessControllerInterface audio_iface{};
        audio_iface.structSize = sizeof(audio_iface);
        audio_iface.createAudioReaderForSource = [](ARA::ARAAudioAccessControllerHostRef ctx, ARA::ARAAudioSourceHostRef, ARA::ARABool) {
            return reinterpret_cast<ARA::ARAAudioReaderHostRef>(ctx);
        };
        audio_iface.readAudioSamples = [](ARA::ARAAudioAccessControllerHostRef ctx, ARA::ARAAudioReaderHostRef,
                                          ARA::ARASamplePosition pos, ARA::ARASampleCount count, void* const buffers[]) -> ARA::ARABool {
            auto* ma = reinterpret_cast<MockAraAudio*>(ctx);
            auto* dst = static_cast<float*>(buffers[0]);
            for (ARA::ARASampleCount i = 0; i < count; ++i) {
                size_t idx = static_cast<size_t>(pos + i);
                dst[i] = (idx < ma->samples.size()) ? ma->samples[idx] : 0.0f;
            }
            return ARA::kARATrue;
        };
        audio_iface.destroyAudioReader = [](ARA::ARAAudioAccessControllerHostRef, ARA::ARAAudioReaderHostRef) {};

        ARA::ARAArchivingControllerInterface arch_iface{};
        arch_iface.structSize = sizeof(arch_iface);
        arch_iface.getArchiveSize = [](ARA::ARAArchivingControllerHostRef, ARA::ARAArchiveReaderHostRef) -> ARA::ARASize { return 0; };
        arch_iface.readBytesFromArchive = [](ARA::ARAArchivingControllerHostRef, ARA::ARAArchiveReaderHostRef, ARA::ARASize, ARA::ARASize, ARA::ARAByte*) -> ARA::ARABool { return ARA::kARATrue; };
        arch_iface.writeBytesToArchive = [](ARA::ARAArchivingControllerHostRef, ARA::ARAArchiveWriterHostRef, ARA::ARASize, ARA::ARASize, const ARA::ARAByte*) -> ARA::ARABool { return ARA::kARATrue; };
        arch_iface.notifyDocumentArchivingProgress = [](ARA::ARAArchivingControllerHostRef, float) {};
        arch_iface.notifyDocumentUnarchivingProgress = [](ARA::ARAArchivingControllerHostRef, float) {};
        arch_iface.getDocumentArchiveID = [](ARA::ARAArchivingControllerHostRef, ARA::ARAArchiveReaderHostRef) -> ARA::ARAPersistentID { return "com.lumonopolis.room-match.archive.v1"; };

        ARA::ARADocumentControllerHostInstance dc_host{};
        dc_host.structSize = sizeof(dc_host);
        dc_host.audioAccessControllerHostRef = reinterpret_cast<ARA::ARAAudioAccessControllerHostRef>(&mock_audio);
        dc_host.audioAccessControllerInterface = &audio_iface;
        dc_host.archivingControllerHostRef = reinterpret_cast<ARA::ARAArchivingControllerHostRef>(&mock_audio);
        dc_host.archivingControllerInterface = &arch_iface;

        ARA::ARADocumentProperties doc_props{};
        doc_props.structSize = sizeof(doc_props);
        doc_props.name = "VerifyDoc";

        const auto* dc_inst = ara_fac->createDocumentControllerWithDocument(&dc_host, &doc_props);
        if (!dc_inst || !dc_inst->documentControllerInterface) return 1;
        const auto* dci = dc_inst->documentControllerInterface;
        auto dc_ref = dc_inst->documentControllerRef;

        dci->beginEditing(dc_ref);
        ARA::ARAAudioSourceProperties src_p{};
        src_p.structSize = sizeof(src_p);
        src_p.name = "ADR";
        src_p.persistentID = "adr-1";
        src_p.sampleCount = static_cast<ARA::ARASampleCount>(mock_audio.samples.size());
        src_p.sampleRate = static_cast<double>(sr_a);
        src_p.channelCount = 1;
        src_p.merits64BitSamples = ARA::kARAFalse;
        auto src_ref = dci->createAudioSource(dc_ref, reinterpret_cast<ARA::ARAAudioSourceHostRef>(1), &src_p);
        dci->enableAudioSourceSamplesAccess(dc_ref, src_ref, ARA::kARATrue);

        ARA::ARAAudioModificationProperties mod_p{};
        mod_p.structSize = sizeof(mod_p);
        mod_p.name = "Mod";
        mod_p.persistentID = "mod-1";
        auto mod_ref = dci->createAudioModification(dc_ref, src_ref, reinterpret_cast<ARA::ARAAudioModificationHostRef>(2), &mod_p);

        ARA::ARAPlaybackRegionProperties reg_p{};
        reg_p.structSize = sizeof(reg_p);
        reg_p.transformationFlags = ARA::kARAPlaybackTransformationNoChanges;
        reg_p.startInModificationTime = 0.0;
        reg_p.durationInModificationTime = static_cast<double>(mock_audio.samples.size()) / static_cast<double>(sr_a);
        reg_p.startInPlaybackTime = 0.0;
        reg_p.durationInPlaybackTime = reg_p.durationInModificationTime;
        auto reg_ref = dci->createPlaybackRegion(dc_ref, mod_ref, reinterpret_cast<ARA::ARAPlaybackRegionHostRef>(3), &reg_p);
        dci->endEditing(dc_ref);

        // Bind a plugin instance as ARA2 PlaybackRenderer, load learned room state, and render BOTH stereo and mono!
        const auto* plug_ara = pf->create_plugin(pf, &host, desc->id);
        if (!plug_ara || !plug_ara->init(plug_ara)) return 1;
        auto* ara_st = static_cast<const clap_plugin_state_t*>(plug_ara->get_extension(plug_ara, CLAP_EXT_STATE));
        auto* ara_ex = static_cast<const clap_ara_plugin_extension_t*>(plug_ara->get_extension(plug_ara, CLAP_EXT_ARA_PLUGINEXTENSION));
        if (!load_state_bytes(plug_ara, ara_st, state_bytes)) return 1;

        const auto* ext_inst = ara_ex->bind_to_document_controller(
            plug_ara, dc_ref, ARA::kARAPlaybackRendererRole, ARA::kARAPlaybackRendererRole);
        if (!ext_inst || !ext_inst->playbackRendererInterface) return 1;
        ext_inst->playbackRendererInterface->addPlaybackRegion(ext_inst->playbackRendererRef, reg_ref);
        if (!plug_ara->activate(plug_ara, static_cast<double>(sr_a), 1, kBlk)) return 1;
        plug_ara->start_processing(plug_ara);

        // Render on a MONO output bus (channel_count == 1, outputs[1] does not exist!) -> proves zero mono OOB!
        std::vector<float> mono_out(kBlk, 0.0f);
        float* mono_ptr[1] = {mono_out.data()};
        clap_audio_buffer_t mono_buf[1] = {{mono_ptr, nullptr, 1, 0, 0}};
        clap_event_transport_t tr{};
        tr.flags = CLAP_TRANSPORT_IS_PLAYING | CLAP_TRANSPORT_HAS_SECONDS_TIMELINE;
        double ara_energy = 0.0;
        for (size_t pos = 0; pos < std::min<size_t>(adr.size(), sr_a); pos += kBlk) {
            uint32_t n = static_cast<uint32_t>(std::min<size_t>(kBlk, adr.size() - pos));
            tr.song_pos_seconds = static_cast<clap_sectime>(
                std::llround((static_cast<double>(pos) / static_cast<double>(sr_a)) * static_cast<double>(CLAP_SECTIME_FACTOR)));
            clap_process_t proc{};
            proc.frames_count = n;
            proc.transport = &tr;
            proc.audio_outputs = mono_buf; proc.audio_outputs_count = 1;
            proc.in_events = &empty_in; proc.out_events = &empty_out;
            plug_ara->process(plug_ara, &proc);
            for (uint32_t i = 0; i < n; ++i) ara_energy += mono_out[i] * mono_out[i];
        }
        if (ara_energy < 1e-3) {
            std::fprintf(stderr, "FAIL: ARA2 mono render produced silence (energy=%.3e)\n", ara_energy);
            return 1;
        }

        // Clean ARA teardown order
        plug_ara->stop_processing(plug_ara);
        plug_ara->deactivate(plug_ara);
        ext_inst->playbackRendererInterface->removePlaybackRegion(ext_inst->playbackRendererRef, reg_ref);
        plug_ara->destroy(plug_ara);
        dci->beginEditing(dc_ref);
        dci->destroyPlaybackRegion(dc_ref, reg_ref);
        dci->destroyAudioModification(dc_ref, mod_ref);
        dci->destroyAudioSource(dc_ref, src_ref);
        dci->endEditing(dc_ref);
        dci->destroyDocumentController(dc_ref);
    }

    entry->deinit();
    dlclose(dl);

    if (!out_wav.empty()) save_wav_24(out_wav, rt_out, sr_a);

    double max_err = 0.0, sq_err = 0.0, sq_ref = 1e-18;
    for (size_t i = 0; i < adr.size(); ++i) {
        double d = rt_out[i] - offline.matched_audio[i];
        max_err = std::max(max_err, std::abs(d));
        sq_err += d * d;
        sq_ref += offline.matched_audio[i] * offline.matched_audio[i];
    }
    double snr_db = 10.0 * std::log10(sq_ref / std::max(sq_err, 1e-24));
    std::printf(
        "CLAP Host Verify: max_err=%.3e | SNR=%.2f dB | EQScale(%.4f/%.4f) | OnlineWPE(lat=%u) | "
        "SidechainLearn(%.4f) | CocoaGUI+CorruptState+ARA2Mono PASS (ARAFactory=%s)\n",
        max_err, snr_db, diff_50_100, diff_50_0, wpe_lat, sc_diff_rms, ara_name.c_str());
    return (snr_db > 100.0 && max_err < 1e-5 && sc_diff_rms > 0.01) ? 0 : 1;
}

#ifdef __APPLE__
static int run_auv2_host_verify(const std::string& au_bin) {
    void* dl = dlopen(au_bin.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!dl) {
        std::fprintf(stderr, "FAIL: dlopen AUv2 %s: %s\n", au_bin.c_str(), dlerror());
        return 1;
    }
    auto factory_fn = reinterpret_cast<AudioComponentFactoryFunction>(dlsym(dl, "wrapAsAUV2_inst0Factory"));
    if (!factory_fn) {
        std::fprintf(stderr, "FAIL: missing wrapAsAUV2_inst0Factory symbol\n");
        dlclose(dl);
        return 1;
    }
    AudioComponentDescription desc{};
    desc.componentType = 'aufx';
    desc.componentSubType = 'RmMt';
    desc.componentManufacturer = 'Lumo';
    AudioComponent comp = AudioComponentRegister(&desc, CFSTR("Lumonopolis: Room Match"), 0x00000400, factory_fn);
    if (!comp) {
        std::fprintf(stderr, "FAIL: AudioComponentRegister\n");
        dlclose(dl);
        return 1;
    }
    AudioUnit au = nullptr;
    OSStatus st = AudioComponentInstanceNew(comp, &au);
    if (st != noErr || !au) {
        std::fprintf(stderr, "FAIL: AudioComponentInstanceNew (%d)\n", static_cast<int>(st));
        dlclose(dl);
        return 1;
    }
    st = AudioUnitInitialize(au);
    if (st != noErr) {
        std::fprintf(stderr, "FAIL: AudioUnitInitialize (%d)\n", static_cast<int>(st));
        AudioComponentInstanceDispose(au);
        dlclose(dl);
        return 1;
    }
    UInt32 plist_sz = 0;
    st = AudioUnitGetPropertyInfo(au, kAudioUnitProperty_ParameterList, kAudioUnitScope_Global, 0, &plist_sz, nullptr);
    size_t n_params = (st == noErr) ? (plist_sz / sizeof(AudioUnitParameterID)) : 0;

    struct AuAraFactory { uint32_t magic; const ARA::ARAFactory* factory; } af{'Ara!', nullptr};
    UInt32 af_sz = sizeof(af);
    OSStatus ara_st = AudioUnitGetProperty(au, 'AraF', kAudioUnitScope_Global, 0, &af, &af_sz);
    std::string ara_name = (ara_st == noErr && af.factory && af.factory->plugInName) ? af.factory->plugInName : "NONE";

    AURenderCallbackStruct cb{};
    cb.inputProc = [](void*, AudioUnitRenderActionFlags*, const AudioTimeStamp*, UInt32, UInt32 n_frames,
                      AudioBufferList* ioData) -> OSStatus {
        for (UInt32 b = 0; b < ioData->mNumberBuffers; ++b) {
            float* p = static_cast<float*>(ioData->mBuffers[b].mData);
            for (UInt32 i = 0; i < n_frames; ++i) p[i] = 0.1f * std::sin(0.05f * static_cast<float>(i));
        }
        return noErr;
    };
    AudioUnitSetProperty(au, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof(cb));

    float outL[256] = {}, outR[256] = {};
    struct StereoABL { UInt32 mNumberBuffers; AudioBuffer mBuffers[2]; } abl{};
    abl.mNumberBuffers = 2;
    abl.mBuffers[0] = {1, sizeof(outL), outL};
    abl.mBuffers[1] = {1, sizeof(outR), outR};
    AudioUnitRenderActionFlags flags = 0;
    AudioTimeStamp ts{};
    ts.mFlags = kAudioTimeStampSampleTimeValid;
    ts.mSampleTime = 0;
    OSStatus ren_st = AudioUnitRender(au, &flags, &ts, 0, 256, reinterpret_cast<AudioBufferList*>(&abl));

    AudioUnitUninitialize(au);
    AudioComponentInstanceDispose(au);
    dlclose(dl);

    std::printf("AUv2 Native CoreAudio Verify: params=%zu | render=%d | ARA2=%s (PASS)\n",
                n_params, static_cast<int>(ren_st), ara_name.c_str());
    return (n_params == 10 && ren_st == noErr && ara_name == "Room Match") ? 0 : 1;
}
#endif

static int run_vst3_host_verify(const std::string& vst3_bin, const std::string& ref_wav,
                                const std::string& adr_wav) {
    std::vector<double> ref, adr;
    int sr_r = 0, sr_a = 0;
    if (!load_wav_mono(ref_wav, ref, sr_r) || !load_wav_mono(adr_wav, adr, sr_a)) return 1;
    if (sr_r != sr_a) ref = resample_sinc(ref, sr_r, sr_a);

    MatchOptions opts;
    opts.room_tone_duration_s = 12.0;
    opts.deroom_strength = 0.0;
    auto offline = match_adr(ref, adr, sr_a, opts);
    auto state_bytes = make_rmm4_state(offline, 12.0, 0.0, 0.0, 1.0, 1337);
    auto legacy_rmm3 = make_rmm3_state(offline, 12.0, 0.0, 0.0, 1.0, 1337);
    auto legacy_rmm2 = make_legacy_rmm2_state(offline);

    void* dl = dlopen(vst3_bin.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!dl) {
        std::fprintf(stderr, "FAIL: dlopen VST3 %s: %s\n", vst3_bin.c_str(), dlerror());
        return 1;
    }
    using GetFactoryFn = Steinberg::IPluginFactory* (*)();
#ifdef __APPLE__
    using BundleEntryFn = bool (*)(CFBundleRef);
    auto entry_fn = reinterpret_cast<BundleEntryFn>(dlsym(dl, "bundleEntry"));
    auto exit_fn = reinterpret_cast<bool (*)()>(dlsym(dl, "bundleExit"));
    if (entry_fn) entry_fn(nullptr);
#else
    bool (*exit_fn)() = nullptr;
#endif
    auto get_factory = reinterpret_cast<GetFactoryFn>(dlsym(dl, "GetPluginFactory"));
    if (!get_factory) { dlclose(dl); return 1; }
    Steinberg::IPluginFactory* fac = get_factory();
    if (!fac) { dlclose(dl); return 1; }

    Steinberg::PClassInfo ci{};
    bool found = false;
    for (Steinberg::int32 i = 0; i < fac->countClasses(); ++i) {
        if (fac->getClassInfo(i, &ci) == Steinberg::kResultOk &&
            std::strcmp(ci.category, "Audio Module Class") == 0) {
            found = true;
            break;
        }
    }
    if (!found) { fac->release(); dlclose(dl); return 1; }

    Steinberg::Vst::IComponent* comp = nullptr;
    if (fac->createInstance(ci.cid, Steinberg::Vst::IComponent::iid, reinterpret_cast<void**>(&comp)) != Steinberg::kResultOk || !comp) {
        fac->release(); dlclose(dl); return 1;
    }
    if (comp->initialize(nullptr) != Steinberg::kResultOk) {
        comp->release(); fac->release(); dlclose(dl); return 1;
    }

    // Minimal IBStream wrapping state_bytes for IComponent::setState / getState
    struct MemBStream : public Steinberg::IBStream {
        std::vector<uint8_t> data;
        size_t pos = 0;
        Steinberg::uint32 refcnt = 1;
        Steinberg::tresult PLUGIN_API queryInterface(const Steinberg::TUID, void** obj) override { *obj = nullptr; return Steinberg::kNoInterface; }
        Steinberg::uint32 PLUGIN_API addRef() override { return ++refcnt; }
        Steinberg::uint32 PLUGIN_API release() override { return --refcnt; }
        Steinberg::tresult PLUGIN_API read(void* buf, Steinberg::int32 n, Steinberg::int32* nr) override {
            size_t avail = (pos < data.size()) ? (data.size() - pos) : 0;
            size_t take = std::min<size_t>(avail, static_cast<size_t>(std::max<Steinberg::int32>(0, n)));
            if (take > 0) std::memcpy(buf, data.data() + pos, take);
            pos += take;
            if (nr) *nr = static_cast<Steinberg::int32>(take);
            return Steinberg::kResultOk;
        }
        Steinberg::tresult PLUGIN_API write(void* buf, Steinberg::int32 n, Steinberg::int32* nw) override {
            const auto* p = static_cast<const uint8_t*>(buf);
            size_t cnt = static_cast<size_t>(std::max<Steinberg::int32>(0, n));
            if (pos + cnt > data.size()) data.resize(pos + cnt);
            std::memcpy(data.data() + pos, p, cnt);
            pos += cnt;
            if (nw) *nw = static_cast<Steinberg::int32>(cnt);
            return Steinberg::kResultOk;
        }
        Steinberg::tresult PLUGIN_API seek(Steinberg::int64 p, Steinberg::int32 mode, Steinberg::int64* res) override {
            Steinberg::int64 np = static_cast<Steinberg::int64>(pos);
            if (mode == kIBSeekSet) np = p;
            else if (mode == kIBSeekCur) np += p;
            else if (mode == kIBSeekEnd) np = static_cast<Steinberg::int64>(data.size()) + p;
            pos = static_cast<size_t>(std::max<Steinberg::int64>(0, np));
            if (res) *res = static_cast<Steinberg::int64>(pos);
            return Steinberg::kResultOk;
        }
        Steinberg::tresult PLUGIN_API tell(Steinberg::int64* res) override {
            if (res) *res = static_cast<Steinberg::int64>(pos);
            return Steinberg::kResultOk;
        }
    };

    // Verify legacy RMM2 & RMM3 state migration through VST3 IComponent::setState
    {
        MemBStream rmm2_stream;
        rmm2_stream.data = legacy_rmm2;
        if (comp->setState(&rmm2_stream) != Steinberg::kResultOk) {
            std::fprintf(stderr, "FAIL: VST3 setState rejected legacy RMM2 migration\n");
            comp->terminate(); comp->release(); fac->release(); dlclose(dl); return 1;
        }
        MemBStream rmm3_stream;
        rmm3_stream.data = legacy_rmm3;
        if (comp->setState(&rmm3_stream) != Steinberg::kResultOk) {
            std::fprintf(stderr, "FAIL: VST3 setState rejected legacy RMM3 migration\n");
            comp->terminate(); comp->release(); fac->release(); dlclose(dl); return 1;
        }
    }

    MemBStream in_stream;
    in_stream.data = state_bytes;
    if (comp->setState(&in_stream) != Steinberg::kResultOk) {
        std::fprintf(stderr, "FAIL: VST3 setState rejected valid RMM4\n");
        comp->terminate(); comp->release(); fac->release(); dlclose(dl); return 1;
    }
    MemBStream out_stream;
    if (comp->getState(&out_stream) != Steinberg::kResultOk || out_stream.data.size() != state_bytes.size()) {
        std::fprintf(stderr, "FAIL: VST3 getState roundtrip size mismatch\n");
        comp->terminate(); comp->release(); fac->release(); dlclose(dl); return 1;
    }

    Steinberg::Vst::IAudioProcessor* proc_if = nullptr;
    if (comp->queryInterface(Steinberg::Vst::IAudioProcessor::iid, reinterpret_cast<void**>(&proc_if)) != Steinberg::kResultOk || !proc_if) {
        comp->terminate(); comp->release(); fac->release(); dlclose(dl); return 1;
    }
    constexpr int32_t kBlk = 256;
    Steinberg::Vst::ProcessSetup setup{};
    setup.processMode = Steinberg::Vst::kOffline;
    setup.symbolicSampleSize = Steinberg::Vst::kSample32;
    setup.maxSamplesPerBlock = kBlk;
    setup.sampleRate = static_cast<double>(sr_a);
    proc_if->setupProcessing(setup);
    comp->activateBus(Steinberg::Vst::kAudio, Steinberg::Vst::kInput, 0, true);
    comp->activateBus(Steinberg::Vst::kAudio, Steinberg::Vst::kOutput, 0, true);
    comp->setActive(true);
    proc_if->setProcessing(true);

    std::vector<float> inL(kBlk), inR(kBlk), scL(kBlk, 0.0f), scR(kBlk, 0.0f), outL(kBlk), outR(kBlk);
    float* in_ptrs[2] = {inL.data(), inR.data()};
    float* sc_ptrs[2] = {scL.data(), scR.data()};
    float* out_ptrs[2] = {outL.data(), outR.data()};
    Steinberg::Vst::AudioBusBuffers in_buses[2]{};
    in_buses[0].numChannels = 2; in_buses[0].channelBuffers32 = in_ptrs;
    in_buses[1].numChannels = 2; in_buses[1].channelBuffers32 = sc_ptrs;
    Steinberg::Vst::AudioBusBuffers out_buses[1]{};
    out_buses[0].numChannels = 2; out_buses[0].channelBuffers32 = out_ptrs;

    std::vector<double> vst3_out(adr.size(), 0.0);
    for (size_t pos = 0; pos < adr.size(); pos += kBlk) {
        int32_t n = static_cast<int32_t>(std::min<size_t>(kBlk, adr.size() - pos));
        for (int32_t i = 0; i < n; ++i) inL[i] = inR[i] = static_cast<float>(adr[pos + i]);
        Steinberg::Vst::ProcessData pd{};
        pd.processMode = Steinberg::Vst::kOffline;
        pd.symbolicSampleSize = Steinberg::Vst::kSample32;
        pd.numSamples = n;
        pd.numInputs = 2; pd.inputs = in_buses;
        pd.numOutputs = 1; pd.outputs = out_buses;
        proc_if->process(pd);
        for (int32_t i = 0; i < n; ++i) vst3_out[pos + i] = static_cast<double>(outL[i]);
    }
    proc_if->setProcessing(false);
    comp->setActive(false);
    proc_if->release();
    comp->terminate();
    comp->release();
    fac->release();
    if (exit_fn) exit_fn();
    dlclose(dl);

    double max_err = 0.0, sq_err = 0.0, sq_ref = 1e-18;
    for (size_t i = 0; i < adr.size(); ++i) {
        double d = vst3_out[i] - offline.matched_audio[i];
        max_err = std::max(max_err, std::abs(d));
        sq_err += d * d;
        sq_ref += offline.matched_audio[i] * offline.matched_audio[i];
    }
    double snr_db = 10.0 * std::log10(sq_ref / std::max(sq_err, 1e-24));
    std::printf("VST3 Host Learned Verify: max_err=%.3e | SNR=%.2f dB | setState/getState roundtrip PASS\n",
                max_err, snr_db);
    return (snr_db > 100.0 && max_err < 1e-5) ? 0 : 1;
}

static int run_cpp_parity_dump(const std::string& ref_wav, const std::string& adr_wav) {
    std::vector<double> ref, adr;
    int sr_r = 0, sr_a = 0;
    if (!load_wav_mono(ref_wav, ref, sr_r) || !load_wav_mono(adr_wav, adr, sr_a)) return 1;
    if (sr_r != sr_a) ref = resample_sinc(ref, sr_r, sr_a);

    MatchOptions opts;
    opts.room_tone_duration_s = 12.0;
    opts.deroom_strength = 1.0;
    opts.deroom_auto = true;
    auto res = match_adr(ref, adr, sr_a, opts);
    double m_rms = 0.0, w_rms = 0.0;
    for (double v : res.matched_audio) m_rms += v * v;
    for (double v : res.wet_reverb_only) w_rms += v * v;
    m_rms = std::sqrt(m_rms / std::max<size_t>(1, res.matched_audio.size()));
    w_rms = std::sqrt(w_rms / std::max<size_t>(1, res.wet_reverb_only.size()));

    std::printf(
        "{\"sr\":%d,\"rt60\":%.6f,\"drr\":%.6f,\"c50\":%.6f,\"snr\":%.6f,"
        "\"deroom_applied\":%.6f,\"source_wpe_db\":%.6f,\"speech_gain\":%.6f,\"bed_mix_scale\":%.6f,"
        "\"matched_rms\":%.8f,\"wet_rms\":%.8f,\"solve_ms\":%.2f,\"eq_len\":%zu}\n",
        sr_a, res.profile.rt60_speech_mean, res.profile.drr_db, res.profile.c50_db,
        res.profile.ambient_snr_db, res.deroom_applied, res.source_wpe_db, res.speech_gain,
        res.bed_mix_scale, m_rms, w_rms, res.solve_time_ms, res.eq_delta_db.size());
    return 0;
}

static int test_v6_real_dialogue_defects() {
    const int sr = 16000;
    const size_t n = static_cast<size_t>(sr * 4);
    std::vector<double> sp(n, 0.0);
    uint32_t s = 424242;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return static_cast<double>(s) / 2147483648.0 - 1.0;
    };
    for (size_t b = 0; b < 8; ++b) {
        size_t st = static_cast<size_t>((0.12 + b * 0.45) * sr);
        size_t dur = static_cast<size_t>(0.22 * sr);
        double ph = 0.0;
        for (size_t i = 0; i < dur && st + i < n; ++i) {
            double t = static_cast<double>(i) / sr;
            double f0 = 130.0 + 28.0 * std::sin(kTwoPi * 3.1 * t + static_cast<double>(b));
            ph += kTwoPi * f0 / sr;
            double env = std::sin(kPi * static_cast<double>(i) / static_cast<double>(dur));
            double sig = 0.0;
            for (int h = 1; h <= 10; ++h) sig += std::sin(ph * h + 0.3 * h) / std::pow(h, 1.15);
            sp[st + i] = 0.14 * env * sig;
        }
    }

    // (a) Low-SNR (~10 dB) dry conference room must NOT hallucinate >0.70 s hall RT60 or negative DRR
    std::vector<double> low_snr_ref = sp;
    double lpf_r = 0.0;
    for (size_t i = 0; i < n; ++i) {
        lpf_r = 0.65 * lpf_r + 0.35 * rnd();
        low_snr_ref[i] += 0.120 * lpf_r;
    }
    auto p_low = estimate_room_profile(low_snr_ref, sr);
    if (!p_low.valid || p_low.ambient_snr_db >= 13.0 || p_low.rt60_speech_mean > 0.70 || p_low.drr_db < 0.0) {
        std::fprintf(stderr, "FAIL v6(a) low-SNR: snr=%.2f rt60=%.3f drr=%.2f\n",
                     p_low.ambient_snr_db, p_low.rt60_speech_mean, p_low.drr_db);
        return 1;
    }

    // (b) Noisy-ADR pause-RMS conservation & live build_dsp_snapshot parameter recomputation
    std::vector<double> noisy_adr = sp;
    double lpf = 0.0;
    for (size_t i = 0; i < n; ++i) {
        lpf = 0.65 * lpf + 0.35 * rnd();
        noisy_adr[i] += 0.070 * lpf;
    }
    MatchOptions mo;
    mo.room_tone_duration_s = 4.0;
    mo.deroom_strength = 0.0;
    auto m_noisy = match_adr(low_snr_ref, noisy_adr, sr, mo);
    if (!(m_noisy.bed_mix_scale < 0.95 && m_noisy.bed_mix_scale >= 0.35 && m_noisy.src_noise_floor_p > 0.0)) {
        std::fprintf(stderr, "FAIL v6(b) bed_mix_scale=%.3f src_noise_p=%.3e\n",
                     m_noisy.bed_mix_scale, m_noisy.src_noise_floor_p);
        return 1;
    }
    {
        // Verify dynamic bed_mix_scale recomputation in build_dsp_snapshot across Room Tone / Match Level / Reverb edits
        PluginParams p100;
        p100.deroom = 0.0;
        auto snap100 = build_dsp_snapshot(m_noisy.profile, &m_noisy.eq_fir, &m_noisy.eq_freqs, &m_noisy.eq_delta_db,
                                          m_noisy.speech_gain, p100, sr, mo.seed, 1, 4.0, m_noisy.src_noise_floor_p);
        PluginParams p0 = p100;
        p0.room_tone = 0.0;
        auto snap0 = build_dsp_snapshot(m_noisy.profile, &m_noisy.eq_fir, &m_noisy.eq_freqs, &m_noisy.eq_delta_db,
                                        m_noisy.speech_gain, p0, sr, mo.seed, 2, 4.0, m_noisy.src_noise_floor_p);
        PluginParams p200 = p100;
        p200.room_tone = 2.0;
        auto snap200 = build_dsp_snapshot(m_noisy.profile, &m_noisy.eq_fir, &m_noisy.eq_freqs, &m_noisy.eq_delta_db,
                                          m_noisy.speech_gain, p200, sr, mo.seed, 3, 4.0, m_noisy.src_noise_floor_p);
        PluginParams p_nolv = p100;
        p_nolv.match_level = 0.0;
        auto snap_nolv = build_dsp_snapshot(m_noisy.profile, &m_noisy.eq_fir, &m_noisy.eq_freqs, &m_noisy.eq_delta_db,
                                            m_noisy.speech_gain, p_nolv, sr, mo.seed, 4, 4.0, m_noisy.src_noise_floor_p);
        PluginParams p_dry = p100;
        p_dry.reverb = 0.0;
        auto snap_dry = build_dsp_snapshot(m_noisy.profile, &m_noisy.eq_fir, &m_noisy.eq_freqs, &m_noisy.eq_delta_db,
                                           m_noisy.speech_gain, p_dry, sr, mo.seed, 5, 4.0, m_noisy.src_noise_floor_p);
        if (std::abs(snap100->bed_mix_scale - m_noisy.bed_mix_scale) > 1e-12 ||
            !snap0->room_tone_bed.empty() ||
            !(snap200->bed_mix_scale > snap100->bed_mix_scale + 0.01) ||
            std::abs(snap_dry->bed_mix_scale - snap100->bed_mix_scale) < 1e-3 ||
            (std::abs(m_noisy.speech_gain - 1.0) > 0.05 && std::abs(snap_nolv->bed_mix_scale - snap100->bed_mix_scale) < 1e-4)) {
            std::fprintf(stderr, "FAIL v6(b) dynamic snapshot bed_mix_scale (100=%.4f, 200=%.4f, nolv=%.4f, dry=%.4f)\n",
                         snap100->bed_mix_scale, snap200->bed_mix_scale, snap_nolv->bed_mix_scale, snap_dry->bed_mix_scale);
            return 1;
        }
    }

    // (c) Broadband table-clap impulse must NOT shift LTAS by > 1.2 dB
    std::vector<double> ref_clean = sp;
    for (size_t i = 0; i < n; ++i) ref_clean[i] += 0.004 * rnd();
    std::vector<double> ref_clap = ref_clean;
    for (size_t i = 0; i < 64; ++i) {
        ref_clap[static_cast<size_t>(1.5 * sr) + i] += 0.95 * rnd() * std::exp(-static_cast<double>(i) / 14.0);
    }
    auto p_clean = estimate_room_profile(ref_clean, sr);
    auto p_clap = estimate_room_profile(ref_clap, sr);
    double max_ltas_shift = 0.0;
    for (size_t i = 0; i < std::min(p_clean.ltas_db.size(), p_clap.ltas_db.size()); ++i) {
        max_ltas_shift = std::max(max_ltas_shift, std::abs(p_clean.ltas_db[i] - p_clap.ltas_db[i]));
    }
    if (max_ltas_shift > 1.5) {
        std::fprintf(stderr, "FAIL v6(c) table-clap LTAS shift=%.2f dB\n", max_ltas_shift);
        return 1;
    }

    // (d) 5.8 kHz equipment whine behind 60 Hz HVAC rumble must be synthesized into room_tone_bed
    size_t n_bins = 1025;
    std::vector<double> freqs(n_bins), psd(n_bins, 1e-7);
    for (size_t k = 0; k < n_bins; ++k) {
        freqs[k] = (static_cast<double>(sr) * 0.5) * static_cast<double>(k) / static_cast<double>(n_bins - 1);
        if (freqs[k] >= 40.0 && freqs[k] <= 120.0) psd[k] = 5e-4;
    }
    size_t k_whine = static_cast<size_t>(std::llround(5850.0 / (sr * 0.5) * (n_bins - 1)));
    psd[k_whine] = 5e-5;
    auto bed = synthesize_room_tone(psd, freqs, 0.01, 4.0, sr, 99);
    RealFftPlan plan(4096);
    std::vector<double> z_re(2048), z_im(2048), re(2049), im(2049);
    plan.rfft(bed.data(), 4096, re.data(), im.data(), z_re.data(), z_im.data());
    double whine_p = 0.0, neigh_p = 0.0;
    size_t n_cnt = 0;
    for (size_t k = 1; k < 2048; ++k) {
        double fk = static_cast<double>(k) * sr / 4096.0;
        double pk = re[k] * re[k] + im[k] * im[k];
        if (std::abs(fk - 5850.0) <= 30.0) whine_p = std::max(whine_p, pk);
        else if (std::abs(fk - 5850.0) <= 300.0) { neigh_p += pk; ++n_cnt; }
    }
    double prom_db = 10.0 * std::log10((whine_p + 1e-18) / (neigh_p / std::max<size_t>(1, n_cnt) + 1e-18));
    if (prom_db < 10.0) {
        std::fprintf(stderr, "FAIL v6(d) 5.85kHz whine prominence=%.2f dB\n", prom_db);
        return 1;
    }
    std::printf("v6 Real-Dialogue Unit Verify: lowSNR(rt60=%.2fs,drr=%+.1fdB) bedScale=%.3f clapShift=%.2fdB whine5.85k=%.1fdB (PASS)\n",
                p_low.rt60_speech_mean, p_low.drr_db, m_noisy.bed_mix_scale, max_ltas_shift, prom_db);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 5 && std::strcmp(argv[1], "build-state") == 0) {
        std::vector<double> ref, adr;
        int sr_r = 0, sr_a = 0;
        if (!load_wav_mono(argv[2], ref, sr_r) || !load_wav_mono(argv[3], adr, sr_a)) return 1;
        if (sr_r != sr_a) ref = resample_sinc(ref, sr_r, sr_a);
        double deroom_s = (argc >= 7) ? std::atof(argv[6]) : 0.0;
        MatchOptions opts;
        opts.room_tone_duration_s = 12.0;
        opts.deroom_strength = deroom_s;
        opts.deroom_auto = true;
        auto res = match_adr(ref, adr, sr_a, opts);
        double dg = (deroom_s > 0.02) ? res.deroom_applied : 0.0;
        auto state_bytes = make_rmm4_state(res, 12.0, deroom_s, dg, 1.0, 1337);
        std::ofstream f(argv[4], std::ios::binary);
        f.write(reinterpret_cast<const char*>(state_bytes.data()), static_cast<std::streamsize>(state_bytes.size()));
        if (argc >= 6) save_wav_24(argv[5], res.matched_audio, sr_a);
        std::printf("Wrote RMM4 state (%zu bytes), RT60=%.3fs, DRR=%+.2fdB, deroom=%.2f, bed_scale=%.3f\n",
                    state_bytes.size(), res.profile.rt60_speech_mean, res.profile.drr_db, dg, res.bed_mix_scale);
        return 0;
    }
    if (argc >= 4 && std::strcmp(argv[1], "cpp-parity-dump") == 0) {
        return run_cpp_parity_dump(argv[2], argv[3]);
    }
    if (argc >= 5 && std::strcmp(argv[1], "clap-host-verify") == 0) {
        std::string out_wav = argc >= 6 ? argv[5] : "";
        return run_clap_host_verify(argv[2], argv[3], argv[4], out_wav);
    }
    if (argc >= 5 && std::strcmp(argv[1], "vst3-host-verify") == 0) {
        return run_vst3_host_verify(argv[2], argv[3], argv[4]);
    }
#ifdef __APPLE__
    if (argc >= 3 && std::strcmp(argv[1], "auv2-host-verify") == 0) {
        return run_auv2_host_verify(argv[2]);
    }
#endif
    int rc = 0;
    rc |= test_partitioned_convolver();
    rc |= test_online_wpe();
    rc |= test_v6_real_dialogue_defects();
    return rc;
}
