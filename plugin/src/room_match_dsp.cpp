#include "room_match_dsp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>

namespace room_match {

namespace {

constexpr double kOctaveBands[7] = {125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0};
constexpr double kThirdOctaveBands[25] = {
    63.0,   80.0,   100.0,  125.0,  160.0,  200.0,  250.0,  315.0,  400.0,
    500.0,  630.0,  800.0,  1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0,
    4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0};

inline double clamp_d(double v, double lo, double hi) {
    if (!std::isfinite(v)) return lo;
    return v < lo ? lo : (v > hi ? hi : v);
}

std::vector<double> sanitize_audio(const std::vector<double>& x) {
    std::vector<double> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        double v = x[i];
        out[i] = std::isfinite(v) ? clamp_d(v, -1e6, 1e6) : 0.0;
    }
    return out;
}

std::vector<double> make_hann(size_t n) {
    std::vector<double> w(n);
    for (size_t i = 0; i < n; ++i) {
        w[i] = 0.5 - 0.5 * std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(n));
    }
    return w;
}

std::vector<double> rfft_freqs(size_t n_fft, int sr) {
    size_t bins = n_fft / 2 + 1;
    std::vector<double> f(bins);
    double scale = static_cast<double>(sr) / static_cast<double>(n_fft);
    for (size_t k = 0; k < bins; ++k) f[k] = static_cast<double>(k) * scale;
    return f;
}

double percentile_vec(const std::vector<double>& v, double q) {
    if (v.empty()) return 0.0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    double idx = (q / 100.0) * static_cast<double>(s.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(s.size() - 1, lo + 1);
    double f = idx - static_cast<double>(lo);
    return s[lo] * (1.0 - f) + s[hi] * f;
}

double median_vec(const std::vector<double>& v) {
    return percentile_vec(v, 50.0);
}

double percentile_masked(const std::vector<double>& v, const std::vector<uint8_t>& mask, double q) {
    std::vector<double> sub;
    sub.reserve(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        if (mask[i]) sub.push_back(v[i]);
    }
    return percentile_vec(sub.empty() ? v : sub, q);
}

std::vector<uint8_t> non_transient_mask(const double* power, size_t n_f, size_t n_bins,
                                        const std::vector<double>& freqs,
                                        const std::vector<double>& frame_db) {
    double p90 = percentile_vec(frame_db, 90.0);
    double hi_f = freqs.empty() ? 0.0 : std::min(7000.0, freqs.back() * 0.95);
    std::vector<size_t> bm;
    for (size_t k = 0; k < n_bins; ++k) {
        if (freqs[k] >= 300.0 && freqs[k] <= hi_f) bm.push_back(k);
    }
    std::vector<uint8_t> keep(n_f, 1);
    size_t keep_cnt = 0;
    if (!bm.empty()) {
        double inv_m = 1.0 / static_cast<double>(bm.size());
        for (size_t f = 0; f < n_f; ++f) {
            const double* row = power + f * n_bins;
            double log_s = 0.0, lin_s = 0.0;
            for (size_t k : bm) {
                double p = row[k] + 1e-18;
                log_s += std::log(p);
                lin_s += p;
            }
            double sfm = std::exp(log_s * inv_m) / (lin_s * inv_m);
            bool is_clap = (frame_db[f] > p90 + 6.0 && sfm > 0.06) || (frame_db[f] > p90 + 14.0);
            keep[f] = is_clap ? 0 : 1;
            if (!is_clap) ++keep_cnt;
        }
    } else {
        for (size_t f = 0; f < n_f; ++f) {
            bool is_clap = frame_db[f] > p90 + 14.0;
            keep[f] = is_clap ? 0 : 1;
            if (!is_clap) ++keep_cnt;
        }
    }
    if (keep_cnt < 8) std::fill(keep.begin(), keep.end(), 1);
    return keep;
}

std::vector<double> interp1d(const std::vector<double>& x_tgt, const std::vector<double>& xp,
                             const std::vector<double>& fp, double left_val, double right_val) {
    std::vector<double> out(x_tgt.size(), 0.0);
    if (xp.empty() || fp.empty()) return out;
    size_t m = xp.size();
    for (size_t i = 0; i < x_tgt.size(); ++i) {
        double x = x_tgt[i];
        if (x <= xp[0]) {
            out[i] = left_val;
        } else if (x >= xp[m - 1]) {
            out[i] = right_val;
        } else {
            size_t lo = 0, hi = m - 1;
            while (hi - lo > 1) {
                size_t mid = (lo + hi) >> 1;
                if (xp[mid] <= x) lo = mid;
                else hi = mid;
            }
            double t = (x - xp[lo]) / std::max(xp[hi] - xp[lo], 1e-18);
            out[i] = fp[lo] * (1.0 - t) + fp[hi] * t;
        }
    }
    return out;
}

struct StftComplex {
    std::vector<double> re;
    std::vector<double> im;
    size_t n_frames = 0;
    size_t n_bins = 0;
};

struct StftPower {
    std::vector<double> power;
    size_t n_frames = 0;
    size_t n_bins = 0;
};

StftComplex stft_complex(const std::vector<double>& audio, size_t n_fft, size_t hop,
                         const std::vector<double>* custom_win = nullptr) {
    std::vector<double> padded;
    const double* x = audio.data();
    size_t x_len = audio.size();
    if (x_len < n_fft) {
        padded.assign(n_fft, 0.0);
        std::copy(audio.begin(), audio.end(), padded.begin());
        x = padded.data();
        x_len = n_fft;
    }
    size_t n_frames = 1 + (x_len - n_fft) / hop;
    size_t n_bins = n_fft / 2 + 1;
    std::vector<double> hann;
    const double* win = custom_win ? custom_win->data() : (hann = make_hann(n_fft), hann.data());

    RealFftPlan plan(n_fft);
    StftComplex out;
    out.n_frames = n_frames;
    out.n_bins = n_bins;
    out.re.resize(n_frames * n_bins);
    out.im.resize(n_frames * n_bins);

    std::vector<double> frame(n_fft), z_re(n_fft / 2), z_im(n_fft / 2);
    for (size_t f = 0; f < n_frames; ++f) {
        size_t s = f * hop;
        for (size_t i = 0; i < n_fft; ++i) frame[i] = x[s + i] * win[i];
        plan.rfft(frame.data(), n_fft, &out.re[f * n_bins], &out.im[f * n_bins],
                  z_re.data(), z_im.data());
    }
    return out;
}

StftPower stft_power(const std::vector<double>& audio, size_t n_fft, size_t hop) {
    auto win = make_hann(n_fft);
    double w_norm = 0.0;
    for (double v : win) w_norm += v * v;
    double inv_w = 1.0 / std::max(w_norm, 1e-12);
    auto sp = stft_complex(audio, n_fft, hop, &win);
    StftPower out;
    out.n_frames = sp.n_frames;
    out.n_bins = sp.n_bins;
    out.power.resize(sp.re.size());
    for (size_t i = 0; i < sp.re.size(); ++i) {
        out.power[i] = (sp.re[i] * sp.re[i] + sp.im[i] * sp.im[i]) * inv_w;
    }
    return out;
}

void solve_hermitian_cholesky(const double* r_re, const double* r_im,
                              const double* b_re, const double* b_im,
                              size_t m, double* out_re, double* out_im) {
    std::vector<double> l_re(m * m, 0.0), l_im(m * m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double sr = r_re[i * m + j];
            double si = r_im[i * m + j];
            for (size_t k = 0; k < j; ++k) {
                double ar = l_re[i * m + k], ai = l_im[i * m + k];
                double cr = l_re[j * m + k], ci = -l_im[j * m + k];
                sr -= ar * cr - ai * ci;
                si -= ar * ci + ai * cr;
            }
            if (i == j) {
                l_re[i * m + i] = std::sqrt(std::max(sr, 1e-18));
                l_im[i * m + i] = 0.0;
            } else {
                double diag = l_re[j * m + j];
                l_re[i * m + j] = sr / diag;
                l_im[i * m + j] = si / diag;
            }
        }
    }
    std::vector<double> y_re(m, 0.0), y_im(m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        double sr = b_re[i], si = b_im[i];
        for (size_t k = 0; k < i; ++k) {
            double ar = l_re[i * m + k], ai = l_im[i * m + k];
            sr -= ar * y_re[k] - ai * y_im[k];
            si -= ar * y_im[k] + ai * y_re[k];
        }
        double diag = l_re[i * m + i];
        y_re[i] = sr / diag;
        y_im[i] = si / diag;
    }
    for (size_t ii = m; ii > 0; --ii) {
        size_t i = ii - 1;
        double sr = y_re[i], si = y_im[i];
        for (size_t k = i + 1; k < m; ++k) {
            double ar = l_re[k * m + i], ai = -l_im[k * m + i];
            sr -= ar * out_re[k] - ai * out_im[k];
            si -= ar * out_im[k] + ai * out_re[k];
        }
        double diag = l_re[i * m + i];
        out_re[i] = sr / diag;
        out_im[i] = si / diag;
    }
}

struct Mulberry32 {
    uint32_t s;
    bool has_spare = false;
    double spare = 0.0;
    explicit Mulberry32(uint32_t seed) : s(seed) {}
    double uniform() {
        s += 0x6d2b79f5u;
        uint32_t t = (s ^ (s >> 15)) * (1u | s);
        t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
        return static_cast<double>(t ^ (t >> 14)) / 4294967296.0;
    }
    double gaussian() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u = 0.0;
        while (u < 1e-12) u = uniform();
        double v = uniform();
        double r = std::sqrt(-2.0 * std::log(u));
        double th = kTwoPi * v;
        spare = r * std::sin(th);
        has_spare = true;
        return r * std::cos(th);
    }
};

std::pair<double, double> nakatani_wpe_features(const std::vector<double>& x16, int sr16,
                                                double delay_ms, double span_ms, int iters,
                                                const StftComplex* pre_y = nullptr) {
    const size_t n_fft = 512, hop = 128;
    double hop_ms = 1000.0 * static_cast<double>(hop) / static_cast<double>(sr16);
    size_t delay = std::max<size_t>(2, static_cast<size_t>(std::llround(delay_ms / hop_ms)));
    size_t taps = std::max<size_t>(8, std::min<size_t>(24, static_cast<size_t>(std::llround(span_ms / hop_ms))));

    StftComplex owned_y;
    const StftComplex& Y = pre_y ? *pre_y : (owned_y = stft_complex(x16, n_fft, hop), owned_y);
    size_t n_f = Y.n_frames;
    size_t n_bins = Y.n_bins;
    size_t start_t = delay + taps;
    if (n_f <= start_t + 16) return {18.0, 0.65};

    auto freqs = rfft_freqs(n_fft, sr16);
    std::vector<double> P(n_f * n_bins);
    std::vector<double> fe(n_f, 0.0);
    for (size_t f = 0; f < n_f; ++f) {
        double s = 0.0;
        for (size_t k = 0; k < n_bins; ++k) {
            double rr = Y.re[f * n_bins + k], ii = Y.im[f * n_bins + k];
            double p = rr * rr + ii * ii;
            P[f * n_bins + k] = p;
            s += p;
        }
        fe[f] = s;
    }

    std::vector<size_t> order(n_f);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fe[a] < fe[b]; });
    size_t k_low = std::max<size_t>(2, static_cast<size_t>(std::llround(0.02 * static_cast<double>(n_f))));
    std::vector<double> amb_p(n_bins, 0.0);
    for (size_t i = 0; i < k_low; ++i) {
        size_t row = order[i] * n_bins;
        for (size_t k = 0; k < n_bins; ++k) amb_p[k] += P[row + k] / static_cast<double>(k_low);
    }

    std::vector<double> fe_db(n_f);
    for (size_t f = 0; f < n_f; ++f) fe_db[f] = 10.0 * std::log10(fe[f] + 1e-18);
    double amb_sum = 1e-18;
    for (double v : amb_p) amb_sum += v;
    double n_db = 10.0 * std::log10(amb_sum);
    auto keep_w = non_transient_mask(P.data(), n_f, n_bins, freqs, fe_db);
    double act_th = std::max(percentile_masked(fe_db, keep_w, 95.0) - 16.0, n_db + 5.0);

    size_t n_t = n_f - start_t;
    std::vector<size_t> act_idx;
    act_idx.reserve(n_t);
    for (size_t t = 0; t < n_t; ++t) {
        if (fe_db[start_t + t] >= act_th && keep_w[start_t + t]) act_idx.push_back(t);
    }
    size_t n_act = act_idx.size();
    if (n_act < 8) return {18.0, 0.65};

    double ex_tot = 0.0, er_tot = 0.0;
    std::vector<double> tap_e(taps, 0.0);

    std::vector<double> y_re(n_f), y_im(n_f);
    std::vector<double> yt_re(n_act), yt_im(n_act), inv_lam(n_act);
    std::vector<double> yl_re(taps * n_act), yl_im(taps * n_act);
    std::vector<double> aw_re(n_act), aw_im(n_act);
    std::vector<double> r_re(taps * taps), r_im(taps * taps);
    std::vector<double> b_re(taps), b_im(taps), g_re(taps), g_im(taps);
    std::vector<double> rh_re(n_act), rh_im(n_act);

    for (size_t fi = 0; fi < n_bins; ++fi) {
        if (freqs[fi] < 250.0 || freqs[fi] > 4000.0) continue;
        double mean_act_p = 0.0;
        for (size_t a = 0; a < n_act; ++a) mean_act_p += P[(start_t + act_idx[a]) * n_bins + fi];
        mean_act_p /= static_cast<double>(n_act);
        if (mean_act_p < amb_p[fi] * 3.0) continue;

        for (size_t f = 0; f < n_f; ++f) {
            y_re[f] = Y.re[f * n_bins + fi];
            y_im[f] = Y.im[f * n_bins + fi];
        }
        double lam_init = amb_p[fi] * 1.5 + 1e-12;
        double lam_iter = amb_p[fi] * 1.2 + 1e-12;
        for (size_t a = 0; a < n_act; ++a) {
            size_t f_idx = start_t + act_idx[a];
            yt_re[a] = y_re[f_idx];
            yt_im[a] = y_im[f_idx];
            inv_lam[a] = 1.0 / std::max(yt_re[a] * yt_re[a] + yt_im[a] * yt_im[a], lam_init);
        }
        for (size_t l = 0; l < taps; ++l) {
            size_t shift = start_t - delay - l;
            for (size_t a = 0; a < n_act; ++a) {
                yl_re[l * n_act + a] = y_re[shift + act_idx[a]];
                yl_im[l * n_act + a] = y_im[shift + act_idx[a]];
            }
        }

        for (int it = 0; it < iters; ++it) {
            for (size_t l1 = 0; l1 < taps; ++l1) {
                const double* y1r = &yl_re[l1 * n_act];
                const double* y1i = &yl_im[l1 * n_act];
                double br = 0.0, bi = 0.0, diag = 0.0;
                for (size_t a = 0; a < n_act; ++a) {
                    double w = inv_lam[a];
                    double ar = y1r[a] * w, ai = -y1i[a] * w;
                    aw_re[a] = ar;
                    aw_im[a] = ai;
                    diag += (y1r[a] * y1r[a] + y1i[a] * y1i[a]) * w;
                    br += ar * yt_re[a] - ai * yt_im[a];
                    bi += ar * yt_im[a] + ai * yt_re[a];
                }
                b_re[l1] = br;
                b_im[l1] = bi;
                r_re[l1 * taps + l1] = diag;
                r_im[l1 * taps + l1] = 0.0;
                for (size_t l2 = l1 + 1; l2 < taps; ++l2) {
                    const double* y2r = &yl_re[l2 * n_act];
                    const double* y2i = &yl_im[l2 * n_act];
                    double sr = 0.0, si = 0.0;
                    for (size_t a = 0; a < n_act; ++a) {
                        sr += aw_re[a] * y2r[a] - aw_im[a] * y2i[a];
                        si += aw_re[a] * y2i[a] + aw_im[a] * y2r[a];
                    }
                    r_re[l1 * taps + l2] = sr;
                    r_im[l1 * taps + l2] = si;
                    r_re[l2 * taps + l1] = sr;
                    r_im[l2 * taps + l1] = -si;
                }
            }
            double tr = 0.0;
            for (size_t l = 0; l < taps; ++l) tr += r_re[l * taps + l];
            double reg = 0.04 * (tr / static_cast<double>(taps)) + 1e-12;
            for (size_t l = 0; l < taps; ++l) r_re[l * taps + l] += reg;

            solve_hermitian_cholesky(r_re.data(), r_im.data(), b_re.data(), b_im.data(),
                                     taps, g_re.data(), g_im.data());

            std::fill(rh_re.begin(), rh_re.end(), 0.0);
            std::fill(rh_im.begin(), rh_im.end(), 0.0);
            for (size_t l = 0; l < taps; ++l) {
                double gr = g_re[l], gi = g_im[l];
                const double* yr = &yl_re[l * n_act];
                const double* yi = &yl_im[l * n_act];
                for (size_t a = 0; a < n_act; ++a) {
                    rh_re[a] += yr[a] * gr - yi[a] * gi;
                    rh_im[a] += yr[a] * gi + yi[a] * gr;
                }
            }
            if (it + 1 < iters) {
                for (size_t a = 0; a < n_act; ++a) {
                    double xr = yt_re[a] - rh_re[a], xi = yt_im[a] - rh_im[a];
                    inv_lam[a] = 1.0 / std::max(xr * xr + xi * xi, lam_iter);
                }
            }
        }

        double px = 0.0, pr_raw = 0.0;
        for (size_t a = 0; a < n_act; ++a) {
            double xr = yt_re[a] - rh_re[a], xi = yt_im[a] - rh_im[a];
            px += std::max(xr * xr + xi * xi - amb_p[fi], 0.0);
            pr_raw += rh_re[a] * rh_re[a] + rh_im[a] * rh_im[a];
        }
        double noise_bias = std::min(
            0.45 * pr_raw,
            amb_p[fi] * static_cast<double>(taps) * 0.8 +
                (static_cast<double>(taps) / static_cast<double>(n_act)) * px * 0.12);
        double pr = std::max(0.0, pr_raw - noise_bias);
        ex_tot += px;
        er_tot += pr;
        for (size_t l = 0; l < taps; ++l) {
            double gp = g_re[l] * g_re[l] + g_im[l] * g_im[l];
            double s = 0.0;
            const double* yr = &yl_re[l * n_act];
            const double* yi = &yl_im[l * n_act];
            for (size_t a = 0; a < n_act; ++a) s += (yr[a] * yr[a] + yi[a] * yi[a]) * gp;
            tap_e[l] += s;
        }
    }

    double wpe_db = 10.0 * std::log10((ex_tot + 1e-12) / (er_tot + 1e-12));
    size_t n_fit = std::min<size_t>(14, taps);
    double hop_s = static_cast<double>(hop) / static_cast<double>(sr16);
    double t_m = 0.0, y_m = 0.0;
    std::vector<double> t_arr(n_fit), y_arr(n_fit);
    for (size_t l = 0; l < n_fit; ++l) {
        t_arr[l] = static_cast<double>(l) * hop_s;
        y_arr[l] = 10.0 * std::log10(tap_e[l] + 1e-18);
        t_m += t_arr[l];
        y_m += y_arr[l];
    }
    t_m /= static_cast<double>(n_fit);
    y_m /= static_cast<double>(n_fit);
    double num = 0.0, den = 0.0;
    for (size_t l = 0; l < n_fit; ++l) {
        double dt = t_arr[l] - t_m;
        num += dt * (y_arr[l] - y_m);
        den += dt * dt;
    }
    double slope = den > 1e-12 ? num / den : -60.0;
    double rt_wpe = clamp_d(-60.0 / std::min(slope, -12.0), 0.10, 4.0);
    return {wpe_db, rt_wpe};
}

void fit_subband_post_offset_rt60(const std::vector<double>& bp, double noise_floor, double hop_s,
                                  std::vector<double>& rts, std::vector<double>& wts) {
    rts.clear();
    wts.clear();
    size_t n = bp.size();
    if (n < 24) return;
    constexpr double kern[5] = {0.1, 0.2, 0.4, 0.2, 0.1};
    std::vector<double> e_db(n), p_db(n);
    double n_db = 10.0 * std::log10(noise_floor + 1e-18);
    for (size_t i = 0; i < n; ++i) {
        double e = 0.0;
        for (int d = -2; d <= 2; ++d) {
            size_t j = (i + d < n) ? (i + d) : (d < 0 ? 0 : n - 1);
            e += bp[j] * kern[d + 2];
        }
        e_db[i] = 10.0 * std::log10(e + 1e-18);
        p_db[i] = 10.0 * std::log10(std::max(e - 1.00 * noise_floor, 0.02 * e + 1e-18));
    }
    double pk_th = std::max(n_db + 13.0, percentile_vec(e_db, 96.0) - 18.0);
    size_t skip_f = std::max<size_t>(4, static_cast<size_t>(std::llround(0.032 / hop_s)));

    size_t i = 3;
    while (i + 16 < n) {
        double local_max = e_db[i];
        for (size_t k = i - 3; k <= i + 3; ++k) local_max = std::max(local_max, e_db[k]);
        if (e_db[i] >= pk_th && e_db[i] >= local_max - 0.1) {
            size_t j = i + 1;
            double mn = p_db[i];
            while (j < n) {
                if (e_db[j] < n_db + 6.5) break;
                if (p_db[j] < mn) {
                    mn = p_db[j];
                } else if (p_db[j] > mn + 2.4) {
                    while (j > i + 1 && p_db[j - 1] > mn + 0.5) --j;
                    break;
                }
                if (static_cast<double>(j - i) * hop_s > 1.8) break;
                ++j;
            }
            size_t s0 = i + skip_f;
            while (s0 + 6 < j && p_db[s0] > p_db[i] - 5.0) ++s0;
            if (j > s0 && (j - s0) >= 7 && (p_db[s0] - p_db[j - 1]) >= 4.5) {
                size_t m = j - s0;
                double tm = 0.0, ym = 0.0;
                for (size_t k = 0; k < m; ++k) {
                    tm += static_cast<double>(k) * hop_s;
                    ym += p_db[s0 + k];
                }
                tm /= static_cast<double>(m);
                ym /= static_cast<double>(m);
                double num = 0.0, den = 0.0, sst = 0.0;
                for (size_t k = 0; k < m; ++k) {
                    double dt = static_cast<double>(k) * hop_s - tm;
                    double dy = p_db[s0 + k] - ym;
                    num += dt * dy;
                    den += dt * dt;
                    sst += dy * dy;
                }
                if (den > 1e-10) {
                    double sl = num / den;
                    if (sl < -12.0) {
                        double sse = 0.0;
                        for (size_t k = 0; k < m; ++k) {
                            double dt = static_cast<double>(k) * hop_s - tm;
                            double err = p_db[s0 + k] - (ym + sl * dt);
                            sse += err * err;
                        }
                        double r2 = 1.0 - sse / (sst + 1e-8);
                        if (r2 > 0.66) {
                            double rt_v = clamp_d(-60.0 / sl, 0.08, 2.8);
                            double dur_s = static_cast<double>(m) * hop_s;
                            rts.push_back(rt_v);
                            wts.push_back(std::pow(dur_s, 1.6) * r2 * (p_db[s0] - p_db[j - 1]));
                        }
                    }
                }
            }
            i = std::max(i + 5, j);
        } else {
            ++i;
        }
    }
}

double weighted_quantile(const std::vector<double>& v, const std::vector<double>& w, double q) {
    std::vector<size_t> idx(v.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return v[a] < v[b]; });
    double tot = 0.0;
    for (double x : w) tot += x;
    tot = std::max(tot, 1e-12);
    double cum = 0.0;
    for (size_t k : idx) {
        cum += w[k] / tot;
        if (cum >= q) return v[k];
    }
    return v[idx.back()];
}

struct MtfFeatures {
    double env_cv = 1.5;
    double log_std = 6.0;
    double rt_ml64 = 0.42;
    double rt_ml120 = 0.42;
    double rt_ml224 = 0.42;
};

MtfFeatures mtf_and_ml_decay(const StftComplex& Y, int sr16, double fallback_rt) {
    const size_t n_fft = 512, hop = 128;
    auto win = make_hann(n_fft);
    double w_norm = 0.0;
    for (double v : win) w_norm += v * v;
    double inv_w = 1.0 / std::max(w_norm, 1e-12);

    size_t n_f = Y.n_frames, n_bins = Y.n_bins;
    std::vector<double> P(n_f * n_bins);
    std::vector<double> fe(n_f, 0.0), fe_db(n_f, 0.0);
    for (size_t f = 0; f < n_f; ++f) {
        double s = 1e-18;
        for (size_t k = 0; k < n_bins; ++k) {
            double rr = Y.re[f * n_bins + k], ii = Y.im[f * n_bins + k];
            double p = (rr * rr + ii * ii) * inv_w;
            P[f * n_bins + k] = p;
            s += p;
        }
        fe[f] = s;
        fe_db[f] = 10.0 * std::log10(s);
    }

    auto freqs = rfft_freqs(n_fft, sr16);
    auto keep_m = non_transient_mask(P.data(), n_f, n_bins, freqs, fe_db);
    double p95 = percentile_masked(fe_db, keep_m, 95.0);
    std::vector<size_t> act20;
    for (size_t f = 0; f < n_f; ++f) if (fe_db[f] >= p95 - 20.0 && keep_m[f]) act20.push_back(f);
    bool use_act20 = act20.size() > 16;

    std::vector<size_t> nz;
    for (size_t f = 0; f < n_f; ++f) if (fe_db[f] >= p95 - 28.0 && keep_m[f]) nz.push_back(f);
    size_t i0 = nz.size() > 16 ? nz.front() : 0;
    size_t i1 = nz.size() > 16 ? nz.back() + 1 : n_f;
    size_t n_s = i1 - i0;

    std::vector<size_t> order(n_f);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fe[a] < fe[b]; });
    size_t k2 = std::max<size_t>(2, static_cast<size_t>(std::llround(0.02 * static_cast<double>(n_f))));
    std::vector<double> amb_p(n_bins, 0.0);
    for (size_t i = 0; i < k2; ++i) {
        size_t row = order[i] * n_bins;
        for (size_t k = 0; k < n_bins; ++k) amb_p[k] += P[row + k] / static_cast<double>(k2);
    }

    constexpr double bands[4][2] = {{250.0, 600.0}, {600.0, 1300.0}, {1300.0, 2600.0}, {2600.0, 4200.0}};
    constexpr double kern[4] = {0.2, 0.3, 0.3, 0.2};
    std::vector<double> env_cvs, log_stds, ml64, ml120, ml224;

    for (const auto& b : bands) {
        std::vector<size_t> bm;
        for (size_t k = 0; k < n_bins; ++k) if (freqs[k] >= b[0] && freqs[k] <= b[1]) bm.push_back(k);
        if (bm.empty()) continue;

        double I_amb = 0.0;
        for (size_t k : bm) I_amb += amb_p[k];

        size_t n_ls = use_act20 ? act20.size() : n_f;
        std::vector<double> ls_vals(n_ls);
        double ls_mean = 0.0;
        for (size_t idx = 0; idx < n_ls; ++idx) {
            size_t f = use_act20 ? act20[idx] : idx;
            double s = 0.0;
            size_t row = f * n_bins;
            for (size_t k : bm) s += P[row + k];
            double s_clean = std::max(s - 0.50 * I_amb, 0.20 * s + 1e-18);
            ls_vals[idx] = 10.0 * std::log10(s_clean);
            ls_mean += ls_vals[idx];
        }
        ls_mean /= static_cast<double>(std::max<size_t>(n_ls, 1));
        double ls_var = 0.0;
        for (double v : ls_vals) ls_var += (v - ls_mean) * (v - ls_mean);
        log_stds.push_back(std::sqrt(ls_var / static_cast<double>(std::max<size_t>(n_ls, 1))));

        if (n_s < 40) continue;
        std::vector<double> I_b(n_s, 0.0);
        double sum_I = 0.0;
        for (size_t t = 0; t < n_s; ++t) {
            double s = 0.0;
            size_t row = (i0 + t) * n_bins;
            for (size_t k : bm) s += P[row + k];
            I_b[t] = s;
            sum_I += s;
        }
        double mean_I = sum_I / static_cast<double>(n_s) + 1e-18;
        if (mean_I < I_amb * 3.0) continue;
        double var_n = 0.0;
        for (size_t t = 0; t < n_s; ++t) {
            double d = I_b[t] / mean_I - 1.0;
            var_n += d * d;
        }
        env_cvs.push_back(std::sqrt(var_n / static_cast<double>(n_s)));

        std::vector<double> I_db_raw(n_s), I_db(n_s);
        for (size_t t = 0; t < n_s; ++t) {
            double sm = 0.0;
            for (int j = 0; j < 4; ++j) {
                int idx = static_cast<int>(t) + j - 2;
                if (idx < 0) idx = 0;
                if (idx >= static_cast<int>(n_s)) idx = static_cast<int>(n_s) - 1;
                sm += I_b[static_cast<size_t>(idx)] * kern[3 - j];
            }
            I_db_raw[t] = 10.0 * std::log10(sm + 1e-18);
            I_db[t] = 10.0 * std::log10(std::max(sm - 0.90 * I_amb, 0.02 * sm + 1e-18));
        }
        double n_b_db = 10.0 * std::log10(I_amb + 1e-18);
        double pk_b = percentile_vec(I_db_raw, 92.0);

        struct ScaleSpec { size_t step; size_t sub; std::vector<double>* out; };
        ScaleSpec specs[3] = {{8, 2, &ml64}, {15, 3, &ml120}, {28, 4, &ml224}};
        for (const auto& sp : specs) {
            if (n_s <= sp.step + 4) continue;
            size_t m = n_s - sp.step;
            std::vector<double> rts;
            double dt_s = static_cast<double>(sp.step * hop) / static_cast<double>(sr16);
            for (size_t t = 0; t < m; ++t) {
                double diff = I_db[t + sp.step] - I_db[t];
                if (!(I_db_raw[t] >= pk_b - 22.0 && I_db_raw[t + sp.step] >= n_b_db + 4.5 && diff < -2.0)) continue;
                bool mono = true;
                for (size_t k = 0; k < sp.step; k += sp.sub) {
                    size_t kend = std::min(sp.step, k + sp.sub);
                    if (I_db[t + kend] - I_db[t + k] >= 1.8) {
                        mono = false;
                        break;
                    }
                }
                if (mono) {
                    double sl = diff / dt_s;
                    rts.push_back(clamp_d(-60.0 / std::min(sl, -8.0), 0.10, 4.5));
                }
            }
            if (rts.size() >= 3) sp.out->push_back(percentile_vec(rts, 80.0));
        }
    }

    MtfFeatures out;
    out.env_cv = env_cvs.empty() ? 1.5 : std::accumulate(env_cvs.begin(), env_cvs.end(), 0.0) / static_cast<double>(env_cvs.size());
    out.log_std = log_stds.empty() ? 6.0 : std::accumulate(log_stds.begin(), log_stds.end(), 0.0) / static_cast<double>(log_stds.size());
    out.rt_ml120 = ml120.empty() ? fallback_rt : median_vec(ml120);
    out.rt_ml64 = ml64.empty() ? out.rt_ml120 : median_vec(ml64);
    out.rt_ml224 = ml224.empty() ? out.rt_ml120 : median_vec(ml224);
    return out;
}

struct CepstrumFeatures {
    double c4_14_db = 20.0;
    double c14_db = 20.0;
    double c32_db = 20.0;
    double c64_db = 20.0;
    double rip_hi_db = 0.0;
    double rip_u_db = 0.0;
    std::vector<double> early_hom_16k;
    std::vector<EarlyTap> early_taps;
    std::vector<double> modal_freqs;
    std::vector<double> modal_db;
};

std::vector<double> box_smooth_edge(const std::vector<double>& x, size_t wb) {
    size_t n = x.size();
    size_t half = wb / 2;
    std::vector<double> out(n, 0.0);
    double inv_w = 1.0 / static_cast<double>(wb);
    for (size_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (size_t j = 0; j < wb; ++j) {
            int idx = static_cast<int>(i) + static_cast<int>(j) - static_cast<int>(half);
            if (idx < 0) idx = 0;
            if (idx >= static_cast<int>(n)) idx = static_cast<int>(n) - 1;
            s += x[static_cast<size_t>(idx)];
        }
        out[i] = s * inv_w;
    }
    return out;
}

CepstrumFeatures cepstrum_and_ripple_4096(const std::vector<double>& x16, int sr16) {
    const size_t n_fft = 4096, hop = 1024;
    auto P = stft_power(x16, n_fft, hop);
    auto freqs = rfft_freqs(n_fft, sr16);
    size_t n_f = P.n_frames, n_bins = P.n_bins;

    std::vector<double> fe(n_f, 0.0), fe_db(n_f, 0.0);
    for (size_t f = 0; f < n_f; ++f) {
        double s = 0.0;
        for (size_t k = 0; k < n_bins; ++k) s += P.power[f * n_bins + k];
        fe[f] = s;
        fe_db[f] = 10.0 * std::log10(s + 1e-18);
    }
    std::vector<size_t> order(n_f);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fe[a] < fe[b]; });
    size_t k4 = std::max<size_t>(2, static_cast<size_t>(std::llround(0.04 * static_cast<double>(n_f))));
    std::vector<double> amb_p(n_bins, 0.0);
    for (size_t i = 0; i < k4; ++i) {
        size_t row = order[i] * n_bins;
        for (size_t k = 0; k < n_bins; ++k) amb_p[k] += P.power[row + k] / static_cast<double>(k4);
    }

    auto keep_c = non_transient_mask(P.power.data(), n_f, n_bins, freqs, fe_db);
    double act_th = percentile_masked(fe_db, keep_c, 95.0) - 16.0;
    std::vector<size_t> act_f;
    for (size_t f = 0; f < n_f; ++f) if (fe_db[f] >= act_th && keep_c[f]) act_f.push_back(f);
    if (act_f.size() < 4) {
        act_f.resize(n_f);
        std::iota(act_f.begin(), act_f.end(), 0);
    }
    std::vector<double> mean_p(n_bins, 0.0), S_log(n_bins, 0.0);
    double inv_na = 1.0 / static_cast<double>(act_f.size());
    for (size_t f : act_f) {
        size_t row = f * n_bins;
        for (size_t k = 0; k < n_bins; ++k) {
            double v = P.power[row + k];
            mean_p[k] += v * inv_na;
            S_log[k] += 10.0 * std::log10(v + 1e-18) * inv_na;
        }
    }

    size_t wb = std::max<size_t>(7, static_cast<size_t>(std::llround(200.0 / (static_cast<double>(sr16) / static_cast<double>(n_fft)))) | 1);
    auto sm = box_smooth_edge(S_log, wb);
    std::vector<double> res(n_bins);
    for (size_t k = 0; k < n_bins; ++k) res[k] = S_log[k] - sm[k];

    std::vector<size_t> mb_idx;
    for (size_t k = 0; k < n_bins; ++k) {
        if (freqs[k] >= 300.0 && freqs[k] <= 3600.0 && mean_p[k] >= amb_p[k] * 8.0) mb_idx.push_back(k);
    }
    if (mb_idx.size() < 48) {
        mb_idx.clear();
        for (size_t k = 0; k < n_bins; ++k) if (freqs[k] >= 300.0 && freqs[k] <= 3600.0) mb_idx.push_back(k);
    }
    std::vector<double> w(n_bins, 0.0);
    if (mb_idx.size() > 1) {
        for (size_t j = 0; j < mb_idx.size(); ++j) {
            w[mb_idx[j]] = 0.5 - 0.5 * std::cos(kTwoPi * static_cast<double>(j) / static_cast<double>(mb_idx.size() - 1));
        }
    }
    double nw2 = 0.0;
    for (double v : w) nw2 += v * v;
    double norm_w = std::sqrt(nw2 / static_cast<double>(n_bins) + 1e-12);

    RealFftPlan plan(n_fft);
    std::vector<double> z_re(n_fft / 2), z_im(n_fft / 2);
    std::vector<double> in_re(n_bins), zero_im(n_bins, 0.0), cep(n_fft);
    for (size_t k = 0; k < n_bins; ++k) in_re[k] = res[k] * w[k] / norm_w;
    plan.irfft(in_re.data(), zero_im.data(), cep.data(), z_re.data(), z_im.data());
    for (double& v : cep) v = std::abs(v);

    auto q_db = [&](double ms0, double ms1) {
        size_t a = static_cast<size_t>(std::llround(ms0 * sr16 / 1000.0));
        size_t b = static_cast<size_t>(std::llround(ms1 * sr16 / 1000.0));
        if (b <= a) return 80.0;
        double e = 0.0;
        for (size_t i = a; i < b; ++i) e += cep[i] * cep[i];
        double val = std::sqrt(e / static_cast<double>(b - a));
        return -20.0 * std::log10(std::max(val, 1e-6));
    };

    std::vector<size_t> hi_bins;
    std::vector<double> sb_hi;
    std::vector<bool> ok_hi;
    size_t ok_cnt = 0;
    for (size_t k = 0; k < n_bins; ++k) {
        if (freqs[k] >= 1200.0 && freqs[k] <= 3400.0) {
            hi_bins.push_back(k);
            sb_hi.push_back(S_log[k]);
            bool ok = mean_p[k] >= amb_p[k] * 8.0;
            ok_hi.push_back(ok);
            if (ok) ++ok_cnt;
        }
    }
    if (ok_cnt < 16) std::fill(ok_hi.begin(), ok_hi.end(), true);
    size_t wb80 = std::max<size_t>(5, static_cast<size_t>(std::llround(80.0 / (static_cast<double>(sr16) / static_cast<double>(n_fft)))) | 1);
    auto sm80 = box_smooth_edge(sb_hi, wb80);
    std::vector<double> hi_res;
    for (size_t i = 0; i < sb_hi.size(); ++i) if (ok_hi[i]) hi_res.push_back(sb_hi[i] - sm80[i]);
    double hi_mean = hi_res.empty() ? 0.0 : std::accumulate(hi_res.begin(), hi_res.end(), 0.0) / static_cast<double>(hi_res.size());
    double hi_var = 0.0;
    for (double v : hi_res) hi_var += (v - hi_mean) * (v - hi_mean);
    double r_var = hi_res.empty() ? 1e-8 : hi_var / static_cast<double>(hi_res.size());
    double rip_hi = std::sqrt(r_var);

    // Split-half non-overlapping-block (stride 4) unbiased ripple cross-variance
    std::vector<size_t> idx_a, idx_b;
    for (size_t a = 0; a < act_f.size(); ++a) {
        if (((a >> 2) & 1u) == 0) idx_a.push_back(act_f[a]);
        else idx_b.push_back(act_f[a]);
    }
    double rip_u_v = std::max(r_var, 0.63);
    if (idx_a.size() >= 2 && idx_b.size() >= 2) {
        std::vector<double> sa(hi_bins.size(), 0.0), sb(hi_bins.size(), 0.0);
        double inv_ma = 1.0 / static_cast<double>(idx_a.size());
        double inv_mb = 1.0 / static_cast<double>(idx_b.size());
        for (size_t i = 0; i < hi_bins.size(); ++i) {
            size_t k = hi_bins[i];
            double as = 0.0, bs = 0.0;
            for (size_t f : idx_a) as += 10.0 * std::log10(P.power[f * n_bins + k] + 1e-18);
            for (size_t f : idx_b) bs += 10.0 * std::log10(P.power[f * n_bins + k] + 1e-18);
            sa[i] = as * inv_ma;
            sb[i] = bs * inv_mb;
        }
        auto sma = box_smooth_edge(sa, wb80);
        auto smb = box_smooth_edge(sb, wb80);
        double c_sum = 0.0;
        size_t c_cnt = 0;
        for (size_t i = 0; i < hi_bins.size(); ++i) {
            if (!ok_hi[i]) continue;
            c_sum += (sa[i] - sma[i]) * (sb[i] - smb[i]);
            ++c_cnt;
        }
        rip_u_v = std::max(c_sum / static_cast<double>(std::max<size_t>(c_cnt, 1)), 0.63);
    }

    // Causal minimum-phase homomorphic early reflections (2.8..56 ms, SNR-gated 100..5800 Hz)
    std::vector<double> snr_w(n_bins), w_band(n_bins);
    double wb_e = 0.0;
    for (size_t k = 0; k < n_bins; ++k) {
        snr_w[k] = clamp_d((mean_p[k] / (amb_p[k] + 1e-18) - 3.0) / 12.0, 0.0, 1.0);
        w_band[k] = clamp_d((freqs[k] - 100.0) / 60.0, 0.0, 1.0) *
                    clamp_d((5800.0 - freqs[k]) / 400.0, 0.0, 1.0) * snr_w[k];
        wb_e += w_band[k] * w_band[k];
    }
    double norm_wb = std::sqrt(wb_e / static_cast<double>(n_bins) + 1e-12);
    const double ln10_20 = std::log(10.0) / 20.0;
    for (size_t k = 0; k < n_bins; ++k) in_re[k] = res[k] * ln10_20 * w_band[k] / std::max(norm_wb, 1e-6);
    std::vector<double> cep_hom(n_fft);
    plan.irfft(in_re.data(), zero_im.data(), cep_hom.data(), z_re.data(), z_im.data());

    size_t q0 = static_cast<size_t>(std::llround(2.8 * sr16 / 1000.0));
    size_t q1 = static_cast<size_t>(std::llround(56.0 * sr16 / 1000.0));
    size_t seg_n = q1 - q0;
    std::vector<double> abs_seg(seg_n);
    for (size_t i = 0; i < seg_n; ++i) abs_seg[i] = std::abs(cep_hom[q0 + i]);
    double med = median_vec(abs_seg) + 1e-8;
    size_t nf_l = std::min<size_t>(10, seg_n / 6);
    size_t nf_r = std::min<size_t>(32, seg_n / 4);
    std::vector<double> c_win(n_fft, 0.0);
    for (size_t i = 0; i < seg_n; ++i) {
        double v = cep_hom[q0 + i];
        double av = std::abs(v);
        double shrunk = (v >= 0.0 ? 1.0 : -1.0) * std::max(av - 0.10 * med, 0.0);
        double tw = 1.0;
        if (nf_l > 1 && i < nf_l) tw = static_cast<double>(i) / static_cast<double>(nf_l - 1);
        if (nf_r > 1 && i >= seg_n - nf_r) {
            tw *= 1.0 - static_cast<double>(i - (seg_n - nf_r)) / static_cast<double>(nf_r - 1);
        }
        c_win[q0 + i] = clamp_d(2.0 * shrunk * tw, -0.65, 0.65);
    }
    std::vector<double> s_re(n_bins), s_im(n_bins), h_re(n_bins), h_im(n_bins), h_full(n_fft);
    plan.rfft(c_win.data(), n_fft, s_re.data(), s_im.data(), z_re.data(), z_im.data());
    for (size_t k = 0; k < n_bins; ++k) {
        double r = std::exp(clamp_d(s_re[k], -1.6, 1.6));
        h_re[k] = r * std::cos(s_im[k]);
        h_im[k] = r * std::sin(s_im[k]);
    }
    plan.irfft(h_re.data(), h_im.data(), h_full.data(), z_re.data(), z_im.data());

    CepstrumFeatures out;
    out.c4_14_db = q_db(4.0, 14.0);
    out.c14_db = q_db(14.0, 32.0);
    out.c32_db = q_db(32.0, 64.0);
    out.c64_db = q_db(64.0, 120.0);
    out.rip_hi_db = -20.0 * std::log10(std::max(rip_hi, 1e-4));
    out.rip_u_db = -10.0 * std::log10(rip_u_v);
    out.early_hom_16k.assign(h_full.begin(), h_full.begin() + static_cast<std::ptrdiff_t>(q1));
    for (size_t i = 0; i < q0; ++i) out.early_hom_16k[i] = 0.0;
    if (nf_r > 1 && out.early_hom_16k.size() > nf_r) {
        for (size_t i = 0; i < nf_r; ++i) {
            out.early_hom_16k[q1 - nf_r + i] *= 1.0 - static_cast<double>(i) / static_cast<double>(nf_r - 1);
        }
    }

    // Top-8 specular early taps
    size_t t0 = static_cast<size_t>(std::llround(3.2 * sr16 / 1000.0));
    size_t t1 = std::min(q1, static_cast<size_t>(std::llround(55.0 * sr16 / 1000.0)));
    if (t1 > t0) {
        size_t len = t1 - t0;
        std::vector<size_t> ord(len);
        std::iota(ord.begin(), ord.end(), 0);
        double emax = 1e-12;
        for (size_t i = 0; i < len; ++i) emax = std::max(emax, std::abs(out.early_hom_16k[t0 + i]));
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
            return std::abs(out.early_hom_16k[t0 + a]) > std::abs(out.early_hom_16k[t0 + b]);
        });
        size_t min_sep = std::max<size_t>(4, static_cast<size_t>(std::llround(2.0 * sr16 / 1000.0)));
        std::vector<std::pair<size_t, double>> picked;
        for (size_t ri : ord) {
            if (picked.size() >= 8) break;
            if (std::abs(out.early_hom_16k[t0 + ri]) < 0.22 * emax) break;
            bool close = false;
            for (const auto& p : picked) {
                if (std::abs(static_cast<int>(ri) - static_cast<int>(p.first)) < static_cast<int>(min_sep)) {
                    close = true;
                    break;
                }
            }
            if (!close) picked.push_back({ri, out.early_hom_16k[t0 + ri] / emax});
        }
        std::sort(picked.begin(), picked.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& p : picked) {
            double ms = static_cast<double>(t0 + p.first) * 1000.0 / static_cast<double>(sr16);
            out.early_taps.push_back({std::round(ms * 100.0) / 100.0, std::round(p.second * 1000.0) / 1000.0});
        }
    }

    // 100..940 Hz fine modal profile
    size_t wb16 = std::max<size_t>(3, static_cast<size_t>(std::llround(16.0 / (static_cast<double>(sr16) / static_cast<double>(n_fft)))) | 1);
    auto sm16 = box_smooth_edge(S_log, wb16);
    std::vector<double> modal_full(n_bins);
    for (size_t k = 0; k < n_bins; ++k) {
        double ft = clamp_d((freqs[k] - 95.0) / 35.0, 0.0, 1.0) * clamp_d((950.0 - freqs[k]) / 130.0, 0.0, 1.0);
        modal_full[k] = clamp_d((sm16[k] - sm[k]) * snr_w[k] * ft, -6.0, 6.0);
    }
    out.modal_freqs.resize(29);
    for (size_t i = 0; i < 29; ++i) out.modal_freqs[i] = 100.0 + (840.0 * static_cast<double>(i)) / 28.0;
    out.modal_db = interp1d(out.modal_freqs, freqs, modal_full, modal_full.front(), modal_full.back());
    return out;
}

std::vector<double> allpass_diffuse(const std::vector<double>& x, size_t delay, double gain) {
    size_t n = x.size();
    std::vector<double> y(n, 0.0), buf(delay, 0.0);
    size_t idx = 0;
    for (size_t i = 0; i < n; ++i) {
        double delayed = buf[idx];
        double v = x[i] - gain * delayed;
        y[i] = delayed + gain * v;
        buf[idx] = v;
        if (++idx == delay) idx = 0;
    }
    return y;
}

std::vector<double> minimum_phase_fir_from_mag(const std::vector<double>& mag_half, size_t n_taps) {
    size_t bins = mag_half.size();
    size_t n_fft = (bins - 1) * 2;
    RealFftPlan plan(n_fft);
    std::vector<double> z_re(n_fft / 2), z_im(n_fft / 2);
    std::vector<double> log_re(bins), zero_im(bins, 0.0), cep(n_fft);
    for (size_t k = 0; k < bins; ++k) log_re[k] = std::log(std::max(mag_half[k], 1e-4));
    plan.irfft(log_re.data(), zero_im.data(), cep.data(), z_re.data(), z_im.data());

    size_t half = n_fft / 2;
    for (size_t i = 1; i < half; ++i) cep[i] *= 2.0;
    for (size_t i = half + 1; i < n_fft; ++i) cep[i] = 0.0;

    std::vector<double> s_re(bins), s_im(bins), e_re(bins), e_im(bins), h_full(n_fft);
    plan.rfft(cep.data(), n_fft, s_re.data(), s_im.data(), z_re.data(), z_im.data());
    for (size_t k = 0; k < bins; ++k) {
        double r = std::exp(s_re[k]);
        e_re[k] = r * std::cos(s_im[k]);
        e_im[k] = r * std::sin(s_im[k]);
    }
    plan.irfft(e_re.data(), e_im.data(), h_full.data(), z_re.data(), z_im.data());
    std::vector<double> h(h_full.begin(), h_full.begin() + static_cast<std::ptrdiff_t>(n_taps));
    size_t fade = std::max<size_t>(8, n_taps / 6);
    for (size_t i = 0; i < fade; ++i) {
        h[n_taps - fade + i] *= 0.5 * (1.0 + std::cos(kPi * static_cast<double>(i) / static_cast<double>(fade)));
    }
    return h;
}

template <typename T>
void write_pod(std::vector<uint8_t>& out, const T& val) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
bool read_pod(const uint8_t* data, size_t len, size_t& off, T& val) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&val, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

void write_vec(std::vector<uint8_t>& out, const std::vector<double>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    write_pod(out, n);
    for (double x : v) write_pod(out, x);
}

bool read_vec(const uint8_t* data, size_t len, size_t& off, std::vector<double>& v, size_t max_n = 131072) {
    uint32_t n = 0;
    if (!read_pod(data, len, off, n) || n > max_n) return false;
    v.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (!read_pod(data, len, off, v[i])) return false;
    }
    return true;
}

}  // namespace

std::vector<double> resample_sinc(const std::vector<double>& x, int orig_sr, int target_sr) {
    if (orig_sr == target_sr || x.empty()) return x;
    double ratio = static_cast<double>(target_sr) / static_cast<double>(orig_sr);
    size_t out_len = std::max<size_t>(1, static_cast<size_t>(std::llround(static_cast<double>(x.size()) * ratio)));
    std::vector<double> out(out_len, 0.0);
    double cutoff = std::min(1.0, ratio) * 0.94;
    int half_k = ratio < 1.0 ? std::min(24, static_cast<int>(std::ceil(8.0 / ratio))) : 8;

    if (orig_sr > target_sr && (orig_sr % target_sr == 0)) {
        int step = orig_sr / target_sr;
        int k_len = 2 * half_k + 1;
        std::vector<double> kernel(static_cast<size_t>(k_len));
        double full_sum = 0.0;
        for (int m = -half_k; m <= half_k; ++m) {
            double u = kPi * cutoff * static_cast<double>(m);
            double sinc = (m == 0) ? 1.0 : std::sin(u) / u;
            double win = 0.54 + 0.46 * std::cos(kPi * static_cast<double>(m) / static_cast<double>(half_k + 1));
            kernel[static_cast<size_t>(m + half_k)] = sinc * win;
            full_sum += sinc * win;
        }
        double inv_full = 1.0 / std::max(full_sum, 1e-12);
        int n = static_cast<int>(x.size());
        for (size_t i = 0; i < out_len; ++i) {
            int center = static_cast<int>(i) * step;
            if (center >= half_k && center + half_k < n) {
                double acc = 0.0;
                const double* xp = x.data() + (center - half_k);
                for (int k = 0; k < k_len; ++k) acc += xp[k] * kernel[static_cast<size_t>(k)];
                out[i] = acc * inv_full;
            } else {
                double acc = 0.0, wsum = 0.0;
                int j0 = std::max(0, center - half_k);
                int j1 = std::min(n - 1, center + half_k);
                for (int j = j0; j <= j1; ++j) {
                    double w = kernel[static_cast<size_t>(j - center + half_k)];
                    acc += x[static_cast<size_t>(j)] * w;
                    wsum += w;
                }
                out[i] = wsum > 1e-12 ? acc / wsum : 0.0;
            }
        }
        return out;
    }

    double inv_ratio = static_cast<double>(orig_sr) / static_cast<double>(target_sr);
    int n = static_cast<int>(x.size());
    for (size_t i = 0; i < out_len; ++i) {
        double center = static_cast<double>(i) * inv_ratio;
        int c_int = static_cast<int>(std::floor(center));
        int j0 = std::max(0, c_int - half_k);
        int j1 = std::min(n - 1, c_int + half_k);
        double acc = 0.0, wsum = 0.0;
        for (int j = j0; j <= j1; ++j) {
            double d = center - static_cast<double>(j);
            double u = kPi * cutoff * d;
            double sinc = std::abs(u) < 1e-8 ? 1.0 : std::sin(u) / u;
            double win = 0.54 + 0.46 * std::cos(kPi * d / static_cast<double>(half_k + 1));
            double w = sinc * win;
            acc += x[static_cast<size_t>(j)] * w;
            wsum += w;
        }
        out[i] = wsum > 1e-12 ? acc / wsum : 0.0;
    }
    return out;
}

double active_speech_rms(const std::vector<double>& audio, int sr, double ambient_rms) {
    size_t frame_len = std::max<size_t>(64, static_cast<size_t>(std::llround(0.020 * sr)));
    size_t n_f = audio.size() / frame_len;
    if (n_f < 2) {
        double e = 0.0;
        for (double v : audio) e += v * v;
        double mean = audio.empty() ? 0.0 : e / static_cast<double>(audio.size());
        return std::sqrt(std::max(mean - ambient_rms * ambient_rms, 1e-12));
    }
    std::vector<double> f_pow(n_f);
    for (size_t f = 0; f < n_f; ++f) {
        double s = 0.0;
        const double* p = audio.data() + f * frame_len;
        for (size_t i = 0; i < frame_len; ++i) s += p[i] * p[i];
        f_pow[f] = s / static_cast<double>(frame_len);
    }
    double p95 = percentile_vec(f_pow, 95.0);
    double hi_cap = std::max(p95 * 16.0, 1e-18);
    double thresh = std::max(p95 * std::pow(10.0, -18.0 / 10.0), ambient_rms * ambient_rms * 4.0);
    double sum_act = 0.0, sum_all = 0.0;
    size_t cnt_act = 0;
    for (double p : f_pow) {
        sum_all += p;
        if (p >= thresh && p <= hi_cap) {
            sum_act += p;
            ++cnt_act;
        }
    }
    double mean_p = cnt_act > 0 ? sum_act / static_cast<double>(cnt_act) : sum_all / static_cast<double>(n_f);
    return std::sqrt(std::max({mean_p - ambient_rms * ambient_rms, mean_p * 0.1, 1e-12}));
}

static double compute_third_octave_ltas_from_stft(const StftPower& st, int sr,
                                                  const std::vector<double>* ambient_psd,
                                                  const std::vector<uint8_t>* speech_mask,
                                                  std::vector<double>& out_freqs,
                                                  std::vector<double>& out_db) {
    size_t n_fft = (st.n_bins - 1) * 2;
    size_t hop = n_fft / 4;
    auto freqs = rfft_freqs(n_fft, sr);
    size_t n_f = st.n_frames, n_bins = st.n_bins;

    std::vector<uint8_t> local_mask;
    const std::vector<uint8_t>* mask = speech_mask;
    if (!mask || mask->size() != n_f) {
        std::vector<double> fe_db(n_f);
        for (size_t f = 0; f < n_f; ++f) {
            double s = 1e-18;
            for (size_t k = 0; k < n_bins; ++k) s += st.power[f * n_bins + k];
            fe_db[f] = 10.0 * std::log10(s);
        }
        auto keep_l = non_transient_mask(st.power.data(), n_f, n_bins, freqs, fe_db);
        double th = percentile_masked(fe_db, keep_l, 95.0) - 18.0;
        local_mask.resize(n_f);
        for (size_t f = 0; f < n_f; ++f) local_mask[f] = (fe_db[f] >= th && keep_l[f]) ? 1 : 0;
        mask = &local_mask;
    }

    std::vector<size_t> act_f;
    for (size_t f = 0; f < n_f; ++f) if ((*mask)[f]) act_f.push_back(f);
    if (act_f.empty()) {
        act_f.resize(n_f);
        std::iota(act_f.begin(), act_f.end(), 0);
    }
    double active_s = static_cast<double>(act_f.size() * hop) / static_cast<double>(sr);

    double fac = std::pow(2.0, 1.0 / 6.0);
    out_freqs.clear();
    for (double fc : kThirdOctaveBands) {
        if (fc * fac < sr * 0.47) out_freqs.push_back(fc);
    }
    out_db.assign(out_freqs.size(), 0.0);
    bool has_amb = ambient_psd && ambient_psd->size() == n_bins;
    std::vector<double> frame_db(act_f.size());
    size_t half_start = act_f.size() / 2;
    size_t hi_end = std::min(act_f.size(), std::max(half_start + 1, static_cast<size_t>(std::llround(0.92 * static_cast<double>(act_f.size())))));
    size_t top_cnt = std::max<size_t>(1, hi_end - half_start);

    for (size_t i = 0; i < out_freqs.size(); ++i) {
        double fc = out_freqs[i];
        std::vector<size_t> bins;
        for (size_t k = 0; k < n_bins; ++k) {
            if (freqs[k] >= fc / fac && freqs[k] <= fc * fac) bins.push_back(k);
        }
        if (bins.empty()) {
            size_t best = 0;
            double best_d = 1e18;
            for (size_t k = 0; k < n_bins; ++k) {
                double d = std::abs(freqs[k] - fc);
                if (d < best_d) { best_d = d; best = k; }
            }
            bins.push_back(best);
        }
        for (size_t a = 0; a < act_f.size(); ++a) {
            double bp = 0.0;
            size_t row = act_f[a] * n_bins;
            for (size_t k : bins) {
                double val = st.power[row + k];
                if (has_amb) val = std::max(val - 0.85 * (*ambient_psd)[k], 0.05 * val + 1e-18);
                bp += val;
            }
            bp /= static_cast<double>(bins.size());
            frame_db[a] = 10.0 * std::log10(std::max(bp, 1e-18));
        }
        std::sort(frame_db.begin(), frame_db.end());
        double sum_db = 0.0;
        for (size_t a = half_start; a < hi_end; ++a) sum_db += frame_db[a];
        out_db[i] = sum_db / static_cast<double>(top_cnt);
    }
    return active_s;
}

void compute_third_octave_ltas(const std::vector<double>& audio, int sr,
                               const std::vector<double>* ambient_psd,
                               const std::vector<uint8_t>* speech_mask,
                               std::vector<double>& out_freqs, std::vector<double>& out_db) {
    size_t n_fft = sr <= 24000 ? 1024 : 2048;
    auto st = stft_power(audio, n_fft, n_fft / 4);
    compute_third_octave_ltas_from_stft(st, sr, ambient_psd, speech_mask, out_freqs, out_db);
}

static double rt60_prior_ratio(double fc) {
    if (fc < 180.0) return 1.04;
    if (fc < 360.0) return 1.07;
    if (fc < 720.0) return 1.05;
    if (fc < 1450.0) return 1.02;
    if (fc < 2900.0) return 0.92;
    if (fc < 5800.0) return 0.78;
    return 0.66;
}

RoomProfile estimate_room_profile(const std::vector<double>& ref_audio_in, int sr) {
    RoomProfile prof;
    prof.sample_rate = sr;
    if (sr < 8000 || ref_audio_in.size() < static_cast<size_t>(0.4 * sr)) return prof;
    auto ref_audio = sanitize_audio(ref_audio_in);

    size_t n_fft_a = sr <= 24000 ? 1024 : 2048;
    auto st_amb = stft_power(ref_audio, n_fft_a, n_fft_a / 4);
    auto amb_freqs = rfft_freqs(n_fft_a, sr);
    size_t nf_a = st_amb.n_frames, nb_a = st_amb.n_bins;

    std::vector<double> fe_a(nf_a), fe_a_db(nf_a);
    for (size_t f = 0; f < nf_a; ++f) {
        double s = 1e-18;
        for (size_t k = 0; k < nb_a; ++k) s += st_amb.power[f * nb_a + k];
        fe_a[f] = s;
        fe_a_db[f] = 10.0 * std::log10(s);
    }
    double p10 = percentile_vec(fe_a_db, 10.0);
    auto keep_nt = non_transient_mask(st_amb.power.data(), nf_a, nb_a, amb_freqs, fe_a_db);
    double p95 = percentile_masked(fe_a_db, keep_nt, 95.0);
    double sp_th = std::max(p10 + 7.5, p95 - 18.0);
    std::vector<uint8_t> sp_mask(nf_a);
    for (size_t f = 0; f < nf_a; ++f) sp_mask[f] = (fe_a_db[f] >= sp_th && keep_nt[f]) ? 1 : 0;

    std::vector<size_t> ord_a(nf_a);
    std::iota(ord_a.begin(), ord_a.end(), 0);
    std::sort(ord_a.begin(), ord_a.end(), [&](size_t a, size_t b) { return fe_a_db[a] < fe_a_db[b]; });
    size_t k_low = std::max<size_t>(3, static_cast<size_t>(std::llround(0.06 * static_cast<double>(nf_a))));
    std::vector<double> psd_q6(nb_a, 0.0);
    for (size_t i = 0; i < k_low; ++i) {
        size_t row = ord_a[i] * nb_a;
        for (size_t k = 0; k < nb_a; ++k) psd_q6[k] += st_amb.power[row + k] / static_cast<double>(k_low);
    }
    std::vector<double> amb_psd = psd_q6;
    if (nf_a >= 5) {
        std::vector<double> col_sm(nf_a);
        constexpr double inv_bias = 1.0 / 0.4141;
        for (size_t k = 0; k < nb_a; ++k) {
            for (size_t f = 0; f < nf_a; ++f) {
                size_t f0 = f >= 2 ? f - 2 : 0;
                size_t f1 = f >= 1 ? f - 1 : 0;
                size_t f3 = f + 1 < nf_a ? f + 1 : nf_a - 1;
                size_t f4 = f + 2 < nf_a ? f + 2 : nf_a - 1;
                col_sm[f] = 0.1 * st_amb.power[f0 * nb_a + k] +
                            0.2 * st_amb.power[f1 * nb_a + k] +
                            0.4 * st_amb.power[f * nb_a + k] +
                            0.2 * st_amb.power[f3 * nb_a + k] +
                            0.1 * st_amb.power[f4 * nb_a + k];
            }
            double psd_ms = percentile_vec(col_sm, 15.0) * inv_bias;
            amb_psd[k] = std::min(psd_q6[k], psd_ms);
        }
    }

    double amb_var = 0.0;
    for (size_t k = 0; k < nb_a; ++k) {
        double w = (k == 0 || (n_fft_a % 2 == 0 && k + 1 == nb_a)) ? 1.0 : 2.0;
        amb_var += w * amb_psd[k];
    }
    amb_var /= static_cast<double>(n_fft_a);
    double amb_rms = std::sqrt(std::max(amb_var, 1e-14));
    double sp_rms = active_speech_rms(ref_audio, sr, amb_rms);

    prof.ref_active_s = compute_third_octave_ltas_from_stft(st_amb, sr, &amb_psd, &sp_mask, prof.ltas_freqs, prof.ltas_db);

    // Fast ~4 ms hop STFT for subband post-offset decay slopes
    size_t n_fft_fast = sr <= 24000 ? 512 : 2048;
    size_t hop_fast = std::max<size_t>(32, static_cast<size_t>(std::llround(0.004 * sr)));
    double hop_s = static_cast<double>(hop_fast) / static_cast<double>(sr);
    auto st_fast = stft_power(ref_audio, n_fft_fast, hop_fast);
    auto freqs_fast = rfft_freqs(n_fft_fast, sr);
    auto amb_fast = interp1d(freqs_fast, amb_freqs, amb_psd, amb_psd.front(), amb_psd.back());

    std::vector<size_t> mid_bins;
    for (size_t k = 0; k < st_fast.n_bins; ++k) {
        if (freqs_fast[k] >= 350.0 && freqs_fast[k] <= 2800.0) mid_bins.push_back(k);
    }
    double mid_pk_db = -20.0;
    if (!mid_bins.empty()) {
        std::vector<double> mdb(st_fast.n_frames);
        for (size_t f = 0; f < st_fast.n_frames; ++f) {
            double s = 1e-18;
            for (size_t k : mid_bins) s += st_fast.power[f * st_fast.n_bins + k];
            mdb[f] = 10.0 * std::log10(s);
        }
        mid_pk_db = percentile_vec(mdb, 96.0);
    }

    double nyq = sr * 0.5;
    std::vector<double> active_fcs;
    std::map<double, double> raw_rt60;
    std::map<double, int> band_counts;
    int total_segs = 0;
    std::vector<double> rts, wts;

    for (double fc : kOctaveBands) {
        double f_lo = fc / std::sqrt(2.0), f_hi = fc * std::sqrt(2.0);
        if (f_hi >= nyq * 0.96) continue;
        active_fcs.push_back(fc);
        std::vector<size_t> bins;
        for (size_t k = 0; k < st_fast.n_bins; ++k) {
            if (freqs_fast[k] >= f_lo && freqs_fast[k] <= f_hi) bins.push_back(k);
        }
        if (bins.empty()) continue;
        std::vector<double> bp(st_fast.n_frames, 0.0);
        double nf = 0.0;
        for (size_t k : bins) nf += amb_fast[k];
        for (size_t f = 0; f < st_fast.n_frames; ++f) {
            double s = 0.0;
            for (size_t k : bins) s += st_fast.power[f * st_fast.n_bins + k];
            bp[f] = s;
        }
        if (fc >= 6000.0) {
            std::vector<double> bdb(st_fast.n_frames);
            for (size_t f = 0; f < st_fast.n_frames; ++f) bdb[f] = 10.0 * std::log10(bp[f] + 1e-18);
            double band_pk = percentile_vec(bdb, 96.0);
            double band_nf = 10.0 * std::log10(nf + 1e-18);
            if (band_pk < mid_pk_db - 24.0 || band_pk < band_nf + 13.0) continue;
        }
        fit_subband_post_offset_rt60(bp, nf, hop_s, rts, wts);
        band_counts[fc] = static_cast<int>(rts.size());
        total_segs += static_cast<int>(rts.size());
        if (rts.size() >= 2) raw_rt60[fc] = weighted_quantile(rts, wts, 0.52);
        else if (rts.size() == 1) raw_rt60[fc] = rts[0];
    }

    std::vector<double> found_sp;
    for (double fc : {250.0, 500.0, 1000.0, 2000.0, 4000.0}) {
        if (raw_rt60.count(fc)) found_sp.push_back(raw_rt60[fc]);
    }
    double anchor = found_sp.empty() ? 0.42 : median_vec(found_sp);
    std::vector<double> mid_norm;
    for (double fc : {500.0, 1000.0, 2000.0}) {
        if (raw_rt60.count(fc)) mid_norm.push_back(raw_rt60[fc] / rt60_prior_ratio(fc));
    }
    double rt_mid_est = mid_norm.empty() ? anchor : median_vec(mid_norm);

    std::vector<double> ratios(active_fcs.size());
    for (size_t i = 0; i < active_fcs.size(); ++i) {
        double fc = active_fcs[i];
        double prior_r = rt60_prior_ratio(fc);
        if (raw_rt60.count(fc)) {
            double obs_r = raw_rt60[fc] / std::max(rt_mid_est, 0.08);
            double k0 = (fc <= 250.0 || fc >= 4000.0) ? 6.0 : 3.0;
            double w_obs = static_cast<double>(band_counts[fc]) / (static_cast<double>(band_counts[fc]) + k0);
            ratios[i] = clamp_d(w_obs * obs_r + (1.0 - w_obs) * prior_r, 0.35, 1.45);
        } else {
            ratios[i] = prior_r;
        }
    }
    std::vector<double> smooth_vals(active_fcs.size());
    for (size_t i = 0; i < active_fcs.size(); ++i) {
        size_t lo = i > 0 ? i - 1 : 0;
        size_t hi = std::min(active_fcs.size() - 1, i + 1);
        double sr_r = 0.15 * ratios[lo] + 0.70 * ratios[i] + 0.15 * ratios[hi];
        smooth_vals[i] = clamp_d(rt_mid_est * sr_r, 0.08, 3.8);
    }

    double po_sum = 0.0;
    int po_cnt = 0;
    for (size_t i = 0; i < active_fcs.size(); ++i) {
        double fc = active_fcs[i];
        if (fc >= 249.0 && fc <= 4001.0) { po_sum += smooth_vals[i]; ++po_cnt; }
    }
    double po_speech = po_cnt > 0 ? po_sum / po_cnt : anchor;

    int sr16 = sr > 18000 ? 16000 : sr;
    std::vector<double> x16 = sr > 18000 ? resample_sinc(ref_audio, sr, 16000) : ref_audio;
    auto st512 = stft_complex(x16, 512, 128);
    auto [wpe48_db, rt_wpe] = nakatani_wpe_features(x16, sr16, 48.0, 192.0, 3, &st512);
    auto mtf = mtf_and_ml_decay(st512, sr16, po_speech);
    auto cep = cepstrum_and_ripple_4096(x16, sr16);

    double amb_snr_db = 20.0 * std::log10(std::max(sp_rms, 1e-8) / std::max(amb_rms, 1e-8));
    double snr_conf = clamp_d((amb_snr_db - 8.0) / 10.0, 0.0, 1.0);
    double log_std_eff = mtf.log_std + 2.2 * (1.0 - snr_conf);
    double wpe48_eff = wpe48_db + 4.5 * (1.0 - snr_conf);

    double ln_ml64 = std::log(std::max(mtf.rt_ml64, 0.05));
    double ln_ml120 = std::log(std::max(mtf.rt_ml120, 0.05));

    double c50_db = clamp_d(-9.00604 + 0.55530 * cep.rip_u_db - 2.24959 * ln_ml64 -
                                2.64308 * ln_ml120 + 0.82776 * log_std_eff +
                                0.85160 * wpe48_eff,
                            -6.0, 26.0);
    double drr_raw = -8.83272 + 0.73702 * cep.rip_u_db - 1.06324 * ln_ml64 -
                     1.24711 * ln_ml120 + 1.46678 * log_std_eff +
                     0.22832 * wpe48_eff;
    double drr_min_snr = 2.0 * (1.0 - snr_conf) - 11.0 * snr_conf;
    double drr_db = clamp_d(std::max(std::min(drr_raw, c50_db - 0.5), drr_min_snr), -11.0, 14.0);

    double rt_short = 0.70 * po_speech + 0.30 * (0.543 * rt_wpe);
    double rt_long = 0.702 * mtf.rt_ml224;
    double w_hall = clamp_d((8.0 - c50_db) / 7.5, 0.0, 0.85) * std::pow(snr_conf, 1.5);
    double rt_fused = (1.0 - w_hall) * rt_short + w_hall * std::max(rt_short, rt_long);
    double scale_rt = rt_fused / std::max(po_speech, 0.08);

    prof.rt60_freqs = active_fcs;
    prof.rt60_vals.resize(active_fcs.size());
    std::map<double, size_t> fc_idx;
    for (size_t i = 0; i < active_fcs.size(); ++i) {
        prof.rt60_vals[i] = clamp_d(smooth_vals[i] * scale_rt, 0.08, 3.8);
        fc_idx[active_fcs[i]] = i;
    }
    double mid_post_sum = 0.0;
    int mid_post_cnt = 0;
    for (double fc : {500.0, 1000.0, 2000.0}) {
        if (fc_idx.count(fc)) { mid_post_sum += prof.rt60_vals[fc_idx[fc]]; ++mid_post_cnt; }
    }
    double rt_mid_post = mid_post_cnt > 0 ? mid_post_sum / mid_post_cnt : rt_fused;
    if (fc_idx.count(4000.0)) {
        double rt1k = fc_idx.count(1000.0) ? prof.rt60_vals[fc_idx[1000.0]] : rt_mid_post;
        double rt2k = fc_idx.count(2000.0) ? prof.rt60_vals[fc_idx[2000.0]] : rt_mid_post;
        double hi_ref = std::max(rt1k, rt2k);
        prof.rt60_vals[fc_idx[4000.0]] = clamp_d(std::min({prof.rt60_vals[fc_idx[4000.0]], rt_mid_post, hi_ref}), 0.08, 3.8);
    }
    if (fc_idx.count(8000.0)) {
        double rt4k = fc_idx.count(4000.0) ? prof.rt60_vals[fc_idx[4000.0]] : rt_mid_post;
        prof.rt60_vals[fc_idx[8000.0]] = clamp_d(std::min({prof.rt60_vals[fc_idx[8000.0]], 0.92 * rt4k, 0.84 * rt_mid_post}), 0.08, 3.8);
    }

    double sp_rt_sum = 0.0;
    int sp_rt_cnt = 0;
    for (size_t i = 0; i < active_fcs.size(); ++i) {
        if (active_fcs[i] >= 249.0 && active_fcs[i] <= 4001.0) {
            sp_rt_sum += prof.rt60_vals[i];
            ++sp_rt_cnt;
        }
    }
    prof.rt60_speech_mean = sp_rt_cnt > 0 ? sp_rt_sum / sp_rt_cnt : 0.42;
    prof.drr_db = drr_db;
    prof.c50_db = c50_db;

    double e_rev_tot = std::pow(10.0, -drr_db / 10.0);
    double e_tot = 1.0 + e_rev_tot;
    double e_late = std::min(e_rev_tot * 0.96, std::max(e_rev_tot * 0.01, e_tot / (1.0 + std::pow(10.0, c50_db / 10.0))));
    double e_early = std::max(1e-8, e_rev_tot - e_late);
    prof.early_to_late_db = clamp_d(10.0 * std::log10(e_early / std::max(e_late, 1e-12)), -12.0, 14.0);

    prof.ambient_rms = amb_rms;
    prof.ambient_rms_db = 20.0 * std::log10(std::max(amb_rms, 1e-8));
    prof.speech_rms = sp_rms;
    prof.ambient_snr_db = 20.0 * std::log10(std::max(sp_rms, 1e-8) / std::max(amb_rms, 1e-8));
    prof.ambient_freqs = std::move(amb_freqs);
    prof.ambient_psd = std::move(amb_psd);
    prof.n_decay_segments = total_segs;
    prof.early_hom_16k = std::move(cep.early_hom_16k);
    prof.early_taps = std::move(cep.early_taps);
    prof.modal_freqs = std::move(cep.modal_freqs);
    prof.modal_db = std::move(cep.modal_db);
    prof.cue_wpe48_db = wpe48_db;
    prof.cue_env_cv = mtf.env_cv;
    prof.cue_log_std = mtf.log_std;
    prof.cue_rip_u_db = cep.rip_u_db;

    // 3-band ambient air modulation depth across quietest 15% frames
    size_t k15 = std::max<size_t>(4, static_cast<size_t>(std::llround(0.15 * static_cast<double>(nf_a))));
    const double mb[3][3] = {{30.0, 250.0, 0.65}, {250.0, 1800.0, 0.45}, {1800.0, sr * 0.46, 0.55}};
    for (int b = 0; b < 3; ++b) {
        std::vector<size_t> bidx;
        for (size_t k = 0; k < nb_a; ++k) {
            if (prof.ambient_freqs[k] >= mb[b][0] && prof.ambient_freqs[k] < mb[b][1]) bidx.push_back(k);
        }
        if (!bidx.empty() && k15 >= 4 && k15 <= nf_a) {
            std::vector<double> sub_db(k15);
            double m = 0.0;
            for (size_t i = 0; i < k15; ++i) {
                size_t row = ord_a[i] * nb_a;
                double s = 1e-18;
                for (size_t k : bidx) s += st_amb.power[row + k];
                sub_db[i] = 10.0 * std::log10(s);
                m += sub_db[i];
            }
            m /= static_cast<double>(k15);
            double v = 0.0;
            for (double d : sub_db) v += (d - m) * (d - m);
            prof.ambient_mod_db[b] = clamp_d(std::sqrt(v / static_cast<double>(k15)) * 0.38, 0.40, 1.50);
        } else {
            prof.ambient_mod_db[b] = mb[b][2];
        }
    }
    prof.valid = true;
    return prof;
}

DereverbResult dereverb_wpe(const std::vector<double>& audio_in, int sr,
                            double strength, bool auto_gate) {
    DereverbResult res;
    auto audio = sanitize_audio(audio_in);
    if (sr < 8000 || strength <= 1e-4 || audio.size() < static_cast<size_t>(0.35 * sr)) {
        res.audio = std::move(audio);
        res.effective_strength = 0.0;
        res.source_wpe_db = 40.0;
        return res;
    }

    size_t max_probe = static_cast<size_t>(std::llround(5.0 * sr));
    std::vector<double> x_probe;
    if (audio.size() > max_probe) {
        size_t p0 = (audio.size() - max_probe) / 2;
        x_probe.assign(audio.begin() + static_cast<std::ptrdiff_t>(p0),
                       audio.begin() + static_cast<std::ptrdiff_t>(p0 + max_probe));
    } else {
        x_probe = audio;
    }
    int sr16 = sr > 18000 ? 16000 : sr;
    std::vector<double> x16 = sr > 18000 ? resample_sinc(x_probe, sr, 16000) : x_probe;
    auto [src_wpe_db, _] = nakatani_wpe_features(x16, sr16, 48.0, 160.0, 2);
    double gate = auto_gate ? clamp_d((25.5 - src_wpe_db) / 6.0, 0.0, 1.0) : 1.0;
    double eff = clamp_d(strength * gate, 0.0, 1.0);
    res.source_wpe_db = src_wpe_db;
    if (eff <= 0.02) {
        res.audio = audio;
        res.effective_strength = 0.0;
        return res;
    }

    bool is_hi_sr = sr > 24000;
    size_t n_fft = is_hi_sr ? 1024 : 512;
    size_t hop = is_hi_sr ? 512 : 128;
    size_t delay = 2;
    size_t taps = is_hi_sr ? 12 : 16;
    auto win = make_hann(n_fft);
    if (is_hi_sr) for (double& v : win) v = std::sqrt(v);

    std::vector<double> xp(audio.size() + 2 * n_fft, 0.0);
    std::copy(audio.begin(), audio.end(), xp.begin() + static_cast<std::ptrdiff_t>(n_fft));
    auto Y = stft_complex(xp, n_fft, hop, &win);
    size_t n_f = Y.n_frames, n_bins = Y.n_bins;
    auto freqs = rfft_freqs(n_fft, sr);

    std::vector<double> fe(n_f, 0.0);
    for (size_t f = 0; f < n_f; ++f) {
        double s = 0.0;
        for (size_t k = 0; k < n_bins; ++k) {
            double rr = Y.re[f * n_bins + k], ii = Y.im[f * n_bins + k];
            s += rr * rr + ii * ii;
        }
        fe[f] = s;
    }
    std::vector<size_t> order(n_f);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fe[a] < fe[b]; });
    size_t k_low = std::max<size_t>(3, static_cast<size_t>(std::llround(0.06 * static_cast<double>(n_f))));
    std::vector<double> src_amb(n_bins, 0.0);
    for (size_t i = 0; i < k_low; ++i) {
        size_t row = order[i] * n_bins;
        for (size_t k = 0; k < n_bins; ++k) {
            double rr = Y.re[row + k], ii = Y.im[row + k];
            src_amb[k] += (rr * rr + ii * ii) / static_cast<double>(k_low);
        }
    }
    double amb_tot = 1e-18;
    for (double v : src_amb) amb_tot += v;
    double src_snr_db = 10.0 * std::log10((percentile_vec(fe, 92.0) + 1e-18) / amb_tot);

    std::vector<double> x_re = Y.re, x_im = Y.im;
    size_t start_t = delay + taps;
    if (n_f > start_t + 8) {
        size_t n_t = n_f - start_t;
        double f_max = std::min(7800.0, sr * 0.46);
        std::vector<double> yc_re(n_f), yc_im(n_f), pow_y(n_t), lam(n_t), inv_lam(n_t);
        std::vector<double> aw_re(n_t), aw_im(n_t), xf_re(n_t), xf_im(n_t);
        std::vector<double> r_re(taps * taps), r_im(taps * taps);
        std::vector<double> b_re(taps), b_im(taps), g_re(taps), g_im(taps);

        for (size_t fi = 0; fi < n_bins; ++fi) {
            if (freqs[fi] < 70.0 || freqs[fi] > f_max) continue;
            for (size_t f = 0; f < n_f; ++f) {
                yc_re[f] = Y.re[f * n_bins + fi];
                yc_im[f] = Y.im[f * n_bins + fi];
            }
            double mean_p = 0.0;
            for (size_t t = 0; t < n_t; ++t) {
                double rr = yc_re[start_t + t], ii = yc_im[start_t + t];
                pow_y[t] = rr * rr + ii * ii;
                mean_p += pow_y[t];
            }
            mean_p /= static_cast<double>(n_t);
            double floor_f = std::max({mean_p * 1e-4, src_amb[fi] * 1.2, 1e-12});
            for (size_t t = 0; t < n_t; ++t) lam[t] = std::max(pow_y[t], floor_f);

            for (int it = 0; it < 3; ++it) {
                for (size_t t = 0; t < n_t; ++t) {
                    double l0 = lam[t > 0 ? t - 1 : 0];
                    double l1 = lam[t];
                    double l2 = lam[t + 1 < n_t ? t + 1 : n_t - 1];
                    inv_lam[t] = 1.0 / std::max(0.25 * l0 + 0.5 * l1 + 0.25 * l2, floor_f);
                }
                for (size_t l1 = 0; l1 < taps; ++l1) {
                    size_t off1 = start_t - delay - l1;
                    double sbr = 0.0, sbi = 0.0, diag = 0.0;
                    for (size_t t = 0; t < n_t; ++t) {
                        double w = inv_lam[t];
                        double y1r = yc_re[off1 + t], y1i = yc_im[off1 + t];
                        double ar = y1r * w, ai = -y1i * w;
                        aw_re[t] = ar;
                        aw_im[t] = ai;
                        diag += (y1r * y1r + y1i * y1i) * w;
                        double yr = yc_re[start_t + t], yi = yc_im[start_t + t];
                        sbr += ar * yr - ai * yi;
                        sbi += ar * yi + ai * yr;
                    }
                    b_re[l1] = sbr;
                    b_im[l1] = sbi;
                    r_re[l1 * taps + l1] = diag;
                    r_im[l1 * taps + l1] = 0.0;
                    for (size_t l2 = l1 + 1; l2 < taps; ++l2) {
                        size_t off2 = start_t - delay - l2;
                        double srr = 0.0, sri = 0.0;
                        for (size_t t = 0; t < n_t; ++t) {
                            double c_r = yc_re[off2 + t], c_i = yc_im[off2 + t];
                            srr += aw_re[t] * c_r - aw_im[t] * c_i;
                            sri += aw_re[t] * c_i + aw_im[t] * c_r;
                        }
                        r_re[l1 * taps + l2] = srr;
                        r_im[l1 * taps + l2] = sri;
                        r_re[l2 * taps + l1] = srr;
                        r_im[l2 * taps + l1] = -sri;
                    }
                }
                double tr = 0.0;
                for (size_t l = 0; l < taps; ++l) tr += r_re[l * taps + l];
                double reg = 0.02 * (tr / static_cast<double>(taps)) + 1e-12;
                for (size_t l = 0; l < taps; ++l) r_re[l * taps + l] += reg;

                solve_hermitian_cholesky(r_re.data(), r_im.data(), b_re.data(), b_im.data(),
                                         taps, g_re.data(), g_im.data());

                for (size_t t = 0; t < n_t; ++t) {
                    double pr = 0.0, pi = 0.0;
                    for (size_t l = 0; l < taps; ++l) {
                        size_t idx = start_t + t - delay - l;
                        pr += yc_re[idx] * g_re[l] - yc_im[idx] * g_im[l];
                        pi += yc_re[idx] * g_im[l] + yc_im[idx] * g_re[l];
                    }
                    double xr = yc_re[start_t + t] - pr, xi = yc_im[start_t + t] - pi;
                    xf_re[t] = xr;
                    xf_im[t] = xi;
                    lam[t] = std::max(xr * xr + xi * xi, floor_f);
                }
            }
            double om = 1.0 - eff;
            for (size_t t = 0; t < n_t; ++t) {
                double mag_y = std::sqrt(pow_y[t] + 1e-18);
                double mag_x = std::hypot(xf_re[t], xf_im[t]);
                double rat = clamp_d(mag_x / mag_y, 0.12, 1.0);
                double sc = (rat * mag_y) / (mag_x + 1e-18);
                size_t pos = (start_t + t) * n_bins + fi;
                x_re[pos] = om * yc_re[start_t + t] + eff * (xf_re[t] * sc);
                x_im[pos] = om * yc_im[start_t + t] + eff * (xf_im[t] * sc);
            }
        }
    }

    if (src_snr_db < 38.0) {
        std::vector<double> g_prev(n_bins, 1.0);
        double om = 1.0 - eff;
        for (size_t f = 0; f < n_f; ++f) {
            size_t row = f * n_bins;
            for (size_t k = 0; k < n_bins; ++k) {
                double rr = x_re[row + k], ii = x_im[row + k];
                double px = rr * rr + ii * ii;
                double g_raw = clamp_d((px - 1.15 * src_amb[k]) / (px + 1e-18), 0.10, 1.0);
                double g_sm = (f == 0) ? g_raw : (0.60 * g_prev[k] + 0.40 * g_raw);
                g_prev[k] = g_sm;
                double g_eff = om + eff * std::sqrt(g_sm);
                x_re[row + k] = rr * g_eff;
                x_im[row + k] = ii * g_eff;
            }
        }
    }

    RealFftPlan plan(n_fft);
    std::vector<double> z_re(n_fft / 2), z_im(n_fft / 2), frame(n_fft);
    std::vector<double> out(xp.size(), 0.0), w_acc(xp.size(), 0.0);
    for (size_t f = 0; f < n_f; ++f) {
        plan.irfft(&x_re[f * n_bins], &x_im[f * n_bins], frame.data(), z_re.data(), z_im.data());
        size_t s = f * hop;
        for (size_t i = 0; i < n_fft; ++i) {
            out[s + i] += frame[i] * win[i];
            w_acc[s + i] += win[i] * win[i];
        }
    }
    res.audio.resize(audio.size());
    for (size_t i = 0; i < audio.size(); ++i) {
        res.audio[i] = out[n_fft + i] / std::max(w_acc[n_fft + i], 1e-12);
    }
    res.effective_strength = eff;
    return res;
}

std::vector<double> synthesize_room_ir(const RoomProfile& profile, int sr, uint32_t seed) {
    Mulberry32 rng(seed);
    double max_rt60 = profile.rt60_speech_mean;
    for (double v : profile.rt60_vals) max_rt60 = std::max(max_rt60, v);
    double ir_dur = clamp_d(max_rt60 * 1.15, 0.24, 3.6);
    size_t n = std::max<size_t>(512, static_cast<size_t>(std::llround(ir_dur * sr)));
    size_t n_fft = next_pow2(n);
    auto freqs = rfft_freqs(n_fft, sr);
    size_t bins = freqs.size();

    std::vector<double> fcs;
    for (double fc : kOctaveBands) if (fc * std::sqrt(2.0) < sr * 0.48) fcs.push_back(fc);
    if (fcs.empty()) fcs = {500.0, 1000.0, 2000.0};
    std::vector<double> log_c(fcs.size());
    for (size_t i = 0; i < fcs.size(); ++i) log_c[i] = std::log2(fcs[i]);
    std::vector<double> log_f(bins);
    for (size_t k = 0; k < bins; ++k) log_f[k] = std::log2(std::max(freqs[k], 20.0));

    std::vector<double> late_ramp(n, 0.0);
    size_t r0 = static_cast<size_t>(std::floor(0.044 * sr));
    size_t r1 = std::min(n, static_cast<size_t>(std::ceil(0.062 * sr)));
    for (size_t i = r0; i < r1; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(sr);
        late_ramp[i] = (t <= 0.044) ? 0.0 : (t >= 0.062 ? 1.0 : std::pow((t - 0.044) / 0.018, 1.3));
    }
    for (size_t i = r1; i < n; ++i) late_ramp[i] = 1.0;

    auto lookup_rt = [&](double fc) {
        size_t m = std::min(profile.rt60_freqs.size(), profile.rt60_vals.size());
        for (size_t i = 0; i < m; ++i) {
            if (std::abs(profile.rt60_freqs[i] - fc) < 1.0) return profile.rt60_vals[i];
        }
        return profile.rt60_speech_mean;
    };

    RealFftPlan plan(n_fft);
    std::vector<double> z_re(n_fft / 2), z_im(n_fft / 2);
    std::vector<double> n_re(bins), n_im(bins), band_noise(n_fft), noise_buf(n), bw(bins);
    std::vector<double> late_tail(n, 0.0);

    for (size_t bi = 0; bi < fcs.size(); ++bi) {
        double fc = fcs[bi], lc = log_c[bi];
        for (size_t k = 0; k < bins; ++k) {
            double lf = log_f[k];
            double w = 0.0;
            if (bi == 0) {
                double hi = fcs.size() > 1 ? log_c[1] : lc + 1.0;
                w = lf <= lc ? 1.0 : (lf < hi ? 0.5 * (1.0 + std::cos(kPi * (lf - lc) / (hi - lc))) : 0.0);
            } else if (bi + 1 == fcs.size()) {
                double lo = log_c[bi - 1];
                w = lf >= lc ? 1.0 : (lf > lo ? 0.5 * (1.0 + std::cos(kPi * (lc - lf) / (lc - lo))) : 0.0);
            } else {
                double lo = log_c[bi - 1], hi = log_c[bi + 1];
                if (lf > lo && lf <= lc) w = 0.5 * (1.0 + std::cos(kPi * (lc - lf) / (lc - lo)));
                else if (lf > lc && lf < hi) w = 0.5 * (1.0 + std::cos(kPi * (lf - lc) / (hi - lc)));
            }
            bw[k] = w;
        }
        for (size_t i = 0; i < n; ++i) noise_buf[i] = rng.gaussian();
        plan.rfft(noise_buf.data(), n, n_re.data(), n_im.data(), z_re.data(), z_im.data());
        for (size_t k = 0; k < bins; ++k) { n_re[k] *= bw[k]; n_im[k] *= bw[k]; }
        plan.irfft(n_re.data(), n_im.data(), band_noise.data(), z_re.data(), z_im.data());

        double rt_b = clamp_d(lookup_rt(fc), 0.06, 4.0);
        double step_dec = std::exp(-6.90775527898 / (rt_b * static_cast<double>(sr)));
        double dec = std::exp(-6.90775527898 * static_cast<double>(r0) / (rt_b * static_cast<double>(sr)));
        for (size_t i = r0; i < n; ++i) {
            late_tail[i] += band_noise[i] * dec * late_ramp[i];
            dec *= step_dec;
        }
    }

    double tau_e = clamp_d(profile.rt60_speech_mean * 0.055, 0.012, 0.038);
    size_t n_guard = std::max<size_t>(2, static_cast<size_t>(std::llround(0.0026 * sr)));
    std::vector<double> early_diff(n, 0.0);
    for (size_t i = n_guard; i < n; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(sr);
        double dec = std::exp(-(t - 0.0026) / tau_e);
        double tail_cut = t <= 0.046 ? 1.0 : std::exp(-(t - 0.046) / 0.006);
        early_diff[i] = rng.gaussian() * dec * tail_cut;
    }
    early_diff = allpass_diffuse(early_diff, std::max<size_t>(9, static_cast<size_t>(std::llround(0.0013 * sr))), 0.45);
    early_diff = allpass_diffuse(early_diff, std::max<size_t>(13, static_cast<size_t>(std::llround(0.0021 * sr))), 0.40);
    for (size_t i = 0; i < n_guard; ++i) early_diff[i] = 0.0;

    std::vector<double> early = early_diff;
    double rt_gate = clamp_d((1.65 - profile.rt60_speech_mean) / 0.60, 0.0, 1.0);
    if (!profile.early_hom_16k.empty() && rt_gate > 0.01) {
        std::vector<double> h_hom = (sr != 16000) ? resample_sinc(profile.early_hom_16k, 16000, sr)
                                                  : profile.early_hom_16k;
        std::vector<double> es(n, 0.0);
        size_t m_len = std::min(n, h_hom.size());
        for (size_t i = n_guard; i < m_len; ++i) es[i] = h_hom[i];
        double es_e = 0.0;
        for (double v : es) es_e += v * v;
        if (es_e > 1e-12) {
            double wet_w = clamp_d((7.5 - profile.drr_db) / 11.0, 0.35, 1.0);
            double eff_mix = clamp_d(0.92 * wet_w * rt_gate, 0.0, 0.96);
            std::vector<double> ed_re(bins), ed_im(bins), es_re(bins), es_im(bins);
            plan.rfft(early_diff.data(), n, ed_re.data(), ed_im.data(), z_re.data(), z_im.data());
            plan.rfft(es.data(), n, es_re.data(), es_im.data(), z_re.data(), z_im.data());
            double ed_b = 1e-15, es_b = 1e-15;
            std::vector<double> in_b(bins);
            for (size_t k = 0; k < bins; ++k) {
                double ib = clamp_d((freqs[k] - 100.0) / 60.0, 0.0, 1.0) *
                            clamp_d((5500.0 - freqs[k]) / 400.0, 0.0, 1.0);
                in_b[k] = ib;
                if (ib > 0.0) {
                    ed_b += (ed_re[k] * ed_re[k] + ed_im[k] * ed_im[k]) * ib;
                    es_b += (es_re[k] * es_re[k] + es_im[k] * es_im[k]) * ib;
                }
            }
            double spec_scale = std::sqrt(ed_b / es_b);
            double sq1 = std::sqrt(1.0 - eff_mix);
            double sq2 = std::sqrt(eff_mix) * spec_scale;
            for (size_t k = 0; k < bins; ++k) {
                double ib = in_b[k];
                double wd = 1.0 - ib + ib * sq1;
                double ws = ib * sq2;
                n_re[k] = ed_re[k] * wd + es_re[k] * ws;
                n_im[k] = ed_im[k] * wd + es_im[k] * ws;
            }
            plan.irfft(n_re.data(), n_im.data(), band_noise.data(), z_re.data(), z_im.data());
            early.assign(band_noise.begin(), band_noise.begin() + static_cast<std::ptrdiff_t>(n));
            for (size_t i = 0; i < n_guard; ++i) early[i] = 0.0;
        }
    }

    double e_rev_tot = std::pow(10.0, -clamp_d(profile.drr_db, -12.0, 20.0) / 10.0);
    double e_tot = 1.0 + e_rev_tot;
    double e_late_tgt = std::min(e_rev_tot * 0.96, std::max(e_rev_tot * 0.01, e_tot / (1.0 + std::pow(10.0, clamp_d(profile.c50_db, -6.0, 28.0) / 10.0))));
    double e_early_tgt = std::max(1e-8, e_rev_tot - e_late_tgt);

    double ee = 1e-15, el = 1e-15;
    for (size_t i = 0; i < n; ++i) { ee += early[i] * early[i]; el += late_tail[i] * late_tail[i]; }
    double ge = std::sqrt(e_early_tgt / ee), gl = std::sqrt(e_late_tgt / el);

    std::vector<double> reverb(n, 0.0);
    for (size_t i = n_guard; i < n; ++i) reverb[i] = early[i] * ge + late_tail[i] * gl;

    size_t n_fade = std::min(n / 5, static_cast<size_t>(std::llround(0.030 * sr)));
    if (n_fade > 2) {
        for (size_t i = 0; i < n_fade; ++i) {
            reverb[n - n_fade + i] *= 1.0 - static_cast<double>(i) / static_cast<double>(n_fade - 1);
        }
    }

    plan.rfft(reverb.data(), n, n_re.data(), n_im.data(), z_re.data(), z_im.data());
    double sb_sum = 0.0;
    size_t sb_cnt = 0;
    for (size_t k = 0; k < bins; ++k) {
        if (freqs[k] >= 125.0 && freqs[k] <= 4000.0) {
            sb_sum += n_re[k] * n_re[k] + n_im[k] * n_im[k];
            ++sb_cnt;
        }
    }
    double e_rev_sb = sb_sum / static_cast<double>(std::max<size_t>(sb_cnt, 1)) + 1e-15;
    double rev_scale = std::sqrt(e_rev_tot / e_rev_sb);

    std::vector<double> ir(n, 0.0);
    ir[0] = 1.0;
    double norm_e = 1.0;
    for (size_t i = 1; i < n; ++i) {
        ir[i] = reverb[i] * rev_scale;
        norm_e += ir[i] * ir[i];
    }
    double inv_n = 1.0 / std::sqrt(norm_e + 1e-15);
    for (double& v : ir) v *= inv_n;
    return ir;
}

static std::vector<double> solve_spd_cholesky(const std::vector<double>& A, const std::vector<double>& b, size_t m) {
    std::vector<double> L(m * m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = A[i * m + j];
            for (size_t k = 0; k < j; ++k) s -= L[i * m + k] * L[j * m + k];
            L[i * m + j] = (i == j) ? std::sqrt(std::max(s, 1e-18)) : (s / L[j * m + j]);
        }
    }
    std::vector<double> y(m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        double s = b[i];
        for (size_t k = 0; k < i; ++k) s -= L[i * m + k] * y[k];
        y[i] = s / L[i * m + i];
    }
    std::vector<double> x(m, 0.0);
    for (size_t ii = m; ii > 0; --ii) {
        size_t i = ii - 1;
        double s = y[i];
        for (size_t k = i + 1; k < m; ++k) s -= L[k * m + i] * x[k];
        x[i] = s / L[i * m + i];
    }
    return x;
}

EqResult fit_minimum_phase_eq(const RoomProfile& ref_profile,
                              const std::vector<double>& adr_after_ir, int sr,
                              double eq_strength, double max_gain_db) {
    EqResult out;
    size_t n_fft_l = sr <= 24000 ? 1024 : 2048;
    auto st_l = stft_power(adr_after_ir, n_fft_l, n_fft_l / 4);
    std::vector<double> adr_ltas;
    double t_adr = compute_third_octave_ltas_from_stft(st_l, sr, nullptr, nullptr, out.eq_freqs, adr_ltas);
    if (out.eq_freqs.empty() || ref_profile.ltas_freqs.empty() ||
        ref_profile.ltas_freqs.size() != ref_profile.ltas_db.size()) {
        out.eq_fir = {1.0};
        return out;
    }

    size_t B = out.eq_freqs.size();
    std::vector<double> log_af(B), log_rf(ref_profile.ltas_freqs.size());
    for (size_t i = 0; i < B; ++i) log_af[i] = std::log2(out.eq_freqs[i]);
    for (size_t i = 0; i < ref_profile.ltas_freqs.size(); ++i) log_rf[i] = std::log2(ref_profile.ltas_freqs[i]);
    auto ref_ltas = interp1d(log_af, log_rf, ref_profile.ltas_db, ref_profile.ltas_db.front(), ref_profile.ltas_db.back());

    double mid_ref_sum = 0.0, mid_adr_sum = 0.0, all_ref_sum = 0.0, all_adr_sum = 0.0;
    size_t mid_cnt = 0;
    double hi_lim = std::min(4000.0, sr * 0.42);
    for (size_t i = 0; i < B; ++i) {
        all_ref_sum += ref_ltas[i];
        all_adr_sum += adr_ltas[i];
        if (out.eq_freqs[i] >= 250.0 && out.eq_freqs[i] <= hi_lim) {
            mid_ref_sum += ref_ltas[i];
            mid_adr_sum += adr_ltas[i];
            ++mid_cnt;
        }
    }
    double ref_mid = mid_cnt > 0 ? mid_ref_sum / static_cast<double>(mid_cnt) : all_ref_sum / static_cast<double>(B);
    double adr_mid = mid_cnt > 0 ? mid_adr_sum / static_cast<double>(mid_cnt) : all_adr_sum / static_cast<double>(B);

    std::vector<double> raw_d(B), w(B, 1.0);
    for (size_t i = 0; i < B; ++i) {
        raw_d[i] = (ref_ltas[i] - ref_mid) - (adr_ltas[i] - adr_mid);
        double fc = out.eq_freqs[i];
        double wi = 1.0;
        if (fc < 90.0) wi = std::max(0.0, std::pow(fc / 90.0, 2.0)) * 0.25;
        else if (fc > 6300.0) wi = clamp_d((9000.0 - fc) / 2700.0, 0.0, 1.0) * std::pow(6300.0 / fc, 1.2);
        double rel_min = std::min(ref_ltas[i] - ref_mid, adr_ltas[i] - adr_mid);
        if (rel_min < -28.0) wi *= clamp_d((rel_min + 40.0) / 12.0, 0.0, 1.0);
        w[i] = wi;
    }

    double t_eff = std::min(std::max(ref_profile.ref_active_s > 0.0 ? ref_profile.ref_active_s : 3.5, 0.4), std::max(t_adr, 0.4));
    double dur_scale = std::pow(3.0 / std::max(t_eff, 0.6), 1.5);
    double lam_d2 = 2.5 * dur_scale;
    double lam_r = 0.04 * dur_scale;

    if (B >= 3) {
        std::vector<double> A(B * B, 0.0), rhs(B, 0.0);
        for (size_t i = 0; i < B; ++i) {
            A[i * B + i] = w[i] + lam_r;
            rhs[i] = w[i] * raw_d[i];
        }
        for (size_t i = 0; i + 1 < B; ++i) {
            double w_pair = std::min(w[i], w[i + 1]);
            if (w_pair < 0.35) {
                double ld1 = 2.5 * dur_scale * (1.0 - w_pair / 0.35);
                A[i * B + i] += ld1;
                A[i * B + (i + 1)] -= ld1;
                A[(i + 1) * B + i] -= ld1;
                A[(i + 1) * B + (i + 1)] += ld1;
            }
        }
        for (size_t i = 0; i + 2 < B; ++i) {
            A[i * B + i] += lam_d2;
            A[i * B + (i + 1)] -= 2.0 * lam_d2;
            A[i * B + (i + 2)] += lam_d2;
            A[(i + 1) * B + i] -= 2.0 * lam_d2;
            A[(i + 1) * B + (i + 1)] += 4.0 * lam_d2;
            A[(i + 1) * B + (i + 2)] -= 2.0 * lam_d2;
            A[(i + 2) * B + i] += lam_d2;
            A[(i + 2) * B + (i + 1)] -= 2.0 * lam_d2;
            A[(i + 2) * B + (i + 2)] += lam_d2;
        }
        out.eq_delta_db = solve_spd_cholesky(A, rhs, B);
    } else {
        out.eq_delta_db = raw_d;
    }

    if (mid_cnt > 0) {
        double ms = 0.0;
        for (size_t i = 0; i < B; ++i) if (out.eq_freqs[i] >= 250.0 && out.eq_freqs[i] <= hi_lim) ms += out.eq_delta_db[i];
        double mm = ms / static_cast<double>(mid_cnt);
        for (double& v : out.eq_delta_db) v -= mm;
    }
    double cap = std::min(max_gain_db, 12.0);
    double inv_cap = 1.0 / std::max(cap, 1e-6);
    for (double& v : out.eq_delta_db) v = cap * std::tanh(v * eq_strength * inv_cap);

    out.eq_fir = synthesize_eq_fir_from_delta(out.eq_freqs, out.eq_delta_db, sr, 1.0, max_gain_db);
    return out;
}

double scale_eq_delta_db(double eq_delta_db, double scale, double max_gain_db) {
    double cap = std::min(max_gain_db, 12.0);
    double inv_cap = 1.0 / std::max(cap, 1e-6);
    if (std::abs(scale - 1.0) < 1e-9) return clamp_d(eq_delta_db, -cap, cap);
    if (scale <= 1e-6) return 0.0;
    double u = clamp_d(eq_delta_db * inv_cap, -0.999999, 0.999999);
    double pre = cap * std::atanh(u);
    return cap * std::tanh(pre * scale * inv_cap);
}

std::vector<double> synthesize_eq_fir_from_delta(const std::vector<double>& eq_freqs,
                                                 const std::vector<double>& eq_delta_db,
                                                 int sr, double scale, double max_gain_db) {
    if (eq_freqs.empty() || eq_freqs.size() != eq_delta_db.size() || scale <= 1e-4) {
        return {1.0};
    }
    std::vector<double> log_af(eq_freqs.size()), scaled_db(eq_delta_db.size());
    for (size_t i = 0; i < eq_freqs.size(); ++i) {
        log_af[i] = std::log2(std::max(eq_freqs[i], 20.0));
        scaled_db[i] = scale_eq_delta_db(eq_delta_db[i], scale, max_gain_db);
    }
    size_t n_fft = sr <= 24000 ? 2048 : 4096;
    size_t n_taps = sr <= 24000 ? 1024 : 2048;
    auto fft_freqs = rfft_freqs(n_fft, sr);
    std::vector<double> log_ff(fft_freqs.size());
    for (size_t k = 0; k < fft_freqs.size(); ++k) log_ff[k] = std::log2(std::max(fft_freqs[k], 20.0));
    auto interp_db = interp1d(log_ff, log_af, scaled_db, scaled_db.front(), scaled_db.back());
    std::vector<double> mag(interp_db.size());
    for (size_t k = 0; k < mag.size(); ++k) mag[k] = std::pow(10.0, interp_db[k] / 20.0);
    return minimum_phase_fir_from_mag(mag, n_taps);
}

std::vector<double> synthesize_room_tone(const std::vector<double>& ambient_psd,
                                         const std::vector<double>& ambient_freqs,
                                         double ambient_rms, double duration_s, int sr,
                                         uint32_t seed, std::array<double, 3> mod_depths) {
    size_t n_fft = sr <= 24000 ? 2048 : 4096;
    size_t n_total = std::max(n_fft, static_cast<size_t>(std::llround(duration_s * sr)));
    if (ambient_rms <= 1e-8 || ambient_psd.empty()) return std::vector<double>(n_total, 0.0);

    Mulberry32 rng(seed);
    size_t hop = n_fft / 4;
    auto freqs = rfft_freqs(n_fft, sr);
    size_t bins = freqs.size();
    auto psd_grid = interp1d(freqs, ambient_freqs, ambient_psd, 0.0, 0.0);
    psd_grid[0] = 0.0;
    for (double& v : psd_grid) if (v < 0.0) v = 0.0;

    std::vector<double> stoch_psd = psd_grid;
    struct TonalCand { double prom; size_t k; double t_pow; double med; };
    std::vector<TonalCand> tonal_cands;
    double mean_psd = 0.0;
    for (double v : psd_grid) mean_psd += v;
    mean_psd = mean_psd / static_cast<double>(bins) + 1e-18;
    double f_tonal_max = std::min(8000.0, 0.45 * static_cast<double>(sr));
    std::vector<double> tmp;
    for (size_t k = 1; k + 1 < bins; ++k) {
        if (freqs[k] >= 40.0 && freqs[k] <= f_tonal_max && psd_grid[k] > mean_psd * 1e-3) {
            size_t lo = k > 7 ? k - 7 : 1;
            size_t hi = std::min(bins - 1, k + 8);
            tmp.assign(psd_grid.begin() + static_cast<std::ptrdiff_t>(lo),
                       psd_grid.begin() + static_cast<std::ptrdiff_t>(hi));
            double med = median_vec(tmp);
            if (psd_grid[k] > 4.0 * std::max(med, 1e-18)) {
                tonal_cands.push_back({psd_grid[k] / std::max(med, 1e-18), k, psd_grid[k] - med, med});
            }
        }
    }
    std::sort(tonal_cands.begin(), tonal_cands.end(), [](const TonalCand& a, const TonalCand& b) {
        if (a.prom != b.prom) return a.prom > b.prom;
        return a.k < b.k;
    });
    std::vector<std::pair<size_t, double>> tonal_bins;
    size_t n_pick = std::min<size_t>(16, tonal_cands.size());
    for (size_t ti = 0; ti < n_pick; ++ti) {
        tonal_bins.push_back({tonal_cands[ti].k, tonal_cands[ti].t_pow});
        stoch_psd[tonal_cands[ti].k] = tonal_cands[ti].med;
    }

    std::vector<double> mag_grid(bins);
    for (size_t k = 0; k < bins; ++k) mag_grid[k] = std::sqrt(std::max(stoch_psd[k], 0.0));

    size_t n_frames = (n_total + hop - 1) / hop;
    double dur_eff = static_cast<double>(n_total) / static_cast<double>(sr);
    constexpr double base_rates[3][4] = {
        {0.055, 0.11, 0.19, 0.29},
        {0.065, 0.13, 0.21, 0.31},
        {0.075, 0.15, 0.23, 0.34}};
    std::array<std::vector<double>, 3> band_curves;
    for (int b = 0; b < 3; ++b) {
        band_curves[b].assign(n_frames, 0.0);
        double depth_db = clamp_d(mod_depths[b], 0.0, 2.0);
        if (depth_db <= 1e-4) continue;
        std::vector<double> acc(n_frames, 0.0);
        for (double rate : base_rates[b]) {
            int cyc = std::max(1, static_cast<int>(std::llround(dur_eff * rate)));
            double ph = rng.uniform() * kTwoPi;
            double w = 1.0 / std::sqrt(rate / 0.055);
            for (size_t f = 0; f < n_frames; ++f) {
                acc[f] += std::sin(kTwoPi * static_cast<double>(cyc * f) / static_cast<double>(n_frames) + ph) * w;
            }
        }
        double m = std::accumulate(acc.begin(), acc.end(), 0.0) / static_cast<double>(std::max<size_t>(1, n_frames));
        double var = 0.0;
        for (double v : acc) var += (v - m) * (v - m);
        double sd = std::sqrt(var / static_cast<double>(std::max<size_t>(1, n_frames))) + 1e-12;
        for (size_t f = 0; f < n_frames; ++f) band_curves[b][f] = clamp_d((acc[f] / sd) * depth_db, -2.5, 2.5);
    }

    std::vector<double> w_low(bins), w_mid(bins), w_high(bins);
    for (size_t k = 0; k < bins; ++k) {
        double wl = clamp_d((320.0 - freqs[k]) / 140.0, 0.0, 1.0);
        double wh = clamp_d((freqs[k] - 1400.0) / 800.0, 0.0, 1.0);
        w_low[k] = wl;
        w_high[k] = wh;
        w_mid[k] = clamp_d(1.0 - wl - wh, 0.0, 1.0);
    }

    auto win = make_hann(n_fft);
    RealFftPlan plan(n_fft);
    std::vector<double> z_re(n_fft / 2), z_im(n_fft / 2), frame(n_fft);
    std::vector<double> re_h(bins), im_h(bins);
    std::vector<double> out(n_total, 0.0), w_sq_acc(n_total, 0.0);

    for (size_t f = 0; f < n_frames; ++f) {
        double g0 = std::pow(10.0, band_curves[0][f] / 20.0);
        double g1 = std::pow(10.0, band_curves[1][f] / 20.0);
        double g2 = std::pow(10.0, band_curves[2][f] / 20.0);
        re_h[0] = 0.0; im_h[0] = 0.0;
        re_h[bins - 1] = mag_grid[bins - 1] * g2; im_h[bins - 1] = 0.0;
        for (size_t k = 1; k + 1 < bins; ++k) {
            double ph = rng.uniform() * kTwoPi;
            double m = mag_grid[k] * (w_low[k] * g0 + w_mid[k] * g1 + w_high[k] * g2);
            re_h[k] = m * std::cos(ph);
            im_h[k] = m * std::sin(ph);
        }
        plan.irfft(re_h.data(), im_h.data(), frame.data(), z_re.data(), z_im.data());
        size_t start = (f * hop) % n_total;
        for (size_t i = 0; i < n_fft; ++i) {
            size_t dst = (start + i < n_total) ? (start + i) : (start + i - n_total);
            out[dst] += frame[i] * win[i];
            w_sq_acc[dst] += win[i] * win[i];
        }
    }
    for (size_t i = 0; i < n_total; ++i) out[i] /= std::sqrt(std::max(w_sq_acc[i], 1e-12));

    size_t max_tonal = std::min<size_t>(16, tonal_bins.size());
    for (size_t ti = 0; ti < max_tonal; ++ti) {
        size_t k = tonal_bins[ti].first;
        double t_pow = tonal_bins[ti].second;
        int cyc = std::max(1, static_cast<int>(std::llround(freqs[k] * dur_eff)));
        double amp = (2.0 / static_cast<double>(n_fft)) * std::sqrt(std::max(t_pow, 0.0));
        double ph = rng.uniform() * kTwoPi;
        double step = kTwoPi * static_cast<double>(cyc) / static_cast<double>(n_total);
        for (size_t i = 0; i < n_total; ++i) out[i] += amp * std::cos(step * static_cast<double>(i) + ph);
    }

    double e = 0.0;
    for (double v : out) e += v * v;
    double scale = ambient_rms / (std::sqrt(e / static_cast<double>(n_total)) + 1e-12);
    for (double& v : out) v *= scale;
    return out;
}

MatchResult match_adr(const std::vector<double>& ref_audio,
                      const std::vector<double>& adr_audio, int sr,
                      const MatchOptions& opts) {
    auto t0 = std::chrono::steady_clock::now();
    MatchResult res;
    res.sample_rate = sr;
    if (sr < 8000 || adr_audio.size() < static_cast<size_t>(0.1 * sr)) return res;

    auto clean_adr = sanitize_audio(adr_audio);
    auto dr = dereverb_wpe(clean_adr, sr, clamp_d(opts.deroom_strength, 0.0, 1.0), opts.deroom_auto);
    const auto& adr = dr.audio;
    res.deroom_applied = dr.effective_strength;
    res.source_wpe_db = dr.source_wpe_db;

    RoomProfile prof = opts.cached_profile ? *opts.cached_profile : estimate_room_profile(sanitize_audio(ref_audio), sr);
    if (!prof.valid) return res;
    if (opts.rt60_scale != 1.0 || opts.drr_offset_db != 0.0) {
        for (double& v : prof.rt60_vals) v = clamp_d(v * opts.rt60_scale, 0.08, 3.6);
        prof.rt60_speech_mean = clamp_d(prof.rt60_speech_mean * opts.rt60_scale, 0.08, 3.6);
        prof.drr_db = clamp_d(prof.drr_db + opts.drr_offset_db, -10.0, 18.0);
    }
    res.profile = prof;

    auto ir_eff = synthesize_room_ir(prof, sr, opts.seed);
    if (opts.reverb_strength != 1.0) {
        double rm = clamp_d(opts.reverb_strength, 0.0, 1.5);
        double ne = ir_eff[0] * ir_eff[0];
        for (size_t i = 1; i < ir_eff.size(); ++i) {
            ir_eff[i] *= rm;
            ne += ir_eff[i] * ir_eff[i];
        }
        double inv = 1.0 / std::sqrt(ne + 1e-15);
        for (double& v : ir_eff) v *= inv;
    }
    res.room_ir = ir_eff;

    auto adr_wet = fft_convolve(adr, ir_eff, adr.size());
    auto eq = fit_minimum_phase_eq(prof, adr_wet, sr, opts.eq_strength);
    res.eq_fir = eq.eq_fir;
    res.eq_freqs = eq.eq_freqs;
    res.eq_delta_db = eq.eq_delta_db;

    auto adr_eq_wet = fft_convolve(adr_wet, eq.eq_fir, adr.size());
    auto adr_eq = fft_convolve(adr, eq.eq_fir, adr.size());
    res.wet_reverb_only.resize(adr.size());
    double d0 = ir_eff[0];
    for (size_t i = 0; i < adr.size(); ++i) res.wet_reverb_only[i] = adr_eq_wet[i] - d0 * adr_eq[i];

    double adr_sp_rms = active_speech_rms(adr_eq_wet, sr, 0.0);
    double gain = prof.speech_rms / std::max(adr_sp_rms, 1e-8);
    res.speech_gain = gain;
    for (size_t i = 0; i < adr.size(); ++i) {
        adr_eq_wet[i] *= gain;
        res.wet_reverb_only[i] *= gain;
    }

    double bed_dur = opts.room_tone_duration_s > 0.0
                         ? opts.room_tone_duration_s
                         : std::max(static_cast<double>(adr.size()) / static_cast<double>(sr), 1.0);
    double target_amb_rms = prof.ambient_rms * clamp_d(opts.room_tone_strength, 0.0, 2.0);
    res.room_tone_bed = synthesize_room_tone(
        prof.ambient_psd, prof.ambient_freqs,
        target_amb_rms,
        bed_dur, sr, opts.seed + 17, prof.ambient_mod_db);

    double src_noise_floor_p = 0.0;
    double bed_mix_scale = 1.0;
    size_t frame_len_p = std::max<size_t>(64, static_cast<size_t>(std::llround(0.020 * sr)));
    size_t n_fp = adr_eq.size() / frame_len_p;
    if (n_fp >= 8) {
        std::vector<double> fp_s(n_fp);
        for (size_t f = 0; f < n_fp; ++f) {
            double s = 0.0;
            const double* p = adr_eq.data() + f * frame_len_p;
            for (size_t i = 0; i < frame_len_p; ++i) {
                s += p[i] * p[i];
            }
            fp_s[f] = s / static_cast<double>(frame_len_p);
        }
        std::sort(fp_s.begin(), fp_s.end());
        double idx90 = 0.90 * static_cast<double>(n_fp - 1);
        size_t lo90 = static_cast<size_t>(std::floor(idx90));
        size_t hi90 = std::min(n_fp - 1, lo90 + 1);
        double frac90 = idx90 - static_cast<double>(lo90);
        double sp_p = fp_s[lo90] * (1.0 - frac90) + fp_s[hi90] * frac90;
        size_t k_low = std::max<size_t>(2, static_cast<size_t>(std::llround(0.04 * static_cast<double>(n_fp))));
        double p_low_eq = 0.0;
        for (size_t i = 0; i < k_low; ++i) p_low_eq += fp_s[i];
        p_low_eq /= static_cast<double>(k_low);
        bool is_stationary_floor = fp_s[k_low - 1] <= 4.0 * std::max(fp_s[0], 1e-18);
        if (is_stationary_floor && p_low_eq > 0.0 && p_low_eq < 0.04 * sp_p &&
            (prof.ambient_snr_db < 26.0 || p_low_eq > 0.004 * sp_p)) {
            src_noise_floor_p = p_low_eq;
            if (target_amb_rms > 1e-8 && !ir_eff.empty()) {
                double dir_scale = gain * ir_eff[0];
                double p_low_src = dir_scale * dir_scale * p_low_eq;
                double p_tgt = target_amb_rms * target_amb_rms;
                bed_mix_scale = std::max(0.35, std::sqrt(std::max(0.0, p_tgt - p_low_src) / std::max(p_tgt, 1e-18)));
            }
        }
    }
    res.src_noise_floor_p = src_noise_floor_p;
    res.bed_mix_scale = bed_mix_scale;

    res.matched_audio.resize(adr.size());
    double pk = 0.0;
    for (size_t i = 0; i < adr.size(); ++i) {
        double v = adr_eq_wet[i] + res.room_tone_bed[i % res.room_tone_bed.size()] * bed_mix_scale;
        res.matched_audio[i] = v;
        pk = std::max(pk, std::abs(v));
    }
    if (pk > 0.98) {
        double lim = 0.98 / pk;
        for (size_t i = 0; i < adr.size(); ++i) {
            res.matched_audio[i] *= lim;
            res.wet_reverb_only[i] *= lim;
        }
    }
    res.solve_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// --- Real-Time Causal RLS-WPE (zero audio-thread allocations) ---
void OnlineDereverbWpe::prepare(int sr) {
    sr_ = std::max(8000, sr);
    n_fft_ = sr_ <= 24000 ? 512 : 1024;
    hop_ = n_fft_ / 4;
    n_bins_ = n_fft_ / 2 + 1;
    delay_ = 2;
    taps_ = 6;
    hist_len_ = delay_ + taps_;
    double df = static_cast<double>(sr_) / static_cast<double>(n_fft_);
    k_lo_ = std::max<size_t>(1, static_cast<size_t>(std::llround(80.0 / df)));
    k_hi_ = std::min(n_bins_ - 1, static_cast<size_t>(std::llround(std::min(7500.0, sr_ * 0.45) / df)));
    n_active_bins_ = (k_hi_ >= k_lo_) ? (k_hi_ - k_lo_ + 1) : 0;

    plan_.init(n_fft_);
    win_ = make_hann(n_fft_);
    z_re_.assign(n_fft_ / 2, 0.0);
    z_im_.assign(n_fft_ / 2, 0.0);
    frame_in_.assign(n_fft_, 0.0);
    frame_out_.assign(n_fft_, 0.0);
    spec_re_.assign(n_bins_, 0.0);
    spec_im_.assign(n_bins_, 0.0);
    in_fifo_.assign(n_fft_, 0.0);
    out_ola_.assign(n_fft_, 0.0);

    hist_re_.assign(n_active_bins_ * hist_len_, 0.0);
    hist_im_.assign(n_active_bins_ * hist_len_, 0.0);
    p_re_.assign(n_active_bins_ * taps_ * taps_, 0.0);
    p_im_.assign(n_active_bins_ * taps_ * taps_, 0.0);
    g_re_.assign(n_active_bins_ * taps_, 0.0);
    g_im_.assign(n_active_bins_ * taps_, 0.0);
    smooth_pow_.assign(n_active_bins_, 1e-4);

    yl_re_.assign(taps_, 0.0);
    yl_im_.assign(taps_, 0.0);
    py_re_.assign(taps_, 0.0);
    py_im_.assign(taps_, 0.0);
    k_re_.assign(taps_, 0.0);
    k_im_.assign(taps_, 0.0);
    reset();
}

void OnlineDereverbWpe::reset() {
    std::fill(in_fifo_.begin(), in_fifo_.end(), 0.0);
    std::fill(out_ola_.begin(), out_ola_.end(), 0.0);
    std::fill(hist_re_.begin(), hist_re_.end(), 0.0);
    std::fill(hist_im_.begin(), hist_im_.end(), 0.0);
    std::fill(g_re_.begin(), g_re_.end(), 0.0);
    std::fill(g_im_.begin(), g_im_.end(), 0.0);
    std::fill(p_re_.begin(), p_re_.end(), 0.0);
    std::fill(p_im_.begin(), p_im_.end(), 0.0);
    for (size_t b = 0; b < n_active_bins_; ++b) {
        for (size_t t = 0; t < taps_; ++t) p_re_[b * taps_ * taps_ + t * taps_ + t] = 10.0;
        smooth_pow_[b] = 1e-4;
    }
    fifo_pos_ = 0;
    hist_head_ = 0;
}

void OnlineDereverbWpe::process_frame(double strength) {
    for (size_t i = 0; i < n_fft_; ++i) frame_in_[i] = in_fifo_[i] * win_[i];
    plan_.rfft(frame_in_.data(), n_fft_, spec_re_.data(), spec_im_.data(), z_re_.data(), z_im_.data());

    const double alpha = 0.985;
    const double inv_alpha = 1.0 / alpha;
    const double eff = clamp_d(strength, 0.0, 1.0);
    const double om = 1.0 - eff;

    for (size_t b = 0; b < n_active_bins_; ++b) {
        size_t k = k_lo_ + b;
        double yr = spec_re_[k], yi = spec_im_[k];
        double* hr = &hist_re_[b * hist_len_];
        double* hi = &hist_im_[b * hist_len_];
        double* gr = &g_re_[b * taps_];
        double* gi = &g_im_[b * taps_];
        double* pr = &p_re_[b * taps_ * taps_];
        double* pi = &p_im_[b * taps_ * taps_];

        // Standard Haykin complex RLS with w^H x: y_hat = sum_l conj(g[l]) * x[l]
        double pred_r = 0.0, pred_i = 0.0;
        for (size_t l = 0; l < taps_; ++l) {
            size_t idx = (hist_head_ + hist_len_ - delay_ - l) % hist_len_;
            yl_re_[l] = hr[idx];
            yl_im_[l] = hi[idx];
            // conj(g[l]) * yl[l] = (gr - i gi)(xr + i xi) = (gr*xr + gi*xi) + i(gr*xi - gi*xr)
            pred_r += gr[l] * yl_re_[l] + gi[l] * yl_im_[l];
            pred_i += gr[l] * yl_im_[l] - gi[l] * yl_re_[l];
        }
        double er = yr - pred_r, ei = yi - pred_i;
        double py = yr * yr + yi * yi;
        double pe = er * er + ei * ei;
        smooth_pow_[b] = 0.70 * smooth_pow_[b] + 0.30 * std::max(pe, 1e-8);
        double lam = std::max(smooth_pow_[b], 1e-7);

        // Hermitian Kalman gain: Px = P * x, denom = alpha * lam + Re(x^H * Px), k = Px / denom
        double denom = alpha * lam;
        for (size_t i = 0; i < taps_; ++i) {
            double sr = 0.0, si = 0.0;
            for (size_t j = 0; j < taps_; ++j) {
                double pij_r = pr[i * taps_ + j], pij_i = pi[i * taps_ + j];
                sr += pij_r * yl_re_[j] - pij_i * yl_im_[j];
                si += pij_r * yl_im_[j] + pij_i * yl_re_[j];
            }
            py_re_[i] = sr;
            py_im_[i] = si;
            denom += yl_re_[i] * sr + yl_im_[i] * si;
        }
        double inv_den = 1.0 / std::max(denom, 1e-12);
        for (size_t i = 0; i < taps_; ++i) {
            k_re_[i] = py_re_[i] * inv_den;
            k_im_[i] = py_im_[i] * inv_den;
        }
        // Exact Haykin update: g <- g + k * conj(e)  (so new g^H x = pred + (x^H k) * e -> yr, yi)
        for (size_t i = 0; i < taps_; ++i) {
            double dgr = k_re_[i] * er + k_im_[i] * ei;
            double dgi = k_im_[i] * er - k_re_[i] * ei;
            gr[i] = clamp_d(gr[i] + dgr, -2.5, 2.5);
            gi[i] = clamp_d(gi[i] + dgi, -2.5, 2.5);
        }
        // Strictly Hermitian covariance update: P <- (P - k * (Px)^H) / alpha, symmetrized
        for (size_t i = 0; i < taps_; ++i) {
            for (size_t j = i; j < taps_; ++j) {
                double sub_r = k_re_[i] * py_re_[j] + k_im_[i] * py_im_[j];
                double sub_i = k_im_[i] * py_re_[j] - k_re_[i] * py_im_[j];
                double nr = (pr[i * taps_ + j] - sub_r) * inv_alpha;
                double ni = (pi[i * taps_ + j] - sub_i) * inv_alpha;
                if (i == j) {
                    pr[i * taps_ + i] = clamp_d(nr, 1e-6, 1e3);
                    pi[i * taps_ + i] = 0.0;
                } else {
                    pr[i * taps_ + j] = nr;
                    pi[i * taps_ + j] = ni;
                    pr[j * taps_ + i] = nr;
                    pi[j * taps_ + i] = -ni;
                }
            }
        }

        // Push current observation into circular history
        hr[hist_head_] = yr;
        hi[hist_head_] = yi;

        // Apply safe spectral guard [0.18, 1.0]
        double mag_y = std::sqrt(py + 1e-18);
        double mag_e = std::hypot(er, ei);
        double rat = clamp_d(mag_e / mag_y, 0.18, 1.0);
        double sc = (rat * mag_y) / (mag_e + 1e-18);
        spec_re_[k] = om * yr + eff * (er * sc);
        spec_im_[k] = om * yi + eff * (ei * sc);
    }
    hist_head_ = (hist_head_ + 1) % hist_len_;

    plan_.irfft(spec_re_.data(), spec_im_.data(), frame_out_.data(), z_re_.data(), z_im_.data());
    // Hann 75% overlap-add normalization: sum(w^2) = 1.5
    const double ola_norm = 1.0 / 1.5;
    for (size_t i = 0; i < n_fft_; ++i) out_ola_[i] += frame_out_[i] * win_[i] * ola_norm;
}

void OnlineDereverbWpe::process_block(double* data, size_t n, double strength) {
    if (n_active_bins_ == 0) return;
    for (size_t i = 0; i < n; ++i) {
        double out_s = out_ola_[fifo_pos_];
        out_ola_[fifo_pos_] = 0.0;
        double in_s = std::isfinite(data[i]) ? clamp_d(data[i], -1e6, 1e6) : 0.0;
        in_fifo_[n_fft_ - hop_ + fifo_pos_] = in_s;
        data[i] = out_s;
        if (++fifo_pos_ == hop_) {
            process_frame(strength);
            // Shift input & output FIFOs left by hop_
            std::copy(in_fifo_.begin() + static_cast<std::ptrdiff_t>(hop_), in_fifo_.end(), in_fifo_.begin());
            std::copy(out_ola_.begin() + static_cast<std::ptrdiff_t>(hop_), out_ola_.end(), out_ola_.begin());
            std::fill(out_ola_.end() - static_cast<std::ptrdiff_t>(hop_), out_ola_.end(), 0.0);
            fifo_pos_ = 0;
        }
    }
}

// --- Serialization ---
void serialize_profile(const RoomProfile& p, std::vector<uint8_t>& out) {
    uint8_t valid_flag = p.valid ? 1 : 0;
    write_pod(out, valid_flag);
    if (!p.valid) return;
    int32_t sr = p.sample_rate;
    write_pod(out, sr);
    write_vec(out, p.rt60_freqs);
    write_vec(out, p.rt60_vals);
    write_pod(out, p.rt60_speech_mean);
    write_pod(out, p.drr_db);
    write_pod(out, p.c50_db);
    write_pod(out, p.early_to_late_db);
    write_pod(out, p.ambient_rms);
    write_pod(out, p.ambient_rms_db);
    write_pod(out, p.speech_rms);
    write_pod(out, p.ambient_snr_db);
    write_vec(out, p.ltas_freqs);
    write_vec(out, p.ltas_db);
    write_vec(out, p.ambient_freqs);
    write_vec(out, p.ambient_psd);
    write_vec(out, p.early_hom_16k);
    write_pod(out, p.ambient_mod_db[0]);
    write_pod(out, p.ambient_mod_db[1]);
    write_pod(out, p.ambient_mod_db[2]);
    write_pod(out, p.ref_active_s);
}

bool deserialize_profile(const uint8_t* data, size_t len, size_t& off, RoomProfile& p,
                         bool has_ref_active_s) {
    uint8_t valid_flag = 0;
    if (!read_pod(data, len, off, valid_flag)) return false;
    p = RoomProfile{};
    if (!valid_flag) return true;
    int32_t sr = 48000;
    if (!read_pod(data, len, off, sr)) return false;
    if (sr < 8000 || sr > 384000) return false;
    p.sample_rate = sr;
    if (!read_vec(data, len, off, p.rt60_freqs, 64)) return false;
    if (!read_vec(data, len, off, p.rt60_vals, 64)) return false;
    if (!read_pod(data, len, off, p.rt60_speech_mean)) return false;
    if (!read_pod(data, len, off, p.drr_db)) return false;
    if (!read_pod(data, len, off, p.c50_db)) return false;
    if (!read_pod(data, len, off, p.early_to_late_db)) return false;
    if (!read_pod(data, len, off, p.ambient_rms)) return false;
    if (!read_pod(data, len, off, p.ambient_rms_db)) return false;
    if (!read_pod(data, len, off, p.speech_rms)) return false;
    if (!read_pod(data, len, off, p.ambient_snr_db)) return false;
    if (!read_vec(data, len, off, p.ltas_freqs, 128)) return false;
    if (!read_vec(data, len, off, p.ltas_db, 128)) return false;
    if (!read_vec(data, len, off, p.ambient_freqs, 8192)) return false;
    if (!read_vec(data, len, off, p.ambient_psd, 8192)) return false;
    if (!read_vec(data, len, off, p.early_hom_16k, 8192)) return false;
    if (!read_pod(data, len, off, p.ambient_mod_db[0])) return false;
    if (!read_pod(data, len, off, p.ambient_mod_db[1])) return false;
    if (!read_pod(data, len, off, p.ambient_mod_db[2])) return false;
    if (has_ref_active_s) {
        if (!read_pod(data, len, off, p.ref_active_s)) return false;
    } else {
        p.ref_active_s = 3.5;
    }

    auto all_finite = [](const std::vector<double>& v) {
        for (double x : v) if (!std::isfinite(x)) return false;
        return true;
    };
    if (p.rt60_freqs.empty() || p.rt60_freqs.size() != p.rt60_vals.size() ||
        p.ltas_freqs.empty() || p.ltas_freqs.size() != p.ltas_db.size() ||
        p.ambient_freqs.empty() || p.ambient_freqs.size() != p.ambient_psd.size()) {
        return false;
    }
    if (!all_finite(p.rt60_freqs) || !all_finite(p.rt60_vals) ||
        !all_finite(p.ltas_freqs) || !all_finite(p.ltas_db) ||
        !all_finite(p.ambient_freqs) || !all_finite(p.ambient_psd) ||
        !all_finite(p.early_hom_16k)) {
        return false;
    }
    if (!std::isfinite(p.rt60_speech_mean) || !std::isfinite(p.drr_db) || !std::isfinite(p.c50_db) ||
        !std::isfinite(p.early_to_late_db) || !std::isfinite(p.ambient_rms) || !std::isfinite(p.ambient_rms_db) ||
        !std::isfinite(p.speech_rms) || !std::isfinite(p.ambient_snr_db) ||
        !std::isfinite(p.ambient_mod_db[0]) || !std::isfinite(p.ambient_mod_db[1]) || !std::isfinite(p.ambient_mod_db[2]) ||
        !std::isfinite(p.ref_active_s) || p.ref_active_s <= 0.0 || p.ref_active_s > 36000.0) {
        return false;
    }
    if (p.ambient_rms < 0.0 || p.ambient_rms > 10.0 || p.speech_rms <= 0.0 || p.speech_rms > 100.0 ||
        p.rt60_speech_mean <= 0.0) return false;
    for (double v : p.rt60_vals) if (v <= 0.0 || v > 20.0) return false;
    for (double v : p.ambient_psd) if (v < 0.0 || v > 1e12) return false;

    p.rt60_speech_mean = clamp_d(p.rt60_speech_mean, 0.06, 6.0);
    p.drr_db = clamp_d(p.drr_db, -20.0, 30.0);
    p.c50_db = clamp_d(p.c50_db, -15.0, 35.0);
    p.valid = true;
    return true;
}

// --- Minimal WAV I/O (16/24/32-bit PCM & 32-bit IEEE float, capped at 128 MB) ---
bool load_wav_mono(const std::string& path, std::vector<double>& samples, int& sr) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize fsize = f.tellg();
    if (fsize < 44 || fsize > 128 * 1024 * 1024) return false;
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    if (!f.read(reinterpret_cast<char*>(buf.data()), fsize)) return false;
    if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        return false;
    }
    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t rate = 0;
    size_t data_off = 0, data_size = 0;
    size_t off = 12;
    while (off + 8 <= buf.size()) {
        uint32_t sz = 0;
        std::memcpy(&sz, buf.data() + off + 4, 4);
        if (std::memcmp(buf.data() + off, "fmt ", 4) == 0 && off + 8 + 16 <= buf.size()) {
            std::memcpy(&fmt, buf.data() + off + 8, 2);
            std::memcpy(&ch, buf.data() + off + 10, 2);
            std::memcpy(&rate, buf.data() + off + 12, 4);
            std::memcpy(&bits, buf.data() + off + 22, 2);
            if (fmt == 0xFFFE && sz >= 40 && off + 8 + 26 <= buf.size()) {
                std::memcpy(&fmt, buf.data() + off + 8 + 24, 2);
            }
        } else if (std::memcmp(buf.data() + off, "data", 4) == 0) {
            data_off = off + 8;
            data_size = std::min<size_t>(sz, buf.size() - data_off);
        }
        size_t adv = 8 + static_cast<size_t>(sz) + (sz & 1u);
        if (adv < 8 || off + adv > buf.size()) break;
        off += adv;
    }
    if (data_off == 0 || ch == 0 || ch > 32 || rate < 8000 || rate > 384000) return false;
    bool valid_fmt = (fmt == 1 && (bits == 16 || bits == 24 || bits == 32)) || (fmt == 3 && (bits == 32 || bits == 64));
    if (!valid_fmt) return false;
    size_t bps = bits / 8;
    size_t n_frames = data_size / (bps * ch);
    samples.assign(n_frames, 0.0);
    sr = static_cast<int>(rate);
    const uint8_t* p = buf.data() + data_off;
    for (size_t i = 0; i < n_frames; ++i) {
        double acc = 0.0;
        for (uint16_t c = 0; c < ch; ++c) {
            double v = 0.0;
            if (fmt == 3 && bits == 32) {
                float fv = 0.0f;
                std::memcpy(&fv, p, 4);
                v = std::isfinite(fv) ? static_cast<double>(fv) : 0.0;
            } else if (fmt == 3 && bits == 64) {
                double dv = 0.0;
                std::memcpy(&dv, p, 8);
                v = std::isfinite(dv) ? dv : 0.0;
            } else if (fmt == 1 && bits == 16) {
                int16_t iv = 0;
                std::memcpy(&iv, p, 2);
                v = static_cast<double>(iv) / 32768.0;
            } else if (fmt == 1 && bits == 24) {
                int32_t iv = (static_cast<int32_t>(p[0])) | (static_cast<int32_t>(p[1]) << 8) |
                             (static_cast<int32_t>(static_cast<int8_t>(p[2])) << 16);
                v = static_cast<double>(iv) / 8388608.0;
            } else if (fmt == 1 && bits == 32) {
                int32_t iv = 0;
                std::memcpy(&iv, p, 4);
                v = static_cast<double>(iv) / 2147483648.0;
            }
            p += bps;
            acc += v;
        }
        samples[i] = acc / static_cast<double>(ch);
    }
    return true;
}

bool save_wav_24(const std::string& path, const std::vector<double>& samples, int sr) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t data_sz = static_cast<uint32_t>(samples.size() * 3);
    uint32_t riff_sz = 36 + data_sz;
    uint16_t fmt = 1, ch = 1, align = 3, bits = 24;
    uint32_t fmt_sz = 16, rate = static_cast<uint32_t>(sr), byte_rate = rate * align;
    f.write("RIFF", 4);
    f.write(reinterpret_cast<const char*>(&riff_sz), 4);
    f.write("WAVEfmt ", 8);
    f.write(reinterpret_cast<const char*>(&fmt_sz), 4);
    f.write(reinterpret_cast<const char*>(&fmt), 2);
    f.write(reinterpret_cast<const char*>(&ch), 2);
    f.write(reinterpret_cast<const char*>(&rate), 4);
    f.write(reinterpret_cast<const char*>(&byte_rate), 4);
    f.write(reinterpret_cast<const char*>(&align), 2);
    f.write(reinterpret_cast<const char*>(&bits), 2);
    f.write("data", 4);
    f.write(reinterpret_cast<const char*>(&data_sz), 4);
    std::vector<uint8_t> bytes(data_sz);
    for (size_t i = 0; i < samples.size(); ++i) {
        double v = clamp_d(samples[i], -1.0, 1.0);
        int32_t iv = static_cast<int32_t>(std::llround(v * 8388607.0));
        iv = std::max(-8388608, std::min(8388607, iv));
        bytes[3 * i] = static_cast<uint8_t>(iv & 0xFF);
        bytes[3 * i + 1] = static_cast<uint8_t>((iv >> 8) & 0xFF);
        bytes[3 * i + 2] = static_cast<uint8_t>((iv >> 16) & 0xFF);
    }
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(f);
}

}  // namespace room_match
