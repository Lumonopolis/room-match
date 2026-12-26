#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace room_match {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;

inline size_t next_pow2(size_t n) {
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

struct FftPlan {
    size_t n = 0;
    std::vector<size_t> bitrev;
    std::vector<double> cos_t;
    std::vector<double> sin_t;

    explicit FftPlan(size_t size = 0) {
        if (size > 0) init(size);
    }

    void init(size_t size) {
        if (size == n) return;
        n = size;
        bitrev.assign(n, 0);
        size_t logn = 0;
        while ((size_t(1) << logn) < n) ++logn;
        for (size_t i = 0; i < n; ++i) {
            size_t r = 0;
            for (size_t b = 0; b < logn; ++b) {
                if (i & (size_t(1) << b)) r |= (size_t(1) << (logn - 1 - b));
            }
            bitrev[i] = r;
        }
        cos_t.resize(n / 2);
        sin_t.resize(n / 2);
        for (size_t k = 0; k < n / 2; ++k) {
            double ang = -kTwoPi * static_cast<double>(k) / static_cast<double>(n);
            cos_t[k] = std::cos(ang);
            sin_t[k] = std::sin(ang);
        }
    }

    void transform(double* re, double* im, bool inverse) const {
        for (size_t i = 0; i < n; ++i) {
            size_t j = bitrev[i];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            size_t half = len >> 1;
            size_t step = n / len;
            for (size_t i = 0; i < n; i += len) {
                size_t tw = 0;
                for (size_t j = 0; j < half; ++j) {
                    double wr = cos_t[tw];
                    double wi = inverse ? -sin_t[tw] : sin_t[tw];
                    tw += step;
                    size_t u = i + j;
                    size_t v = u + half;
                    double tr = wr * re[v] - wi * im[v];
                    double ti = wr * im[v] + wi * re[v];
                    re[v] = re[u] - tr;
                    im[v] = im[u] - ti;
                    re[u] += tr;
                    im[u] += ti;
                }
            }
        }
        if (inverse) {
            double inv_n = 1.0 / static_cast<double>(n);
            for (size_t i = 0; i < n; ++i) {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
};

struct RealFftPlan {
    size_t n = 0;
    size_t half = 0;
    FftPlan cplan;
    std::vector<double> w_re;
    std::vector<double> w_im;

    explicit RealFftPlan(size_t size = 0) {
        if (size > 0) init(size);
    }

    void init(size_t size) {
        if (size == n) return;
        n = size;
        half = size / 2;
        cplan.init(half);
        w_re.resize(half);
        w_im.resize(half);
        for (size_t k = 0; k < half; ++k) {
            double ang = -kTwoPi * static_cast<double>(k) / static_cast<double>(n);
            w_re[k] = std::cos(ang);
            w_im[k] = std::sin(ang);
        }
    }

    void rfft(const double* x, size_t x_len, double* out_re, double* out_im,
              double* z_re, double* z_im) const {
        for (size_t k = 0; k < half; ++k) {
            size_t e = 2 * k;
            z_re[k] = (e < x_len) ? x[e] : 0.0;
            z_im[k] = (e + 1 < x_len) ? x[e + 1] : 0.0;
        }
        cplan.transform(z_re, z_im, false);
        out_re[0] = z_re[0] + z_im[0];
        out_im[0] = 0.0;
        out_re[half] = z_re[0] - z_im[0];
        out_im[half] = 0.0;
        for (size_t k = 1; k < half; ++k) {
            size_t mk = half - k;
            double zr = z_re[k], zi = z_im[k];
            double zmr = z_re[mk], zmi = z_im[mk];
            double er = 0.5 * (zr + zmr);
            double ei = 0.5 * (zi - zmi);
            double or_ = 0.5 * (zi + zmi);
            double oi = 0.5 * (zmr - zr);
            double wr = w_re[k], wi = w_im[k];
            double tr = wr * or_ - wi * oi;
            double ti = wr * oi + wi * or_;
            out_re[k] = er + tr;
            out_im[k] = ei + ti;
        }
    }

    void irfft(const double* in_re, const double* in_im, double* out,
               double* z_re, double* z_im) const {
        z_re[0] = 0.5 * (in_re[0] + in_re[half]);
        z_im[0] = 0.5 * (in_re[0] - in_re[half]);
        for (size_t k = 1; k < half; ++k) {
            size_t mk = half - k;
            double xr = in_re[k], xi = in_im[k];
            double xmr = in_re[mk], xmi = -in_im[mk];
            double er = 0.5 * (xr + xmr);
            double ei = 0.5 * (xi + xmi);
            double dr = xr - xmr;
            double di = xi - xmi;
            // conj(W_k) * (-i) * (X_k - conj(X_{M-k})) * 0.5
            double wr = w_re[k], wi = -w_im[k];
            double od_r = 0.5 * (dr * wr - di * wi);
            double od_i = 0.5 * (dr * wi + di * wr);
            // multiply by -i: (a + bi)(-i) = b - ai -> actually Z_k = E_k + i * O_k
            // Wait: X_k = E_k + W_k O_k => O_k = conj(W_k) * (X_k - X^*_{M-k}) / 2; Z_k = E_k + i O_k
            z_re[k] = er - od_i;
            z_im[k] = ei + od_r;
        }
        cplan.transform(z_re, z_im, true);
        for (size_t k = 0; k < half; ++k) {
            out[2 * k] = z_re[k];
            out[2 * k + 1] = z_im[k];
        }
    }
};

inline std::vector<double> fft_convolve(const std::vector<double>& x, const std::vector<double>& h,
                                        size_t out_len) {
    if (x.empty() || h.empty() || out_len == 0) return std::vector<double>(out_len, 0.0);
    size_t h_len = h.size();
    size_t n_fft = next_pow2(std::min<size_t>(std::max<size_t>(h_len * 2, 2048), 65536));
    if (n_fft <= h_len) n_fft = next_pow2(h_len * 2);
    size_t block = n_fft - h_len + 1;

    RealFftPlan plan(n_fft);
    size_t bins = n_fft / 2 + 1;
    std::vector<double> z_re(n_fft / 2), z_im(n_fft / 2);
    std::vector<double> h_re(bins), h_im(bins);
    plan.rfft(h.data(), h_len, h_re.data(), h_im.data(), z_re.data(), z_im.data());

    std::vector<double> x_re(bins), x_im(bins), y_blk(n_fft);
    std::vector<double> out(out_len, 0.0);

    for (size_t pos = 0; pos < x.size() && pos < out_len; pos += block) {
        size_t chunk = std::min(block, x.size() - pos);
        plan.rfft(x.data() + pos, chunk, x_re.data(), x_im.data(), z_re.data(), z_im.data());
        for (size_t k = 0; k < bins; ++k) {
            double xr = x_re[k], xi = x_im[k];
            double hr = h_re[k], hi = h_im[k];
            x_re[k] = xr * hr - xi * hi;
            x_im[k] = xr * hi + xi * hr;
        }
        plan.irfft(x_re.data(), x_im.data(), y_blk.data(), z_re.data(), z_im.data());
        size_t copy_len = std::min(n_fft, out_len - pos);
        for (size_t i = 0; i < copy_len; ++i) out[pos + i] += y_blk[i];
    }
    return out;
}

// Zero-latency uniform partitioned overlap-save FFT convolver (audio-thread lock-free & allocation-free).
class PartitionedConvolver {
public:
    static constexpr size_t kBlock = 512;
    static constexpr size_t kFft = kBlock * 2;
    static constexpr size_t kBins = kFft / 2 + 1;

    PartitionedConvolver() : plan_(kFft) {
        z_re_.assign(kFft / 2, 0.0);
        z_im_.assign(kFft / 2, 0.0);
        in_time_.assign(kFft, 0.0);
        out_time_.assign(kFft, 0.0);
        acc_re_.assign(kBins, 0.0);
        acc_im_.assign(kBins, 0.0);
        in_ring_.assign(kBlock, 0.0);
        out_ring_.assign(kBlock, 0.0);
    }

    void load_ir(const std::vector<double>& ir) {
        size_t len = ir.empty() ? 1 : ir.size();
        num_parts_ = (len + kBlock - 1) / kBlock;
        ir_re_.assign(num_parts_ * kBins, 0.0);
        ir_im_.assign(num_parts_ * kBins, 0.0);
        std::vector<double> part(kFft, 0.0);
        for (size_t p = 0; p < num_parts_; ++p) {
            std::fill(part.begin(), part.end(), 0.0);
            size_t start = p * kBlock;
            size_t count = std::min(kBlock, ir.size() > start ? ir.size() - start : 0);
            for (size_t i = 0; i < count; ++i) part[i] = ir[start + i];
            plan_.rfft(part.data(), kFft, &ir_re_[p * kBins], &ir_im_[p * kBins],
                       z_re_.data(), z_im_.data());
        }
        // Keep exact direct-block FIR for zero-latency sample-by-sample convolution of samples [0..kBlock-1]
        direct_ir_.assign(kBlock, 0.0);
        size_t d_len = std::min(kBlock, ir.size());
        for (size_t i = 0; i < d_len; ++i) direct_ir_[i] = ir[i];

        fdl_re_.assign(num_parts_ * kBins, 0.0);
        fdl_im_.assign(num_parts_ * kBins, 0.0);
        reset();
    }

    void reset() {
        std::fill(fdl_re_.begin(), fdl_re_.end(), 0.0);
        std::fill(fdl_im_.begin(), fdl_im_.end(), 0.0);
        std::fill(in_time_.begin(), in_time_.end(), 0.0);
        std::fill(in_ring_.begin(), in_ring_.end(), 0.0);
        std::fill(out_ring_.begin(), out_ring_.end(), 0.0);
        direct_hist_.assign(kBlock, 0.0);
        direct_pos_ = 0;
        fdl_head_ = 0;
        block_pos_ = 0;
    }

    // Zero-latency processing: partition 0 computed via direct time-domain FIR? Wait:
    // For kBlock=512, direct FIR of 512 taps per sample is 512 MACs/sample (~24M ops/s/ch = 0.4% CPU on M-series!).
    // Even better: standard overlap-save with block=128 or hybrid (direct 64 taps + 64-block FFT)?
    // Actually 512-sample zero-latency via direct p=0 FIR + FFT partitions p>=1 gives EXACT 0-sample latency!
    // Wait: let's make kDirect=128 & kBlock=512? No, p=0 covers [0..511], so direct covers [0..511],
    // while FFT partitions p=1..P-1 cover [512..end] with exact 512-sample natural delay = 0 added latency!
    inline double process_sample(double x) {
        if (num_parts_ == 0) return x;
        // 1. Direct convolution of partition 0 ([0..kBlock-1]) -> exact 0-sample latency!
        direct_hist_[direct_pos_] = x;
        double y = 0.0;
        const double* h = direct_ir_.data();
        const double* hist = direct_hist_.data();
        // Split circular loop into two contiguous inner loops for auto-vectorization
        size_t first = direct_pos_ + 1;
        for (size_t i = 0; i < first; ++i) y += h[i] * hist[direct_pos_ - i];
        size_t rem = kBlock - first;
        for (size_t i = 0; i < rem; ++i) y += h[first + i] * hist[kBlock - 1 - i];
        direct_pos_ = (direct_pos_ + 1) & (kBlock - 1);

        // 2. Add tail output from FFT partitions p >= 1
        y += out_ring_[block_pos_];
        in_ring_[block_pos_] = x;
        ++block_pos_;
        if (block_pos_ == kBlock) {
            process_tail_block();
            block_pos_ = 0;
        }
        return y;
    }

private:
    void process_tail_block() {
        if (num_parts_ <= 1) {
            std::fill(out_ring_.begin(), out_ring_.end(), 0.0);
            return;
        }
        // Shift overlap-save input buffer: [prev_block | curr_block]
        std::copy(in_time_.begin() + kBlock, in_time_.end(), in_time_.begin());
        std::copy(in_ring_.begin(), in_ring_.end(), in_time_.begin() + kBlock);

        // Push spectrum into frequency delay line
        fdl_head_ = (fdl_head_ == 0) ? (num_parts_ - 1) : (fdl_head_ - 1);
        double* slot_re = &fdl_re_[fdl_head_ * kBins];
        double* slot_im = &fdl_im_[fdl_head_ * kBins];
        plan_.rfft(in_time_.data(), kFft, slot_re, slot_im, z_re_.data(), z_im_.data());

        // Accumulate partitions p = 1..num_parts_-1 (partition p delays by p*kBlock:
        // since slot at fdl_head_ holds the block that JUST ended, slot at (fdl_head_ + p - 1)
        // holds the block starting p*kBlock samples before the NEXT output block!)
        std::fill(acc_re_.begin(), acc_re_.end(), 0.0);
        std::fill(acc_im_.begin(), acc_im_.end(), 0.0);
        for (size_t p = 1; p < num_parts_; ++p) {
            size_t fdl_idx = (fdl_head_ + p - 1) % num_parts_;
            const double* xr = &fdl_re_[fdl_idx * kBins];
            const double* xi = &fdl_im_[fdl_idx * kBins];
            const double* hr = &ir_re_[p * kBins];
            const double* hi = &ir_im_[p * kBins];
            for (size_t k = 0; k < kBins; ++k) {
                acc_re_[k] += xr[k] * hr[k] - xi[k] * hi[k];
                acc_im_[k] += xr[k] * hi[k] + xi[k] * hr[k];
            }
        }
        plan_.irfft(acc_re_.data(), acc_im_.data(), out_time_.data(), z_re_.data(), z_im_.data());
        // Overlap-save valid second half [kBlock .. kFft-1]
        std::copy(out_time_.begin() + kBlock, out_time_.end(), out_ring_.begin());
    }

    RealFftPlan plan_;
    size_t num_parts_ = 0;
    std::vector<double> ir_re_, ir_im_;
    std::vector<double> direct_ir_, direct_hist_;
    size_t direct_pos_ = 0;
    std::vector<double> fdl_re_, fdl_im_;
    size_t fdl_head_ = 0;
    std::vector<double> z_re_, z_im_, in_time_, out_time_, acc_re_, acc_im_;
    std::vector<double> in_ring_, out_ring_;
    size_t block_pos_ = 0;
};

}  // namespace room_match
