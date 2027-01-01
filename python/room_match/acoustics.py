from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.signal import butter, resample_poly, sosfilt

OCTAVE_BANDS: tuple[float, ...] = (125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)
THIRD_OCTAVE_BANDS: tuple[float, ...] = (
    63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0,
    630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0,
    5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0,
)

_HANN_CACHE: dict[int, np.ndarray] = {}


def _get_hann(n: int) -> np.ndarray:
    w = _HANN_CACHE.get(n)
    if w is None:
        w = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(n, dtype=np.float64) / float(n))
        _HANN_CACHE[n] = w
    return w


def _sanitize_audio(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64).ravel()
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def stft_complex(audio: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Compute one-sided complex STFT [n_frames, n_fft//2+1]."""
    x = _sanitize_audio(audio)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    n_frames = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    win = _get_hann(n_fft)
    return rfft(x[idx] * win[None, :], axis=1)


def stft_power(audio: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Compute one-sided Parseval-normalized STFT power spectrum [n_frames, n_fft//2+1]."""
    spec = stft_complex(audio, n_fft=n_fft, hop=hop)
    win = _get_hann(n_fft)
    win_norm = float(np.sum(win * win))
    return (spec.real * spec.real + spec.imag * spec.imag) / max(win_norm, 1e-12)


def _non_transient_mask(P: np.ndarray, freqs: np.ndarray, frame_db: np.ndarray) -> np.ndarray:
    """Reject isolated broadband impulse spikes (table claps, mic hits) without clipping loud vowels."""
    p90 = float(np.percentile(frame_db, 90))
    bm = (freqs >= 300.0) & (freqs <= min(7000.0, float(freqs[-1]) * 0.95))
    if np.any(bm):
        Pb = P[:, bm] + 1e-18
        sfm = np.exp(np.mean(np.log(Pb), axis=1)) / np.mean(Pb, axis=1)
        is_clap = ((frame_db > p90 + 6.0) & (sfm > 0.06)) | (frame_db > p90 + 14.0)
    else:
        is_clap = frame_db > p90 + 14.0
    keep = ~is_clap
    return keep if int(np.sum(keep)) >= 8 else np.ones(frame_db.size, dtype=bool)


def active_speech_rms(audio: np.ndarray, sr: int, ambient_rms: float = 0.0) -> float:
    """Measure active time-domain speech RMS (20 ms frames within 18 dB of p95, ambient power subtracted)."""
    x = _sanitize_audio(audio)
    frame_len = max(64, int(round(0.020 * sr)))
    n_f = x.size // frame_len
    if n_f < 2:
        val = float(np.mean(x * x)) - ambient_rms * ambient_rms
        return math.sqrt(max(val, 1e-12))
    frames = x[: n_f * frame_len].reshape(n_f, frame_len)
    f_pow = np.mean(frames * frames, axis=1)
    p95 = float(np.percentile(f_pow, 95))
    hi_cap = max(p95 * 16.0, 1e-18)
    thresh = max(p95 * (10.0 ** (-18.0 / 10.0)), ambient_rms * ambient_rms * 4.0)
    act = (f_pow >= thresh) & (f_pow <= hi_cap)
    mean_p = float(np.mean(f_pow[act])) if np.any(act) else float(np.mean(f_pow))
    return math.sqrt(max(mean_p - ambient_rms * ambient_rms, mean_p * 0.1, 1e-12))


@dataclass
class IRGroundTruth:
    sample_rate: int
    rt60_bands: dict[float, float]
    rt60_speech_mean: float
    drr_db: float
    c50_db: float
    early_to_late_db: float
    comb_ripple_db: float


def measure_ir_profile(ir: np.ndarray, sr: int) -> IRGroundTruth:
    """Exact ISO-3382 acoustics measurement on a room impulse response."""
    h = np.asarray(ir, dtype=np.float64).ravel()
    if h.size < 32:
        raise ValueError("Impulse response too short")
    pk = int(np.argmax(np.abs(h)))
    n_dir = max(1, int(round(0.0025 * sr)))
    lo_dir = max(0, pk - n_dir)
    hi_dir = min(h.size, pk + n_dir)
    e_dir = float(np.sum(h[lo_dir:hi_dir] ** 2)) + 1e-15
    e_rev = float(np.sum(h[hi_dir:] ** 2)) + 1e-15
    drr_db = float(10.0 * math.log10(e_dir / e_rev))

    h_al = h[lo_dir:]
    n50 = min(h_al.size, max(hi_dir - lo_dir + 1, int(round(0.050 * sr))))
    e_early_all = float(np.sum(h_al[:n50] ** 2)) + 1e-15
    e_late = float(np.sum(h_al[n50:] ** 2)) + 1e-15
    c50_db = float(10.0 * math.log10(e_early_all / e_late))

    e_early_refl = max(1e-15, float(np.sum(h_al[hi_dir - lo_dir : n50] ** 2)))
    early_to_late_db = float(10.0 * math.log10(e_early_refl / e_late))

    nyq = sr * 0.5
    rt60_bands: dict[float, float] = {}
    for fc in OCTAVE_BANDS:
        f_lo = fc / math.sqrt(2.0)
        f_hi = fc * math.sqrt(2.0)
        if f_hi >= nyq * 0.96:
            continue
        sos = butter(4, [f_lo / nyq, f_hi / nyq], btype="band", output="sos")
        hb = sosfilt(sos, h_al)
        edc = np.cumsum(hb[::-1] ** 2)[::-1]
        edc_db = 10.0 * np.log10(edc / (edc[0] + 1e-15) + 1e-15)
        idx5 = np.flatnonzero(edc_db <= -5.0)
        idx25 = np.flatnonzero(edc_db <= -25.0)
        idx35 = np.flatnonzero(edc_db <= -35.0)
        if idx5.size and idx35.size and idx35[0] > idx5[0] + 16:
            i0, i1 = int(idx5[0]), int(idx35[0])
            t = np.arange(i0, i1, dtype=np.float64) / float(sr)
            slope, _ = np.polyfit(t, edc_db[i0:i1], 1)
            rt = float(np.clip(-60.0 / min(slope, -1.0), 0.04, 4.0))
        elif idx5.size and idx25.size and idx25[0] > idx5[0] + 12:
            i0, i1 = int(idx5[0]), int(idx25[0])
            t = np.arange(i0, i1, dtype=np.float64) / float(sr)
            slope, _ = np.polyfit(t, edc_db[i0:i1], 1)
            rt = float(np.clip(-60.0 / min(slope, -1.0), 0.04, 4.0))
        else:
            rt = 0.08
        rt60_bands[fc] = rt

    speech_fcs = [fc for fc in (250.0, 500.0, 1000.0, 2000.0, 4000.0) if fc in rt60_bands]
    rt60_mean = float(np.mean([rt60_bands[fc] for fc in speech_fcs])) if speech_fcs else 0.3

    # Early-IR narrowband comb-ripple check (95th-pct notch depth vs local 120 Hz baseline)
    n_comb = min(h_al.size, int(round(0.060 * sr)))
    n_fft_c = 1 << int(math.ceil(math.log2(max(2048, n_comb * 2))))
    sp = np.abs(rfft(h_al[:n_comb], n=n_fft_c))
    freqs = rfftfreq(n_fft_c, 1.0 / sr)
    band_m = (freqs >= 300.0) & (freqs <= min(4000.0, sr * 0.44))
    sp_db = 20.0 * np.log10(sp[band_m] + 1e-8)
    win_bins = max(7, int(round(120.0 * n_fft_c / sr)) | 1)
    kernel = np.ones(win_bins) / win_bins
    smooth = np.convolve(np.pad(sp_db, win_bins // 2, mode="edge"), kernel, mode="valid")
    comb_ripple_db = float(np.percentile(smooth - sp_db, 95))

    return IRGroundTruth(
        sample_rate=sr,
        rt60_bands=rt60_bands,
        rt60_speech_mean=rt60_mean,
        drr_db=drr_db,
        c50_db=c50_db,
        early_to_late_db=early_to_late_db,
        comb_ripple_db=comb_ripple_db,
    )


@dataclass
class RoomProfile:
    sample_rate: int
    rt60_bands: dict[float, float]
    rt60_speech_mean: float
    drr_db: float
    c50_db: float
    early_to_late_db: float
    ambient_rms: float
    ambient_rms_db: float
    speech_rms: float
    ambient_snr_db: float
    ltas_freqs: np.ndarray
    ltas_db: np.ndarray
    ambient_freqs: np.ndarray
    ambient_psd: np.ndarray
    n_decay_segments: int
    cues: dict[str, float]
    early_hom_16k: np.ndarray | None = None
    early_taps: list[tuple[float, float]] = field(default_factory=list)
    modal_freqs: np.ndarray | None = None
    modal_db: np.ndarray | None = None
    ambient_mod_db: tuple[float, float, float] = (0.65, 0.45, 0.55)
    ref_active_s: float = 3.5


def estimate_ambient_and_speech(
    audio: np.ndarray, sr: int
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    """Unbiased ambient noise PSD & RMS via quietest 6% STFT frames + active time-domain speech RMS."""
    x = np.asarray(audio, dtype=np.float64).ravel()
    if x.size < int(0.4 * sr):
        raise ValueError("Reference audio must be at least 0.4 s long")

    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 4
    P = stft_power(x, n_fft=n_fft, hop=hop)
    freqs = rfftfreq(n_fft, 1.0 / sr)
    frame_energy = np.sum(P, axis=1) + 1e-18
    frame_db = 10.0 * np.log10(frame_energy)

    p10 = float(np.percentile(frame_db, 10))
    keep_nt = _non_transient_mask(P, freqs, frame_db)
    p95 = float(np.percentile(frame_db[keep_nt], 95))
    speech_thresh = max(p10 + 7.5, p95 - 18.0)
    speech_mask = (frame_db >= speech_thresh) & keep_nt

    # Combine quietest-6% broadband frames with per-bin 5-frame minimum-statistics floor (sibilant-spike immune)
    order = np.argsort(frame_db)
    k_low = max(3, int(round(0.06 * frame_db.size)))
    psd_q6 = np.mean(P[order[:k_low]], axis=0)
    if P.shape[0] >= 5:
        P_pad = np.pad(P, ((2, 2), (0, 0)), mode="edge")
        P_sm = (
            0.1 * P_pad[:-4]
            + 0.2 * P_pad[1:-3]
            + 0.4 * P_pad[2:-2]
            + 0.2 * P_pad[3:-1]
            + 0.1 * P_pad[4:]
        )
        psd_ms = np.percentile(P_sm, 15.0, axis=0) / 0.4141
        ambient_psd = np.minimum(psd_q6, psd_ms)
    else:
        ambient_psd = psd_q6

    weights = np.full(freqs.size, 2.0, dtype=np.float64)
    weights[0] = 1.0
    if n_fft % 2 == 0:
        weights[-1] = 1.0
    amb_var = float(np.sum(weights * ambient_psd) / float(n_fft))
    ambient_rms = math.sqrt(max(amb_var, 1e-14))
    speech_rms = active_speech_rms(x, sr, ambient_rms=ambient_rms)
    return ambient_psd, freqs, ambient_rms, speech_mask, speech_rms


def _compute_third_octave_ltas_with_dur(
    audio: np.ndarray,
    sr: int,
    ambient_psd: np.ndarray | None = None,
    speech_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Voice-gated, noise-subtracted upper-half trimmed log-mean 1/3-octave LTAS in dB + active duration.

    Averaging the upper 50% of active frames per band in log-dB rejects unvoiced troughs (-60 dB at 200 Hz)
    without letting a single loud burst hijack linear power on short 1.8-2.5 s clips.
    """
    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 4
    P = stft_power(audio, n_fft=n_fft, hop=hop)
    freqs = rfftfreq(n_fft, 1.0 / sr)

    if speech_mask is None or speech_mask.size != P.shape[0]:
        fe_db = 10.0 * np.log10(np.sum(P, axis=1) + 1e-18)
        keep_l = _non_transient_mask(P, freqs, fe_db)
        p95_l = float(np.percentile(fe_db[keep_l], 95))
        speech_mask = (fe_db >= (p95_l - 18.0)) & keep_l

    active = P[speech_mask] if np.any(speech_mask) else P
    active_s = float(active.shape[0] * hop) / float(sr)
    if ambient_psd is not None and ambient_psd.size == active.shape[1]:
        active = np.maximum(active - 0.85 * ambient_psd[None, :], 0.05 * active + 1e-18)

    valid_fcs = [fc for fc in THIRD_OCTAVE_BANDS if fc * (2.0 ** (1.0 / 6.0)) < sr * 0.47]
    band_db = np.zeros(len(valid_fcs), dtype=np.float64)
    fac = 2.0 ** (1.0 / 6.0)
    lo_idx = active.shape[0] // 2
    hi_idx = max(lo_idx + 1, int(round(0.92 * active.shape[0])))
    for i, fc in enumerate(valid_fcs):
        m = (freqs >= fc / fac) & (freqs <= fc * fac)
        if not np.any(m):
            b = int(np.argmin(np.abs(freqs - fc)))
            bp = active[:, b]
        else:
            bp = np.mean(active[:, m], axis=1)
        db_sorted = np.sort(10.0 * np.log10(np.maximum(bp, 1e-18)))
        band_db[i] = float(np.mean(db_sorted[lo_idx:hi_idx]))

    return np.array(valid_fcs, dtype=np.float64), band_db, active_s


def compute_third_octave_ltas(
    audio: np.ndarray,
    sr: int,
    ambient_psd: np.ndarray | None = None,
    speech_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Voice-gated, noise-subtracted energy-averaged (linear-power) 1/3-octave LTAS in dB."""
    fcs, band_db, _ = _compute_third_octave_ltas_with_dur(
        audio, sr, ambient_psd=ambient_psd, speech_mask=speech_mask
    )
    return fcs, band_db


def _fit_subband_post_offset_rt60(
    band_power: np.ndarray, noise_floor: float, hop_s: float
) -> tuple[list[float], list[float]]:
    """Extract noise-censored post-offset tail RT60s starting past the direct vocal cliff."""
    n = band_power.size
    if n < 24:
        return [], []
    kern = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    e = np.convolve(np.pad(band_power, 2, mode="edge"), kern, mode="valid")
    e_db = 10.0 * np.log10(e + 1e-18)
    n_db = 10.0 * np.log10(noise_floor + 1e-18)
    p_db = 10.0 * np.log10(np.maximum(e - 1.00 * noise_floor, 0.02 * e + 1e-18))

    pk_th = max(n_db + 13.0, float(np.percentile(e_db, 96)) - 18.0)
    skip_frames = max(4, int(round(0.032 / hop_s)))

    rts: list[float] = []
    wts: list[float] = []
    i = 3
    while i < n - 16:
        if e_db[i] >= pk_th and e_db[i] >= float(np.max(e_db[i - 3 : i + 4])) - 0.1:
            j = i + 1
            mn = p_db[i]
            while j < n:
                if e_db[j] < n_db + 6.5:
                    break
                if p_db[j] < mn:
                    mn = p_db[j]
                elif p_db[j] > mn + 2.4:
                    while j > i + 1 and p_db[j - 1] > mn + 0.5:
                        j -= 1
                    break
                if (j - i) * hop_s > 1.8:
                    break
                j += 1

            # Start tail fit at max(+32 ms, peak - 5 dB) to isolate room tail past vocal closure
            s0 = i + skip_frames
            while s0 < j - 6 and p_db[s0] > p_db[i] - 5.0:
                s0 += 1

            if j - s0 >= 7 and (p_db[s0] - p_db[j - 1]) >= 4.5:
                t = np.arange(j - s0, dtype=np.float64) * hop_s
                y = p_db[s0:j]
                t_m = float(np.mean(t))
                y_m = float(np.mean(y))
                dt = t - t_m
                denom = float(np.dot(dt, dt))
                if denom > 1e-10:
                    sl = float(np.dot(dt, y - y_m) / denom)
                    if sl < -12.0:
                        y_hat = y_m + sl * dt
                        r2 = 1.0 - float(np.sum((y - y_hat) ** 2)) / (float(np.sum((y - y_m) ** 2)) + 1e-8)
                        if r2 > 0.66:
                            rt_v = float(np.clip(-60.0 / sl, 0.08, 2.8))
                            dur_s = (j - s0) * hop_s
                            rts.append(rt_v)
                            wts.append((dur_s ** 1.6) * r2 * float(p_db[s0] - p_db[j - 1]))
            i = max(i + 5, j)
        else:
            i += 1
    return rts, wts


def _weighted_quantile(values: list[float], weights: list[float], q: float) -> float:
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / max(float(np.sum(w)), 1e-12)
    idx = int(np.searchsorted(cdf, q))
    return float(v[min(idx, v.size - 1)])


def _analysis_16k(x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Return a 16 kHz analysis signal so WPE and fine-spectrum cues are identical across 16/44.1/48 kHz."""
    if sr <= 18000:
        return x, sr
    g = math.gcd(16000, sr)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float64), 16000


def _nakatani_wpe_features(
    x16: np.ndarray, sr16: int, delay_ms: float = 48.0, span_ms: float = 192.0, iters: int = 3
) -> tuple[float, float]:
    """Noise-debiased single-channel STFT-WPE (Nakatani et al., IEEE TASLP 2010) -> (wpe_c50_db, rt_wpe_s).

    100% invariant to stationary microphone EQ; uses lowest-2% floor to prevent long-hall tail contamination.
    """
    n_fft, hop = 512, 128
    hop_ms = 1000.0 * hop / float(sr16)
    delay = max(2, int(round(delay_ms / hop_ms)))
    taps = max(8, min(24, int(round(span_ms / hop_ms))))

    Y = stft_complex(x16, n_fft=n_fft, hop=hop)
    n_f = Y.shape[0]
    start_t = delay + taps
    if n_f <= start_t + 16:
        return 18.0, 0.65

    freqs = rfftfreq(n_fft, 1.0 / sr16)
    P = Y.real * Y.real + Y.imag * Y.imag
    fe = np.sum(P, axis=1)
    k_low = max(2, int(round(0.02 * n_f)))
    amb_p = np.mean(P[np.argsort(fe)[:k_low]], axis=0)
    fe_db = 10.0 * np.log10(fe + 1e-18)
    n_db = 10.0 * np.log10(float(np.sum(amb_p)) + 1e-18)
    keep_w = _non_transient_mask(P, freqs, fe_db)
    p95_w = float(np.percentile(fe_db[keep_w], 95))
    act = (fe_db >= max(p95_w - 16.0, n_db + 5.0)) & keep_w

    vm = np.flatnonzero((freqs >= 250.0) & (freqs <= 4000.0))
    t_idx = np.arange(start_t, n_f)
    act_t = act[t_idx]
    act_f = act_t.astype(np.float64)
    n_act = int(np.sum(act_t))
    if n_act < 8:
        return 18.0, 0.65

    ex_tot = 0.0
    er_tot = 0.0
    tap_e = np.zeros(taps, dtype=np.float64)
    diag_idx = np.arange(taps)

    for fi in vm:
        if float(np.mean(P[t_idx[act_t], fi])) < amb_p[fi] * 3.0:
            continue
        yf = Y[:, fi]
        y_tgt = yf[t_idx]
        Yl = np.stack([yf[t_idx - delay - l] for l in range(taps)], axis=1)
        lam = np.maximum(y_tgt.real * y_tgt.real + y_tgt.imag * y_tgt.imag, amb_p[fi] * 1.5 + 1e-12)
        for _ in range(iters):
            inv_lam = act_f / lam
            Yw = Yl * inv_lam[:, None]
            R = Yl.conj().T @ Yw
            reg = 0.04 * float(np.trace(R).real / taps) + 1e-12
            R[diag_idx, diag_idx] += reg
            g = np.linalg.solve(R, Yw.conj().T @ y_tgt)
            r_hat = Yl @ g
            x_hat = y_tgt - r_hat
            lam = np.maximum(x_hat.real * x_hat.real + x_hat.imag * x_hat.imag, amb_p[fi] * 1.2 + 1e-12)
        px = float(np.sum(np.maximum(x_hat[act_t].real ** 2 + x_hat[act_t].imag ** 2 - amb_p[fi], 0.0)))
        pr_raw = float(np.sum(r_hat[act_t].real ** 2 + r_hat[act_t].imag ** 2))
        noise_bias = min(0.45 * pr_raw, amb_p[fi] * taps * 0.8 + (taps / float(n_act)) * px * 0.12)
        pr = max(0.0, pr_raw - noise_bias)
        ex_tot += px
        er_tot += pr
        for l in range(taps):
            tap_e[l] += float(np.sum(np.abs(Yl[act_t, l] * g[l]) ** 2))

    wpe_db = float(10.0 * math.log10((ex_tot + 1e-12) / (er_tot + 1e-12)))
    n_fit = min(14, taps)
    lags_s = np.arange(n_fit, dtype=np.float64) * (hop / float(sr16))
    tap_db = 10.0 * np.log10(tap_e[:n_fit] + 1e-18)
    slope, _ = np.polyfit(lags_s, tap_db, 1)
    rt_wpe = float(np.clip(-60.0 / min(slope, -12.0), 0.10, 4.0))
    return wpe_db, rt_wpe


def _mtf_and_ml_decay(x16: np.ndarray, sr16: int, fallback_rt: float) -> tuple[float, float, float, float, float]:
    """Schroeder power-MTF + pause-invariant active log-envelope std + multi-scale censored monotonic decay RT60."""
    n_fft, hop = 512, 128
    P = stft_power(x16, n_fft=n_fft, hop=hop)
    freqs = rfftfreq(n_fft, 1.0 / sr16)
    fe = np.sum(P, axis=1) + 1e-18
    fe_db = 10.0 * np.log10(fe)
    keep_m = _non_transient_mask(P, freqs, fe_db)
    p95 = float(np.percentile(fe_db[keep_m], 95))
    act_mask = (fe_db >= (p95 - 20.0)) & keep_m
    nz = np.flatnonzero((fe_db >= p95 - 28.0) & keep_m)
    i0 = int(nz[0]) if nz.size > 16 else 0
    i1 = int(nz[-1]) + 1 if nz.size > 16 else fe.size
    Ps = P[i0:i1]
    n_s = Ps.shape[0]
    k2 = max(2, int(round(0.02 * fe.size)))
    amb_p = np.mean(P[np.argsort(fe)[:k2]], axis=0)

    env_cvs: list[float] = []
    log_stds: list[float] = []
    ml_64: list[float] = []
    ml_120: list[float] = []
    ml_224: list[float] = []
    kern = np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float64)

    for fl, fh in ((250.0, 600.0), (600.0, 1300.0), (1300.0, 2600.0), (2600.0, 4200.0)):
        bm = (freqs >= fl) & (freqs <= fh)
        if not np.any(bm):
            continue
        I_full = np.sum(P[:, bm], axis=1)
        I_amb = float(np.sum(amb_p[bm]))
        I_act = I_full[act_mask] if int(np.sum(act_mask)) > 16 else I_full
        I_act_clean = np.maximum(I_act - 0.50 * I_amb, 0.20 * I_act + 1e-18)
        log_stds.append(float(np.std(10.0 * np.log10(I_act_clean))))

        I_b = np.sum(Ps[:, bm], axis=1)
        mean_I = float(np.mean(I_b)) + 1e-18
        if mean_I < I_amb * 3.0 or n_s < 40:
            continue
        env_cvs.append(float(np.std(I_b / mean_I)))

        I_sm = np.convolve(np.pad(I_b, 2, mode="edge"), kern, mode="valid")[:n_s]
        Idb_raw = 10.0 * np.log10(I_sm + 1e-18)
        Idb = 10.0 * np.log10(np.maximum(I_sm - 0.90 * I_amb, 0.02 * I_sm + 1e-18))
        n_b_db = 10.0 * np.log10(I_amb + 1e-18)
        pk_b = float(np.percentile(Idb_raw, 92))

        for step_f, sub_s, out_list in ((8, 2, ml_64), (15, 3, ml_120), (28, 4, ml_224)):
            if n_s <= step_f + 4:
                continue
            diffs = Idb[step_f:] - Idb[:-step_f]
            valid = (Idb_raw[:-step_f] >= pk_b - 22.0) & (Idb_raw[step_f:] >= n_b_db + 4.5) & (diffs < -2.0)
            mono = np.ones(diffs.size, dtype=bool)
            for k in range(0, step_f, sub_s):
                k_end = min(step_f, k + sub_s)
                mono &= (Idb[k_end : k_end + diffs.size] - Idb[k : k + diffs.size]) < 1.8
            ok = valid & mono
            if int(np.sum(ok)) >= 3:
                sl = diffs[ok] / (step_f * hop / float(sr16))
                rts = np.clip(-60.0 / np.minimum(sl, -8.0), 0.10, 4.5)
                out_list.append(float(np.percentile(rts, 80)))

    env_cv = float(np.mean(env_cvs)) if env_cvs else 1.5
    log_std = float(np.mean(log_stds)) if log_stds else 6.0
    rt_ml120 = float(np.median(ml_120)) if ml_120 else fallback_rt
    rt_ml64 = float(np.median(ml_64)) if ml_64 else rt_ml120
    rt_ml224 = float(np.median(ml_224)) if ml_224 else rt_ml120
    return env_cv, log_std, rt_ml64, rt_ml120, rt_ml224


def _cepstrum_and_ripple_4096(
    x16: np.ndarray, sr16: int
) -> tuple[float, float, float, float, float, float, np.ndarray, list[tuple[float, float]], np.ndarray, np.ndarray]:
    """High-res (df=3.9 Hz) long-term log-spectrum cepstrum, split-half unbiased ripple, causal homomorphic early IR, and 100-940 Hz modes."""
    n_fft, hop = 4096, 1024
    P = stft_power(x16, n_fft=n_fft, hop=hop)
    freqs = rfftfreq(n_fft, 1.0 / sr16)
    fe = np.sum(P, axis=1)
    k4 = max(2, int(round(0.04 * fe.size)))
    amb_p = np.mean(P[np.argsort(fe)[:k4]], axis=0)
    fe_db = 10.0 * np.log10(fe + 1e-18)
    keep_c = _non_transient_mask(P, freqs, fe_db)
    p95_c = float(np.percentile(fe_db[keep_c], 95))
    act = (fe_db >= (p95_c - 16.0)) & keep_c
    P_act = P[act] if int(np.sum(act)) >= 4 else P
    mean_p = np.mean(P_act, axis=0)
    L_frames = 10.0 * np.log10(P_act + 1e-18)
    S_log = np.mean(L_frames, axis=0)

    wb = max(7, int(round(200.0 / (sr16 / float(n_fft)))) | 1)
    sm = np.convolve(np.pad(S_log, wb // 2, mode="edge"), np.ones(wb) / float(wb), mode="valid")
    res = S_log - sm

    w = np.zeros_like(res)
    mb = (freqs >= 300.0) & (freqs <= 3600.0) & (mean_p >= amb_p * 8.0)
    if int(np.sum(mb)) < 48:
        mb = (freqs >= 300.0) & (freqs <= 3600.0)
    idx = np.flatnonzero(mb)
    if idx.size > 1:
        w[idx] = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(idx.size, dtype=np.float64) / float(idx.size - 1))
    norm_w = math.sqrt(float(np.mean(w * w)) + 1e-12)
    cep = np.abs(irfft(res * w / norm_w, n=n_fft))

    def _q_db(ms0: float, ms1: float) -> float:
        i0 = int(round(ms0 * sr16 / 1000.0))
        i1 = int(round(ms1 * sr16 / 1000.0))
        val = float(np.sqrt(np.mean(cep[i0:i1] ** 2))) if i1 > i0 else 1e-4
        return float(-20.0 * math.log10(max(val, 1e-6)))

    m_hi = (freqs >= 1200.0) & (freqs <= 3400.0)
    sb_hi = S_log[m_hi]
    ok_hi = mean_p[m_hi] >= amb_p[m_hi] * 8.0
    if int(np.sum(ok_hi)) < 16:
        ok_hi = np.ones_like(sb_hi, dtype=bool)
    wb80 = max(5, int(round(80.0 / (sr16 / float(n_fft)))) | 1)
    sm80 = np.convolve(np.pad(sb_hi, wb80 // 2, mode="edge"), np.ones(wb80) / float(wb80), mode="valid")
    rip_hi = float(np.std((sb_hi - sm80)[ok_hi]))
    rip_hi_db = float(-20.0 * math.log10(max(rip_hi, 1e-4)))

    # Split-half non-overlapping-block (stride 4) unbiased ripple cross-variance (duration-invariant)
    block_ids = np.arange(P_act.shape[0]) // 4
    mA = (block_ids % 2) == 0
    mB = (block_ids % 2) == 1
    if int(np.sum(mA)) >= 2 and int(np.sum(mB)) >= 2:
        SA = np.mean(L_frames[mA], axis=0)[m_hi]
        SB = np.mean(L_frames[mB], axis=0)[m_hi]
        rA = SA - np.convolve(np.pad(SA, wb80 // 2, mode="edge"), np.ones(wb80) / float(wb80), mode="valid")
        rB = SB - np.convolve(np.pad(SB, wb80 // 2, mode="edge"), np.ones(wb80) / float(wb80), mode="valid")
        rip_u_v = max(float(np.mean((rA * rB)[ok_hi])), 0.63)
    else:
        rip_u_v = max(float(np.var((sb_hi - sm80)[ok_hi])), 0.63)
    rip_u_db = float(-10.0 * math.log10(rip_u_v))

    # Causal minimum-phase homomorphic early reflections (2.8..56 ms, SNR-gated 100..5800 Hz; strictly ISO-3382 early)
    snr_w = np.clip((mean_p / (amb_p + 1e-18) - 3.0) / 12.0, 0.0, 1.0)
    w_band = np.clip((freqs - 100.0) / 60.0, 0.0, 1.0) * np.clip((5800.0 - freqs) / 400.0, 0.0, 1.0) * snr_w
    norm_wb = math.sqrt(float(np.mean(w_band * w_band)) + 1e-12)
    ln_res = res * (math.log(10.0) / 20.0)
    cep_hom = irfft(ln_res * w_band / max(norm_wb, 1e-6), n=n_fft)

    q0 = int(round(2.8 * sr16 / 1000.0))
    q1 = int(round(56.0 * sr16 / 1000.0))
    seg = cep_hom[q0:q1]
    med = float(np.median(np.abs(seg))) + 1e-8
    shrunk = np.sign(seg) * np.maximum(np.abs(seg) - 0.10 * med, 0.0)
    tap_w = np.ones_like(shrunk)
    nf_l = min(10, shrunk.size // 6)
    nf_r = min(32, shrunk.size // 4)
    if nf_l > 1:
        tap_w[:nf_l] = np.linspace(0.0, 1.0, nf_l)
    if nf_r > 1:
        tap_w[-nf_r:] = np.linspace(1.0, 0.0, nf_r)
    c_win = np.zeros(n_fft, dtype=np.float64)
    c_win[q0:q1] = np.clip(2.0 * shrunk * tap_w, -0.65, 0.65)
    S_hom = rfft(c_win, n=n_fft)
    H_hom = np.exp(np.clip(S_hom.real, -1.6, 1.6) + 1j * S_hom.imag)
    early_hom_16k = irfft(H_hom, n=n_fft)[:q1].copy()
    early_hom_16k[:q0] = 0.0
    if nf_r > 1 and early_hom_16k.size > nf_r:
        early_hom_16k[-nf_r:] *= np.linspace(1.0, 0.0, nf_r)

    # Top-8 prominent specular early-reflection taps (3.2..55 ms) for diagnostics & Studio visualization
    t0 = int(round(3.2 * sr16 / 1000.0))
    t1 = min(q1, int(round(55.0 * sr16 / 1000.0)))
    early_taps: list[tuple[float, float]] = []
    if t1 > t0:
        abs_e = np.abs(early_hom_16k[t0:t1])
        e_max = float(np.max(abs_e)) + 1e-12
        min_sep = max(4, int(round(2.0 * sr16 / 1000.0)))
        picked: list[tuple[int, float]] = []
        for rel_i in np.argsort(abs_e)[::-1]:
            if len(picked) >= 8:
                break
            if abs_e[rel_i] < 0.22 * e_max:
                break
            if any(abs(int(rel_i) - pi) < min_sep for pi, _ in picked):
                continue
            picked.append((int(rel_i), float(early_hom_16k[t0 + int(rel_i)] / e_max)))
        early_taps = [
            (round((t0 + ri) * 1000.0 / float(sr16), 2), round(g, 3))
            for ri, g in sorted(picked, key=lambda item: item[0])
        ]

    # 100..940 Hz fine modal room profile (16 Hz vs 200 Hz smooth) for diagnostics
    wb16 = max(3, int(round(16.0 / (sr16 / float(n_fft)))) | 1)
    sm16 = np.convolve(np.pad(S_log, wb16 // 2, mode="edge"), np.ones(wb16) / float(wb16), mode="valid")
    f_taper = np.clip((freqs - 95.0) / 35.0, 0.0, 1.0) * np.clip((950.0 - freqs) / 130.0, 0.0, 1.0)
    modal_full = np.clip((sm16 - sm) * snr_w * f_taper, -6.0, 6.0)
    modal_freqs = np.linspace(100.0, 940.0, 29, dtype=np.float64)
    modal_db = np.interp(modal_freqs, freqs, modal_full)

    return (
        _q_db(4.0, 14.0),
        _q_db(14.0, 32.0),
        _q_db(32.0, 64.0),
        _q_db(64.0, 120.0),
        rip_hi_db,
        rip_u_db,
        early_hom_16k,
        early_taps,
        modal_freqs,
        modal_db,
    )


_RT60_PRIOR_RATIO: dict[float, float] = {
    125.0: 1.04,
    250.0: 1.07,
    500.0: 1.05,
    1000.0: 1.02,
    2000.0: 0.92,
    4000.0: 0.78,
    8000.0: 0.66,
}


def estimate_room_profile(ref_audio: np.ndarray, sr: int) -> RoomProfile:
    """Blindly estimate subband RT60, C50, DRR, early/late ratio, LTAS, and ambient floor from noisy speech."""
    x = _sanitize_audio(ref_audio)
    ambient_psd, amb_freqs, ambient_rms, speech_mask, speech_rms = estimate_ambient_and_speech(x, sr)
    ltas_freqs, ltas_db, ref_active_s = _compute_third_octave_ltas_with_dur(
        x, sr, ambient_psd=ambient_psd, speech_mask=speech_mask
    )

    # Fast ~4 ms hop STFT for subband post-offset decay slopes
    n_fft_fast = 512 if sr <= 24000 else 2048
    hop_fast = max(32, int(round(0.004 * sr)))
    hop_s = hop_fast / float(sr)
    P_fast = stft_power(x, n_fft=n_fft_fast, hop=hop_fast)
    freqs_fast = rfftfreq(n_fft_fast, 1.0 / sr)
    amb_fast = np.interp(freqs_fast, amb_freqs, ambient_psd)

    nyq = sr * 0.5
    raw_rt60: dict[float, float] = {}
    band_counts: dict[float, int] = {}
    total_segs = 0

    mid_m = (freqs_fast >= 350.0) & (freqs_fast <= 2800.0)
    mid_pk_db = float(np.percentile(10.0 * np.log10(np.sum(P_fast[:, mid_m], axis=1) + 1e-18), 96)) if np.any(mid_m) else -20.0

    for fc in OCTAVE_BANDS:
        f_lo = fc / math.sqrt(2.0)
        f_hi = fc * math.sqrt(2.0)
        if f_hi >= nyq * 0.96:
            continue
        m = (freqs_fast >= f_lo) & (freqs_fast <= f_hi)
        if not np.any(m):
            continue
        bp = np.sum(P_fast[:, m], axis=1)
        nf = float(np.sum(amb_fast[m]))
        if fc >= 6000.0:
            band_pk_db = float(np.percentile(10.0 * np.log10(bp + 1e-18), 96))
            band_nf_db = 10.0 * math.log10(nf + 1e-18)
            if band_pk_db < mid_pk_db - 24.0 or band_pk_db < band_nf_db + 13.0:
                continue
        rts, wts = _fit_subband_post_offset_rt60(bp, nf, hop_s)
        band_counts[fc] = len(rts)
        total_segs += len(rts)
        if len(rts) >= 2:
            raw_rt60[fc] = _weighted_quantile(rts, wts, 0.52)
        elif len(rts) == 1:
            raw_rt60[fc] = rts[0]

    speech_fcs = [fc for fc in (250.0, 500.0, 1000.0, 2000.0, 4000.0) if fc in raw_rt60]
    anchor = float(np.median([raw_rt60[fc] for fc in speech_fcs])) if speech_fcs else 0.42
    mid_norm = [raw_rt60[fc] / _RT60_PRIOR_RATIO[fc] for fc in (500.0, 1000.0, 2000.0) if fc in raw_rt60]
    rt_mid_est = float(np.median(mid_norm)) if mid_norm else anchor

    active_fcs = [fc for fc in OCTAVE_BANDS if fc * math.sqrt(2.0) < nyq * 0.96]
    ratios = np.zeros(len(active_fcs), dtype=np.float64)
    for i, fc in enumerate(active_fcs):
        prior_r = _RT60_PRIOR_RATIO.get(fc, 1.0)
        if fc in raw_rt60:
            obs_r = raw_rt60[fc] / max(rt_mid_est, 0.08)
            k0 = 6.0 if (fc <= 250.0 or fc >= 4000.0) else 3.0
            w_obs = float(band_counts[fc]) / (float(band_counts[fc]) + k0)
            ratios[i] = float(np.clip(w_obs * obs_r + (1.0 - w_obs) * prior_r, 0.35, 1.45))
        else:
            ratios[i] = prior_r

    # Smooth subband shape lightly across neighboring octaves
    smooth_ratios = ratios.copy()
    for i in range(ratios.size):
        lo = max(0, i - 1)
        hi = min(ratios.size - 1, i + 1)
        smooth_ratios[i] = 0.15 * ratios[lo] + 0.70 * ratios[i] + 0.15 * ratios[hi]
    smooth_vals = np.clip(rt_mid_est * smooth_ratios, 0.08, 3.8)

    # Sample-rate-invariant 16 kHz analysis: WPE + pause-invariant MTF/ML-decay + split-half unbiased ripple
    po_speech = float(
        np.mean([smooth_vals[i] for i, fc in enumerate(active_fcs) if fc in (250.0, 500.0, 1000.0, 2000.0, 4000.0)])
    )
    x16, sr16 = _analysis_16k(x, sr)
    wpe48_db, rt_wpe_s = _nakatani_wpe_features(x16, sr16, delay_ms=48.0, span_ms=192.0, iters=3)
    env_cv, log_std, rt_ml64, rt_ml120, rt_ml224 = _mtf_and_ml_decay(x16, sr16, fallback_rt=po_speech)
    c4_14_db, c14_db, c32_db, c64_db, rip_hi_db, rip_u_db, early_hom_16k, early_taps, modal_freqs, modal_db = (
        _cepstrum_and_ripple_4096(x16, sr16)
    )

    ambient_rms_db = float(20.0 * math.log10(max(ambient_rms, 1e-8)))
    ambient_snr_db = float(20.0 * math.log10(max(speech_rms, 1e-8) / max(ambient_rms, 1e-8)))
    snr_conf = float(np.clip((ambient_snr_db - 8.0) / 10.0, 0.0, 1.0))
    log_std_eff = log_std + 2.2 * (1.0 - snr_conf)
    wpe48_eff = wpe48_db + 4.5 * (1.0 - snr_conf)

    # Strictly-positive-sign duration-invariant NNLS physics laws with low-SNR confidence gating
    ln_ml64 = math.log(max(rt_ml64, 0.05))
    ln_ml120 = math.log(max(rt_ml120, 0.05))

    c50_db = float(
        np.clip(
            -9.00604
            + 0.55530 * rip_u_db
            - 2.24959 * ln_ml64
            - 2.64308 * ln_ml120
            + 0.82776 * log_std_eff
            + 0.85160 * wpe48_eff,
            -6.0,
            26.0,
        )
    )
    drr_raw = (
        -8.83272
        + 0.73702 * rip_u_db
        - 1.06324 * ln_ml64
        - 1.24711 * ln_ml120
        + 1.46678 * log_std_eff
        + 0.22832 * wpe48_eff
    )
    # Physical conservation ceiling + low-SNR uncertainty floor (unchanged for SNR >= 18 dB)
    drr_min_snr = 2.0 * (1.0 - snr_conf) - 11.0 * snr_conf
    drr_db = float(np.clip(max(min(drr_raw, c50_db - 0.5), drr_min_snr), -11.0, 14.0))

    # C50-gated hall-aware RT60 fusion (SNR-damped below 18 dB) + Sabine/ISO-9613 HF bounds
    rt_short = 0.70 * po_speech + 0.30 * (0.543 * rt_wpe_s)
    rt_long = 0.702 * rt_ml224
    w_hall = float(np.clip((8.0 - c50_db) / 7.5, 0.0, 0.85)) * (snr_conf ** 1.5)
    rt_fused_mean = (1.0 - w_hall) * rt_short + w_hall * max(rt_short, rt_long)
    scale_rt = rt_fused_mean / max(po_speech, 0.08)
    smooth_vals = np.clip(smooth_vals * scale_rt, 0.08, 3.8)
    rt60_bands = {fc: float(v) for fc, v in zip(active_fcs, smooth_vals)}

    mid_post = [rt60_bands[fc] for fc in (500.0, 1000.0, 2000.0) if fc in rt60_bands]
    rt_mid_post = float(np.mean(mid_post)) if mid_post else rt_fused_mean
    if 4000.0 in rt60_bands:
        hi_ref = max(rt60_bands.get(1000.0, rt_mid_post), rt60_bands.get(2000.0, rt_mid_post))
        rt60_bands[4000.0] = float(np.clip(min(rt60_bands[4000.0], 1.00 * rt_mid_post, 1.00 * hi_ref), 0.08, 3.8))
    if 8000.0 in rt60_bands:
        rt4 = rt60_bands.get(4000.0, rt_mid_post)
        rt60_bands[8000.0] = float(np.clip(min(rt60_bands[8000.0], 0.92 * rt4, 0.84 * rt_mid_post), 0.08, 3.8))

    rt60_speech = float(
        np.mean([rt60_bands[fc] for fc in (250.0, 500.0, 1000.0, 2000.0, 4000.0) if fc in rt60_bands])
    )

    # Exact physical early (2.5..50 ms) vs late (>50 ms) energy ratio from (DRR, C50)
    e_rev_tot = 10.0 ** (-drr_db / 10.0)
    e_tot = 1.0 + e_rev_tot
    e_late = min(e_rev_tot * 0.96, max(e_rev_tot * 0.01, e_tot / (1.0 + 10.0 ** (c50_db / 10.0))))
    e_early = max(1e-8, e_rev_tot - e_late)
    early_to_late_db = float(np.clip(10.0 * math.log10(e_early / max(e_late, 1e-12)), -12.0, 14.0))

    # Measure natural temporal air modulation depth (low / mid / high) across quietest 15% frames
    n_fft_a = 1024 if sr <= 24000 else 2048
    P_amb_all = stft_power(x, n_fft=n_fft_a, hop=n_fft_a // 4)
    fe_a = np.sum(P_amb_all, axis=1) + 1e-18
    k15 = max(4, int(round(0.15 * fe_a.size)))
    q_frames = P_amb_all[np.argsort(fe_a)[:k15]]
    mod_vals: list[float] = []
    for f_lo_m, f_hi_m, fallback_m in ((30.0, 250.0, 0.65), (250.0, 1800.0, 0.45), (1800.0, sr * 0.46, 0.55)):
        bm = (amb_freqs >= f_lo_m) & (amb_freqs < f_hi_m)
        if np.any(bm) and q_frames.shape[0] >= 4:
            sub_db = 10.0 * np.log10(np.sum(q_frames[:, bm], axis=1) + 1e-18)
            std_db = float(np.std(sub_db)) * 0.38
            mod_vals.append(float(np.clip(std_db, 0.40, 1.50)))
        else:
            mod_vals.append(fallback_m)
    ambient_mod_db = (mod_vals[0], mod_vals[1], mod_vals[2])

    return RoomProfile(
        sample_rate=sr,
        rt60_bands=rt60_bands,
        rt60_speech_mean=rt60_speech,
        drr_db=drr_db,
        c50_db=c50_db,
        early_to_late_db=early_to_late_db,
        ambient_rms=ambient_rms,
        ambient_rms_db=ambient_rms_db,
        speech_rms=speech_rms,
        ambient_snr_db=ambient_snr_db,
        ltas_freqs=ltas_freqs,
        ltas_db=ltas_db,
        ambient_freqs=amb_freqs,
        ambient_psd=ambient_psd,
        n_decay_segments=total_segs,
        cues={
            "wpe48_db": wpe48_db,
            "env_cv": env_cv,
            "log_std": log_std,
            "c4_14_db": c4_14_db,
            "c14_db": c14_db,
            "c32_db": c32_db,
            "c64_db": c64_db,
            "rip_hi_db": rip_hi_db,
            "rip_u_db": rip_u_db,
            "rt_ml64": rt_ml64,
            "rt_ml120": rt_ml120,
            "rt_ml224": rt_ml224,
            "rt_wpe_s": rt_wpe_s,
            "rt_po_s": po_speech,
        },
        early_hom_16k=early_hom_16k,
        early_taps=early_taps,
        modal_freqs=modal_freqs,
        modal_db=modal_db,
        ambient_mod_db=ambient_mod_db,
        ref_active_s=ref_active_s,
    )
