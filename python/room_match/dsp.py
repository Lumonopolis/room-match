from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.signal import fftconvolve

from .acoustics import (
    OCTAVE_BANDS,
    RoomProfile,
    _analysis_16k,
    _compute_third_octave_ltas_with_dur,
    _get_hann,
    _nakatani_wpe_features,
    _sanitize_audio,
    active_speech_rms,
    estimate_room_profile,
)


def dereverb_wpe(
    audio: np.ndarray,
    sr: int,
    strength: float = 1.0,
    auto_gate: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Zero-ML variance-normalized STFT-WPE blind dereverberator with automatic dry-source bypass.

    Returns (dereverbed_audio, effective_strength, source_wpe48_db). Dry studio pickups (wpe48 >= 25.5 dB
    or anechoic decay rt_ml64 < 0.22 s with crisp modulation env_cv > 1.65) bypass with zero alteration;
    boxy/reverberant pickups undergo full-band (70..7800 Hz) WPE tail removal plus gentle source-room
    ambient suppression before re-rooming into the target space.
    """
    x = _sanitize_audio(audio)
    if strength <= 1e-4 or x.size < int(0.35 * sr):
        return x.copy(), 0.0, 40.0

    max_probe = int(5.0 * sr)
    if x.size > max_probe:
        p0 = (x.size - max_probe) // 2
        x_probe = x[p0 : p0 + max_probe]
    else:
        x_probe = x
    x16, sr16 = _analysis_16k(x_probe, sr)
    src_wpe_db, _ = _nakatani_wpe_features(x16, sr16, delay_ms=48.0, span_ms=160.0, iters=2)
    gate = float(np.clip((25.5 - src_wpe_db) / 6.0, 0.0, 1.0)) if auto_gate else 1.0
    eff = float(np.clip(strength * gate, 0.0, 1.0))
    if eff <= 0.02:
        return x.copy(), 0.0, src_wpe_db

    if sr <= 24000:
        n_fft, hop, delay, taps = 512, 128, 2, 16
        win = _get_hann(n_fft)
    else:
        n_fft, hop, delay, taps = 1024, 512, 2, 12
        win = np.sqrt(_get_hann(n_fft))
    xp = np.pad(x, (n_fft, n_fft), mode="constant")
    n_frames = 1 + (xp.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    Y = rfft(xp[idx] * win[None, :], axis=1)
    freqs = rfftfreq(n_fft, 1.0 / sr)
    P = Y.real * Y.real + Y.imag * Y.imag

    fe = np.sum(P, axis=1)
    k_low = max(3, int(round(0.06 * n_frames)))
    src_amb = np.mean(P[np.argsort(fe)[:k_low]], axis=0)
    src_snr_db = 10.0 * math.log10((float(np.percentile(fe, 92)) + 1e-18) / (float(np.sum(src_amb)) + 1e-18))

    X_hat = Y.copy()
    start_t = delay + taps
    if n_frames > start_t + 8:
        t_idx = np.arange(start_t, n_frames)
        diag_idx = np.arange(taps)
        vm = np.flatnonzero((freqs >= 70.0) & (freqs <= min(7800.0, sr * 0.46)))
        lam_kern = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        for fi in vm:
            yf = Y[:, fi]
            y_tgt = yf[t_idx]
            Yl = np.stack([yf[t_idx - delay - l] for l in range(taps)], axis=1)
            pow_y = y_tgt.real * y_tgt.real + y_tgt.imag * y_tgt.imag
            floor_f = max(float(np.mean(pow_y)) * 1e-4, src_amb[fi] * 1.2, 1e-12)
            lam = np.maximum(pow_y, floor_f)
            for _ in range(3):
                lam_s = np.convolve(np.pad(lam, 1, mode="edge"), lam_kern, mode="valid")
                inv_lam = 1.0 / np.maximum(lam_s, floor_f)
                Yw = Yl * inv_lam[:, None]
                R = Yl.conj().T @ Yw
                reg = 0.020 * float(np.trace(R).real / taps) + 1e-12
                R[diag_idx, diag_idx] += reg
                g = np.linalg.solve(R, Yw.conj().T @ y_tgt)
                x_f = y_tgt - (Yl @ g)
                lam = np.maximum(x_f.real * x_f.real + x_f.imag * x_f.imag, floor_f)
            mag_y = np.sqrt(pow_y + 1e-18)
            mag_x = np.abs(x_f)
            ratio = np.clip(mag_x / mag_y, 0.12, 1.0)
            x_safe = x_f * (ratio * mag_y / (mag_x + 1e-18))
            X_hat[t_idx, fi] = (1.0 - eff) * y_tgt + eff * x_safe

    if src_snr_db < 38.0:
        px = X_hat.real * X_hat.real + X_hat.imag * X_hat.imag
        g_raw = np.clip((px - 1.15 * src_amb[None, :]) / (px + 1e-18), 0.10, 1.0)
        g_sm = g_raw.copy()
        for t in range(1, n_frames):
            g_sm[t] = 0.60 * g_sm[t - 1] + 0.40 * g_raw[t]
        X_hat *= (1.0 - eff) + eff * np.sqrt(g_sm)

    frames = irfft(X_hat, n=n_fft, axis=1) * win[None, :]
    out = np.zeros(xp.size, dtype=np.float64)
    w_acc = np.zeros(xp.size, dtype=np.float64)
    w2 = win * win
    for f in range(n_frames):
        s = f * hop
        out[s : s + n_fft] += frames[f]
        w_acc[s : s + n_fft] += w2
    out /= np.maximum(w_acc, 1e-12)
    return out[n_fft : n_fft + x.size], eff, src_wpe_db


def _resample_sinc_exact(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Deterministic Hamming-windowed sinc resampler matching TS resampleLinearSinc bit-for-bit."""
    if orig_sr == target_sr or x.size == 0:
        return x.copy()
    ratio = float(target_sr) / float(orig_sr)
    out_len = max(1, int(round(x.size * ratio)))
    cutoff = min(1.0, ratio) * 0.94
    half_k = min(24, int(math.ceil(8.0 / ratio))) if ratio < 1.0 else 8
    inv_ratio = float(orig_sr) / float(target_sr)
    out = np.zeros(out_len, dtype=np.float64)
    n = x.size
    for i in range(out_len):
        center = i * inv_ratio
        c_int = int(math.floor(center))
        j0 = max(0, c_int - half_k)
        j1 = min(n - 1, c_int + half_k)
        js = np.arange(j0, j1 + 1, dtype=np.float64)
        d = center - js
        u = math.pi * cutoff * d
        sinc = np.where(np.abs(u) < 1e-8, 1.0, np.sin(u) / np.where(np.abs(u) < 1e-8, 1.0, u))
        win = 0.54 + 0.46 * np.cos(math.pi * d / float(half_k + 1))
        w = sinc * win
        w_sum = float(np.sum(w))
        out[i] = float(np.dot(x[j0 : j1 + 1], w) / w_sum) if w_sum > 1e-12 else 0.0
    return out


def _allpass_diffuse(x: np.ndarray, delay: int, gain: float) -> np.ndarray:
    """Short Schroeder allpass diffuser eliminating bare early-reflection comb spikes."""
    n = x.size
    y = np.zeros(n, dtype=np.float64)
    buf = np.zeros(delay, dtype=np.float64)
    idx = 0
    for i in range(n):
        delayed = buf[idx]
        v = x[i] - gain * delayed
        y[i] = delayed + gain * v
        buf[idx] = v
        idx += 1
        if idx == delay:
            idx = 0
    return y


def synthesize_room_ir(profile: RoomProfile, sr: int | None = None, seed: int = 1337) -> np.ndarray:
    """Synthesize a zero-comb decorrelated acoustic IR matching profile.rt60_bands, drr_db, and c50_db."""
    sr = int(sr or profile.sample_rate)
    rng = np.random.default_rng(seed)

    max_rt60 = max(profile.rt60_bands.values()) if profile.rt60_bands else profile.rt60_speech_mean
    ir_dur = float(np.clip(max_rt60 * 1.15, 0.24, 3.6))
    n = max(512, int(round(ir_dur * sr)))
    n_fft = 1 << int(math.ceil(math.log2(n)))
    freqs = rfftfreq(n_fft, 1.0 / sr)
    t = np.arange(n, dtype=np.float64) / float(sr)

    # 1. Frequency-dependent decorrelated late tail starting past 50 ms (crossfade 36..58 ms)
    active_fcs = sorted(fc for fc in OCTAVE_BANDS if fc * math.sqrt(2.0) < sr * 0.48)
    if not active_fcs:
        active_fcs = [500.0, 1000.0, 2000.0]

    log_f = np.log2(np.maximum(freqs, 20.0))
    log_c = np.log2(np.array(active_fcs, dtype=np.float64))
    band_weights = np.zeros((len(active_fcs), freqs.size), dtype=np.float64)
    for bi, lc in enumerate(log_c):
        if bi == 0:
            hi = log_c[1] if len(log_c) > 1 else lc + 1.0
            w = np.where(log_f <= lc, 1.0, np.where(log_f < hi, 0.5 * (1.0 + np.cos(math.pi * (log_f - lc) / (hi - lc))), 0.0))
        elif bi == len(log_c) - 1:
            lo = log_c[bi - 1]
            w = np.where(log_f >= lc, 1.0, np.where(log_f > lo, 0.5 * (1.0 + np.cos(math.pi * (lc - log_f) / (lc - lo))), 0.0))
        else:
            lo = log_c[bi - 1]
            hi = log_c[bi + 1]
            w = np.where(
                (log_f > lo) & (log_f <= lc),
                0.5 * (1.0 + np.cos(math.pi * (lc - log_f) / (lc - lo))),
                np.where((log_f > lc) & (log_f < hi), 0.5 * (1.0 + np.cos(math.pi * (log_f - lc) / (hi - lc))), 0.0),
            )
        band_weights[bi] = w

    late_ramp = np.clip((t - 0.044) / 0.018, 0.0, 1.0) ** 1.3
    late_tail = np.zeros(n, dtype=np.float64)
    for bi, fc in enumerate(active_fcs):
        rt_b = float(np.clip(profile.rt60_bands.get(fc, profile.rt60_speech_mean), 0.06, 4.0))
        noise = rng.standard_normal(n)
        band_noise = irfft(rfft(noise, n=n_fft) * band_weights[bi], n=n_fft)[:n]
        decay_env = np.exp(-6.90775527898 * t / rt_b) * late_ramp
        late_tail += band_noise * decay_env

    # 2. Diffuse early reflections (2.6..48 ms) + band-split homomorphic specular reflections (100..5500 Hz)
    tau_e = float(np.clip(profile.rt60_speech_mean * 0.055, 0.012, 0.038))
    n_guard = max(2, int(round(0.0026 * sr)))
    early_env = np.where(t >= 0.0026, np.exp(-(t - 0.0026) / tau_e), 0.0) * np.where(
        t <= 0.046, 1.0, np.exp(-(t - 0.046) / 0.006)
    )
    early_diff = rng.standard_normal(n) * early_env
    early_diff = _allpass_diffuse(early_diff, max(9, int(round(0.0013 * sr))), 0.45)
    early_diff = _allpass_diffuse(early_diff, max(13, int(round(0.0021 * sr))), 0.40)
    early_diff[:n_guard] = 0.0

    early = early_diff
    rt_gate = float(np.clip((1.65 - profile.rt60_speech_mean) / 0.60, 0.0, 1.0))
    if profile.early_hom_16k is not None and profile.early_hom_16k.size > 0 and rt_gate > 0.01:
        h_hom = (
            _resample_sinc_exact(profile.early_hom_16k, 16000, sr)
            if sr != 16000
            else profile.early_hom_16k
        )
        es = np.zeros(n, dtype=np.float64)
        m_len = min(n, h_hom.size)
        es[:m_len] = h_hom[:m_len]
        es[:n_guard] = 0.0
        if float(np.sum(es * es)) > 1e-12:
            wet_w = float(np.clip((7.5 - profile.drr_db) / 11.0, 0.35, 1.0))
            eff_mix = float(np.clip(0.92 * wet_w * rt_gate, 0.0, 0.96))
            E_diff = rfft(early_diff, n=n_fft)
            E_spec = rfft(es, n=n_fft)
            in_b = np.clip((freqs - 100.0) / 60.0, 0.0, 1.0) * np.clip((5500.0 - freqs) / 400.0, 0.0, 1.0)
            ed_b = float(np.sum((E_diff.real ** 2 + E_diff.imag ** 2) * in_b)) + 1e-15
            es_b = float(np.sum((E_spec.real ** 2 + E_spec.imag ** 2) * in_b)) + 1e-15
            spec_scale = math.sqrt(ed_b / es_b)
            w_d = 1.0 - in_b + in_b * math.sqrt(1.0 - eff_mix)
            w_s = in_b * math.sqrt(eff_mix) * spec_scale
            early = irfft(E_diff * w_d + E_spec * w_s, n=n_fft)[:n]
            early[:n_guard] = 0.0

    # 3. Exact physical (DRR, C50) energy split + speech-band (125..4000 Hz) SR-invariant DRR normalization
    e_rev_tot = 10.0 ** (-float(np.clip(profile.drr_db, -12.0, 20.0)) / 10.0)
    e_tot = 1.0 + e_rev_tot
    e_late_tgt = e_tot / (1.0 + 10.0 ** (float(np.clip(profile.c50_db, -6.0, 28.0)) / 10.0))
    e_late_tgt = min(e_rev_tot * 0.96, max(e_rev_tot * 0.01, e_late_tgt))
    e_early_tgt = max(1e-8, e_rev_tot - e_late_tgt)

    early *= math.sqrt(e_early_tgt / (float(np.sum(early * early)) + 1e-15))
    late_tail *= math.sqrt(e_late_tgt / (float(np.sum(late_tail * late_tail)) + 1e-15))
    reverb = early + late_tail
    reverb[:n_guard] = 0.0

    n_fade = min(n // 5, int(round(0.030 * sr)))
    if n_fade > 2:
        reverb[-n_fade:] *= np.linspace(1.0, 0.0, n_fade)

    # Normalize reverb power inside 125..4000 Hz against direct delta (|D(f)|^2 = 1) -> 48 kHz == 16 kHz!
    R_pow = np.abs(rfft(reverb, n=n_fft)) ** 2
    sb = (freqs >= 125.0) & (freqs <= 4000.0)
    e_rev_sb = float(np.mean(R_pow[sb])) + 1e-15
    reverb *= math.sqrt(e_rev_tot / e_rev_sb)

    ir = reverb.copy()
    ir[0] = 1.0
    ir /= math.sqrt(float(np.sum(ir * ir)) + 1e-15)
    return ir


def _minimum_phase_fir_from_mag(mag_rfft: np.ndarray, n_taps: int) -> np.ndarray:
    """Reconstruct strictly minimum-phase causal FIR from one-sided target magnitude via real cepstrum."""
    n_fft = (mag_rfft.size - 1) * 2
    log_mag = np.log(np.maximum(mag_rfft, 1e-4))
    cep = irfft(log_mag, n=n_fft)
    win = np.zeros(n_fft, dtype=np.float64)
    win[0] = 1.0
    win[1 : n_fft // 2] = 2.0
    win[n_fft // 2] = 1.0
    min_phase_spec = np.exp(rfft(cep * win, n=n_fft))
    h = irfft(min_phase_spec, n=n_fft)[:n_taps].copy()
    fade = max(8, n_taps // 6)
    h[-fade:] *= 0.5 * (1.0 + np.cos(math.pi * np.arange(fade) / float(fade)))
    return h


def _fit_parametric_bands(freqs: np.ndarray, gain_db: np.ndarray) -> list[dict[str, float]]:
    """Summarize continuous 1/3-octave EQ delta into 8 clean DAW parametric EQ bands."""
    centers = [80.0, 160.0, 315.0, 630.0, 1250.0, 2500.0, 5000.0, 10000.0]
    bands: list[dict[str, float]] = []
    max_f = float(freqs[-1])
    for idx, fc in enumerate(centers):
        if fc > max_f * 0.95:
            continue
        g = float(np.interp(math.log2(fc), np.log2(freqs), gain_db))
        btype = "low_shelf" if idx == 0 else ("high_shelf" if fc >= 5000.0 and fc * 1.6 > max_f else "peaking")
        bands.append({"freq_hz": round(fc, 1), "gain_db": round(g, 2), "q": 1.1 if btype == "peaking" else 0.71, "type": btype})
    return bands


def _solve_spd_cholesky(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Small real symmetric positive-definite Cholesky solve (exact bit-for-bit mirror in TS & C++)."""
    m = A.shape[0]
    L = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1):
            s = float(A[i, j])
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                L[i, i] = math.sqrt(max(s, 1e-18))
            else:
                L[i, j] = s / L[j, j]
    y = np.zeros(m, dtype=np.float64)
    for i in range(m):
        s = float(b[i])
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    x = np.zeros(m, dtype=np.float64)
    for i in range(m - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, m):
            s -= L[k, i] * x[k]
        x[i] = s / L[i, i]
    return x


def fit_minimum_phase_eq(
    ref_profile: RoomProfile,
    adr_after_ir: np.ndarray,
    sr: int,
    eq_strength: float = 1.0,
    max_gain_db: float = 18.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, float]]]:
    """Compute duration-regularized, smooth minimum-phase 1/3-octave LTAS matching FIR and DAW parametric EQ bands."""
    adr_freqs, adr_ltas_db, t_adr = _compute_third_octave_ltas_with_dur(adr_after_ir, sr)
    ref_ltas_db = np.interp(np.log2(adr_freqs), np.log2(ref_profile.ltas_freqs), ref_profile.ltas_db)

    mid_m = (adr_freqs >= 250.0) & (adr_freqs <= min(4000.0, sr * 0.42))
    ref_mid = float(np.mean(ref_ltas_db[mid_m])) if np.any(mid_m) else float(np.mean(ref_ltas_db))
    adr_mid = float(np.mean(adr_ltas_db[mid_m])) if np.any(mid_m) else float(np.mean(adr_ltas_db))

    raw_delta = (ref_ltas_db - ref_mid) - (adr_ltas_db - adr_mid)
    B = adr_freqs.size
    w = np.ones(B, dtype=np.float64)
    for i, fc in enumerate(adr_freqs):
        if fc < 90.0:
            w[i] = max(0.0, (fc / 90.0) ** 2.0) * 0.25
        elif fc > 6300.0:
            w[i] = float(np.clip((9000.0 - fc) / 2700.0, 0.0, 1.0)) * ((6300.0 / fc) ** 1.2)
        rel_min = min(float(ref_ltas_db[i] - ref_mid), float(adr_ltas_db[i] - adr_mid))
        if rel_min < -28.0:
            w[i] *= float(np.clip((rel_min + 40.0) / 12.0, 0.0, 1.0))

    t_eff = min(max(float(getattr(ref_profile, "ref_active_s", 3.5)), 0.4), max(t_adr, 0.4))
    dur_scale = (3.0 / max(t_eff, 0.6)) ** 1.5
    lam_d2 = 2.5 * dur_scale
    lam_r = 0.04 * dur_scale

    if B >= 3:
        A = np.diag(w) + lam_r * np.eye(B, dtype=np.float64)
        for i in range(B - 1):
            w_pair = min(float(w[i]), float(w[i + 1]))
            if w_pair < 0.35:
                ld1 = 2.5 * dur_scale * (1.0 - w_pair / 0.35)
                A[i, i] += ld1
                A[i, i + 1] -= ld1
                A[i + 1, i] -= ld1
                A[i + 1, i + 1] += ld1
        for i in range(B - 2):
            A[i, i] += lam_d2
            A[i, i + 1] -= 2.0 * lam_d2
            A[i, i + 2] += lam_d2
            A[i + 1, i] -= 2.0 * lam_d2
            A[i + 1, i + 1] += 4.0 * lam_d2
            A[i + 1, i + 2] -= 2.0 * lam_d2
            A[i + 2, i] += lam_d2
            A[i + 2, i + 1] -= 2.0 * lam_d2
            A[i + 2, i + 2] += lam_d2
        delta_db = _solve_spd_cholesky(A, w * raw_delta)
    else:
        delta_db = raw_delta.copy()

    if np.any(mid_m):
        delta_db -= float(np.mean(delta_db[mid_m]))
    cap = min(float(max_gain_db), 12.0)
    delta_db = cap * np.tanh((delta_db * float(eq_strength)) / max(cap, 1e-6))

    n_fft = 2048 if sr <= 24000 else 4096
    n_taps = 1024 if sr <= 24000 else 2048
    fft_freqs = rfftfreq(n_fft, 1.0 / sr)
    interp_db = np.interp(
        np.log2(np.maximum(fft_freqs, 20.0)),
        np.log2(adr_freqs),
        delta_db,
        left=float(delta_db[0]),
        right=float(delta_db[-1]),
    )
    mag = np.power(10.0, interp_db / 20.0)
    eq_fir = _minimum_phase_fir_from_mag(mag, n_taps=n_taps)
    param_bands = _fit_parametric_bands(adr_freqs, delta_db)
    return eq_fir, adr_freqs, delta_db, param_bands


def synthesize_room_tone(
    ambient_psd: np.ndarray,
    ambient_freqs: np.ndarray,
    ambient_rms: float,
    duration_s: float = 60.0,
    sr: int = 48000,
    seed: int = 42,
    mod_depths: tuple[float, float, float] = (0.65, 0.45, 0.55),
) -> np.ndarray:
    """Synthesize a living, circularly seamless room-tone bed with tonal-peak coherence and organic multi-band drift."""
    n_fft = 2048 if sr <= 24000 else 4096
    n_total = max(n_fft, int(round(duration_s * sr)))
    if ambient_rms <= 1e-8:
        return np.zeros(n_total, dtype=np.float64)

    rng = np.random.default_rng(seed)
    hop = n_fft // 4
    freqs = rfftfreq(n_fft, 1.0 / sr)

    psd_grid = np.interp(freqs, ambient_freqs, np.maximum(ambient_psd, 0.0), left=0.0, right=0.0)
    psd_grid[0] = 0.0

    # 1. Separate narrowband tonal peaks (> +6 dB over 15-bin median in 40..min(8000, 0.45*sr) Hz)
    stoch_psd = psd_grid.copy()
    tonal_cands: list[tuple[float, int, float, float]] = []
    mean_psd = float(np.mean(psd_grid)) + 1e-18
    f_tonal_max = min(8000.0, 0.45 * sr)
    for k in range(1, freqs.size - 1):
        fk = float(freqs[k])
        if 40.0 <= fk <= f_tonal_max and psd_grid[k] > mean_psd * 1e-3:
            lo = max(1, k - 7)
            hi = min(freqs.size - 1, k + 8)
            med = float(np.median(psd_grid[lo:hi]))
            if psd_grid[k] > 4.0 * max(med, 1e-18):
                prom = float(psd_grid[k]) / max(med, 1e-18)
                tonal_cands.append((prom, k, float(psd_grid[k] - med), med))
    tonal_cands.sort(key=lambda item: (-item[0], item[1]))
    tonal_bins: list[tuple[int, float]] = []
    for _, k, t_pow, med in tonal_cands[:16]:
        tonal_bins.append((k, t_pow))
        stoch_psd[k] = med

    mag_grid = np.sqrt(np.maximum(stoch_psd, 0.0))

    # 2. Strictly periodic multi-band living air drift (integer cycles over n_total -> exact wrap at t=0==duration_s!)
    n_frames = int(math.ceil(n_total / float(hop)))
    dur_eff = n_total / float(sr)
    has_drift = any(d > 1e-4 for d in mod_depths)
    band_curves = np.zeros((3, n_frames), dtype=np.float64)
    if has_drift:
        u = np.arange(n_frames, dtype=np.float64) / float(max(n_frames, 1))
        base_rates = ((0.055, 0.11, 0.19, 0.29), (0.065, 0.13, 0.21, 0.31), (0.075, 0.15, 0.23, 0.34))
        for b in range(3):
            depth_db = float(np.clip(mod_depths[b], 0.0, 2.0))
            if depth_db <= 1e-4:
                continue
            acc = np.zeros(n_frames, dtype=np.float64)
            for rate in base_rates[b]:
                cyc = max(1, int(round(dur_eff * rate)))
                ph = float(rng.uniform(0.0, 2.0 * math.pi))
                acc += np.sin(2.0 * math.pi * cyc * u + ph) / math.sqrt(rate / 0.055)
            std_a = float(np.std(acc)) + 1e-12
            band_curves[b] = np.clip((acc / std_a) * depth_db, -2.5, 2.5)

    w_low = np.clip((320.0 - freqs) / 140.0, 0.0, 1.0)
    w_high = np.clip((freqs - 1400.0) / 800.0, 0.0, 1.0)
    w_mid = np.clip(1.0 - w_low - w_high, 0.0, 1.0)

    win = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft))
    win_sq = win * win
    out = np.zeros(n_total, dtype=np.float64)
    w_sq_acc = np.zeros(n_total, dtype=np.float64)
    for f in range(n_frames):
        phases = rng.uniform(0.0, 2.0 * math.pi, size=freqs.size)
        phases[0] = 0.0
        phases[-1] = 0.0
        drift_db = w_low * band_curves[0, f] + w_mid * band_curves[1, f] + w_high * band_curves[2, f]
        mag_f = mag_grid * np.power(10.0, drift_db / 20.0)
        frame = irfft(mag_f * np.exp(1j * phases), n=n_fft) * win
        start = (f * hop) % n_total
        end = start + n_fft
        if end <= n_total:
            out[start:end] += frame
            w_sq_acc[start:end] += win_sq
        else:
            first = n_total - start
            out[start:] += frame[:first]
            out[: n_fft - first] += frame[first:]
            w_sq_acc[start:] += win_sq[:first]
            w_sq_acc[: n_fft - first] += win_sq[first:]

    out /= np.sqrt(np.maximum(w_sq_acc, 1e-12))

    # 3. Sum phase-coherent circular sinusoids for narrowband hums (zero OLA flutter & zero loop click!)
    if tonal_bins:
        t_idx = np.arange(n_total, dtype=np.float64) / float(n_total)
        for k, t_pow in tonal_bins[:16]:
            cyc = max(1, int(round(float(freqs[k]) * dur_eff)))
            amp = (2.0 / float(n_fft)) * math.sqrt(max(t_pow, 0.0))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            out += amp * np.cos(2.0 * math.pi * cyc * t_idx + ph)

    cur_rms = float(np.sqrt(np.mean(out * out))) + 1e-12
    out *= ambient_rms / cur_rms
    return out


@dataclass
class MatchResult:
    matched_audio: np.ndarray
    wet_reverb_only: np.ndarray
    room_ir: np.ndarray
    eq_fir: np.ndarray
    eq_freqs: np.ndarray
    eq_delta_db: np.ndarray
    parametric_eq: list[dict[str, float]]
    room_tone_bed: np.ndarray
    profile: RoomProfile
    sample_rate: int
    solve_time_ms: float
    deroom_applied: float = 0.0
    source_wpe_db: float = 40.0
    bed_mix_scale: float = 1.0


def match_adr(
    ref_audio: np.ndarray,
    adr_audio: np.ndarray,
    sr: int,
    eq_strength: float = 1.0,
    reverb_strength: float = 1.0,
    room_tone_strength: float = 1.0,
    rt60_scale: float = 1.0,
    drr_offset_db: float = 0.0,
    room_tone_duration_s: float | None = None,
    seed: int = 1337,
    cached_profile: RoomProfile | None = None,
    deroom_strength: float = 1.0,
    deroom_auto: bool = True,
    cached_adr: tuple[np.ndarray, float, float] | None = None,
) -> MatchResult:
    """Match dry or boxy-room ADR audio to the acoustics, mic EQ, loudness, and living ambient floor of ref_audio."""
    t0 = time.perf_counter()
    ref = _sanitize_audio(ref_audio)
    adr_raw = _sanitize_audio(adr_audio)
    if adr_raw.size < int(0.1 * sr):
        raise ValueError("ADR audio too short")

    if cached_adr is not None:
        adr, deroom_applied, src_wpe_db = cached_adr
    else:
        adr, deroom_applied, src_wpe_db = dereverb_wpe(
            adr_raw, sr=sr, strength=float(np.clip(deroom_strength, 0.0, 1.0)), auto_gate=deroom_auto
        )

    base_profile = cached_profile if cached_profile is not None else estimate_room_profile(ref, sr)
    if rt60_scale == 1.0 and drr_offset_db == 0.0:
        profile = base_profile
    else:
        profile = RoomProfile(
            sample_rate=base_profile.sample_rate,
            rt60_bands={fc: float(np.clip(v * rt60_scale, 0.08, 3.6)) for fc, v in base_profile.rt60_bands.items()},
            rt60_speech_mean=float(np.clip(base_profile.rt60_speech_mean * rt60_scale, 0.08, 3.6)),
            drr_db=float(np.clip(base_profile.drr_db + drr_offset_db, -10.0, 18.0)),
            c50_db=base_profile.c50_db,
            early_to_late_db=base_profile.early_to_late_db,
            ambient_rms=base_profile.ambient_rms,
            ambient_rms_db=base_profile.ambient_rms_db,
            speech_rms=base_profile.speech_rms,
            ambient_snr_db=base_profile.ambient_snr_db,
            ltas_freqs=base_profile.ltas_freqs,
            ltas_db=base_profile.ltas_db,
            ambient_freqs=base_profile.ambient_freqs,
            ambient_psd=base_profile.ambient_psd,
            n_decay_segments=base_profile.n_decay_segments,
            cues=base_profile.cues,
            early_hom_16k=base_profile.early_hom_16k,
            early_taps=base_profile.early_taps,
            modal_freqs=base_profile.modal_freqs,
            modal_db=base_profile.modal_db,
            ambient_mod_db=base_profile.ambient_mod_db,
            ref_active_s=base_profile.ref_active_s,
        )
    ir_eff = synthesize_room_ir(profile, sr=sr, seed=seed)
    if reverb_strength != 1.0:
        ir_eff = ir_eff.copy()
        ir_eff[1:] *= float(np.clip(reverb_strength, 0.0, 1.5))
        ir_eff /= math.sqrt(float(np.sum(ir_eff * ir_eff)) + 1e-15)

    adr_wet = fftconvolve(adr, ir_eff, mode="full")[: adr.size]
    eq_fir, eq_freqs, eq_delta_db, param_eq = fit_minimum_phase_eq(
        profile, adr_wet, sr=sr, eq_strength=eq_strength
    )
    adr_eq_wet = fftconvolve(adr_wet, eq_fir, mode="full")[: adr.size]
    adr_eq = fftconvolve(adr, eq_fir, mode="full")[: adr.size]
    wet_only = adr_eq_wet - ir_eff[0] * adr_eq

    # Time-domain active speech RMS loudness matching (exact, ambient-free)
    adr_sp_rms = active_speech_rms(adr_eq_wet, sr, ambient_rms=0.0)
    gain = profile.speech_rms / max(adr_sp_rms, 1e-8)
    adr_eq_wet *= gain
    wet_only *= gain

    bed_dur = room_tone_duration_s if room_tone_duration_s is not None else max(adr.size / float(sr), 1.0)
    target_amb_rms = profile.ambient_rms * float(np.clip(room_tone_strength, 0.0, 2.0))
    room_tone = synthesize_room_tone(
        profile.ambient_psd,
        profile.ambient_freqs,
        target_amb_rms,
        duration_s=bed_dur,
        sr=sr,
        seed=seed + 17,
        mod_depths=profile.ambient_mod_db,
    )
    bed_for_mix = room_tone[: adr.size]
    if bed_for_mix.size < adr.size:
        reps = int(math.ceil(adr.size / float(bed_for_mix.size)))
        bed_for_mix = np.tile(bed_for_mix, reps)[: adr.size]

    # Energy-conserving mix: subtract verified stationary noise floor already carried by source ADR
    bed_mix_scale = 1.0
    frame_len_p = max(64, int(round(0.020 * sr)))
    n_fp = adr_eq.size // frame_len_p
    if n_fp >= 8 and target_amb_rms > 1e-8:
        dir_scale = gain * ir_eff[0]
        fp_src = np.mean((adr_eq[: n_fp * frame_len_p] * dir_scale).reshape(n_fp, frame_len_p) ** 2, axis=1)
        fp_s = np.sort(fp_src)
        sp_p = float(np.percentile(fp_s, 90))
        k_low = max(2, int(round(0.04 * n_fp)))
        p_low_src = float(np.mean(fp_s[:k_low]))
        is_stationary_floor = fp_s[k_low - 1] <= 4.0 * max(float(fp_s[0]), 1e-18)
        if is_stationary_floor and p_low_src < 0.04 * sp_p and (profile.ambient_snr_db < 26.0 or p_low_src > 0.004 * sp_p):
            p_tgt = target_amb_rms * target_amb_rms
            bed_mix_scale = max(0.35, math.sqrt(max(0.0, p_tgt - p_low_src) / max(p_tgt, 1e-18)))

    matched = adr_eq_wet + bed_for_mix * bed_mix_scale
    pk = float(np.max(np.abs(matched)))
    if pk > 0.98:
        lim = 0.98 / pk
        matched *= lim
        wet_only *= lim

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return MatchResult(
        matched_audio=matched,
        wet_reverb_only=wet_only,
        room_ir=ir_eff,
        eq_fir=eq_fir,
        eq_freqs=eq_freqs,
        eq_delta_db=eq_delta_db,
        parametric_eq=param_eq,
        room_tone_bed=room_tone,
        profile=profile,
        sample_rate=sr,
        solve_time_ms=elapsed_ms,
        deroom_applied=deroom_applied,
        source_wpe_db=src_wpe_db,
        bed_mix_scale=bed_mix_scale,
    )


@dataclass
class MultichannelMatchResult:
    matched_audio: np.ndarray  # [N, C] interleaved
    wet_reverb_only: np.ndarray  # [N, C]
    room_ir: np.ndarray  # [L, C]
    room_tone_bed: np.ndarray  # [T, C]
    channel_results: list[MatchResult]
    sample_rate: int
    channels: int
    solve_time_ms: float


def match_adr_multichannel(
    ref_audio: np.ndarray,
    adr_audio: np.ndarray,
    sr: int,
    eq_strength: float = 1.0,
    reverb_strength: float = 1.0,
    room_tone_strength: float = 1.0,
    rt60_scale: float = 1.0,
    drr_offset_db: float = 0.0,
    room_tone_duration_s: float | None = None,
    seed: int = 1337,
    cached_profiles: list[RoomProfile] | None = None,
    deroom_strength: float = 1.0,
    deroom_auto: bool = True,
) -> MultichannelMatchResult:
    """Match mono or multi-channel (e.g. 2-ch Boom+Lav) ADR preserving independent per-channel acoustics & sample-0 sync."""
    t0 = time.perf_counter()
    ref_arr = np.asarray(ref_audio, dtype=np.float64)
    adr_arr = np.asarray(adr_audio, dtype=np.float64)
    ref_2d = ref_arr[:, None] if ref_arr.ndim == 1 else ref_arr
    adr_2d = adr_arr[:, None] if adr_arr.ndim == 1 else adr_arr
    c_ref = ref_2d.shape[1]
    c_adr = adr_2d.shape[1]
    n_ch = max(c_ref, c_adr)

    ch_results: list[MatchResult] = []
    shared_base: RoomProfile | None = None
    if c_ref == 1:
        if cached_profiles is not None and len(cached_profiles) > 0:
            shared_base = cached_profiles[0]
        else:
            shared_base = estimate_room_profile(ref_2d[:, 0], sr)

    for ch in range(n_ch):
        r_ch = ref_2d[:, ch if ch < c_ref else 0]
        a_ch = adr_2d[:, ch if ch < c_adr else 0]
        prof_hint = shared_base if c_ref == 1 else (
            cached_profiles[ch] if (cached_profiles is not None and ch < len(cached_profiles)) else None
        )
        res = match_adr(
            r_ch,
            a_ch,
            sr=sr,
            eq_strength=eq_strength,
            reverb_strength=reverb_strength,
            room_tone_strength=room_tone_strength,
            rt60_scale=rt60_scale,
            drr_offset_db=drr_offset_db,
            room_tone_duration_s=room_tone_duration_s,
            seed=seed + ch * 101,
            cached_profile=prof_hint,
            deroom_strength=deroom_strength,
            deroom_auto=deroom_auto,
        )
        ch_results.append(res)

    matched = np.column_stack([r.matched_audio for r in ch_results])
    wet = np.column_stack([r.wet_reverb_only for r in ch_results])
    max_ir = max(r.room_ir.size for r in ch_results)
    irs = np.zeros((max_ir, n_ch), dtype=np.float64)
    for ch, r in enumerate(ch_results):
        irs[: r.room_ir.size, ch] = r.room_ir
    max_bed = max(r.room_tone_bed.size for r in ch_results)
    beds = np.zeros((max_bed, n_ch), dtype=np.float64)
    for ch, r in enumerate(ch_results):
        beds[: r.room_tone_bed.size, ch] = r.room_tone_bed

    return MultichannelMatchResult(
        matched_audio=matched,
        wet_reverb_only=wet,
        room_ir=irs,
        room_tone_bed=beds,
        channel_results=ch_results,
        sample_rate=sr,
        channels=n_ch,
        solve_time_ms=(time.perf_counter() - t0) * 1000.0,
    )
