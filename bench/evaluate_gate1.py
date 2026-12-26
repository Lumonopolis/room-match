from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import RoomMatchCase, build_benchmark_cases
from room_match.acoustics import (
    RoomProfile,
    active_speech_rms,
    compute_third_octave_ltas,
    estimate_room_profile,
    measure_ir_profile,
    stft_power,
)
from room_match.dsp import (
    fit_minimum_phase_eq,
    match_adr,
    synthesize_room_ir,
    synthesize_room_tone,
)


def _build_mel_fb(sr: int, n_fft: int = 1024, n_mels: int = 40, fmin: float = 60.0) -> np.ndarray:
    fmax = sr * 0.47
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_bins)
    m_lo = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m_hi = 2595.0 * math.log10(1.0 + fmax / 700.0)
    hz_pts = 700.0 * (np.power(10.0, np.linspace(m_lo, m_hi, n_mels + 2) / 2595.0) - 1.0)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        lo, mid, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        w = np.maximum(0.0, np.minimum((freqs - lo) / max(mid - lo, 1e-8), (hi - freqs) / max(hi - mid, 1e-8)))
        s = float(np.sum(w))
        if s > 1e-8:
            fb[m] = w / s
    return fb


def compute_match_metrics(
    cand: np.ndarray,
    gt: np.ndarray,
    sr: int,
    mel_fb: np.ndarray,
    ref_ltas_db: np.ndarray | None = None,
    ref_ambient_psd: np.ndarray | None = None,
) -> dict[str, float]:
    n = min(cand.size, gt.size)
    y = cand[:n].copy()
    t = gt[:n].copy()
    rms_y = float(np.sqrt(np.mean(y * y))) + 1e-12
    rms_t = float(np.sqrt(np.mean(t * t))) + 1e-12
    rms_err_db = abs(20.0 * math.log10(rms_y / rms_t))

    P_t = np.sqrt(stft_power(t, 1024, 256) + 1e-18)
    P_y = np.sqrt(stft_power(y, 1024, 256) + 1e-18)
    M_t = np.maximum(P_t @ mel_fb.T, 0.0)
    M_y = np.maximum(P_y @ mel_fb.T, 0.0)

    log_mel_l1 = float(np.mean(np.abs(np.log(M_y + 1e-5) - np.log(M_t + 1e-5))))
    p_floor = (float(np.max(M_t)) + 1e-8) * 0.001
    pmel_l1 = float(np.mean(np.abs(np.log(M_y + p_floor) - np.log(M_t + p_floor))))

    f_t, ltas_t = compute_third_octave_ltas(t, sr)
    _, ltas_y = compute_third_octave_ltas(y, sr)
    band_m = (f_t >= 100.0) & (f_t <= min(7000.0, sr * 0.44))
    diff_raw = ltas_y[band_m] - ltas_t[band_m]
    ltas_rmse_db = float(np.sqrt(np.mean(diff_raw * diff_raw)))
    diff_shape = diff_raw - float(np.mean(diff_raw))
    ltas_shape_rmse_db = float(np.sqrt(np.mean(diff_shape * diff_shape)))

    # Noise-subtracted LTAS vs target ref_audio LTAS (apples-to-apples vocal tonal match!)
    _, ltas_y_clean = compute_third_octave_ltas(y, sr, ambient_psd=ref_ambient_psd)
    if ref_ltas_db is not None and ref_ltas_db.size == ltas_y_clean.size:
        d_ref = ltas_y_clean[band_m] - ref_ltas_db[band_m]
        d_ref = d_ref - float(np.mean(d_ref))
        ref_ltas_rmse_db = float(np.sqrt(np.mean(d_ref * d_ref)))
    else:
        ref_ltas_rmse_db = ltas_shape_rmse_db

    stft_l1 = float(np.mean(np.abs(np.log1p(P_y * 15.0) - np.log1p(P_t * 15.0))))

    return {
        "log_mel_l1": log_mel_l1,
        "pmel_l1": pmel_l1,
        "stft_l1": stft_l1,
        "ltas_rmse_db": ltas_rmse_db,
        "ltas_shape_rmse_db": ltas_shape_rmse_db,
        "ref_ltas_rmse_db": ref_ltas_rmse_db,
        "rms_err_db": rms_err_db,
    }


def _baseline_dry(case: RoomMatchCase) -> np.ndarray:
    prof = estimate_room_profile(case.ref_audio, case.sample_rate)
    adr_rms = active_speech_rms(case.dry_adr, case.sample_rate, ambient_rms=0.0)
    return case.dry_adr * (prof.speech_rms / max(adr_rms, 1e-8))


def _baseline_eq_only(case: RoomMatchCase) -> np.ndarray:
    sr = case.sample_rate
    prof = estimate_room_profile(case.ref_audio, sr)
    eq_fir, _, _, _ = fit_minimum_phase_eq(prof, case.dry_adr, sr=sr, eq_strength=1.0)
    y = fftconvolve(case.dry_adr, eq_fir, mode="full")[: case.dry_adr.size]
    adr_rms = active_speech_rms(y, sr, ambient_rms=0.0)
    return y * (prof.speech_rms / max(adr_rms, 1e-8))


def _baseline_eq_plus_tone(case: RoomMatchCase) -> np.ndarray:
    sr = case.sample_rate
    prof = estimate_room_profile(case.ref_audio, sr)
    y = _baseline_eq_only(case)
    tone = synthesize_room_tone(prof.ambient_psd, prof.ambient_freqs, prof.ambient_rms, duration_s=y.size / sr, sr=sr, seed=99)
    return y + tone[: y.size]


def _baseline_eq_fixed_reverb(case: RoomMatchCase) -> np.ndarray:
    sr = case.sample_rate
    prof = estimate_room_profile(case.ref_audio, sr)
    fixed_prof = RoomProfile(
        sample_rate=sr,
        rt60_bands={fc: 0.45 for fc in prof.rt60_bands},
        rt60_speech_mean=0.45,
        drr_db=6.0,
        c50_db=10.0,
        early_to_late_db=2.0,
        ambient_rms=prof.ambient_rms,
        ambient_rms_db=prof.ambient_rms_db,
        speech_rms=prof.speech_rms,
        ambient_snr_db=prof.ambient_snr_db,
        ltas_freqs=prof.ltas_freqs,
        ltas_db=prof.ltas_db,
        ambient_freqs=prof.ambient_freqs,
        ambient_psd=prof.ambient_psd,
        n_decay_segments=0,
        cues={},
    )
    ir = synthesize_room_ir(fixed_prof, sr=sr, seed=77)
    wet = fftconvolve(case.dry_adr, ir, mode="full")[: case.dry_adr.size]
    eq_fir, _, _, _ = fit_minimum_phase_eq(prof, wet, sr=sr, eq_strength=1.0)
    y = fftconvolve(wet, eq_fir, mode="full")[: case.dry_adr.size]
    adr_rms = active_speech_rms(y, sr, ambient_rms=0.0)
    y *= prof.speech_rms / max(adr_rms, 1e-8)
    tone = synthesize_room_tone(prof.ambient_psd, prof.ambient_freqs, prof.ambient_rms, duration_s=y.size / sr, sr=sr, seed=79)
    return y + tone[: y.size]


def evaluate_split(split: str = "dev", sr: int = 16000, verbose: bool = True) -> dict:
    cases = build_benchmark_cases(split=split, sr=sr)
    mel_fb = _build_mel_fb(sr)
    methods = ["dry_unprocessed", "eq_only", "eq_plus_tone", "eq_fixed_reverb", "room_match"]
    per_m: dict[str, list[dict]] = {m: [] for m in methods}

    rt60_rel_errs: list[float] = []
    rt60_subband_rel_errs: list[float] = []
    drr_abs_errs: list[float] = []
    drr_signed_errs: list[float] = []
    comb_ripples_db: list[float] = []
    solve_times_ms: list[float] = []
    diag_rows: list[dict] = []

    for c in cases:
        res = match_adr(c.ref_audio, c.dry_adr, sr=sr, room_tone_duration_s=c.dry_adr.size / sr)
        solve_times_ms.append(res.solve_time_ms)
        prof = res.profile
        gt = c.ir_gt

        rt_rel = abs(prof.rt60_speech_mean - gt.rt60_speech_mean) / max(gt.rt60_speech_mean, 0.05)
        rt60_rel_errs.append(rt_rel)
        sub_errs = [
            abs(prof.rt60_bands[fc] - gt.rt60_bands[fc]) / max(gt.rt60_bands[fc], 0.05)
            for fc in (250.0, 500.0, 1000.0, 2000.0, 4000.0)
            if fc in prof.rt60_bands and fc in gt.rt60_bands
        ]
        if sub_errs:
            rt60_subband_rel_errs.append(float(np.median(sub_errs)))

        drr_err = prof.drr_db - gt.drr_db
        drr_abs_errs.append(abs(drr_err))
        drr_signed_errs.append(drr_err)

        syn_gt = measure_ir_profile(res.room_ir, sr)
        comb_ripples_db.append(syn_gt.comb_ripple_db)

        outs = {
            "dry_unprocessed": _baseline_dry(c),
            "eq_only": _baseline_eq_only(c),
            "eq_plus_tone": _baseline_eq_plus_tone(c),
            "eq_fixed_reverb": _baseline_eq_fixed_reverb(c),
            "room_match": res.matched_audio,
        }
        for m_name, out_y in outs.items():
            amb_for_m = prof.ambient_psd if m_name not in ("dry_unprocessed", "eq_only") else None
            per_m[m_name].append(
                {
                    "id": c.id,
                    **compute_match_metrics(
                        out_y, c.gt_matched_adr, sr, mel_fb, ref_ltas_db=prof.ltas_db, ref_ambient_psd=amb_for_m
                    ),
                }
            )

        diag_rows.append(
            {
                "id": c.id,
                "split": c.split,
                "snr_db": c.snr_db,
                "true_rt60": round(gt.rt60_speech_mean, 3),
                "est_rt60": round(prof.rt60_speech_mean, 3),
                "rt60_rel_pct": round(rt_rel * 100.0, 1),
                "true_drr": round(gt.drr_db, 2),
                "est_drr": round(prof.drr_db, 2),
                "drr_err": round(drr_err, 2),
                "cues": {k: round(v, 3) for k, v in prof.cues.items()},
                "eq_only_lmel": round(per_m["eq_only"][-1]["log_mel_l1"], 4),
                "eq_tone_lmel": round(per_m["eq_plus_tone"][-1]["log_mel_l1"], 4),
                "eq_fixrev_lmel": round(per_m["eq_fixed_reverb"][-1]["log_mel_l1"], 4),
                "ours_lmel": round(per_m["room_match"][-1]["log_mel_l1"], 4),
                "ours_ltas": round(per_m["room_match"][-1]["ltas_rmse_db"], 2),
                "comb_db": round(syn_gt.comb_ripple_db, 2),
            }
        )

    # Check 60s seamless room-tone loop boundary jump on first case
    bed60 = synthesize_room_tone(
        cases[0].true_ambient_rms ** 2 * np.ones(513),
        np.linspace(0, sr / 2, 513),
        cases[0].true_ambient_rms,
        duration_s=60.0,
        sr=sr,
    )
    # Boundary wrap jump vs RMS (compare |bed[-1] - bed[0]| vs median step diff)
    step_rms = float(np.sqrt(np.mean(np.diff(bed60[:4096]) ** 2))) + 1e-12
    seam_diff = abs(float(bed60[-1] - bed60[0]))
    seam_ratio_db = 20.0 * math.log10(max(seam_diff, 1e-12) / max(float(np.max(np.abs(bed60))), 1e-12))

    # Measure exact 10s clip solve speed
    adr10 = np.tile(cases[0].dry_adr, 3)[: int(10.0 * sr)]
    t_s = time.perf_counter()
    match_adr(cases[0].ref_audio, adr10, sr=sr, room_tone_duration_s=10.0)
    solve_10s_ms = (time.perf_counter() - t_s) * 1000.0

    summary = {}
    for m in methods:
        rows = per_m[m]
        summary[m] = {
            "log_mel_l1": float(np.mean([r["log_mel_l1"] for r in rows])),
            "pmel_l1": float(np.mean([r["pmel_l1"] for r in rows])),
            "stft_l1": float(np.mean([r["stft_l1"] for r in rows])),
            "ltas_rmse_db": float(np.mean([r["ltas_rmse_db"] for r in rows])),
            "ltas_shape_rmse_db": float(np.mean([r["ltas_shape_rmse_db"] for r in rows])),
            "ref_ltas_rmse_db": float(np.mean([r["ref_ltas_rmse_db"] for r in rows])),
            "rms_err_db": float(np.mean([r["rms_err_db"] for r in rows])),
        }

    eq_lm = summary["eq_only"]["log_mel_l1"]
    eqt_lm = summary["eq_plus_tone"]["log_mel_l1"]
    our_lm = summary["room_match"]["log_mel_l1"]
    gain_vs_eq_pct = (eq_lm - our_lm) / max(eq_lm, 1e-8) * 100.0
    gain_vs_eqt_pct = (eqt_lm - our_lm) / max(eqt_lm, 1e-8) * 100.0

    # Per sub-split breakdown (e.g., test_mit vs test_openair)
    subsplits: dict[str, dict] = {}
    unique_sub = sorted({r["split"] for r in diag_rows})
    if len(unique_sub) > 1:
        for ss in unique_sub:
            idxs = [i for i, r in enumerate(diag_rows) if r["split"] == ss]
            ss_eq = float(np.mean([per_m["eq_only"][i]["log_mel_l1"] for i in idxs]))
            ss_eqt = float(np.mean([per_m["eq_plus_tone"][i]["log_mel_l1"] for i in idxs]))
            ss_fix = float(np.mean([per_m["eq_fixed_reverb"][i]["log_mel_l1"] for i in idxs]))
            ss_ours = float(np.mean([per_m["room_match"][i]["log_mel_l1"] for i in idxs]))
            wins_vs_fix = sum(1 for i in idxs if per_m["room_match"][i]["log_mel_l1"] < per_m["eq_fixed_reverb"][i]["log_mel_l1"])
            subsplits[ss] = {
                "n": len(idxs),
                "eq_only_log_mel_l1": ss_eq,
                "eq_plus_tone_log_mel_l1": ss_eqt,
                "eq_fixed_reverb_log_mel_l1": ss_fix,
                "room_match_log_mel_l1": ss_ours,
                "wins_vs_fixed_reverb": wins_vs_fix,
                "gain_vs_eq_only_pct": (ss_eq - ss_ours) / max(ss_eq, 1e-8) * 100.0,
                "gain_vs_eq_plus_tone_pct": (ss_eqt - ss_ours) / max(ss_eqt, 1e-8) * 100.0,
                "ltas_rmse_db": float(np.mean([per_m["room_match"][i]["ltas_rmse_db"] for i in idxs])),
                "rt60_subband_median_rel_err_pct": float(statistics.median([rt60_subband_rel_errs[i] for i in idxs]) * 100.0),
                "drr_mae_db": float(np.mean([drr_abs_errs[i] for i in idxs])),
            }

    report = {
        "split": split,
        "n_cases": len(cases),
        "summary": summary,
        "subsplits": subsplits,
        "gain_vs_eq_only_log_mel_pct": gain_vs_eq_pct,
        "gain_vs_eq_plus_tone_log_mel_pct": gain_vs_eqt_pct,
        "rt60_median_rel_err_pct": float(statistics.median(rt60_rel_errs) * 100.0),
        "rt60_subband_median_rel_err_pct": float(statistics.median(rt60_subband_rel_errs) * 100.0),
        "drr_mae_db": float(np.mean(drr_abs_errs)),
        "drr_bias_db": float(np.mean(drr_signed_errs)),
        "comb_ripple_median_db": float(statistics.median(comb_ripples_db)),
        "solve_median_ms": float(statistics.median(solve_times_ms)),
        "solve_10s_ms": solve_10s_ms,
        "seam_jump_vs_step_ratio": seam_diff / step_rms,
        "seam_jump_vs_peak_db": seam_ratio_db,
        "cases": diag_rows,
    }

    if verbose:
        print(f"\n=== GATE 1 EVALUATION: {split} (n={len(cases)}, sr={sr}) ===")
        print(f"{'Method':<18} {'LogMel':>8} {'pMel':>8} {'STFT':>8} {'LTAS_gt':>8} {'LTAS_ref':>8} {'RMSdB':>7}")
        print("-" * 72)
        for m, s in summary.items():
            print(
                f"{m:<18} {s['log_mel_l1']:>8.4f} {s['pmel_l1']:>8.4f} {s['stft_l1']:>8.4f} "
                f"{s['ltas_rmse_db']:>8.2f} {s['ref_ltas_rmse_db']:>8.2f} {s['rms_err_db']:>7.2f}"
            )
        print(
            f"Gain vs eq_only Log-Mel L1: -{gain_vs_eq_pct:.1f}% (target >=25%) | "
            f"vs eq+tone: -{gain_vs_eqt_pct:.1f}% | "
            f"LTAS vs ref: {summary['room_match']['ref_ltas_rmse_db']:.2f} dB (target <=1.5 dB) / vs gt(4s diff-utt): {summary['room_match']['ltas_rmse_db']:.2f} dB"
        )
        print(
            f"RT60 med rel err: {report['rt60_median_rel_err_pct']:.1f}% broadband / "
            f"{report['rt60_subband_median_rel_err_pct']:.1f}% subband (target <=20%) | "
            f"DRR MAE: {report['drr_mae_db']:.2f} dB (bias {report['drr_bias_db']:+.2f}, target <=2.0 dB)"
        )
        print(
            f"Comb ripple med: {report['comb_ripple_median_db']:.2f} dB | "
            f"10s solve: {solve_10s_ms:.0f} ms (target <1000 ms) | "
            f"60s loop seam/step: {report['seam_jump_vs_step_ratio']:.2f}x"
        )
        if subsplits:
            for ss, sd in subsplits.items():
                print(
                    f"  [{ss} n={sd['n']}] LogMel {sd['eq_only_log_mel_l1']:.3f}->{sd['room_match_log_mel_l1']:.3f} "
                    f"(-{sd['gain_vs_eq_only_pct']:.1f}% vs eq, -{sd['gain_vs_eq_plus_tone_pct']:.1f}% vs eq+tone, "
                    f"vs fixrev {sd['eq_fixed_reverb_log_mel_l1']:.3f} wins={sd['wins_vs_fixed_reverb']}/{sd['n']}) | "
                    f"LTAS={sd['ltas_rmse_db']:.2f}dB | RT60sub={sd['rt60_subband_median_rel_err_pct']:.1f}% | DRR={sd['drr_mae_db']:.2f}dB"
                )
    return report


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "dev"
    rep = evaluate_split(split=sp, sr=16000, verbose=True)
    if "--save" in sys.argv:
        idx = sys.argv.index("--save")
        out_p = Path(sys.argv[idx + 1])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"Saved report -> {out_p}")
    if "--details" in sys.argv:
        for r in rep["cases"]:
            print(
                f"  {r['id']:<34s} RT60 {r['true_rt60']:.2f}->{r['est_rt60']:.2f} ({r['rt60_rel_pct']:5.1f}%) | "
                f"DRR {r['true_drr']:+5.1f}->{r['est_drr']:+5.1f} ({r['drr_err']:+5.1f}) | "
                f"LMel {r['eq_only_lmel']:.3f}/{r['eq_tone_lmel']:.3f}->{r['ours_lmel']:.3f} LTAS={r['ours_ltas']:.2f}dB"
            )
