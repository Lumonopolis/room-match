from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy.fft import rfftfreq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import build_benchmark_cases
from bench.evaluate_gate1 import _build_mel_fb, compute_match_metrics
from room_match.acoustics import active_speech_rms, stft_power
from room_match.dsp import match_adr


def _hf_balance_db(x: np.ndarray, sr: int) -> float:
    P = np.mean(stft_power(x, 2048, 512), axis=0)
    f = rfftfreq(2048, 1.0 / sr)
    hm = (f >= 4000.0) & (f <= 10000.0)
    mm = (f >= 250.0) & (f <= 2000.0)
    return 10.0 * math.log10((float(np.sum(P[hm])) + 1e-18) / (float(np.sum(P[mm])) + 1e-18))


def evaluate_short_splice(split: str = "test", sr: int = 48000) -> dict:
    """Held-out 48 kHz short-clip (2.0-2.2 s) splice stress test vs true Oracle location splices."""
    cases = build_benchmark_cases(split=split, sr=sr)
    mel_fb = _build_mel_fb(sr)
    t0 = time.perf_counter()

    rows: list[dict] = []
    for c in cases:
        ref2 = c.ref_audio[int(0.30 * sr) : int(2.50 * sr)]
        adr2 = c.dry_adr[int(0.40 * sr) : int(2.40 * sr)]
        gt2 = c.gt_matched_adr[int(0.40 * sr) : int(2.40 * sr)]
        res = match_adr(ref2, adr2, sr=sr, room_tone_duration_s=2.0)

        m_raw = compute_match_metrics(adr2, gt2, sr, mel_fb)
        m_mat = compute_match_metrics(res.matched_audio, gt2, sr, mel_fb)

        rt_est = res.profile.rt60_bands
        rt_tru = c.ir_gt.rt60_bands
        rt4_err = abs(rt_est[4000.0] - rt_tru[4000.0]) / max(rt_tru[4000.0], 0.05) * 100.0
        rt8_err = abs(rt_est[8000.0] - rt_tru[8000.0]) / max(rt_tru[8000.0], 0.05) * 100.0
        mid_est = float(np.mean([rt_est[500.0], rt_est[1000.0], rt_est[2000.0]]))
        hf_inv = (rt_est[4000.0] > mid_est + 1e-9) or (rt_est[8000.0] > rt_est[4000.0] + 1e-9)

        rms_mat = active_speech_rms(res.matched_audio, sr, res.profile.ambient_rms)
        rms_ora = active_speech_rms(gt2, sr, res.profile.ambient_rms)
        rms_diff_db = abs(20.0 * math.log10(rms_mat / max(rms_ora, 1e-8)))
        hf_diff_db = abs(_hf_balance_db(res.matched_audio, sr) - _hf_balance_db(gt2, sr))

        rows.append(
            {
                "id": c.id,
                "split": c.split,
                "raw_log_mel_l1": round(m_raw["log_mel_l1"], 4),
                "matched_log_mel_l1": round(m_mat["log_mel_l1"], 4),
                "raw_ltas_shape_db": round(m_raw["ltas_shape_rmse_db"], 2),
                "matched_ltas_shape_db": round(m_mat["ltas_shape_rmse_db"], 2),
                "max_eq_delta_db": round(float(np.max(np.abs(res.eq_delta_db))), 2),
                "c50_err_db": round(res.profile.c50_db - c.ir_gt.c50_db, 2),
                "drr_err_db": round(res.profile.drr_db - c.ir_gt.drr_db, 2),
                "rt60_4k_rel_pct": round(rt4_err, 1),
                "rt60_8k_rel_pct": round(rt8_err, 1),
                "hf_rt60_inverted": bool(hf_inv),
                "active_rms_diff_db": round(rms_diff_db, 2),
                "hf_4_10k_diff_db": round(hf_diff_db, 2),
            }
        )

    summary = {
        "split": split,
        "sr": sr,
        "n_cases": len(rows),
        "raw_log_mel_l1": round(float(np.mean([r["raw_log_mel_l1"] for r in rows])), 4),
        "matched_log_mel_l1": round(float(np.mean([r["matched_log_mel_l1"] for r in rows])), 4),
        "raw_ltas_shape_db": round(float(np.mean([r["raw_ltas_shape_db"] for r in rows])), 2),
        "matched_ltas_shape_db": round(float(np.mean([r["matched_ltas_shape_db"] for r in rows])), 2),
        "max_eq_delta_median_db": round(float(statistics.median([r["max_eq_delta_db"] for r in rows])), 2),
        "max_eq_delta_worst_db": round(float(max(r["max_eq_delta_db"] for r in rows)), 2),
        "c50_mae_db": round(float(np.mean([abs(r["c50_err_db"]) for r in rows])), 2),
        "c50_bias_db": round(float(np.mean([r["c50_err_db"] for r in rows])), 2),
        "drr_mae_db": round(float(np.mean([abs(r["drr_err_db"]) for r in rows])), 2),
        "drr_bias_db": round(float(np.mean([r["drr_err_db"] for r in rows])), 2),
        "rt60_4k_median_rel_pct": round(float(statistics.median([r["rt60_4k_rel_pct"] for r in rows])), 1),
        "rt60_8k_median_rel_pct": round(float(statistics.median([r["rt60_8k_rel_pct"] for r in rows])), 1),
        "hf_rt60_inversions": sum(1 for r in rows if r["hf_rt60_inverted"]),
        "active_rms_mae_db": round(float(np.mean([r["active_rms_diff_db"] for r in rows])), 2),
        "hf_4_10k_mae_db": round(float(np.mean([r["hf_4_10k_diff_db"] for r in rows])), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cases": rows,
    }
    out_p = ROOT / "bench" / "results" / f"short_splice_{split}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    return summary


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "test"
    evaluate_short_splice(sp)
