from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import _apply_mic_eq, _make_colored_room_tone, build_benchmark_cases
from bench.evaluate_gate1 import _build_mel_fb, compute_match_metrics
from room_match.dsp import match_adr


def evaluate_deroom_split(split: str = "test", sr: int = 16000) -> dict:
    """Strictly held-out De-Room -> Re-Room benchmark: boxy/reverberant real-room pickups matched to distinct target rooms."""
    cases = build_benchmark_cases(split=split, sr=sr)
    mel_fb = _build_mel_fb(sr)

    # Select genuine boxy/reverberant real source rooms (RT60 >= 0.30s, DRR <= +8.5 dB) within the same split (0 train/test leakage!)
    src_pool = [c for c in cases if c.ir_gt.rt60_speech_mean >= 0.30 and c.ir_gt.drr_db <= 8.5]
    n_pairs = min(20, len(cases))
    rows: list[dict] = []
    t0 = time.perf_counter()

    for k in range(n_pairs):
        src_case = src_pool[k % len(src_pool)]
        tgt_case = cases[(k * 7 + 3) % len(cases)]
        if tgt_case.id == src_case.id:
            tgt_case = cases[(k * 7 + 4) % len(cases)]
        rng = np.random.default_rng((8100 if split == "test" else 7100) + k)

        # Realistic untreated room pickup: dry ADR convolved with real source room IR + chest lav EQ + 25 dB room floor
        adr_raw = tgt_case.dry_adr
        boxy_wet = fftconvolve(_apply_mic_eq(adr_raw, sr, "lav_chest"), src_case.true_ir, mode="full")[: adr_raw.size]
        boxy_wet *= 0.085 / (float(np.sqrt(np.mean(boxy_wet * boxy_wet))) + 1e-12)
        amb = _make_colored_room_tone(boxy_wet.size, sr, "room_air", rng) * (0.085 * (10.0 ** (-25.0 / 20.0)))
        boxy_pickup = boxy_wet + amb

        r_v3 = match_adr(tgt_case.ref_audio, boxy_pickup, sr=sr, seed=1337 + k, deroom_strength=0.0)
        r_v4 = match_adr(tgt_case.ref_audio, boxy_pickup, sr=sr, seed=1337 + k, deroom_strength=1.0, deroom_auto=True)

        m_raw = compute_match_metrics(boxy_pickup, tgt_case.gt_matched_adr, sr, mel_fb)
        m_v3 = compute_match_metrics(r_v3.matched_audio, tgt_case.gt_matched_adr, sr, mel_fb)
        m_v4 = compute_match_metrics(r_v4.matched_audio, tgt_case.gt_matched_adr, sr, mel_fb)
        rows.append(
            {
                "pair": f"{src_case.room_name} -> {tgt_case.room_name}",
                "src_rt60": round(src_case.ir_gt.rt60_speech_mean, 2),
                "src_drr": round(src_case.ir_gt.drr_db, 1),
                "tgt_rt60": round(tgt_case.ir_gt.rt60_speech_mean, 2),
                "tgt_drr": round(tgt_case.ir_gt.drr_db, 1),
                "deroom_applied": round(r_v4.deroom_applied, 2),
                "source_wpe_db": round(r_v4.source_wpe_db, 2),
                "raw_lm": round(m_raw["log_mel_l1"], 4),
                "v3_lm": round(m_v3["log_mel_l1"], 4),
                "v4_lm": round(m_v4["log_mel_l1"], 4),
                "v3_stft": round(m_v3["stft_l1"], 4),
                "v4_stft": round(m_v4["stft_l1"], 4),
                "win": bool(m_v4["log_mel_l1"] < m_v3["log_mel_l1"]),
            }
        )

    v3_lm_mean = float(np.mean([r["v3_lm"] for r in rows]))
    v4_lm_mean = float(np.mean([r["v4_lm"] for r in rows]))
    v3_stft_mean = float(np.mean([r["v3_stft"] for r in rows]))
    v4_stft_mean = float(np.mean([r["v4_stft"] for r in rows]))
    raw_lm_mean = float(np.mean([r["raw_lm"] for r in rows]))
    wins = sum(1 for r in rows if r["win"])

    summary = {
        "split": split,
        "sr": sr,
        "n_pairs": len(rows),
        "raw_log_mel_l1": round(raw_lm_mean, 4),
        "v3_no_deroom_log_mel_l1": round(v3_lm_mean, 4),
        "v4_deroom_log_mel_l1": round(v4_lm_mean, 4),
        "log_mel_delta_pct": round((v4_lm_mean - v3_lm_mean) / max(v3_lm_mean, 1e-12) * 100.0, 2),
        "v3_no_deroom_stft_l1": round(v3_stft_mean, 4),
        "v4_deroom_stft_l1": round(v4_stft_mean, 4),
        "stft_delta_pct": round((v4_stft_mean - v3_stft_mean) / max(v3_stft_mean, 1e-12) * 100.0, 2),
        "wins_vs_v3": wins,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pairs": rows,
    }
    out_p = ROOT / "bench" / "results" / f"deroom_{split}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "pairs"}, indent=2))
    for r in rows:
        print(
            f"  {r['pair']:<52s} | eff={r['deroom_applied']:.2f} | "
            f"LM {r['v3_lm']:.3f}->{r['v4_lm']:.3f} | STFT {r['v3_stft']:.4f}->{r['v4_stft']:.4f}"
        )
    return summary


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "test"
    evaluate_deroom_split(sp)
