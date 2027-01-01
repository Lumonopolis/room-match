from __future__ import annotations

import glob
import io
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import _apply_mic_eq, _load_speech_splits, _make_colored_room_tone
from bench.evaluate_gate1 import _build_mel_fb, compute_match_metrics
from room_match.acoustics import RoomProfile, active_speech_rms, measure_ir_profile
from room_match.dsp import fit_minimum_phase_eq, match_adr, synthesize_room_ir, synthesize_room_tone


def _baseline_outputs(ref: np.ndarray, adr: np.ndarray, prof: RoomProfile, sr: int, seed: int) -> dict[str, np.ndarray]:
    dry = adr * (prof.speech_rms / max(active_speech_rms(adr, sr, 0.0), 1e-8))
    eq_fir, _, _, _ = fit_minimum_phase_eq(prof, adr, sr=sr, eq_strength=1.0)
    eq_sig = fftconvolve(adr, eq_fir, mode="full")[: adr.size]
    eq_sig *= prof.speech_rms / max(active_speech_rms(eq_sig, sr, 0.0), 1e-8)
    bed = synthesize_room_tone(prof.ambient_psd, prof.ambient_freqs, prof.ambient_rms, duration_s=max(adr.size / sr, 1.0), sr=sr, seed=seed + 17)[: adr.size]
    eq_tone = eq_sig + bed
    fixed_prof = RoomProfile(
        sample_rate=sr,
        rt60_bands={fc: 0.45 for fc in prof.rt60_bands},
        rt60_speech_mean=0.45,
        drr_db=6.0,
        c50_db=12.0,
        early_to_late_db=3.0,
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
    ir_fix = synthesize_room_ir(fixed_prof, sr=sr, seed=seed + 99)
    fix_wet = fftconvolve(adr, ir_fix, mode="full")[: adr.size]
    fix_eq, _, _, _ = fit_minimum_phase_eq(prof, fix_wet, sr=sr, eq_strength=1.0)
    fix_sig = fftconvolve(fix_wet, fix_eq, mode="full")[: adr.size]
    fix_sig *= prof.speech_rms / max(active_speech_rms(fix_sig, sr, 0.0), 1e-8)
    return {
        "dry_unprocessed": dry,
        "eq_only": eq_sig,
        "eq_plus_tone": eq_tone,
        "eq_fixed_reverb": fix_sig + bed,
    }

HF_OPENRIR_GLOB = (
    str(Path.home() / ".cache/huggingface/hub/datasets--Lumonopolis--openrir-ccby/snapshots/*/data/test-00000-of-00001.parquet")
)


def _find_openrir_parquet(split: str = "test") -> Path:
    local_p = ROOT / "bench" / "data_cache" / "openrir_ccby" / f"{split}-00000-of-00001.parquet"
    if local_p.exists():
        return local_p
    cands = sorted(glob.glob(str(Path.home() / f".cache/huggingface/hub/datasets--Lumonopolis--openrir-ccby/snapshots/*/data/{split}-00000-of-00001.parquet")))
    if cands:
        return Path(cands[-1])
    raise FileNotFoundError(
        f"Missing Lumonopolis/openrir-ccby {split} parquet. Run `python3 bench/fetch_corpora.py` or download from Hugging Face."
    )


def _load_openrir_test_rooms(sr: int = 16000) -> list[dict]:
    """Select one median-DRR representative RIR per distinct physical room in Lumonopolis/openrir-ccby test split."""
    import pyarrow.parquet as pq

    pq_path = _find_openrir_parquet("test")
    t = pq.read_table(
        pq_path,
        columns=["id", "source_corpus", "room_id", "space_family", "license_spdx", "sr", "rt60_s", "drr_2p5ms_db", "audio"],
    )
    by_room: dict[tuple[str, str], list[dict]] = {}
    for row in t.to_pylist():
        if row["rt60_s"] is None or row["drr_2p5ms_db"] is None:
            continue
        by_room.setdefault((row["source_corpus"], row["room_id"]), []).append(row)

    picked: list[dict] = []
    for (sc, rid), items in sorted(by_room.items()):
        items.sort(key=lambda r: (float(r["drr_2p5ms_db"]), str(r["id"])))
        # Pick median-DRR position within each room (skip extreme RT60 > 3.6s halls only if outside synthesis cap? Keep all!)
        rep = items[len(items) // 2]
        raw_bytes = rep["audio"]["bytes"] if isinstance(rep["audio"], dict) else rep["audio"]
        h_raw, rir_sr = sf.read(io.BytesIO(raw_bytes), dtype="float64")
        if h_raw.ndim > 1:
            h_raw = h_raw[:, 0]
        if rir_sr != sr:
            g = math.gcd(sr, rir_sr)
            h_raw = resample_poly(h_raw, sr // g, rir_sr // g).astype(np.float64)
        pk = int(np.argmax(np.abs(h_raw)))
        lo = max(0, pk - int(round(0.0025 * sr)))
        h = h_raw[lo:].copy()
        h /= math.sqrt(float(np.sum(h * h)) + 1e-15)
        gt = measure_ir_profile(h, sr)
        if not (0.16 <= gt.rt60_speech_mean <= 3.6 and -11.0 <= gt.drr_db <= 14.0):
            continue
        picked.append({
            "id": rep["id"],
            "source_corpus": sc,
            "room_id": rid,
            "space_family": rep["space_family"],
            "license_spdx": rep["license_spdx"],
            "ir": h,
            "gt": gt,
        })
    return picked


def evaluate_openrir(sr: int = 16000) -> dict:
    """Strictly held-out primary-verified CC-BY-4.0/MIT OpenRIR-CCBY test benchmark (disjoint LibriSpeech speakers)."""
    rooms = _load_openrir_test_rooms(sr=sr)
    _, test_utts = _load_speech_splits(sr)
    by_spk: dict[str, list[dict]] = {}
    for u in test_utts:
        by_spk.setdefault(u["speaker_id"], []).append(u)
    spk_pairs = [(v[0], v[1]) for _, v in sorted(by_spk.items()) if len(v) >= 2]

    loc_mics = ["lav_chest", "boom_shotgun", "warm_dynamic", "flat"]
    adr_mics = ["bright_condenser", "flat"]
    tone_kinds = ["hvac_office", "street_rumble", "room_air"]
    snrs = [22.0, 26.0, 30.0, 34.0]

    mel_fb = _build_mel_fb(sr)
    methods = ["dry_unprocessed", "eq_only", "eq_plus_tone", "eq_fixed_reverb", "room_match"]
    per_m: dict[str, list[dict]] = {m: [] for m in methods}
    rt60_rel_errs: list[float] = []
    rt60_sub_errs: list[float] = []
    drr_errs: list[float] = []
    rows: list[dict] = []
    t0 = time.perf_counter()

    for idx, rm in enumerate(rooms):
        rng = np.random.default_rng(7000 + idx * 31)
        h = rm["ir"]
        gt_ir = rm["gt"]
        p0, p1 = spk_pairs[idx % len(spk_pairs)]
        u_ref, u_adr = (p0, p1) if (idx % 2 == 0) else (p1, p0)

        ref_clean = np.concatenate([np.zeros(int(0.12 * sr)), u_ref["audio"][: int(4.6 * sr)], np.zeros(int(0.35 * sr))])
        adr_clean = np.concatenate([np.zeros(int(0.10 * sr)), u_adr["audio"][: int(6.5 * sr)], np.zeros(int(0.35 * sr))])
        loc_mic = loc_mics[idx % len(loc_mics)]
        adr_mic = adr_mics[idx % len(adr_mics)]
        tone_kind = tone_kinds[idx % len(tone_kinds)]
        snr_db = snrs[idx % len(snrs)]

        ref_wet_raw = fftconvolve(_apply_mic_eq(ref_clean, sr, loc_mic), h, mode="full")[: ref_clean.size]
        gt_wet_raw = fftconvolve(_apply_mic_eq(adr_clean, sr, loc_mic), h, mode="full")[: adr_clean.size]
        g_sc = 0.085 / (float(np.sqrt(np.mean(ref_wet_raw ** 2))) + 1e-12)
        pk_m = max(float(np.max(np.abs(ref_wet_raw))), float(np.max(np.abs(gt_wet_raw))), 1e-12) * g_sc
        if pk_m > 0.72:
            g_sc *= 0.72 / pk_m
        ref_wet = ref_wet_raw * g_sc
        gt_wet = gt_wet_raw * g_sc
        amb_rms = (float(np.sqrt(np.mean(ref_wet ** 2))) + 1e-12) * (10.0 ** (-snr_db / 20.0))
        ref_noisy = ref_wet + _make_colored_room_tone(ref_wet.size, sr, tone_kind, rng) * amb_rms
        gt_matched = gt_wet + _make_colored_room_tone(gt_wet.size, sr, tone_kind, rng) * amb_rms
        dry_adr = _apply_mic_eq(adr_clean, sr, adr_mic)
        dry_adr *= 0.085 / (float(np.sqrt(np.mean(dry_adr ** 2))) + 1e-12)

        res = match_adr(ref_noisy, dry_adr, sr=sr, seed=1337 + idx)
        outs = _baseline_outputs(ref_noisy, dry_adr, res.profile, sr=sr, seed=1337 + idx)
        outs["room_match"] = res.matched_audio

        case_m = {}
        for m in methods:
            cm = compute_match_metrics(
                outs[m], gt_matched, sr, mel_fb,
                ref_ltas_db=res.profile.ltas_db, ref_ambient_psd=res.profile.ambient_psd,
            )
            per_m[m].append(cm)
            case_m[m] = cm

        rt_rel = abs(res.profile.rt60_speech_mean - gt_ir.rt60_speech_mean) / max(gt_ir.rt60_speech_mean, 0.05)
        rt60_rel_errs.append(rt_rel)
        for fc in (250.0, 500.0, 1000.0, 2000.0, 4000.0):
            if fc in res.profile.rt60_bands and fc in gt_ir.rt60_bands:
                rt60_sub_errs.append(abs(res.profile.rt60_bands[fc] - gt_ir.rt60_bands[fc]) / max(gt_ir.rt60_bands[fc], 0.05))
        drr_errs.append(abs(res.profile.drr_db - gt_ir.drr_db))
        rows.append({
            "id": rm["id"],
            "source_corpus": rm["source_corpus"],
            "license_spdx": rm["license_spdx"],
            "space_family": rm["space_family"],
            "true_rt60": round(gt_ir.rt60_speech_mean, 3),
            "est_rt60": round(res.profile.rt60_speech_mean, 3),
            "true_drr": round(gt_ir.drr_db, 2),
            "est_drr": round(res.profile.drr_db, 2),
            "eq_only_lm": round(case_m["eq_only"]["log_mel_l1"], 4),
            "eq_tone_lm": round(case_m["eq_plus_tone"]["log_mel_l1"], 4),
            "eq_fix_lm": round(case_m["eq_fixed_reverb"]["log_mel_l1"], 4),
            "ours_lm": round(case_m["room_match"]["log_mel_l1"], 4),
            "win_vs_fix": bool(case_m["room_match"]["log_mel_l1"] < case_m["eq_fixed_reverb"]["log_mel_l1"]),
        })

    summary = {
        m: {
            k: round(float(np.mean([r[k] for r in per_m[m]])), 4)
            for k in ("log_mel_l1", "pmel_l1", "stft_l1", "ltas_rmse_db", "ltas_shape_rmse_db", "rms_err_db")
        }
        for m in methods
    }
    eq_lm = summary["eq_only"]["log_mel_l1"]
    eqt_lm = summary["eq_plus_tone"]["log_mel_l1"]
    our_lm = summary["room_match"]["log_mel_l1"]
    wins_fix = sum(1 for r in rows if r["win_vs_fix"])

    report = {
        "benchmark": "openrir_ccby_test",
        "license": "CC-BY-4.0 / MIT (primary-verified Lumonopolis/openrir-ccby test split + OpenSLR LibriSpeech test-clean)",
        "n_rooms": len(rows),
        "sr": sr,
        "summary": summary,
        "gain_vs_eq_only_pct": round((eq_lm - our_lm) / max(eq_lm, 1e-8) * 100.0, 1),
        "gain_vs_eq_plus_tone_pct": round((eqt_lm - our_lm) / max(eqt_lm, 1e-8) * 100.0, 1),
        "wins_vs_fixed_reverb": f"{wins_fix}/{len(rows)}",
        "rt60_median_rel_err_pct": round(statistics.median(rt60_rel_errs) * 100.0, 1),
        "rt60_subband_median_rel_err_pct": round(statistics.median(rt60_sub_errs) * 100.0, 1),
        "drr_mae_db": round(float(np.mean(drr_errs)), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cases": rows,
    }
    out_p = ROOT / "bench" / "results" / "openrir_ccby_test.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    return report


if __name__ == "__main__":
    evaluate_openrir()
