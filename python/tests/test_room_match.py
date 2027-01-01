from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from room_match import (
    RoomProfile,
    active_speech_rms,
    dereverb_wpe,
    estimate_ambient_and_speech,
    estimate_room_profile,
    fit_minimum_phase_eq,
    load_wav,
    match_adr,
    measure_ir_profile,
    save_wav,
    synthesize_room_ir,
    synthesize_room_tone,
)
from room_match.cli import main as cli_main


def _make_speech_like(dur_s: float, sr: int, seed: int = 10) -> np.ndarray:
    """Syllabic multi-formant harmonic voice signal with pauses (deterministic, zero external files)."""
    rng = np.random.default_rng(seed)
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Moving pitch F0 (115..165 Hz) + voiced harmonics
    phase = 2.0 * math.pi * np.cumsum(135.0 + 22.0 * np.sin(2.0 * math.pi * 0.9 * t)) / float(sr)
    src = sum((1.0 / (k ** 1.15)) * np.sin(k * phase + rng.uniform(0, 6.28)) for k in range(1, 14))
    # Syllabic bursts with clean inter-word pauses
    env = np.zeros(n, dtype=np.float64)
    pos = int(0.15 * sr)
    while pos < n - int(0.45 * sr):
        syll = int(rng.uniform(0.14, 0.34) * sr)
        end = min(n - int(0.35 * sr), pos + syll)
        w = np.maximum(0.0, np.sin(math.pi * np.arange(end - pos) / max(end - pos - 1, 1))) ** 1.3
        env[pos:end] = w * rng.uniform(0.5, 1.0)
        pos = end + int(rng.uniform(0.08, 0.42) * sr)
    y = src * env
    y /= float(np.sqrt(np.mean(y * y))) + 1e-12
    return y * 0.12


def test_measure_ir_profile_matches_known_exponential_rir() -> None:
    sr = 16000
    rng = np.random.default_rng(7)
    n = int(1.6 * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    true_rt60 = 0.65
    tail = rng.standard_normal(n) * np.exp(-6.90775528 * t / true_rt60)
    tail[:48] = 0.0
    # Set exact DRR = +4.0 dB
    target_rev_e = 10.0 ** (-4.0 / 10.0)
    tail *= math.sqrt(target_rev_e / float(np.sum(tail * tail)))
    h = tail.copy()
    h[0] = 1.0
    gt = measure_ir_profile(h, sr)
    assert abs(gt.rt60_speech_mean - true_rt60) / true_rt60 < 0.12
    assert abs(gt.drr_db - 4.0) < 0.4
    assert gt.c50_db > gt.drr_db


def test_ambient_estimator_unbiased_and_sr_invariant() -> None:
    sr = 16000
    rng = np.random.default_rng(12)
    sp = _make_speech_like(4.5, sr, seed=1)
    true_amb = 0.004
    noisy = sp + rng.standard_normal(sp.size) * true_amb
    _, _, est_amb, _, est_sp = estimate_ambient_and_speech(noisy, sr)
    assert abs(est_amb - true_amb) / true_amb < 0.22
    assert abs(est_sp - active_speech_rms(sp, sr)) / active_speech_rms(sp, sr) < 0.12

    # 16 kHz vs 48 kHz WPE & ripple consistency
    p16 = estimate_room_profile(noisy, 16000)
    from room_match.io import resample_audio

    noisy48 = resample_audio(noisy, 16000, 48000)
    p48 = estimate_room_profile(noisy48, 48000)
    assert abs(p16.cues["wpe48_db"] - p48.cues["wpe48_db"]) < 0.6
    assert abs(p16.cues["c32_db"] - p48.cues["c32_db"]) < 0.6
    assert abs(p16.cues["env_cv"] - p48.cues["env_cv"]) < 0.08


def test_synthesize_room_ir_hits_target_rt60_and_drr() -> None:
    sr = 48000
    prof = RoomProfile(
        sample_rate=sr,
        rt60_bands={125.0: 0.85, 250.0: 0.78, 500.0: 0.70, 1000.0: 0.65, 2000.0: 0.58, 4000.0: 0.48, 8000.0: 0.38},
        rt60_speech_mean=0.64,
        drr_db=2.5,
        c50_db=8.5,
        early_to_late_db=-1.0,
        ambient_rms=0.002,
        ambient_rms_db=-54.0,
        speech_rms=0.1,
        ambient_snr_db=34.0,
        ltas_freqs=np.array([100.0, 1000.0, 8000.0]),
        ltas_db=np.array([-20.0, -20.0, -25.0]),
        ambient_freqs=np.array([0.0, 24000.0]),
        ambient_psd=np.array([1e-6, 1e-6]),
        n_decay_segments=10,
        cues={},
    )
    ir = synthesize_room_ir(prof, sr=sr, seed=42)
    gt = measure_ir_profile(ir, sr)
    # Check in-band speech DRR (125..4000 Hz) matches target precisely across sample rates
    from scipy.fft import rfft, rfftfreq

    n_fft = 1 << int(math.ceil(math.log2(ir.size)))
    freqs = rfftfreq(n_fft, 1.0 / sr)
    sb = (freqs >= 125.0) & (freqs <= 4000.0)
    p_dir = float(np.mean(np.abs(rfft(ir[:1], n=n_fft)[sb]) ** 2))
    p_rev = float(np.mean(np.abs(rfft(ir[1:], n=n_fft)[sb]) ** 2))
    drr_sb = 10.0 * math.log10((p_dir + 1e-15) / (p_rev + 1e-15))
    assert abs(drr_sb - 2.5) < 0.35
    assert abs(gt.c50_db - 8.5) < 1.2
    assert abs(gt.rt60_speech_mean - 0.64) / 0.64 < 0.18
    assert gt.comb_ripple_db < 8.5


def test_minimum_phase_eq_is_causal_and_zero_preringing() -> None:
    sr = 16000
    ref = _make_speech_like(4.0, sr, seed=3)
    adr = _make_speech_like(4.0, sr, seed=4)
    prof = estimate_room_profile(ref, sr)
    eq_fir, _, _, bands = fit_minimum_phase_eq(prof, adr, sr=sr)
    # Minimum-phase FIR must concentrate energy at the very start (causal, zero pre-ringing!)
    e_total = float(np.sum(eq_fir * eq_fir))
    e_head = float(np.sum(eq_fir[: eq_fir.size // 8] ** 2))
    assert e_head / e_total > 0.92
    assert len(bands) >= 6


def test_seamless_60s_room_tone_has_no_loop_click_or_48k_cola_swell() -> None:
    for sr in (16000, 48000):
        freqs = np.linspace(0.0, sr / 2.0, 513)
        psd = 1.0 / (np.maximum(freqs, 40.0) ** 1.4)
        psd[0] = 0.0
        bed = synthesize_room_tone(psd, freqs, ambient_rms=0.005, duration_s=60.0, sr=sr, seed=99)
        assert bed.size == 60 * sr
        assert abs(float(np.sqrt(np.mean(bed * bed))) - 0.005) / 0.005 < 0.02
        step_rms = float(np.sqrt(np.mean(np.diff(bed[:4096]) ** 2)))
        seam_jump = abs(float(bed[-1] - bed[0]))
        assert seam_jump < 2.5 * step_rms
        # Verify zero deterministic COLA power swell over wrapped head at 48 kHz (2,880,000 % 1024 == 512)
        head_p = float(
            np.mean(
                [
                    np.mean(synthesize_room_tone(psd, freqs, 0.005, 60.0, sr, seed=100 + s, mod_depths=(0.0, 0.0, 0.0))[:4096] ** 2)
                    for s in range(4)
                ]
            )
        )
        wrap_bias_db = abs(10.0 * math.log10((head_p + 1e-18) / (0.005 ** 2)))
        assert wrap_bias_db < 0.35, f"sr={sr} wrap COLA bias={wrap_bias_db:.2f} dB"
        # Verify circular continuity WITH living multi-band drift enabled (zero sudden boundary step)
        r_pre = math.sqrt(float(np.mean(bed[-sr:] ** 2)))
        r_post = math.sqrt(float(np.mean(bed[:sr] ** 2)))
        assert abs(20.0 * math.log10((r_post + 1e-12) / (r_pre + 1e-12))) < 0.85

    # Short duration (< n_fft samples at 48 kHz) must pad to n_fft cleanly without broadcasting error
    short_bed = synthesize_room_tone(
        np.ones(513, dtype=np.float64),
        np.linspace(0.0, 24000.0, 513),
        ambient_rms=0.004,
        duration_s=0.02,
        sr=48000,
        seed=7,
    )
    assert short_bed.size == 4096
    assert np.all(np.isfinite(short_bed))


def test_wav_24bit_roundtrip_and_cli_exports(tmp_path: Path) -> None:
    sr = 48000
    ref = _make_speech_like(3.2, sr, seed=21) + np.random.default_rng(22).standard_normal(int(3.2 * sr)) * 0.003
    adr = _make_speech_like(3.0, sr, seed=23)
    ref_p = tmp_path / "ref.wav"
    adr_p = tmp_path / "adr.wav"
    save_wav(ref_p, ref, sample_rate=sr, bit_depth=24)
    save_wav(adr_p, adr, sample_rate=sr, bit_depth=24)

    loaded, sr_in = load_wav(ref_p)
    assert sr_in == sr
    assert float(np.max(np.abs(loaded - np.clip(ref, -0.999999, 0.999999)))) < 1e-6

    out_wav = tmp_path / "matched.wav"
    ir_wav = tmp_path / "room_ir.wav"
    wet_wav = tmp_path / "wet.wav"
    tone_wav = tmp_path / "tone60.wav"
    eq_json = tmp_path / "eq.json"
    eq_csv = tmp_path / "eq.csv"
    prof_json = tmp_path / "profile.json"

    rc = cli_main(
        [
            "match",
            str(ref_p),
            str(adr_p),
            "-o",
            str(out_wav),
            "--ir",
            str(ir_wav),
            "--wet",
            str(wet_wav),
            "--room-tone",
            str(tone_wav),
            "--room-tone-sec",
            "5.0",
            "--eq",
            str(eq_json),
            "--eq-csv",
            str(eq_csv),
            "--profile",
            str(prof_json),
            "--sr",
            "48000",
            "--bit-depth",
            "24",
        ]
    )
    assert rc == 0
    for p in (out_wav, ir_wav, wet_wav, tone_wav, eq_json, eq_csv, prof_json):
        assert p.exists() and p.stat().st_size > 0

    m_audio, m_sr = load_wav(out_wav)
    assert m_sr == 48000
    assert m_audio.size == adr.size
    eq_data = json.loads(eq_json.read_text())
    assert eq_data["format"] == "room-match-eq-v1" and len(eq_data["bands"]) == 8

    # Analyze subcommand
    an_json = tmp_path / "an.json"
    assert cli_main(["analyze", str(ref_p), "--sr", "48000", "--json", str(an_json)]) == 0
    an_data = json.loads(an_json.read_text())
    assert 0.08 <= an_data["rt60_speech_mean_s"] <= 3.6

    # Error path: too-short audio raises ValueError cleanly
    with pytest.raises(ValueError):
        match_adr(np.zeros(100), adr, sr=48000)


def test_v3_homomorphic_early_ir_sr_invariance_and_modal_cues() -> None:
    from room_match.io import resample_audio

    sr16 = 16000
    sp = _make_speech_like(4.4, sr16, seed=31)
    # Hard tiled-room synthetic IR with distinct 9 ms & 17 ms specular bounces + diffuse tail
    ir_true = np.zeros(int(0.6 * sr16), dtype=np.float64)
    ir_true[0] = 1.0
    ir_true[int(0.009 * sr16)] = 0.55
    ir_true[int(0.017 * sr16)] = -0.42
    ir_true[int(0.029 * sr16)] = 0.30
    t = np.arange(ir_true.size) / float(sr16)
    rng = np.random.default_rng(32)
    tail = rng.standard_normal(ir_true.size) * np.exp(-6.90775528 * t / 0.55) * 0.14
    tail[: int(0.015 * sr16)] = 0.0
    ir_true += tail
    ref16 = np.convolve(sp, ir_true)[: sp.size] + rng.standard_normal(sp.size) * 0.002

    p16 = estimate_room_profile(ref16, sr16)
    assert p16.early_hom_16k is not None and p16.early_hom_16k.size == int(round(56.0 * sr16 / 1000.0))
    assert float(np.sum(p16.early_hom_16k ** 2)) > 1e-6
    assert len(p16.early_taps) >= 2
    assert p16.modal_freqs is not None and p16.modal_db is not None and p16.modal_db.size == 29

    # 48 kHz synthesis produces valid finite IR with matched speech-band DRR & bounded specular ripple
    ref48 = resample_audio(ref16, sr16, 48000)
    p48 = estimate_room_profile(ref48, 48000)
    ir48 = synthesize_room_ir(p48, sr=48000, seed=1337)
    assert np.all(np.isfinite(ir48))
    gt_true = measure_ir_profile(ir_true, sr16)
    gt48 = measure_ir_profile(ir48, 48000)
    assert gt48.comb_ripple_db <= max(11.5, gt_true.comb_ripple_db + 1.0)
    assert abs(p16.rt60_speech_mean - p48.rt60_speech_mean) < 0.12
    assert p48.early_hom_16k is not None
    corr_hom = float(np.corrcoef(p16.early_hom_16k, p48.early_hom_16k)[0, 1])
    assert corr_hom > 0.90, f"16k vs 48k homomorphic early IR corr={corr_hom:.3f}"


def test_bwf_bext_time_reference_roundtrip_and_resampling(tmp_path: Path) -> None:
    from room_match import load_wav_with_meta, make_bext_chunk, parse_bext_time_reference

    sr = 48000
    # 01:00:00:00 at 48 kHz = 172,800,000 samples (plus odd sample count to test RIFF word padding!)
    tc_48k = 172_800_000
    bext = make_bext_chunk(time_reference=tc_48k, description="Scene 4A ADR Take 3", originator="ProTools")
    sig = _make_speech_like(1.5, sr, seed=41)[:-1]  # odd length -> odd 24-bit byte size!
    wav_p = tmp_path / "adr_bwf.wav"
    save_wav(wav_p, sig, sample_rate=sr, bit_depth=24, bext_chunk=bext)

    arr, sr_out, meta = load_wav_with_meta(wav_p)
    assert sr_out == sr and arr.size == sig.size
    assert meta.bext_chunk is not None
    assert meta.time_reference == tc_48k
    assert parse_bext_time_reference(meta.bext_chunk) == tc_48k
    assert b"Scene 4A ADR Take 3" in meta.bext_chunk

    # Resampling 48 kHz -> 16 kHz scales TimeReference exactly by 1/3!
    _, sr16, meta16 = load_wav_with_meta(wav_p, target_sr=16000)
    assert sr16 == 16000
    assert meta16.time_reference == tc_48k // 3

    # Exact uint64 precision above 2^53 & overflow clamp (no float loss, no struct.error!)
    from room_match import rescale_bext_chunk

    big_tc = 9007199254740993
    big_scaled = rescale_bext_chunk(make_bext_chunk(time_reference=big_tc), 48000, 44100)
    assert parse_bext_time_reference(big_scaled) == 8275364315293287
    max_u64 = (1 << 64) - 1
    ovf_scaled = rescale_bext_chunk(make_bext_chunk(time_reference=max_u64), 48000, 96000)
    assert parse_bext_time_reference(ovf_scaled) == max_u64

    # Trailing bext chunk placed AFTER data chunk is still parsed cleanly
    raw = wav_p.read_bytes()
    # Build RIFF with fmt -> data -> bext order
    import struct
    fmt_pos = raw.index(b"fmt ")
    fmt_sz = struct.unpack_from("<I", raw, fmt_pos + 4)[0]
    fmt_chunk = raw[fmt_pos : fmt_pos + 8 + fmt_sz + (fmt_sz & 1)]
    data_pos = raw.index(b"data")
    data_sz = struct.unpack_from("<I", raw, data_pos + 4)[0]
    data_chunk = raw[data_pos : data_pos + 8 + data_sz + (data_sz & 1)]
    bext_chunk_full = b"bext" + struct.pack("<I", len(bext)) + bext
    body = fmt_chunk + data_chunk + bext_chunk_full
    trail_p = tmp_path / "trailing_bext.wav"
    trail_p.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body)
    _, _, meta_t = load_wav_with_meta(trail_p)
    assert meta_t.time_reference == tc_48k


def test_multichannel_boom_lav_bwf_and_cli_batch(tmp_path: Path) -> None:
    from room_match import load_wav_with_meta, make_bext_chunk, match_adr_multichannel

    sr = 48000
    rng = np.random.default_rng(51)
    n_ref = int(3.2 * sr)
    n_adr = int(2.6 * sr)
    ref_boom = _make_speech_like(3.2, sr, seed=52) + rng.standard_normal(n_ref) * 0.003
    ref_lav = _make_speech_like(3.2, sr, seed=53) * 0.8 + rng.standard_normal(n_ref) * 0.002
    adr_boom = _make_speech_like(2.6, sr, seed=54)
    adr_lav = _make_speech_like(2.6, sr, seed=55)

    ref_2ch = np.column_stack([ref_boom, ref_lav])
    adr_2ch = np.column_stack([adr_boom, adr_lav])
    tc_val = 48000 * 3600 + 1234
    bext = make_bext_chunk(time_reference=tc_val, description="Boom+Lav ADR")

    ref_p = tmp_path / "loc_boom_lav.wav"
    adr_dir = tmp_path / "adr_takes"
    adr_dir.mkdir()
    adr1_p = adr_dir / "line01.wav"
    adr2_p = adr_dir / "line02.wav"
    save_wav(ref_p, ref_2ch, sample_rate=sr, bit_depth=24)
    save_wav(adr1_p, adr_2ch, sample_rate=sr, bit_depth=24, bext_chunk=bext)
    save_wav(adr2_p, adr_boom, sample_rate=sr, bit_depth=24, bext_chunk=make_bext_chunk(time_reference=tc_val + 96000))

    # Direct Python API 2-ch test
    mres = match_adr_multichannel(ref_2ch, adr_2ch, sr=sr, room_tone_duration_s=3.0)
    assert mres.channels == 2
    assert mres.matched_audio.shape == (n_adr, 2)
    assert mres.wet_reverb_only.shape == (n_adr, 2)
    assert mres.room_ir.shape[1] == 2
    assert mres.room_tone_bed.shape == (int(3.0 * sr), 2)
    # Boom & Lav channels must not be identical copies
    assert float(np.mean(np.abs(mres.matched_audio[:, 0] - mres.matched_audio[:, 1]))) > 1e-3

    # Regression test: 1-ch ref + 2-ch ADR with rt60_scale & drr_offset_db must NOT double-scale ch1!
    mres_12 = match_adr_multichannel(
        ref_boom, adr_2ch, sr=sr, rt60_scale=1.5, drr_offset_db=-3.0, room_tone_duration_s=1.5
    )
    p_ch0, p_ch1 = mres_12.channel_results[0].profile, mres_12.channel_results[1].profile
    assert abs(p_ch0.rt60_speech_mean - p_ch1.rt60_speech_mean) < 1e-12
    assert abs(p_ch0.drr_db - p_ch1.drr_db) < 1e-12

    # CLI match preserves 2-ch Boom+Lav + BWF TimeReference on BOTH matched & wet stems!
    out_2ch = tmp_path / "matched_2ch.wav"
    wet_2ch = tmp_path / "wet_2ch.wav"
    rc = cli_main(["match", str(ref_p), str(adr1_p), "-o", str(out_2ch), "--wet", str(wet_2ch), "--sr", "48000"])
    assert rc == 0
    m_arr, m_sr, m_meta = load_wav_with_meta(out_2ch, preserve_channels=True)
    w_arr, _, w_meta = load_wav_with_meta(wet_2ch, preserve_channels=True)
    assert m_sr == 48000 and m_arr.shape == (n_adr, 2) and w_arr.shape == (n_adr, 2)
    assert m_meta.time_reference == tc_val
    assert w_meta.time_reference == tc_val

    # CLI batch (single ref -> multi ADR directory) + wet + ir + room-tone + eq + BWF preserved!
    out_dir = tmp_path / "batch_out"
    rc_b = cli_main(
        [
            "batch",
            str(ref_p),
            str(adr_dir),
            "-o",
            str(out_dir),
            "--wet",
            "--ir",
            "--room-tone",
            "--room-tone-sec",
            "3.0",
            "--eq",
            "--sr",
            "48000",
        ]
    )
    assert rc_b == 0
    rep = json.loads((out_dir / "batch_report.json").read_text())
    assert rep["count"] == 2
    assert (out_dir / "line01_matched.wav").exists() and (out_dir / "line01_wet.wav").exists()
    assert (out_dir / "line02_matched.wav").exists() and (out_dir / "line02_wet.wav").exists()
    assert (out_dir / "room_tone_3s.wav").exists()
    _, _, b1_meta = load_wav_with_meta(out_dir / "line01_matched.wav", preserve_channels=True)
    _, _, b2_meta = load_wav_with_meta(out_dir / "line02_matched.wav", preserve_channels=True)
    assert b1_meta.time_reference == tc_val and b1_meta.channels == 2
    assert b2_meta.time_reference == tc_val + 96000 and b2_meta.channels == 2

    # Paired-folder pre-validation fails cleanly before writing partial outputs when a ref is missing
    partial_refs = tmp_path / "partial_refs"
    partial_refs.mkdir()
    save_wav(partial_refs / "line01.wav", ref_boom, sample_rate=sr, bit_depth=24)
    abort_out = tmp_path / "abort_out"
    with pytest.raises(SystemExit):
        cli_main(["batch", str(partial_refs), str(adr_dir), "-o", str(abort_out), "--sr", "48000"])
    assert not (abort_out / "line01_matched.wav").exists()


def test_v4_blind_deroom_wpe_and_living_room_tone() -> None:
    from scipy.signal import fftconvolve

    sr = 16000
    rng_sp = np.random.default_rng(61)
    # Realistic non-stationary dry speech: ~60% duty-cycle voiced+fricative syllables over 4.8 s
    n_tot = int(4.8 * sr)
    dry = np.zeros(n_tot, dtype=np.float64)
    for i in range(15):
        s = int((0.12 + i * 0.30) * sr)
        e = min(n_tot - int(0.15 * sr), s + int(0.19 * sr))
        if s >= e:
            continue
        m = e - s
        t = np.arange(m, dtype=np.float64) / float(sr)
        f0 = rng_sp.uniform(115.0, 215.0) * (1.0 + 0.25 * t / max(t[-1], 1e-3))
        ph = 2.0 * math.pi * np.cumsum(f0) / float(sr)
        voiced = 0.22 * np.sin(ph) + 0.14 * np.sin(2.0 * ph + 0.7) + 0.08 * np.sin(3.0 * ph + 1.3)
        burst = voiced + rng_sp.standard_normal(m)
        dry[s:e] = burst * np.hanning(m)
    dry /= float(np.sqrt(np.mean(dry * dry))) + 1e-12
    dry *= 0.12

    # 1. Dry speech auto-bypasses De-Room with zero alteration
    out_dry, eff_dry, wpe_dry = dereverb_wpe(dry, sr=sr, strength=1.0, auto_gate=True)
    assert eff_dry == 0.0 and wpe_dry >= 25.5
    assert np.array_equal(out_dry, dry)

    # 2. Boxy/reverberant speech triggers De-Room cleanly and measurably increases directness (wpe_db)
    t_ir = np.arange(int(0.65 * sr), dtype=np.float64) / float(sr)
    rng = np.random.default_rng(77)
    boxy_ir = rng.standard_normal(t_ir.size) * np.exp(-6.907755 * t_ir / 0.55)
    boxy_ir[0] = 0.0
    boxy_ir /= math.sqrt(float(np.sum(boxy_ir * boxy_ir)) + 1e-15)
    boxy_ir[0] = 0.75
    boxy_ir /= math.sqrt(float(np.sum(boxy_ir * boxy_ir)))
    boxy_speech = fftconvolve(dry, boxy_ir, mode="full")[: dry.size]
    boxy_speech += rng.standard_normal(dry.size) * 0.0025

    deroomed, eff_boxy, wpe_before = dereverb_wpe(boxy_speech, sr=sr, strength=1.0, auto_gate=True)
    _, _, wpe_after = dereverb_wpe(deroomed, sr=sr, strength=1.0, auto_gate=True)
    assert eff_boxy > 0.4 and wpe_after > wpe_before + 3.0

    # 3. Living room tone with narrowband 120 Hz HVAC hum stays circularly seamless and preserves hum cleanly
    n_bins = 1025
    freqs = np.linspace(0.0, sr * 0.5, n_bins)
    psd = 1e-6 * np.ones(n_bins)
    k_hum = int(np.argmin(np.abs(freqs - 120.0)))
    psd[k_hum] = 4e-4  # +26 dB narrowband hum peak
    bed = synthesize_room_tone(psd, freqs, ambient_rms=0.005, duration_s=10.0, sr=sr, seed=99)
    assert bed.size == 10 * sr
    # Exact wrap continuity: |bed[-1] - bed[0]| <= 2.5 * adjacent-sample step RMS
    step_rms = math.sqrt(float(np.mean(np.diff(bed[:4096]) ** 2)))
    assert abs(float(bed[-1] - bed[0])) < 2.5 * step_rms
    # RMS across the wrap boundary matches within 0.35 dB
    r_pre = math.sqrt(float(np.mean(bed[-2048:] ** 2)))
    r_post = math.sqrt(float(np.mean(bed[:2048] ** 2)))
    assert abs(20.0 * math.log10((r_post + 1e-12) / (r_pre + 1e-12))) < 0.35


def test_nan_inf_input_sanitization() -> None:
    sr = 16000
    ref = _make_speech_like(2.5, sr, seed=81)
    adr = _make_speech_like(2.0, sr, seed=82)
    ref_bad = ref.copy()
    ref_bad[100] = np.nan
    ref_bad[500] = np.inf
    ref_bad[900] = -np.inf
    adr_bad = adr.copy()
    adr_bad[200] = np.nan
    adr_bad[600] = np.inf

    res = match_adr(ref_bad, adr_bad, sr=sr, room_tone_duration_s=2.0)
    assert np.all(np.isfinite(res.matched_audio))
    assert np.all(np.isfinite(res.wet_reverb_only))
    assert np.all(np.isfinite(res.room_ir))
    assert np.all(np.isfinite(res.eq_fir))
    assert np.all(np.isfinite(res.room_tone_bed))
    assert math.isfinite(res.profile.rt60_speech_mean) and math.isfinite(res.profile.drr_db)


def test_v5_short_clip_eq_smoothness_and_physical_hf_rt60() -> None:
    sr = 48000
    rng = np.random.default_rng(91)
    ref = _make_speech_like(2.1, sr, seed=92) + rng.standard_normal(int(2.1 * sr)) * 0.002
    adr = _make_speech_like(1.9, sr, seed=93)
    res = match_adr(ref, adr, sr=sr, room_tone_duration_s=2.0)

    # Smooth duration-regularized EQ never pins +-18..24 dB rails on short 2 s utterances
    assert float(np.max(np.abs(res.eq_delta_db))) < 11.8
    # Band-limited / ultrasonic noise floor holds flat across 8-16 kHz (no upward extrapolation lift!)
    assert abs(float(res.eq_delta_db[-1] - res.eq_delta_db[-4])) < 1.5, f"Ultrasonic slope: {res.eq_delta_db[-4:]}"
    assert float(res.eq_delta_db[-1]) < 4.5, f"Ultrasonic EQ lift: {res.eq_delta_db[-4:]}"
    # Physical HF air-absorption monotonicity: 4 kHz <= midband and 8 kHz <= 0.92 * 4 kHz
    rt = res.profile.rt60_bands
    mid = float(np.mean([rt[500.0], rt[1000.0], rt[2000.0]]))
    assert rt[4000.0] <= mid + 1e-9
    assert rt[8000.0] <= 0.92 * rt[4000.0] + 1e-9
    assert "log_std" in res.profile.cues and "rip_u_db" in res.profile.cues


def test_v6_real_dialogue_low_snr_pause_clap_and_hf_whine() -> None:
    sr = 16000
    rng = np.random.default_rng(101)
    sp = _make_speech_like(4.2, sr, seed=102)
    sp_adr = _make_speech_like(4.0, sr, seed=103)

    # (a) Low-SNR (~10 dB) dry room must NOT hallucinate wet hall RT60 (>0.70 s) or negative DRR
    low_snr_ref = sp + rng.standard_normal(sp.size) * 0.062
    p_low = estimate_room_profile(low_snr_ref, sr)
    assert p_low.ambient_snr_db < 13.0
    assert p_low.rt60_speech_mean < 0.70, f"Low-SNR wet-hall hallucination: RT60={p_low.rt60_speech_mean:.3f}s"
    assert p_low.drr_db >= 0.0, f"Low-SNR DRR collapse: {p_low.drr_db:.2f} dB"

    # (b) Noisy-ADR pause-RMS conservation: energy-conserving bed_mix_scale prevents additive floor bloat
    room_floor = np.convolve(rng.standard_normal(sp_adr.size), np.ones(12) / math.sqrt(12.0), mode="same")
    noisy_adr = sp_adr + room_floor * 0.050
    res_noisy = match_adr(low_snr_ref, noisy_adr, sr=sr, room_tone_duration_s=4.0, deroom_strength=0.0)
    assert 0.35 <= res_noisy.bed_mix_scale < 0.85, f"Expected bed_mix_scale attenuation, got {res_noisy.bed_mix_scale:.3f}"
    # Clean studio ADR keeps full room-tone bed (bed_mix_scale == 1.0)
    clean_ref = sp + rng.standard_normal(sp.size) * 0.004
    res_clean = match_adr(clean_ref, sp_adr, sr=sr, room_tone_duration_s=4.0)
    assert res_clean.bed_mix_scale == 1.0

    # (c) Isolated broadband table-clap impulse must NOT corrupt LTAS or speech RMS
    clap_ref = clean_ref.copy()
    clap_i = int(1.6 * sr)
    clap_ref[clap_i : clap_i + 64] += rng.standard_normal(64) * 0.95 * np.exp(-np.arange(64) / 14.0)
    p_clean = estimate_room_profile(clean_ref, sr)
    p_clap = estimate_room_profile(clap_ref, sr)
    ltas_shift = float(np.max(np.abs(p_clean.ltas_db - p_clap.ltas_db)))
    assert ltas_shift < 1.5, f"Table-clap shifted LTAS by {ltas_shift:.2f} dB"

    # (d) 5.85 kHz narrowband equipment whine behind strong 60 Hz HVAC rumble must survive room-tone synthesis
    from scipy.fft import rfft, rfftfreq

    freqs = np.linspace(0.0, sr * 0.5, 1025)
    psd = np.full(1025, 1e-7, dtype=np.float64)
    psd[(freqs >= 40.0) & (freqs <= 120.0)] = 5e-4
    psd[int(np.argmin(np.abs(freqs - 5850.0)))] = 5e-5
    bed = synthesize_room_tone(psd, freqs, ambient_rms=0.01, duration_s=4.0, sr=sr, seed=99)
    sp_b = np.abs(rfft(bed[:4096])) ** 2
    fb = rfftfreq(4096, 1.0 / sr)
    whine_p = float(np.max(sp_b[np.abs(fb - 5850.0) <= 30.0]))
    neigh_p = float(np.mean(sp_b[(np.abs(fb - 5850.0) > 30.0) & (np.abs(fb - 5850.0) <= 300.0)]))
    prom_db = 10.0 * math.log10((whine_p + 1e-18) / (neigh_p + 1e-18))
    assert prom_db > 10.0, f"5.85 kHz whine missed in room_tone_bed (prominence={prom_db:.2f} dB)"

