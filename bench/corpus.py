from __future__ import annotations

import glob
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.signal import fftconvolve

from room_match.acoustics import IRGroundTruth, measure_ir_profile
from room_match.io import load_wav

DATA_CACHE = Path(__file__).resolve().parent / "data_cache"


@dataclass
class RoomMatchCase:
    id: str
    split: str  # "dev" | "test_mit" | "test_openair"
    room_name: str
    ir_path: str
    sample_rate: int
    ref_audio: np.ndarray  # 3.5-5.0s noisy location production reference
    dry_adr: np.ndarray  # dry studio ADR (different utterance!)
    gt_matched_adr: np.ndarray  # true ADR convolved with true real IR + mic EQ + ambient floor
    true_ir: np.ndarray
    ir_gt: IRGroundTruth
    true_ambient_rms: float
    snr_db: float
    mic_eq_name: str


def _apply_mic_eq(x: np.ndarray, sr: int, preset: str) -> np.ndarray:
    """Apply realistic production microphone frequency response (boom/lav/condenser coloration)."""
    n_fft = 1 << int(math.ceil(math.log2(max(2048, x.size))))
    freqs = rfftfreq(n_fft, 1.0 / sr)
    f_safe = np.maximum(freqs, 20.0)
    log_f = np.log2(f_safe / 1000.0)

    if preset == "flat":
        gain_db = np.zeros_like(freqs)
    elif preset == "lav_chest":
        # Chest resonance (+4.5 dB @ 220 Hz), presence dip (-3.5 dB @ 3.2 kHz), mild HF rolloff
        gain_db = (
            4.5 * np.exp(-0.5 * ((np.log2(f_safe / 220.0)) / 0.65) ** 2)
            - 3.5 * np.exp(-0.5 * ((np.log2(f_safe / 3200.0)) / 0.75) ** 2)
            - 1.2 * np.maximum(0.0, log_f - 1.5)
        )
    elif preset == "boom_shotgun":
        # Highpass rolloff below 110 Hz, crisp presence lift (+4 dB @ 2.8 kHz)
        gain_db = (
            -10.0 / (1.0 + (f_safe / 95.0) ** 4)
            + 4.0 * np.exp(-0.5 * ((np.log2(f_safe / 2800.0)) / 0.8) ** 2)
            - 2.0 * np.exp(-0.5 * ((np.log2(f_safe / 420.0)) / 0.6) ** 2)
        )
    elif preset == "warm_dynamic":
        # Warm low-mid (+3.5 dB @ 300 Hz), darker top (-4.5 dB above 4 kHz)
        gain_db = (
            3.5 * np.exp(-0.5 * ((np.log2(f_safe / 300.0)) / 0.85) ** 2)
            - 4.5 / (1.0 + (4200.0 / f_safe) ** 3)
        )
    elif preset == "bright_condenser":
        # Studio ADR bright air (+4 dB @ 5.5 kHz, lean lows -2.5 dB @ 160 Hz)
        gain_db = (
            -2.5 * np.exp(-0.5 * ((np.log2(f_safe / 160.0)) / 0.7) ** 2)
            + 4.0 * np.exp(-0.5 * ((np.log2(f_safe / 5500.0)) / 0.9) ** 2)
        )
    else:
        gain_db = np.zeros_like(freqs)

    # Minimum-phase mic filter via real cepstrum
    mag = np.power(10.0, gain_db / 20.0)
    cep = irfft(np.log(np.maximum(mag, 1e-4)), n=n_fft)
    win = np.zeros(n_fft, dtype=np.float64)
    win[0] = 1.0
    win[1 : n_fft // 2] = 2.0
    win[n_fft // 2] = 1.0
    H = np.exp(rfft(cep * win, n=n_fft))
    y = irfft(rfft(x, n=n_fft) * H, n=n_fft)[: x.size]
    return y


def _make_colored_room_tone(n: int, sr: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Generate realistic stationary location room tone (HVAC rumble, office air, street low-end, preamp hiss)."""
    n_fft = 1 << int(math.ceil(math.log2(max(4096, n))))
    freqs = rfftfreq(n_fft, 1.0 / sr)
    f_safe = np.maximum(freqs, 25.0)
    if kind == "hvac_office":
        psd = (120.0 / f_safe) ** 1.6 + 0.15 * np.exp(-0.5 * ((f_safe - 120.0) / 18.0) ** 2) + 0.04
    elif kind == "street_rumble":
        psd = (90.0 / f_safe) ** 2.2 + 0.02
    elif kind == "room_air":
        psd = (200.0 / f_safe) ** 1.15 + 0.08
    else:
        psd = (160.0 / f_safe) ** 1.4 + 0.05
    psd[0] = 0.0
    phases = rng.uniform(0.0, 2.0 * math.pi, size=freqs.size)
    phases[0] = 0.0
    phases[-1] = 0.0
    noise = irfft(np.sqrt(psd) * np.exp(1j * phases), n=n_fft)[:n]
    noise /= float(np.sqrt(np.mean(noise * noise))) + 1e-12
    return noise


def _select_disjoint_mit_rooms(sr: int) -> tuple[list[tuple[Path, IRGroundTruth]], list[tuple[Path, IRGroundTruth]]]:
    """Stratify real MIT Survey indoor/architectural rooms (RT60 0.16s..2.3s, DRR -8..+10.5 dB) into disjoint dev (16) & test (24)."""
    outdoor_kw = (
        "outside", "street", "porch", "soccer", "forest", "field",
        "park", "patio", "yard", "deck", "courtyard", "outdoor",
    )
    mit_wavs = sorted(glob.glob(str(DATA_CACHE / "mit_ir" / "**" / "*.wav"), recursive=True))
    eligible: list[tuple[Path, IRGroundTruth]] = []
    for p_str in mit_wavs:
        p = Path(p_str)
        if any(k in p.name.lower() for k in outdoor_kw):
            continue
        h, _ = load_wav(p, target_sr=sr)
        gt = measure_ir_profile(h, sr)
        if 0.16 <= gt.rt60_speech_mean <= 2.3 and -8.0 <= gt.drr_db <= 10.5:
            eligible.append((p, gt))

    eligible.sort(key=lambda item: (round(item[1].rt60_speech_mean, 3), round(item[1].drr_db, 2), item[0].name))
    pick_idx = np.linspace(0, len(eligible) - 1, min(40, len(eligible)), dtype=int)
    picked = [eligible[int(i)] for i in pick_idx]
    dev_rooms: list[tuple[Path, IRGroundTruth]] = []
    test_rooms: list[tuple[Path, IRGroundTruth]] = []
    for k, item in enumerate(picked):
        if k % 5 in (0, 3) and len(dev_rooms) < 16:
            dev_rooms.append(item)
        else:
            test_rooms.append(item)
    return dev_rooms, test_rooms[:24]


def _load_openair_rooms(sr: int) -> list[tuple[Path, IRGroundTruth]]:
    oa_dir = DATA_CACHE / "openair"
    man_p = oa_dir / "MANIFEST.json"
    if not man_p.exists():
        return []
    man = json.loads(man_p.read_text())
    out: list[tuple[Path, IRGroundTruth]] = []
    for item in man:
        p = oa_dir / item["file"]
        if not p.exists():
            continue
        h, _ = load_wav(p, target_sr=sr)
        gt = measure_ir_profile(h, sr)
        out.append((p, gt))
    return out


def _load_speech_splits(sr: int) -> tuple[list[dict], list[dict]]:
    sp_dir = DATA_CACHE / "librispeech_clean"
    man = json.loads((sp_dir / "MANIFEST.json").read_text())
    # Split strictly by speaker_id (first 6 speakers -> dev, remaining 7 speakers -> held-out test!)
    speakers = sorted({m["speaker_id"] for m in man})
    dev_spks = set(speakers[:6])
    dev_utts: list[dict] = []
    test_utts: list[dict] = []
    for m in man:
        wav, _ = load_wav(sp_dir / m["file"], target_sr=sr)
        # Normalize speech active RMS cleanly to 0.12
        rms = float(np.sqrt(np.mean(wav * wav))) + 1e-12
        wav = wav * (0.12 / rms)
        entry = {**m, "audio": wav}
        if m["speaker_id"] in dev_spks:
            dev_utts.append(entry)
        else:
            test_utts.append(entry)
    return dev_utts, test_utts


def build_benchmark_cases(split: str = "test", sr: int = 16000) -> list[RoomMatchCase]:
    """Build strictly disjoint dev or held-out test cases using real measured IRs + real LibriSpeech utterances."""
    dev_rooms, test_mit_rooms = _select_disjoint_mit_rooms(sr)
    test_openair_rooms = _load_openair_rooms(sr)
    dev_utts, test_utts = _load_speech_splits(sr)

    if split == "dev":
        room_specs = [(p, gt, "dev") for p, gt in dev_rooms]
        utts = dev_utts
        base_seed = 1000
    else:
        room_specs = [(p, gt, "test_mit") for p, gt in test_mit_rooms] + [
            (p, gt, "test_openair") for p, gt in test_openair_rooms
        ]
        utts = test_utts
        base_seed = 5000

    loc_mics = ["lav_chest", "boom_shotgun", "warm_dynamic", "flat"]
    adr_mics = ["bright_condenser", "flat"]
    tone_kinds = ["hvac_office", "street_rumble", "room_air"]
    snrs = [22.0, 26.0, 30.0, 34.0]

    # Group by speaker for authentic ADR (same actor, DIFFERENT utterances & studio-vs-location mic!)
    by_spk: dict[str, list[dict]] = {}
    for u in utts:
        by_spk.setdefault(u["speaker_id"], []).append(u)
    spk_pairs = [(v[0], v[1]) for _, v in sorted(by_spk.items()) if len(v) >= 2]

    cases: list[RoomMatchCase] = []
    for idx, (ir_p, gt, sub_split) in enumerate(room_specs):
        rng = np.random.default_rng(base_seed + idx * 31)
        h_raw, _ = load_wav(ir_p, target_sr=sr)
        pk = int(np.argmax(np.abs(h_raw)))
        lo = max(0, pk - int(round(0.0025 * sr)))
        h = h_raw[lo:].copy()
        h /= math.sqrt(float(np.sum(h * h)) + 1e-15)
        gt_aligned = measure_ir_profile(h, sr)

        # Same speaker, two distinct utterances (alternate which is ref vs ADR)
        p0, p1 = spk_pairs[idx % len(spk_pairs)]
        u_ref, u_adr = (p0, p1) if (idx % 2 == 0) else (p1, p0)

        # Slice 3.8..5.0s location reference with realistic pause headroom
        ref_len = min(u_ref["audio"].size, int(round(4.6 * sr)))
        ref_clean = u_ref["audio"][:ref_len].copy()
        # Pad 0.35s leading/trailing silence so realistic natural breath/room tails exist
        ref_clean = np.concatenate([np.zeros(int(0.12 * sr)), ref_clean, np.zeros(int(0.35 * sr))])

        adr_len = min(u_adr["audio"].size, int(round(6.5 * sr)))
        adr_clean = u_adr["audio"][:adr_len].copy()
        adr_clean = np.concatenate([np.zeros(int(0.10 * sr)), adr_clean, np.zeros(int(0.35 * sr))])

        loc_mic = loc_mics[idx % len(loc_mics)]
        adr_mic = adr_mics[idx % len(adr_mics)]
        tone_kind = tone_kinds[idx % len(tone_kinds)]
        snr_db = snrs[idx % len(snrs)]

        # Location production reference = (ref_clean * loc_mic_eq * real_room_IR) + colored ambient bed
        # Scale both ref_wet & gt_wet by the SAME realistic gain so broadcast dialogue sits at ~-21 dBFS (zero clipping!)
        ref_wet_raw = fftconvolve(_apply_mic_eq(ref_clean, sr, loc_mic), h, mode="full")[: ref_clean.size]
        gt_wet_raw = fftconvolve(_apply_mic_eq(adr_clean, sr, loc_mic), h, mode="full")[: adr_clean.size]
        gain_scale = 0.085 / (float(np.sqrt(np.mean(ref_wet_raw * ref_wet_raw))) + 1e-12)
        pk_max = max(float(np.max(np.abs(ref_wet_raw))), float(np.max(np.abs(gt_wet_raw))), 1e-12) * gain_scale
        if pk_max > 0.72:
            gain_scale *= 0.72 / pk_max

        ref_wet = ref_wet_raw * gain_scale
        gt_wet = gt_wet_raw * gain_scale
        ref_speech_rms = float(np.sqrt(np.mean(ref_wet * ref_wet))) + 1e-12
        amb_rms = ref_speech_rms * (10.0 ** (-snr_db / 20.0))
        ref_tone = _make_colored_room_tone(ref_wet.size, sr, tone_kind, rng) * amb_rms
        ref_noisy = ref_wet + ref_tone

        # Dry studio ADR (recorded on a studio condenser mic at realistic broadcast level)
        dry_adr = _apply_mic_eq(adr_clean, sr, adr_mic)
        dry_adr *= 0.085 / (float(np.sqrt(np.mean(dry_adr * dry_adr))) + 1e-12)

        # True ground-truth matched ADR = adr_clean through the EXACT SAME real location mic + real room IR + same ambient bed stats
        gt_tone = _make_colored_room_tone(gt_wet.size, sr, tone_kind, rng) * amb_rms
        gt_matched = gt_wet + gt_tone

        cases.append(
            RoomMatchCase(
                id=f"{sub_split}_{idx + 1:02d}_{ir_p.stem[:26]}",
                split=sub_split,
                room_name=ir_p.stem,
                ir_path=str(ir_p),
                sample_rate=sr,
                ref_audio=ref_noisy,
                dry_adr=dry_adr,
                gt_matched_adr=gt_matched,
                true_ir=h,
                ir_gt=gt_aligned,
                true_ambient_rms=amb_rms,
                snr_db=snr_db,
                mic_eq_name=f"{adr_mic}->{loc_mic}",
            )
        )
    return cases
