from __future__ import annotations

import io
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import DATA_CACHE, _apply_mic_eq, _make_colored_room_tone
from room_match.acoustics import measure_ir_profile
from room_match.dsp import match_adr
from room_match.io import load_wav, resample_audio, save_wav

SR = 48000

# Strictly primary-verified CC-BY-4.0 native 48 kHz RIRs from Lumonopolis/openrir-ccby
DEMO_RIRS = {
    "lecture_hall": ("test", "tu_ilmenau_srir__h1527__0001"),
    "boxy_room": ("test", "tu_ilmenau_srir__h3520__0000"),
    "classroom": ("val", "th_koeln_srir__classroom__0004"),
    "office": ("test", "ieee_ace__office_2__0000"),
}


def _find_openrir_parquet(split: str) -> Path:
    local = DATA_CACHE / "openrir_ccby" / f"{split}-00000-of-00001.parquet"
    if local.exists():
        return local
    hf_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--Lumonopolis--openrir-ccby" / "snapshots"
    if hf_root.exists():
        matches = sorted(hf_root.glob(f"*/data/{split}-00000-of-00001.parquet"))
        if matches:
            return matches[-1]
    raise FileNotFoundError(
        f"Missing OpenRIR-CCBY {split} Parquet; run python3 bench/fetch_corpora.py first."
    )


def _load_openrir_ir(split: str, sample_id: str) -> np.ndarray:
    pq_path = _find_openrir_parquet(split)
    tbl = pq.read_table(pq_path, columns=["id", "license_spdx", "audio"])
    for row in tbl.to_pylist():
        if row["id"] == sample_id:
            if row["license_spdx"] not in ("CC-BY-4.0", "MIT", "CC0-1.0"):
                raise ValueError(f"Refusing non-permissive RIR {sample_id}: {row['license_spdx']}")
            data, sr_in = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float64")
            if data.ndim > 1:
                data = data[:, 0]
            if sr_in != SR:
                data = resample_audio(data, sr_in, SR)
            pk = int(np.argmax(np.abs(data)))
            h = data[max(0, pk - int(round(0.0025 * SR))) :].copy()
            h /= math.sqrt(float(np.sum(h * h)) + 1e-15)
            return h
    raise KeyError(f"OpenRIR-CCBY sample {sample_id} not found in {split}")


def _load_speech(filename: str) -> np.ndarray:
    x, _ = load_wav(DATA_CACHE / "librispeech_clean" / filename, target_sr=SR)
    x /= float(np.sqrt(np.mean(x * x))) + 1e-12
    return x * 0.12


def _make_location(
    speech: np.ndarray,
    h: np.ndarray,
    loc_mic: str,
    tone_kind: str,
    snr_db: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    wet = fftconvolve(_apply_mic_eq(speech, SR, loc_mic), h, mode="full")[: speech.size]
    sc = 0.095 / (float(np.sqrt(np.mean(wet * wet))) + 1e-12)
    wet *= sc
    amb_rms = float(np.sqrt(np.mean(wet * wet))) * (10.0 ** (-snr_db / 20.0))
    tone = _make_colored_room_tone(wet.size, SR, tone_kind, rng) * amb_rms
    return wet + tone


def _xfade_concat(parts: list[np.ndarray], xf_ms: float = 28.0) -> np.ndarray:
    xf = int(round(xf_ms * SR / 1000.0))
    out = parts[0].copy()
    for nxt in parts[1:]:
        n = min(xf, out.size // 3, nxt.size // 3)
        if n > 2:
            t = np.linspace(0.0, 0.5 * math.pi, n)
            out[-n:] = out[-n:] * np.cos(t) + nxt[:n] * np.sin(t)
            out = np.concatenate([out, nxt[n:]])
        else:
            out = np.concatenate([out, nxt])
    return out


def _fade(x: np.ndarray, fade_ms: float = 14.0) -> np.ndarray:
    y = x.copy()
    nf = min(y.size // 4, int(round(fade_ms * SR / 1000.0)))
    if nf > 1:
        r = np.linspace(0.0, 1.0, nf)
        y[:nf] *= r
        y[-nf:] *= r[::-1]
    return y


def _norm_clip(x: np.ndarray, target_rms: float = 0.11) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x))) + 1e-12
    y = x * (target_rms / rms)
    pk = float(np.max(np.abs(y)))
    if pk > 0.90:
        y *= 0.90 / pk
    return y


def _chime(freqs: list[float], dur_s: float, amp: float) -> np.ndarray:
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / float(SR)
    env = np.sin(math.pi * np.arange(n) / max(n - 1, 1)) ** 1.4
    sig = sum(np.sin(2.0 * math.pi * f * t) for f in freqs) / float(len(freqs))
    return amp * env * sig


def _section_cue() -> np.ndarray:
    c1 = _chime([523.25], 0.095, 0.055)
    c2 = _chime([783.99], 0.125, 0.055)
    return np.concatenate([c1, np.zeros(int(0.03 * SR)), c2])


def _ab_cue() -> np.ndarray:
    return _chime([659.25], 0.085, 0.045)


def _encode_mp3(audio: np.ndarray, dst_mp3: Path, bitrate: str = "192k") -> None:
    dst_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = dst_mp3.with_suffix(".tmp.wav")
    save_wav(tmp_wav, audio, sample_rate=SR, bit_depth=24)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", bitrate, str(dst_mp3)],
            check=True,
            capture_output=True,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)


def main() -> None:
    demos_dir = ROOT / "web" / "public" / "demos"
    assets_dir = ROOT / "docs" / "assets"

    # 1. Cut 1 — Boxy Small-Room Pickup -> Lecture Hall H1527 ADR Splice (100% CC-BY-4.0 OpenRIR + LibriSpeech)
    sp1 = _load_speech("7176-92135-0020.wav")
    s1_0, s1_1, s1_2, s1_e = int(0.14 * SR), int(2.84 * SR), int(4.65 * SR), min(sp1.size, int(7.05 * SR))
    sp1_full = np.concatenate([sp1[s1_0:s1_e], np.zeros(int(0.35 * SR))])
    i1, i2 = s1_1 - s1_0, s1_2 - s1_0
    h1 = _load_openrir_ir(*DEMO_RIRS["lecture_hall"])
    loc1 = _make_location(sp1_full, h1, "boom_shotgun", "room_air", 26.0, seed=101)
    loc1_pre, loc1_post = loc1[:i1], loc1[i2:]
    ref1 = np.concatenate([loc1_pre, loc1_post])
    h1_boxy = _load_openrir_ir(*DEMO_RIRS["boxy_room"])
    dry1 = _make_location(sp1_full[i1:i2], h1_boxy, "bright_condenser", "hvac_office", 26.0, seed=199)
    dry1 *= float(np.sqrt(np.mean(loc1_pre**2))) / (float(np.sqrt(np.mean(dry1**2))) + 1e-12)
    res1 = match_adr(ref1, dry1, sr=SR, room_tone_duration_s=5.0, seed=1337, deroom_strength=1.0, deroom_auto=True)
    raw1 = _fade(_norm_clip(_xfade_concat([loc1_pre, dry1, loc1_post], 25.0)))
    mat1 = _fade(_norm_clip(_xfade_concat([loc1_pre, res1.matched_audio, loc1_post], 28.0)))

    # 2. Cut 2 — Boom-to-Lav Mid-Scene Cut + Pause (TH Koeln Classroom, CC-BY-4.0 OpenRIR + LibriSpeech)
    sp2 = _load_speech("4507-16021-0033.wav")
    boom2 = np.concatenate([sp2[int(0.38 * SR) : int(2.74 * SR)], np.zeros(int(0.35 * SR))])
    lav2 = np.concatenate([sp2[int(2.74 * SR) : int(5.15 * SR)], np.zeros(int(0.28 * SR))])
    h2 = _load_openrir_ir(*DEMO_RIRS["classroom"])
    loc2 = _make_location(boom2, h2, "boom_shotgun", "hvac_office", 23.0, seed=205)
    dry2 = _apply_mic_eq(lav2, SR, "lav_chest")
    dry2 *= float(np.sqrt(np.mean(loc2**2))) / (float(np.sqrt(np.mean(dry2**2))) + 1e-12)
    res2 = match_adr(loc2, dry2, sr=SR, room_tone_duration_s=5.0, seed=1338)
    pause_n = int(0.55 * SR)
    raw2 = _fade(_norm_clip(_xfade_concat([loc2, np.zeros(pause_n), dry2], 24.0)))
    mat2 = _fade(_norm_clip(_xfade_concat([loc2, res2.room_tone_bed[:pause_n], res2.matched_audio], 30.0)))

    # 3. Cut 3 — Podcast / Doc Studio Pickup Fix (IEEE ACE Office 2, CC-BY-4.0 OpenRIR + LibriSpeech)
    sp3 = _load_speech("7729-102255-0002.wav")
    s3_0, s3_1, s3_2, s3_e = int(0.32 * SR), int(2.63 * SR), int(4.76 * SR), int(7.88 * SR)
    sp3_full = np.concatenate([sp3[s3_0:s3_e], np.zeros(int(0.25 * SR))])
    j1, j2 = s3_1 - s3_0, s3_2 - s3_0
    h3 = _load_openrir_ir(*DEMO_RIRS["office"])
    loc3 = _make_location(sp3_full, h3, "warm_dynamic", "hvac_office", 25.0, seed=303)
    loc3_pre, loc3_post = loc3[:j1], loc3[j2:]
    ref3 = np.concatenate([loc3_pre, loc3_post])
    dry3 = _apply_mic_eq(sp3_full[j1:j2], SR, "bright_condenser")
    dry3 *= float(np.sqrt(np.mean(loc3_pre**2))) / (float(np.sqrt(np.mean(dry3**2))) + 1e-12)
    res3 = match_adr(ref3, dry3, sr=SR, room_tone_duration_s=5.0, seed=1339)
    raw3 = _fade(_norm_clip(_xfade_concat([loc3_pre, dry3, loc3_post], 25.0)))
    mat3 = _fade(_norm_clip(_xfade_concat([loc3_pre, res3.matched_audio, loc3_post], 28.0)))

    gap_cue = np.zeros(int(0.22 * SR))
    gap_sec = np.zeros(int(0.45 * SR))
    sec_cue = _section_cue()
    ab_cue = _ab_cue()

    cuts = [
        ("cut1_film_adr_lecture_hall", raw1, mat1, res1, measure_ir_profile(h1, SR)),
        ("cut2_boom_to_lav_classroom", raw2, mat2, res2, measure_ir_profile(h2, SR)),
        ("cut3_doc_pickup_office", raw3, mat3, res3, measure_ir_profile(h3, SR)),
    ]

    segments: list[np.ndarray] = []
    timeline: list[dict] = []
    cursor_s = 0.0

    for idx, (name, raw_s, mat_s, res, gt) in enumerate(cuts):
        if idx > 0:
            segments.append(gap_sec)
            cursor_s += gap_sec.size / float(SR)
        cut_start = cursor_s
        for piece in (sec_cue, gap_cue):
            segments.append(piece)
            cursor_s += piece.size / float(SR)
        raw_start = cursor_s
        segments.append(raw_s)
        cursor_s += raw_s.size / float(SR)
        for piece in (gap_cue, ab_cue, gap_cue):
            segments.append(piece)
            cursor_s += piece.size / float(SR)
        mat_start = cursor_s
        segments.append(mat_s)
        cursor_s += mat_s.size / float(SR)
        timeline.append(
            {
                "cut": name,
                "start_s": round(cut_start, 2),
                "raw_start_s": round(raw_start, 2),
                "matched_start_s": round(mat_start, 2),
                "end_s": round(cursor_s, 2),
                "true_rt60_s": round(gt.rt60_speech_mean, 2),
                "est_rt60_s": round(res.profile.rt60_speech_mean, 2),
                "true_drr_db": round(gt.drr_db, 1),
                "est_drr_db": round(res.profile.drr_db, 1),
                "deroom_applied": round(res.deroom_applied, 2),
                "source_wpe_db": round(res.source_wpe_db, 2),
            }
        )

    full = np.concatenate(segments)
    showcase_mp3 = assets_dir / "showcase-demo.mp3"
    _encode_mp3(full, showcase_mp3, bitrate="192k")

    _encode_mp3(_fade(ref1, 10.0), demos_dir / "adr_ref.mp3", bitrate="128k")
    _encode_mp3(_fade(dry1, 10.0), demos_dir / "adr_adr.mp3", bitrate="128k")
    _encode_mp3(_fade(loc2, 10.0), demos_dir / "boom_lav_ref.mp3", bitrate="128k")
    _encode_mp3(_fade(dry2, 10.0), demos_dir / "boom_lav_adr.mp3", bitrate="128k")
    _encode_mp3(_fade(ref3, 10.0), demos_dir / "doc_ref.mp3", bitrate="128k")
    _encode_mp3(_fade(dry3, 10.0), demos_dir / "doc_adr.mp3", bitrate="128k")

    meta = {
        "showcase_mp3": str(showcase_mp3.relative_to(ROOT)),
        "license": "CC-BY-4.0 (Lumonopolis/openrir-ccby + OpenSLR LibriSpeech test-clean)",
        "duration_s": round(cursor_s, 2),
        "bytes": showcase_mp3.stat().st_size,
        "studio_splits_s": {
            "adr": round(loc1_pre.size / float(SR), 4),
            "boom_lav": None,
            "doc": round(loc3_pre.size / float(SR), 4),
        },
        "timeline": timeline,
    }
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
