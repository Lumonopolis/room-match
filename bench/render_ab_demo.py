from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import build_benchmark_cases
from room_match.acoustics import measure_ir_profile
from room_match.dsp import match_adr
from room_match.io import save_wav


def _soft_tone(freq_hz: float, dur_s: float, sr: int, amp: float = 0.08) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.sin(math.pi * np.arange(n) / max(n - 1, 1)) ** 1.5
    return amp * env * np.sin(2.0 * math.pi * freq_hz * t)


def _fade(x: np.ndarray, sr: int, fade_ms: float = 15.0) -> np.ndarray:
    y = x.copy()
    nf = min(y.size // 4, int(round(fade_ms * sr / 1000.0)))
    if nf > 1:
        r = np.linspace(0.0, 1.0, nf)
        y[:nf] *= r
        y[-nf:] *= r[::-1]
    return y


def _norm_clip(x: np.ndarray, target_rms: float = 0.12) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x))) + 1e-12
    y = x * (target_rms / rms)
    pk = float(np.max(np.abs(y)))
    if pk > 0.90:
        y *= 0.90 / pk
    return y


def _slice_phrase(x: np.ndarray, sr: int, min_s: float = 3.2, max_s: float = 4.9) -> int:
    """Choose a clean inter-word low-energy phrase boundary between min_s and max_s (avoids cutting mid-word!)."""
    n_max = min(x.size, int(round(max_s * sr)))
    n_min = min(n_max, int(round(min_s * sr)))
    if n_max <= n_min + int(0.1 * sr):
        return n_max
    win = int(round(0.060 * sr))
    step = int(round(0.015 * sr))
    best_pos = n_max
    best_rms = float("inf")
    for pos in range(n_min, n_max - win, step):
        seg = x[pos : pos + win]
        r = float(np.sqrt(np.mean(seg * seg)))
        if r < best_rms:
            best_rms = r
            best_pos = pos + win // 2
    return best_pos


def main() -> None:
    sr = 48000
    cases = build_benchmark_cases(split="test", sr=sr)

    # Pick 3 iconic contrasting held-out real rooms: Tiled Bathroom, Classroom (~0.55s+), University Stairwell (OpenAIR 48 kHz)
    bath = next((c for c in cases if "Bathroom" in c.id), None)
    cls_c = next((c for c in cases if "Classroom" in c.id and c.ir_gt.rt60_speech_mean >= 0.55), None)
    stair = next((c for c in cases if "stairway-univer" in c.id), None)
    picks = [p for p in (bath, cls_c, stair) if p is not None]
    assert len(picks) == 3, f"Expected 3 picks, got {[p.id for p in picks]}"

    gap_short = np.zeros(int(0.28 * sr), dtype=np.float64)
    gap_room = np.zeros(int(0.65 * sr), dtype=np.float64)
    chime_room = _soft_tone(523.25, 0.14, sr, 0.06)
    chime_step = _soft_tone(880.0, 0.06, sr, 0.04)

    segments: list[np.ndarray] = []
    manifest: list[dict] = []
    cursor_s = 0.0

    for idx, c in enumerate(picks):
        res = match_adr(c.ref_audio, c.dry_adr, sr=sr, room_tone_duration_s=60.0, seed=1337 + idx)
        n_ref = _slice_phrase(c.ref_audio, sr, min_s=3.4, max_s=5.6)
        n_adr = _slice_phrase(c.dry_adr, sr, min_s=3.4, max_s=5.6)

        dry_seg = _fade(_norm_clip(c.dry_adr[:n_adr], 0.11), sr)
        ref_seg = _fade(_norm_clip(c.ref_audio[:n_ref], 0.11), sr)
        mat_seg = _fade(_norm_clip(res.matched_audio[:n_adr], 0.11), sr)

        room_start = cursor_s
        for piece in (chime_room, gap_short, dry_seg, gap_short, chime_step, gap_short, ref_seg, gap_short, chime_step, gap_short, mat_seg, gap_room):
            segments.append(piece)
            cursor_s += piece.size / float(sr)

        manifest.append(
            {
                "room": c.id,
                "start_s": round(room_start, 2),
                "true_rt60": round(c.ir_gt.rt60_speech_mean, 2),
                "est_rt60": round(res.profile.rt60_speech_mean, 2),
                "true_drr": round(c.ir_gt.drr_db, 1),
                "est_drr": round(res.profile.drr_db, 1),
                "solve_ms_48k": round(res.solve_time_ms, 1),
                "comb_db": round(measure_ir_profile(res.room_ir, sr).comb_ripple_db, 2),
            }
        )

    # Append 4.0 s seamless 60 s room-tone loop-boundary preview (last 2.0 s -> wrap -> first 2.0 s, boosted slightly so audible!)
    res_tone = match_adr(picks[1].ref_audio, picks[1].dry_adr, sr=sr, room_tone_duration_s=60.0, seed=1338)
    bed60 = res_tone.room_tone_bed
    seam_clip = np.concatenate([bed60[-int(2.0 * sr) :], bed60[: int(2.0 * sr)]])
    seam_clip = _fade(_norm_clip(seam_clip, 0.05), sr)
    segments.extend([chime_room, gap_short, seam_clip])
    cursor_s += (chime_room.size + gap_short.size + seam_clip.size) / float(sr)

    full_audio = np.concatenate(segments)
    out_dir = ROOT / "docs" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / "ab-demo.wav"
    mp3_path = out_dir / "ab-demo.mp3"
    save_wav(wav_path, full_audio, sample_rate=sr, bit_depth=24)

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
        check=True,
        capture_output=True,
    )
    # Remove bulky uncompressed 48k24b intermediate wav; keep compact mp3 in docs/assets/
    wav_path.unlink(missing_ok=True)
    print(f"Rendered {mp3_path} ({mp3_path.stat().st_size / 1024:.1f} KB, {cursor_s:.1f}s @ 48 kHz)")
    for row in manifest:
        print(" ", row)


if __name__ == "__main__":
    main()
