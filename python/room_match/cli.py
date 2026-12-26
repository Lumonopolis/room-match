from __future__ import annotations

import argparse
import json
from pathlib import Path

from .acoustics import RoomProfile, estimate_room_profile
from .dsp import match_adr, match_adr_multichannel
from .io import (
    export_parametric_eq_csv,
    export_parametric_eq_json,
    load_wav,
    load_wav_with_meta,
    save_wav,
)


def _profile_to_dict(profile: RoomProfile) -> dict:
    return {
        "sample_rate": profile.sample_rate,
        "rt60_speech_mean_s": round(profile.rt60_speech_mean, 4),
        "rt60_bands_s": {str(int(k)): round(v, 4) for k, v in profile.rt60_bands.items()},
        "drr_db": round(profile.drr_db, 2),
        "c50_db": round(profile.c50_db, 2),
        "early_to_late_db": round(profile.early_to_late_db, 2),
        "ambient_rms_db": round(profile.ambient_rms_db, 2),
        "ambient_snr_db": round(profile.ambient_snr_db, 2),
        "n_decay_segments": profile.n_decay_segments,
        "early_taps_ms_gain": [[d, g] for d, g in profile.early_taps],
        "cues": {k: round(v, 4) for k, v in profile.cues.items()},
    }


def _run_pair(
    ref_path: Path,
    adr_path: Path,
    out_path: Path,
    sr: int,
    bit_depth: int,
    eq_strength: float,
    reverb_strength: float,
    tone_strength: float,
    rt60_scale: float,
    drr_offset_db: float,
    room_tone_sec: float,
    seed: int,
    deroom_strength: float = 1.0,
    deroom_auto: bool = True,
    force_mono: bool = False,
    ir_path: Path | None = None,
    wet_path: Path | None = None,
    room_tone_path: Path | None = None,
    eq_path: Path | None = None,
    eq_csv_path: Path | None = None,
    profile_path: Path | None = None,
    cached_profiles: list[RoomProfile] | None = None,
) -> dict:
    preserve = not force_mono
    ref, sr_out, _ = load_wav_with_meta(ref_path, target_sr=sr, preserve_channels=preserve)
    adr, _, adr_meta = load_wav_with_meta(adr_path, target_sr=sr_out, preserve_channels=preserve)
    tone_dur = room_tone_sec if room_tone_path else max(adr.shape[0] / float(sr_out), 1.0)
    bext = adr_meta.bext_chunk

    is_multi = (ref.ndim == 2 and ref.shape[1] > 1) or (adr.ndim == 2 and adr.shape[1] > 1)
    if is_multi:
        mres = match_adr_multichannel(
            ref,
            adr,
            sr=sr_out,
            eq_strength=eq_strength,
            reverb_strength=reverb_strength,
            room_tone_strength=tone_strength,
            rt60_scale=rt60_scale,
            drr_offset_db=drr_offset_db,
            room_tone_duration_s=tone_dur,
            seed=seed,
            cached_profiles=cached_profiles,
            deroom_strength=deroom_strength,
            deroom_auto=deroom_auto,
        )
        save_wav(out_path, mres.matched_audio, sample_rate=sr_out, bit_depth=bit_depth, bext_chunk=bext)
        if ir_path:
            save_wav(ir_path, mres.room_ir, sample_rate=sr_out, bit_depth=bit_depth)
        if wet_path:
            save_wav(wet_path, mres.wet_reverb_only, sample_rate=sr_out, bit_depth=bit_depth, bext_chunk=bext)
        if room_tone_path:
            save_wav(room_tone_path, mres.room_tone_bed, sample_rate=sr_out, bit_depth=bit_depth)
        p0 = mres.channel_results[0].profile
        if eq_path:
            export_parametric_eq_json(mres.channel_results[0].parametric_eq, eq_path)
        if eq_csv_path:
            export_parametric_eq_csv(mres.channel_results[0].parametric_eq, eq_csv_path)
        if profile_path:
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            profile_path.write_text(
                json.dumps({"channels": [_profile_to_dict(r.profile) for r in mres.channel_results]}, indent=2),
                encoding="utf-8",
            )
        return {
            "adr": adr_path.name,
            "ref": ref_path.name,
            "out": str(out_path),
            "channels": mres.channels,
            "sample_rate": sr_out,
            "bwf_time_reference": adr_meta.time_reference,
            "rt60_s": round(p0.rt60_speech_mean, 3),
            "drr_db": round(p0.drr_db, 2),
            "c50_db": round(p0.c50_db, 2),
            "snr_db": round(p0.ambient_snr_db, 1),
            "deroom_applied": round(mres.channel_results[0].deroom_applied, 2),
            "solve_ms": round(mres.solve_time_ms, 1),
            "profiles": [r.profile for r in mres.channel_results],
        }

    cached_mono = cached_profiles[0] if cached_profiles else None
    res = match_adr(
        ref,
        adr,
        sr=sr_out,
        eq_strength=eq_strength,
        reverb_strength=reverb_strength,
        room_tone_strength=tone_strength,
        rt60_scale=rt60_scale,
        drr_offset_db=drr_offset_db,
        room_tone_duration_s=tone_dur,
        seed=seed,
        cached_profile=cached_mono,
        deroom_strength=deroom_strength,
        deroom_auto=deroom_auto,
    )
    save_wav(out_path, res.matched_audio, sample_rate=sr_out, bit_depth=bit_depth, bext_chunk=bext)
    if ir_path:
        save_wav(ir_path, res.room_ir, sample_rate=sr_out, bit_depth=bit_depth)
    if wet_path:
        save_wav(wet_path, res.wet_reverb_only, sample_rate=sr_out, bit_depth=bit_depth, bext_chunk=bext)
    if room_tone_path:
        save_wav(room_tone_path, res.room_tone_bed, sample_rate=sr_out, bit_depth=bit_depth)
    if eq_path:
        export_parametric_eq_json(res.parametric_eq, eq_path)
    if eq_csv_path:
        export_parametric_eq_csv(res.parametric_eq, eq_csv_path)
    if profile_path:
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(json.dumps(_profile_to_dict(res.profile), indent=2), encoding="utf-8")
    return {
        "adr": adr_path.name,
        "ref": ref_path.name,
        "out": str(out_path),
        "channels": 1,
        "sample_rate": sr_out,
        "bwf_time_reference": adr_meta.time_reference,
        "rt60_s": round(res.profile.rt60_speech_mean, 3),
        "drr_db": round(res.profile.drr_db, 2),
        "c50_db": round(res.profile.c50_db, 2),
        "snr_db": round(res.profile.ambient_snr_db, 1),
        "deroom_applied": round(res.deroom_applied, 2),
        "solve_ms": round(res.solve_time_ms, 1),
        "profiles": [res.profile],
    }


def _add_match_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sr", type=int, default=48000, help="Output sample rate (default: 48000).")
    p.add_argument("--bit-depth", type=int, choices=[16, 24], default=24, help="Output PCM bit depth (default: 24).")
    p.add_argument("--mono", action="store_true", help="Downmix multichannel inputs to mono instead of matching per-channel.")
    p.add_argument("--eq-strength", type=float, default=1.0, help="Match EQ strength 0..1.5 (default: 1.0).")
    p.add_argument("--reverb-strength", type=float, default=1.0, help="Room reverb wet strength 0..1.5 (default: 1.0).")
    p.add_argument("--tone-strength", type=float, default=1.0, help="Room-tone bed strength 0..2.0 (default: 1.0).")
    p.add_argument("--rt60-scale", type=float, default=1.0, help="RT60 trim multiplier 0.5..2.0 (default: 1.0).")
    p.add_argument("--drr-offset-db", type=float, default=0.0, help="DRR trim offset in dB -6..+6 (default: 0.0).")
    p.add_argument("--deroom", type=float, default=1.0, help="Blind WPE source De-Room strength 0..1 (default: 1.0 auto-gated).")
    p.add_argument("--force-deroom", action="store_true", help="Apply --deroom without auto dry-source bypass gate.")
    p.add_argument("--room-tone-sec", type=float, default=60.0, help="Room-tone bed duration in seconds (default: 60).")
    p.add_argument("--seed", type=int, default=1337, help="Deterministic synthesis seed.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="room-match",
        description="Blind ADR room-acoustics, minimum-phase match EQ, and seamless room-tone matcher.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze", help="Estimate RT60, DRR, C50, early taps, LTAS, and ambient profile from a location clip.")
    pa.add_argument("ref", type=Path, help="Location reference WAV file (3-10 s speech).")
    pa.add_argument("--sr", type=int, default=48000, help="Working sample rate (default: 48000).")
    pa.add_argument("--json", dest="json_out", type=Path, default=None, help="Write JSON room profile to file.")

    pm = sub.add_parser("match", help="Match dry ADR audio (mono or 2-ch Boom+Lav) to a location reference clip.")
    pm.add_argument("ref", type=Path, help="Location reference WAV file.")
    pm.add_argument("adr", type=Path, help="Dry studio ADR WAV file (BWF bext timecode preserved).")
    pm.add_argument("-o", "--out", type=Path, required=True, help="Output matched WAV file.")
    pm.add_argument("--ir", type=Path, default=None, help="Export matched room IR WAV.")
    pm.add_argument("--wet", type=Path, default=None, help="Export reverb-only wet stem WAV.")
    pm.add_argument("--room-tone", type=Path, default=None, help="Export seamless room-tone bed WAV.")
    pm.add_argument("--eq", type=Path, default=None, help="Export 8-band parametric EQ JSON.")
    pm.add_argument("--eq-csv", type=Path, default=None, help="Export 8-band parametric EQ CSV.")
    pm.add_argument("--profile", type=Path, default=None, help="Export estimated RoomProfile JSON.")
    _add_match_common_args(pm)

    pb = sub.add_parser("batch", help="Batch-match a folder of ADR WAVs against one reference WAV or a paired reference folder.")
    pb.add_argument("ref", type=Path, help="Single reference WAV file OR directory of paired reference WAV files.")
    pb.add_argument("adr_dir", type=Path, help="Directory of dry ADR WAV files.")
    pb.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory for matched WAVs and optional stems.")
    pb.add_argument("--wet", action="store_true", help="Also write <stem>_wet.wav parallel reverb-only stems.")
    pb.add_argument("--ir", action="store_true", help="Also write <stem>_ir.wav room impulse responses.")
    pb.add_argument("--room-tone", action="store_true", help="Also write seamless room-tone bed WAV(s).")
    pb.add_argument("--eq", action="store_true", help="Also write <stem>_eq.json parametric EQ files.")
    pb.add_argument("--report", type=Path, default=None, help="Write JSON batch summary report (default: <out_dir>/batch_report.json).")
    _add_match_common_args(pb)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "analyze":
            ref, sr = load_wav(args.ref, target_sr=args.sr)
            prof = estimate_room_profile(ref, sr)
            text = json.dumps(_profile_to_dict(prof), indent=2)
            if args.json_out:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(text, encoding="utf-8")
            else:
                print(text)
            return 0

        if args.cmd == "match":
            info = _run_pair(
                ref_path=args.ref,
                adr_path=args.adr,
                out_path=args.out,
                sr=args.sr,
                bit_depth=args.bit_depth,
                eq_strength=args.eq_strength,
                reverb_strength=args.reverb_strength,
                tone_strength=args.tone_strength,
                rt60_scale=args.rt60_scale,
                drr_offset_db=args.drr_offset_db,
                room_tone_sec=args.room_tone_sec,
                seed=args.seed,
                deroom_strength=args.deroom,
                deroom_auto=not args.force_deroom,
                force_mono=args.mono,
                ir_path=args.ir,
                wet_path=args.wet,
                room_tone_path=args.room_tone,
                eq_path=args.eq,
                eq_csv_path=args.eq_csv,
                profile_path=args.profile,
            )
            bwf_s = f" BWF={info['bwf_time_reference']}" if info["bwf_time_reference"] is not None else ""
            print(
                f"Matched -> {args.out} ({info['sample_rate']} Hz {args.bit_depth}-bit {info['channels']}ch{bwf_s} | "
                f"RT60={info['rt60_s']:.2f}s DRR={info['drr_db']:+.1f}dB "
                f"C50={info['c50_db']:+.1f}dB SNR={info['snr_db']:.1f}dB | {info['solve_ms']:.0f} ms)"
            )
            return 0

        if args.cmd == "batch":
            if not args.adr_dir.is_dir():
                raise SystemExit(f"ADR directory not found: {args.adr_dir}")
            adr_files = sorted(p for p in args.adr_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
            if not adr_files:
                raise SystemExit(f"No .wav files found in {args.adr_dir}")

            single_ref = args.ref.is_file()
            ref_by_stem: dict[str, Path] = {}
            if not single_ref:
                if not args.ref.is_dir():
                    raise SystemExit(f"Reference path not found: {args.ref}")
                ref_files = sorted(p for p in args.ref.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
                for rp in ref_files:
                    key = rp.stem.lower()
                    if key in ref_by_stem:
                        raise SystemExit(f"Duplicate reference stem '{rp.stem}' in {args.ref}")
                    ref_by_stem[key] = rp
                missing = [ap.name for ap in adr_files if ap.stem.lower() not in ref_by_stem]
                if missing:
                    raise SystemExit(f"Missing matching reference WAV(s) in {args.ref}: {', '.join(missing[:5])}")

            args.out_dir.mkdir(parents=True, exist_ok=True)
            cached_profiles: list[RoomProfile] | None = None
            if single_ref:
                ref_pre, sr_pre, _ = load_wav_with_meta(args.ref, target_sr=args.sr, preserve_channels=not args.mono)
                if ref_pre.ndim == 2:
                    cached_profiles = [estimate_room_profile(ref_pre[:, c], sr_pre) for c in range(ref_pre.shape[1])]
                else:
                    cached_profiles = [estimate_room_profile(ref_pre, sr_pre)]

            tone_tag = f"room_tone_{int(round(args.room_tone_sec))}s.wav"
            rows: list[dict] = []
            for idx, adr_p in enumerate(adr_files):
                ref_p = args.ref if single_ref else ref_by_stem[adr_p.stem.lower()]
                stem = adr_p.stem
                out_p = args.out_dir / f"{stem}_matched.wav"
                wet_p = (args.out_dir / f"{stem}_wet.wav") if args.wet else None
                ir_p = (args.out_dir / f"{stem}_ir.wav") if args.ir else None
                eq_p = (args.out_dir / f"{stem}_eq.json") if args.eq else None
                tone_p: Path | None = None
                if args.room_tone:
                    if single_ref:
                        tone_p = (args.out_dir / tone_tag) if idx == 0 else None
                    else:
                        tone_p = args.out_dir / f"{stem}_tone.wav"

                info = _run_pair(
                    ref_path=ref_p,
                    adr_path=adr_p,
                    out_path=out_p,
                    sr=args.sr,
                    bit_depth=args.bit_depth,
                    eq_strength=args.eq_strength,
                    reverb_strength=args.reverb_strength,
                    tone_strength=args.tone_strength,
                    rt60_scale=args.rt60_scale,
                    drr_offset_db=args.drr_offset_db,
                    room_tone_sec=args.room_tone_sec,
                    seed=args.seed + idx * 7,
                    deroom_strength=args.deroom,
                    deroom_auto=not args.force_deroom,
                    force_mono=args.mono,
                    ir_path=ir_p,
                    wet_path=wet_p,
                    room_tone_path=tone_p,
                    eq_path=eq_p,
                    cached_profiles=cached_profiles if single_ref else None,
                )
                row = {k: v for k, v in info.items() if k != "profiles"}
                rows.append(row)

            report_p = args.report or (args.out_dir / "batch_report.json")
            report_p.parent.mkdir(parents=True, exist_ok=True)
            report_p.write_text(json.dumps({"count": len(rows), "files": rows}, indent=2), encoding="utf-8")
            print(f"Batch matched {len(rows)} files -> {args.out_dir} (report: {report_p})")
            return 0
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
