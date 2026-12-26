from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import wave
from argparse import ArgumentParser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "web" / "dist"
ASSETS_DIR = ROOT / "docs" / "assets"
CHROMIUM_BIN = os.environ.get("PLAYWRIGHT_CHROMIUM_PATH")

sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import _apply_mic_eq
from bench.render_showcase_demo import (
    SR,
    _fade,
    _load_ir,
    _load_speech,
    _make_location,
    _norm_clip,
    _xfade_concat,
)
from room_match.dsp import match_adr
from room_match.io import save_wav

FPS = 30
WIDTH = 1280
HEIGHT = 720

CLIP = {"x": 0, "y": 0, "width": WIDTH, "height": HEIGHT}


def build_scenes_and_audio(tmp_dir: Path) -> tuple[np.ndarray, dict]:
    """Keep the original mixes and record each crossfade center before editing the gaps."""
    anchors = {}

    def mix(key: str, parts: list[np.ndarray], ms: float) -> np.ndarray:
        audio = _fade(_norm_clip(_xfade_concat(parts, ms)))
        first, insert = parts[0].size, parts[1].size
        overlap = round(ms * SR / 1000)
        anchors[key] = [0, (first - .5 * overlap) / SR, (first + insert - 1.5 * overlap) / SR, audio.size / SR]
        return audio

    def shorten(key: str, audio: np.ndarray) -> np.ndarray:
        excerpt = audio[:round((anchors[key][2] + .6) * SR)].copy()
        n = round(.12 * SR)
        excerpt[-n:] *= .5 + .5 * np.cos(np.linspace(0, np.pi, n))
        return excerpt

    sp1 = _load_speech("7176-92135-0020.wav")
    s1_0, s1_1, s1_2, s1_e = int(0.14 * SR), int(2.84 * SR), int(4.65 * SR), min(sp1.size, int(7.05 * SR))
    sp1_full = np.concatenate([sp1[s1_0:s1_e], np.zeros(int(0.35 * SR))])
    i1, i2 = s1_1 - s1_0, s1_2 - s1_0
    h1 = _load_ir("openair/openair_04_stairway-university-york.wav")
    loc1 = _make_location(sp1_full, h1, "boom_shotgun", "room_air", 26.0, seed=101)
    loc1_pre, loc1_post = loc1[:i1], loc1[i2:]
    ref1 = np.concatenate([loc1_pre, loc1_post])
    h1_boxy = _load_ir("mit_ir/Audio/h007_Bathroom_Small_41txts.wav")
    dry1 = _make_location(sp1_full[i1:i2], h1_boxy, "bright_condenser", "hvac_office", 26.0, seed=199)
    dry1 *= float(np.sqrt(np.mean(loc1_pre ** 2))) / (float(np.sqrt(np.mean(dry1 ** 2))) + 1e-12)
    res1 = match_adr(ref1, dry1, sr=SR, room_tone_duration_s=5.0, seed=1337, deroom_strength=1.0, deroom_auto=True)
    raw1 = mix("c1_raw", [loc1_pre, dry1, loc1_post], 25.0)
    mat1 = mix("c1_mat", [loc1_pre, res1.matched_audio, loc1_post], 28.0)
    save_wav(tmp_dir / "adr_ref.wav", _fade(ref1, 10.0), sample_rate=SR, bit_depth=16)
    save_wav(tmp_dir / "adr_adr.wav", _fade(dry1, 10.0), sample_rate=SR, bit_depth=16)

    sp2 = _load_speech("4507-16021-0033.wav")
    boom2 = np.concatenate([sp2[int(0.38 * SR) : int(2.74 * SR)], np.zeros(int(0.35 * SR))])
    lav2 = np.concatenate([sp2[int(2.74 * SR) : int(5.15 * SR)], np.zeros(int(0.28 * SR))])
    h2 = _load_ir("mit_ir/Audio/h028_Classroom_8txts.wav")
    loc2 = _make_location(boom2, h2, "boom_shotgun", "hvac_office", 23.0, seed=205)
    dry2 = _apply_mic_eq(lav2, SR, "lav_chest")
    dry2 *= float(np.sqrt(np.mean(loc2 ** 2))) / (float(np.sqrt(np.mean(dry2 ** 2))) + 1e-12)
    res2 = match_adr(loc2, dry2, sr=SR, room_tone_duration_s=5.0, seed=1338)
    pause_n = int(0.55 * SR)
    raw2 = mix("c2_raw", [loc2, np.zeros(pause_n), dry2], 24.0)
    mat2 = mix("c2_mat", [loc2, res2.room_tone_bed[:pause_n], res2.matched_audio], 30.0)
    save_wav(tmp_dir / "boom_lav_ref.wav", _fade(loc2, 10.0), sample_rate=SR, bit_depth=16)
    save_wav(tmp_dir / "boom_lav_adr.wav", _fade(dry2, 10.0), sample_rate=SR, bit_depth=16)

    sp3 = _load_speech("7729-102255-0002.wav")
    s3_0, s3_1, s3_2, s3_e = int(0.32 * SR), int(2.63 * SR), int(4.76 * SR), int(7.88 * SR)
    sp3_full = np.concatenate([sp3[s3_0:s3_e], np.zeros(int(0.25 * SR))])
    j1, j2 = s3_1 - s3_0, s3_2 - s3_0
    h3 = _load_ir("mit_ir/Audio/h082_HomeFoyer_2txts.wav")
    loc3 = _make_location(sp3_full, h3, "warm_dynamic", "hvac_office", 25.0, seed=303)
    loc3_pre, loc3_post = loc3[:j1], loc3[j2:]
    ref3 = np.concatenate([loc3_pre, loc3_post])
    dry3 = _apply_mic_eq(sp3_full[j1:j2], SR, "bright_condenser")
    dry3 *= float(np.sqrt(np.mean(loc3_pre ** 2))) / (float(np.sqrt(np.mean(dry3 ** 2))) + 1e-12)
    res3 = match_adr(ref3, dry3, sr=SR, room_tone_duration_s=5.0, seed=1339)
    raw3 = mix("c3_raw", [loc3_pre, dry3, loc3_post], 25.0)
    mat3 = mix("c3_mat", [loc3_pre, res3.matched_audio, loc3_post], 28.0)
    save_wav(tmp_dir / "doc_ref.wav", _fade(ref3, 10.0), sample_rate=SR, bit_depth=16)
    save_wav(tmp_dir / "doc_adr.wav", _fade(dry3, 10.0), sample_rate=SR, bit_depth=16)

    def gap(seconds: float) -> np.ndarray:
        return np.zeros(round(seconds * SR))

    blocks = [
        ("intro", gap(1.6)),
        ("c1_lead", gap(1.2)),
        ("c1_raw", shorten("c1_raw", raw1)),
        ("c1_mid", gap(.5)),
        ("c1_mat", mat1),
        ("c2_lead", gap(1.2)),
        ("c2_raw", raw2),
        ("c2_mid", gap(.5)),
        ("c2_mat", mat2),
        ("c3_lead", gap(1.2)),
        ("c3_raw", shorten("c3_raw", raw3)),
        ("c3_mid", gap(.5)),
        ("c3_mat", mat3),
        ("tail", gap(1)),
    ]
    full = np.clip(np.concatenate([b for _, b in blocks]), -0.96, 0.96)
    marks: dict[str, tuple[float, float]] = {}
    cur = 0
    for name, seg in blocks:
        marks[name] = (cur / SR, (cur + seg.size) / SR)
        cur += seg.size

    return full, {"duration_s": cur / SR, "marks": marks, "anchors": anchors}


def capture(url: str, work: Path, meta: dict, output) -> list[int]:
    camera = Path(__file__).with_name("showcase_camera.js").read_text(encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=CHROMIUM_BIN, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": WIDTH, "height": 900})
        errors, downloads = [], []
        page.on("download", downloads.append)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("requestfailed", lambda req: errors.append(f"{req.url}: {req.failure}"))
        wavs = {wav.name: wav for wav in work.glob("*_*.wav")}
        page.route("**/scenes/*.wav", lambda route: route.fulfill(
            path=wavs[route.request.url.rsplit("/", 1)[-1]], content_type="audio/wav"
        ))
        page.clock.install(time=1700000000)
        page.clock.pause_at(1700000001)
        page.goto(url + "?headless=1")
        page.evaluate("document.fonts.ready")
        plan = page.evaluate(camera, dict(meta, fps=FPS))
        frames = plan["review"]
        preview = sorted(set(frames + plan["actions"]))
        png = None
        now = 0
        for index in range(round(meta["duration_s"] * FPS)) if output else preview:
            tick = round(1000 * index / FPS)
            if tick > now:
                page.clock.run_for(tick - now)
            now = tick
            changed = page.evaluate("i => captureFrame(i)", index)
            if errors:
                raise RuntimeError(f"Capture failed at frame {index}: {errors}")
            if output or index in frames:
                if changed or png is None or not output:
                    png = page.screenshot(type="png", clip=CLIP)
                if index == frames[-1]:
                    (work / "room-match-poster.png").write_bytes(png)
                if output:
                    output.write(png)
                else:
                    (work / f"{index}.png").write_bytes(png)
        if len(downloads) != 1 or downloads[0].suggested_filename != "room-match-doc-48k24b.wav":
            raise RuntimeError("Expected one matched WAV export")
        with wave.open(str(downloads[0].path()), "rb") as wav:
            if (wav.getframerate(), wav.getsampwidth()) != (SR, 3) or not wav.getnframes():
                raise RuntimeError("Invalid 48 kHz 24-bit export")
        browser.close()
    return frames


def review(work: Path, frames: list[int], dest: Path, video: Path | None):
    from PIL import Image, ImageDraw, ImageFont

    dest.mkdir(parents=True, exist_ok=True)
    if video:
        select = "+".join(f"eq(n,{i})" for i in frames)
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select='{select}'",
            "-fps_mode", "passthrough", "-start_number", "0", str(work / "shot-%d.png"),
        ], check=True)
    font = ImageFont.load_default(size=16)
    for name, shots, cols, width in [
        ("shots", range(1, 26), 5, 390),
        ("pairs", [6, 9, 14, 16, 20, 23], 2, 800),
        ("drawings", [3, 4, 8, 10, 17, 24], 2, 720),
    ]:
        height = round(width * HEIGHT / WIDTH)
        rows = math.ceil(len(shots) / cols)
        sheet = Image.new("RGB", (cols * (width + 4), rows * (height + 30)), "#1B1A17")
        draw = ImageDraw.Draw(sheet)
        for j, n in enumerate(shots):
            index = frames[n - 1]
            path = work / (f"shot-{n - 1}.png" if video else f"{index}.png")
            x, y = (j % cols) * (width + 4), (j // cols) * (height + 30)
            with Image.open(path) as image:
                sheet.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y))
            label = f"Shot {n:02}    |    {index / FPS:05.2f} s    |    Frame {index}"
            draw.text((x + 4, y + height + 5), label, font=font, fill="#EFE8DA")
        sheet.save(dest / f"{name}.jpg", quality=95, subsampling=0)


def main() -> None:
    parser = ArgumentParser(description="Film the room-match Studio using the original ADR mixes.")
    parser.add_argument("--review-dir", type=Path, help="Save timed shot sheets and splice comparisons (requires Pillow)")
    parser.add_argument("--preview", action="store_true", help="Review frames only, without encoding or replacing assets")
    args = parser.parse_args()
    if args.preview and not args.review_dir:
        parser.error("--preview requires --review-dir")
    assert (DIST_DIR / "index.html").exists(), f"Build room-match web first: {DIST_DIR}"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    serve = partial(SimpleHTTPRequestHandler, directory=str(DIST_DIR))
    with tempfile.TemporaryDirectory(dir=ASSETS_DIR) as tmp, ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
        work = Path(tmp)
        audio, meta = build_scenes_and_audio(work)
        wav = work / "showcase.wav"
        poster = work / "room-match-poster.png"
        video = work / "room-match-showcase.mp4"
        save_wav(wav, audio, sample_rate=SR, bit_depth=24)
        url = f"http://127.0.0.1:{server.server_port}/"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            if args.preview:
                frames = capture(url, work, meta, None)
            else:
                with subprocess.Popen([
                    "ffmpeg", "-v", "error", "-f", "image2pipe", "-vcodec", "png", "-framerate", str(FPS),
                    "-i", "-", "-i", str(wav), "-c:v", "libx264", "-profile:v", "main", "-level:v", "4.0",
                    "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium", "-c:a", "aac", "-b:a", "224k",
                    "-ar", str(SR), "-ac", "1", "-movflags", "+faststart", str(video),
                ], stdin=subprocess.PIPE) as encoder:
                    frames = capture(url, work, meta, encoder.stdin)
                    encoder.stdin.close()
                    if encoder.wait(timeout=120):
                        raise RuntimeError(f"FFmpeg exited with status {encoder.returncode}")
        finally:
            server.shutdown()
        if args.review_dir:
            review(work, frames, args.review_dir, None if args.preview else video)
        if not args.preview:
            video.replace(ASSETS_DIR / video.name)
            poster.replace(ASSETS_DIR / poster.name)
    print(json.dumps(dict(meta, review_frames=frames), indent=2))


if __name__ == "__main__":
    main()
