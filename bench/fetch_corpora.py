"""Reproducibly download commercially permissive real-room IR and speech corpora into bench/data_cache/."""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"

MIT_IR_URL = "https://mcdermottlab.mit.edu/Reverb/IRMAudio/Audio.zip"
OPENAIR_FILES = [
    (
        "openair_01_r1-nuclear-reactor-hall",
        "https://webfiles.york.ac.uk/OPENAIR/IRs/r1-nuclear-reactor-hall/mono/r1_omni.wav",
        "CC-BY-4.0 (OpenAIR York)",
    ),
    (
        "openair_02_terrys-typing-room",
        "https://webfiles.york.ac.uk/OPENAIR/IRs/terrys-typing-room/mono/terrys_typing_omni.wav",
        "CC-BY-4.0 (OpenAIR York)",
    ),
    (
        "openair_03_usina-del-arte-symphony-",
        "https://webfiles.york.ac.uk/OPENAIR/IRs/usina-del-arte-symphony-hall/mono/ir_posic2-pb.wav",
        "CC-BY-4.0 (OpenAIR York)",
    ),
    (
        "openair_04_stairway-university-york",
        "https://webfiles.york.ac.uk/OPENAIR/IRs/stairway-university-york/stereo/stairwell_ortf.wav",
        "CC-BY-4.0 (OpenAIR York)",
    ),
]


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "room-match-bench/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp, dst.open("wb") as out:
        out.write(resp.read())


def fetch_mit_ir() -> None:
    mit_dir = CACHE_DIR / "mit_ir"
    if list(mit_dir.glob("**/h*.wav")):
        return
    zip_p = mit_dir / "Audio.zip"
    _download(MIT_IR_URL, zip_p)
    with zipfile.ZipFile(zip_p, "r") as zf:
        zf.extractall(mit_dir)
    zip_p.unlink(missing_ok=True)


def fetch_openair() -> None:
    oa_dir = CACHE_DIR / "openair"
    oa_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for item_id, url, lic in OPENAIR_FILES:
        fname = f"{item_id}.wav"
        _download(url, oa_dir / fname)
        manifest.append({"id": item_id, "file": fname, "source_url": url, "license": lic})
    (oa_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def fetch_librispeech_clean(limit_rows: int = 120) -> None:
    sp_dir = CACHE_DIR / "librispeech_clean"
    man_p = sp_dir / "MANIFEST.json"
    if man_p.exists() and list(sp_dir.glob("*.wav")):
        return
    sp_dir.mkdir(parents=True, exist_ok=True)
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset=openslr%2Flibrispeech_asr&config=clean&split=test&offset=0&length={min(limit_rows, 100)}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "room-match-bench/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        rows = json.loads(resp.read().decode("utf-8"))["rows"]

    by_spk: dict[str, list[dict]] = {}
    for item in rows:
        r = item["row"]
        spk = str(r["speaker_id"])
        by_spk.setdefault(spk, []).append(r)

    manifest = []
    for spk, items in sorted(by_spk.items()):
        if len(items) < 2:
            continue
        for r in items[:2]:
            uid = r["id"]
            audio_url = r["audio"][0]["src"]
            fname = f"{uid}.wav"
            _download(audio_url, sp_dir / fname)
            manifest.append(
                {
                    "id": uid,
                    "speaker_id": spk,
                    "chapter_id": r["chapter_id"],
                    "text": r["text"],
                    "file": fname,
                    "license": "CC-BY-4.0",
                    "source": "openslr/librispeech_asr (test-clean)",
                }
            )
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    fetch_mit_ir()
    fetch_openair()
    fetch_librispeech_clean()
    print(f"Corpora cached under {CACHE_DIR}")
