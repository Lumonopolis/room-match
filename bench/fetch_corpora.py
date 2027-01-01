"""Reproducibly download primary-verified CC-BY-4.0 / MIT evaluation and demo corpora into bench/data_cache/.

Primary redistributable corpora (used for all shipped demos, showcase media, and primary open benchmarks):
  - Lumonopolis/openrir-ccby (CC-BY-4.0 / MIT, primary-verified real measured RIRs)
  - OpenSLR LibriSpeech test-clean (CC-BY-4.0)

Optional legacy research-evaluation-only corpora (--include-legacy-eval, NEVER redistributed):
  - MIT Acoustical Reverberation Scene Statistics Survey (no open redistribution license; local research eval only)
  - OpenAIR University of York subset (mixed per-object licenses: r1-nuclear-reactor-hall CC-BY-4.0,
    usina-del-arte-symphony-hall CC-BY-SA-3.0, terrys-typing-room & stairway-university-york unverified; local eval only)
"""

from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"

OPENRIR_BASE_URL = "https://huggingface.co/datasets/Lumonopolis/openrir-ccby/resolve/main/data"
OPENRIR_SPLITS = ("val", "test")

MIT_IR_URL = "https://mcdermottlab.mit.edu/Reverb/IRMAudio/Audio.zip"
OPENAIR_FILES = [
    (
        "openair_01_r1-nuclear-reactor-hall",
        "https://webfiles.york.ac.uk/OPENAIR/IRs/r1-nuclear-reactor-hall/mono/r1_omni.wav",
        "CC-BY-4.0 (OpenAIR York; verified)",
    ),
    (
        "openair_02_terrys-typing-room",
        "https://webfiles.york.ac.uk/OPENAIR/IRs/terrys-typing-room/mono/terrys_typing_omni.wav",
        "Unverified per-object license (OpenAIR York; local eval only, do not redistribute)",
    ),
    (
        "openair_03_usina-del-arte-symphony-",
        "https://webfiles.york.ac.uk/OPENAIR/IRs/usina-del-arte-symphony-hall/mono/ir_posic2-pb.wav",
        "CC-BY-SA-3.0 (OpenAIR York; local eval only, do not redistribute)",
    ),
    (
        "openair_04_stairway-university-york",
        "https://webfiles.york.ac.uk/OPENAIR/IRs/stairway-university-york/stereo/stairwell_ortf.wav",
        "Unverified per-object license (OpenAIR York; local eval only, do not redistribute)",
    ),
]


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "room-match-bench/0.6"})
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out:
        out.write(resp.read())


def fetch_openrir_ccby() -> None:
    """Download primary-verified CC-BY-4.0 / MIT Lumonopolis/openrir-ccby val/test Parquet splits."""
    out_dir = CACHE_DIR / "openrir_ccby"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for split in OPENRIR_SPLITS:
        fname = f"{split}-00000-of-00001.parquet"
        url = f"{OPENRIR_BASE_URL}/{fname}"
        _download(url, out_dir / fname)
        manifest.append(
            {
                "split": split,
                "file": fname,
                "source_url": url,
                "license": "CC-BY-4.0 / MIT (primary-verified Lumonopolis/openrir-ccby)",
            }
        )
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def fetch_mit_ir() -> None:
    """Local research-evaluation-only MIT IR Survey (no open redistribution license; never ship audio)."""
    mit_dir = CACHE_DIR / "mit_ir"
    if list(mit_dir.glob("**/h*.wav")):
        return
    zip_p = mit_dir / "Audio.zip"
    _download(MIT_IR_URL, zip_p)
    with zipfile.ZipFile(zip_p, "r") as zf:
        zf.extractall(mit_dir)
    zip_p.unlink(missing_ok=True)


def fetch_openair() -> None:
    """Local research-evaluation-only OpenAIR York subset (mixed/unverified per-object licenses; never ship audio)."""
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
    req = urllib.request.Request(url, headers={"User-Agent": "room-match-bench/0.6"})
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
    fetch_openrir_ccby()
    fetch_librispeech_clean()
    if "--include-legacy-eval" in sys.argv:
        fetch_mit_ir()
        fetch_openair()
    print(f"Corpora cached under {CACHE_DIR}")
