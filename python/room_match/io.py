from __future__ import annotations

import csv
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

BEXT_MIN_SIZE = 602
BEXT_TIME_REF_OFFSET = 338


@dataclass
class WavMeta:
    sample_rate: int
    channels: int
    bit_depth: int
    bext_chunk: bytes | None = None
    time_reference: int | None = None


def parse_bext_time_reference(bext_chunk: bytes | None) -> int | None:
    """Extract 64-bit BWF TimeReference (samples since midnight) from EBU Tech 3285 bext payload."""
    if bext_chunk is None or len(bext_chunk) < BEXT_TIME_REF_OFFSET + 8:
        return None
    return int(struct.unpack_from("<Q", bext_chunk, BEXT_TIME_REF_OFFSET)[0])


def rescale_bext_chunk(bext_chunk: bytes | None, orig_sr: int, target_sr: int) -> bytes | None:
    """Preserve all BWF bext metadata while rescaling 64-bit TimeReference exactly with uint64 clamping."""
    if bext_chunk is None:
        return None
    if orig_sr == target_sr or orig_sr <= 0 or target_sr <= 0 or len(bext_chunk) < BEXT_TIME_REF_OFFSET + 8:
        return bytes(bext_chunk)
    buf = bytearray(bext_chunk)
    old_ref = int(struct.unpack_from("<Q", buf, BEXT_TIME_REF_OFFSET)[0])
    max_u64 = (1 << 64) - 1
    new_ref = (old_ref * int(target_sr) + (int(orig_sr) // 2)) // int(orig_sr)
    struct.pack_into("<Q", buf, BEXT_TIME_REF_OFFSET, min(max_u64, max(0, new_ref)))
    return bytes(buf)


def make_bext_chunk(
    time_reference: int = 0,
    description: str = "",
    originator: str = "room-match",
    origination_date: str = "",
    origination_time: str = "",
) -> bytes:
    """Build a valid EBU Tech 3285 v1 BWF bext chunk (602 bytes) with exact TimeReference."""
    buf = bytearray(BEXT_MIN_SIZE)
    desc_b = description.encode("ascii", errors="ignore")[:256]
    orig_b = originator.encode("ascii", errors="ignore")[:32]
    date_b = origination_date.encode("ascii", errors="ignore")[:10]
    time_b = origination_time.encode("ascii", errors="ignore")[:8]
    buf[0 : len(desc_b)] = desc_b
    buf[256 : 256 + len(orig_b)] = orig_b
    buf[320 : 320 + len(date_b)] = date_b
    buf[330 : 330 + len(time_b)] = time_b
    struct.pack_into("<QH", buf, BEXT_TIME_REF_OFFSET, max(0, int(time_reference)), 1)
    return bytes(buf)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if orig_sr == target_sr or arr.size == 0:
        return arr.copy()
    g = math.gcd(int(orig_sr), int(target_sr))
    up, down = int(target_sr) // g, int(orig_sr) // g
    if arr.ndim == 1:
        return resample_poly(arr, up, down).astype(np.float64)
    return np.column_stack([resample_poly(arr[:, c], up, down) for c in range(arr.shape[1])]).astype(np.float64)


def load_wav_with_meta(
    path: str | Path,
    target_sr: int | None = None,
    preserve_channels: bool = False,
) -> tuple[np.ndarray, int, WavMeta]:
    """Load mono/multichannel PCM (8/16/24/32-bit int), IEEE float32/64, or WAVE_FORMAT_EXTENSIBLE WAV + BWF bext."""
    raw_bytes = Path(path).read_bytes()
    if len(raw_bytes) < 44 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        raise ValueError(f"Invalid WAV file: {path}")

    fmt_code = 1
    n_channels = 1
    sr = 48000
    bits = 16
    has_fmt = False
    data_chunk = b""
    bext_chunk: bytes | None = None
    pos = 12
    while pos + 8 <= len(raw_bytes):
        cid = raw_bytes[pos : pos + 4]
        csize = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
        body = pos + 8
        chunk_end = min(len(raw_bytes), body + csize)
        if cid == b"fmt ":
            if csize < 16 or body + 16 > len(raw_bytes):
                raise ValueError(f"Truncated WAV fmt chunk: {path}")
            fmt_code, n_channels, sr = struct.unpack_from("<HHI", raw_bytes, body)
            bits = struct.unpack_from("<H", raw_bytes, body + 14)[0]
            if fmt_code == 0xFFFE and csize >= 40 and body + 26 <= len(raw_bytes):
                fmt_code = struct.unpack_from("<H", raw_bytes, body + 24)[0]
            has_fmt = True
        elif cid == b"bext":
            bext_chunk = raw_bytes[body:chunk_end]
        elif cid == b"data":
            data_chunk = raw_bytes[body:chunk_end]
        pos = body + csize + (csize & 1)

    if not has_fmt:
        raise ValueError(f"WAV file missing fmt chunk: {path}")
    if not data_chunk:
        raise ValueError(f"WAV file missing data chunk: {path}")
    if n_channels <= 0 or sr <= 0:
        raise ValueError(f"Invalid WAV header channels={n_channels} sr={sr}: {path}")

    if fmt_code == 3 and bits == 32:
        n_samp = len(data_chunk) // 4
        arr = np.frombuffer(data_chunk[: n_samp * 4], dtype="<f4").astype(np.float64)
    elif fmt_code == 3 and bits == 64:
        n_samp = len(data_chunk) // 8
        arr = np.frombuffer(data_chunk[: n_samp * 8], dtype="<f8").copy()
    elif fmt_code == 1 and bits == 8:
        arr = (np.frombuffer(data_chunk, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif fmt_code == 1 and bits == 16:
        n_samp = len(data_chunk) // 2
        arr = np.frombuffer(data_chunk[: n_samp * 2], dtype="<i2").astype(np.float64) / 32768.0
    elif fmt_code == 1 and bits == 24:
        n_samp = len(data_chunk) // 3
        b = np.frombuffer(data_chunk[: n_samp * 3], dtype=np.uint8).reshape(n_samp, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float64) / 8388608.0
    elif fmt_code == 1 and bits == 32:
        n_samp = len(data_chunk) // 4
        arr = np.frombuffer(data_chunk[: n_samp * 4], dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV format fmt={fmt_code} bits={bits}")

    if n_channels > 1:
        n_frames = arr.size // n_channels
        mat = arr[: n_frames * n_channels].reshape(n_frames, n_channels)
        arr = mat.copy() if preserve_channels else mat.mean(axis=1)

    orig_sr = sr
    if target_sr is not None and sr != target_sr and arr.size > 0:
        arr = resample_audio(arr, sr, target_sr)
        bext_chunk = rescale_bext_chunk(bext_chunk, orig_sr, target_sr)
        sr = target_sr

    out_channels = arr.shape[1] if arr.ndim == 2 else 1
    meta = WavMeta(
        sample_rate=sr,
        channels=out_channels,
        bit_depth=bits,
        bext_chunk=bext_chunk,
        time_reference=parse_bext_time_reference(bext_chunk),
    )
    return arr, sr, meta


def load_wav(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load mono/stereo WAV to 1D float64 mono array + sample rate."""
    arr, sr, _ = load_wav_with_meta(path, target_sr=target_sr, preserve_channels=False)
    return arr, sr


def _wav_chunk(cid: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if (len(payload) & 1) else b""
    return cid + struct.pack("<I", len(payload)) + payload + pad


def save_wav(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 48000,
    bit_depth: int = 24,
    bext_chunk: bytes | None = None,
) -> Path:
    """Save mono (N,) or multichannel interleaved (N, C) float64 audio to 16-bit or 24-bit PCM WAV (+ optional BWF bext)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        n_channels = 1
        flat = arr
    elif arr.ndim == 2:
        n_channels = arr.shape[1]
        flat = arr.reshape(-1)
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    x = np.clip(flat, -0.999999, 0.999999)
    if bit_depth == 16:
        pcm = np.round(x * 32767.0).astype("<i2").tobytes()
        sw = 2
    elif bit_depth == 24:
        vals = np.round(x * 8388607.0).astype(np.int32)
        vals = np.where(vals < 0, vals + 0x1000000, vals)
        raw = np.empty((vals.size, 3), dtype=np.uint8)
        raw[:, 0] = vals & 0xFF
        raw[:, 1] = (vals >> 8) & 0xFF
        raw[:, 2] = (vals >> 16) & 0xFF
        pcm = raw.tobytes()
        sw = 3
    else:
        raise ValueError(f"Unsupported bit_depth={bit_depth}; expected 16 or 24")

    sr_i = int(sample_rate)
    block_align = n_channels * sw
    byte_rate = sr_i * block_align
    fmt_payload = struct.pack("<HHIIHH", 1, n_channels, sr_i, byte_rate, block_align, bit_depth)

    body = bytearray()
    if bext_chunk is not None and len(bext_chunk) > 0:
        body += _wav_chunk(b"bext", bytes(bext_chunk))
    body += _wav_chunk(b"fmt ", fmt_payload)
    body += _wav_chunk(b"data", pcm)

    riff = b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + bytes(body)
    out.write_bytes(riff)
    return out


def export_parametric_eq_json(bands: list[dict[str, float]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"format": "room-match-eq-v1", "bands": bands}, indent=2))
    return out


def export_parametric_eq_csv(bands: list[dict[str, float]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["freq_hz", "gain_db", "q", "type"])
        w.writeheader()
        for b in bands:
            w.writerow(b)
    return out
