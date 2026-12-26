import type { ParametricEqBand } from "./dsp.js";

const BEXT_MIN_SIZE = 602;
const BEXT_TIME_REF_OFFSET = 338;

export interface WavMeta {
  sampleRate: number;
  channels: number;
  bitDepth: number;
  bextChunk: Uint8Array | null;
  timeReference: bigint | null;
}

export interface EncodeWavOptions {
  bextChunk?: Uint8Array | null;
}

export function parseBextTimeReference(bextChunk: Uint8Array | null | undefined): bigint | null {
  if (!bextChunk || bextChunk.byteLength < BEXT_TIME_REF_OFFSET + 8) return null;
  const view = new DataView(bextChunk.buffer, bextChunk.byteOffset, bextChunk.byteLength);
  return view.getBigUint64(BEXT_TIME_REF_OFFSET, true);
}

export function rescaleBextChunk(
  bextChunk: Uint8Array | null | undefined,
  origSr: number,
  targetSr: number
): Uint8Array | null {
  if (!bextChunk) return null;
  const copy = new Uint8Array(bextChunk);
  if (origSr === targetSr || origSr <= 0 || targetSr <= 0 || copy.byteLength < BEXT_TIME_REF_OFFSET + 8) {
    return copy;
  }
  const view = new DataView(copy.buffer, copy.byteOffset, copy.byteLength);
  const oldRef = view.getBigUint64(BEXT_TIME_REF_OFFSET, true);
  const maxU64 = 0xffffffffffffffffn;
  const origBig = BigInt(Math.round(origSr));
  const tgtBig = BigInt(Math.round(targetSr));
  const scaled = (oldRef * tgtBig + (origBig >> 1n)) / origBig;
  view.setBigUint64(BEXT_TIME_REF_OFFSET, scaled > maxU64 ? maxU64 : scaled, true);
  return copy;
}

export function makeBextChunk(
  timeReference: number | bigint = 0n,
  description = "",
  originator = "room-match"
): Uint8Array {
  const buf = new Uint8Array(BEXT_MIN_SIZE);
  const view = new DataView(buf.buffer);
  const writeAscii = (off: number, s: string, maxLen: number) => {
    const n = Math.min(s.length, maxLen);
    for (let i = 0; i < n; i++) buf[off + i] = s.charCodeAt(i) & 0x7f;
  };
  writeAscii(0, description, 256);
  writeAscii(256, originator, 32);
  const tr = typeof timeReference === "bigint" ? timeReference : BigInt(Math.max(0, Math.round(timeReference)));
  view.setBigUint64(BEXT_TIME_REF_OFFSET, tr < 0n ? 0n : tr, true);
  view.setUint16(BEXT_TIME_REF_OFFSET + 8, 1, true);
  return buf;
}

export function encodeWav(
  samples: Float64Array | Float32Array | Array<Float64Array | Float32Array>,
  sampleRate = 48000,
  bitDepth: 16 | 24 = 24,
  opts: EncodeWavOptions = {}
): Uint8Array {
  const chList: Array<Float64Array | Float32Array> = Array.isArray(samples) ? samples : [samples];
  const nChannels = chList.length;
  if (nChannels <= 0) throw new Error("Cannot encode empty channel list");
  const nFrames = chList[0].length;
  for (let c = 1; c < nChannels; c++) {
    if (chList[c].length !== nFrames) throw new Error("All channels must have identical length");
  }

  const bytesPerSample = bitDepth === 24 ? 3 : 2;
  const blockAlign = nChannels * bytesPerSample;
  const dataSize = nFrames * blockAlign;
  const dataPad = dataSize & 1;

  const bext = opts.bextChunk && opts.bextChunk.byteLength > 0 ? opts.bextChunk : null;
  const bextSize = bext ? bext.byteLength : 0;
  const bextPad = bextSize & 1;
  const bextBlock = bext ? 8 + bextSize + bextPad : 0;

  const totalSize = 12 + bextBlock + 24 + 8 + dataSize + dataPad;
  const buf = new ArrayBuffer(totalSize);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);

  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, totalSize - 8, true);
  writeStr(8, "WAVE");

  let off = 12;
  if (bext) {
    writeStr(off, "bext");
    view.setUint32(off + 4, bextSize, true);
    bytes.set(bext, off + 8);
    off += 8 + bextSize + bextPad;
  }

  writeStr(off, "fmt ");
  view.setUint32(off + 4, 16, true);
  view.setUint16(off + 8, 1, true);
  view.setUint16(off + 10, nChannels, true);
  view.setUint32(off + 12, Math.round(sampleRate), true);
  view.setUint32(off + 16, Math.round(sampleRate) * blockAlign, true);
  view.setUint16(off + 20, blockAlign, true);
  view.setUint16(off + 22, bitDepth, true);
  off += 24;

  writeStr(off, "data");
  view.setUint32(off + 4, dataSize, true);
  off += 8;

  if (bitDepth === 16) {
    for (let i = 0; i < nFrames; i++) {
      for (let c = 0; c < nChannels; c++) {
        const x = Math.max(-0.999999, Math.min(0.999999, chList[c][i]));
        view.setInt16(off, Math.round(x * 32767), true);
        off += 2;
      }
    }
  } else {
    for (let i = 0; i < nFrames; i++) {
      for (let c = 0; c < nChannels; c++) {
        const x = Math.max(-0.999999, Math.min(0.999999, chList[c][i]));
        let v = Math.round(x * 8388607);
        if (v < 0) v += 0x1000000;
        bytes[off] = v & 0xff;
        bytes[off + 1] = (v >> 8) & 0xff;
        bytes[off + 2] = (v >> 16) & 0xff;
        off += 3;
      }
    }
  }
  return bytes;
}

export function decodeWavWithMeta(bytes: Uint8Array): {
  channels: Float64Array[];
  samples: Float64Array;
  sampleRate: number;
  meta: WavMeta;
} {
  if (bytes.byteLength < 44) {
    throw new Error("Invalid WAV header");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (o: number) =>
    String.fromCharCode(view.getUint8(o), view.getUint8(o + 1), view.getUint8(o + 2), view.getUint8(o + 3));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") {
    throw new Error("Invalid WAV header");
  }
  let fmt = 0;
  let nChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let hasFmt = false;
  let dataOffset = -1;
  let dataSize = 0;
  let bextChunk: Uint8Array | null = null;

  let pos = 12;
  while (pos + 8 <= bytes.byteLength) {
    const id = tag(pos);
    const size = view.getUint32(pos + 4, true);
    const body = pos + 8;
    const chunkEnd = Math.min(bytes.byteLength, body + size);
    if (id === "fmt ") {
      if (size < 16 || body + 16 > bytes.byteLength) {
        throw new Error("Truncated WAV fmt chunk");
      }
      fmt = view.getUint16(body, true);
      nChannels = view.getUint16(body + 2, true);
      sampleRate = view.getUint32(body + 4, true);
      bitsPerSample = view.getUint16(body + 14, true);
      if (fmt === 0xfffe && size >= 40 && body + 26 <= bytes.byteLength) {
        fmt = view.getUint16(body + 24, true);
      }
      hasFmt = true;
    } else if (id === "bext") {
      bextChunk = bytes.slice(body, chunkEnd);
    } else if (id === "data") {
      dataOffset = body;
      dataSize = chunkEnd - body;
    }
    pos = body + size + (size & 1);
  }
  if (!hasFmt) throw new Error("WAV file missing fmt chunk");
  if (dataOffset < 0) throw new Error("WAV file missing data chunk");
  if (nChannels <= 0 || sampleRate <= 0 || bitsPerSample <= 0 || (bitsPerSample & 7) !== 0) {
    throw new Error(`Invalid WAV format header: ch=${nChannels} sr=${sampleRate} bits=${bitsPerSample}`);
  }
  if (fmt !== 1 && fmt !== 3) {
    throw new Error(`Unsupported WAV format fmt=${fmt} bits=${bitsPerSample}`);
  }

  const bps = bitsPerSample >> 3;
  const nFrames = Math.floor(dataSize / (bps * nChannels));
  const channels = Array.from({ length: nChannels }, () => new Float64Array(nFrames));
  const mono = new Float64Array(nFrames);
  let p = dataOffset;
  for (let i = 0; i < nFrames; i++) {
    let acc = 0;
    for (let c = 0; c < nChannels; c++) {
      let s = 0;
      if (fmt === 3 && bitsPerSample === 32) {
        s = view.getFloat32(p, true);
      } else if (fmt === 3 && bitsPerSample === 64) {
        s = view.getFloat64(p, true);
      } else if (fmt === 1 && bitsPerSample === 16) {
        s = view.getInt16(p, true) / 32768;
      } else if (fmt === 1 && bitsPerSample === 24) {
        let v = bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16);
        if (v >= 0x800000) v -= 0x1000000;
        s = v / 8388608;
      } else if (fmt === 1 && bitsPerSample === 32) {
        s = view.getInt32(p, true) / 2147483648;
      } else if (fmt === 1 && bitsPerSample === 8) {
        s = (bytes[p] - 128) / 128;
      } else {
        throw new Error(`Unsupported WAV format fmt=${fmt} bits=${bitsPerSample}`);
      }
      channels[c][i] = s;
      acc += s;
      p += bps;
    }
    mono[i] = acc / nChannels;
  }

  return {
    channels,
    samples: mono,
    sampleRate,
    meta: {
      sampleRate,
      channels: nChannels,
      bitDepth: bitsPerSample,
      bextChunk,
      timeReference: parseBextTimeReference(bextChunk),
    },
  };
}

export function decodeWav(bytes: Uint8Array): { samples: Float64Array; sampleRate: number } {
  const { samples, sampleRate } = decodeWavWithMeta(bytes);
  return { samples, sampleRate };
}

export function formatParametricEqJson(bands: ParametricEqBand[]): string {
  return JSON.stringify({ format: "room-match-eq-v1", bands }, null, 2);
}

export function formatParametricEqCsv(bands: ParametricEqBand[]): string {
  const lines = ["freq_hz,gain_db,q,type"];
  for (const b of bands) {
    lines.push(`${b.freqHz},${b.gainDb},${b.q},${b.type}`);
  }
  return lines.join("\n") + "\n";
}
