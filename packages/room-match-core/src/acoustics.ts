import { getHann, irfft, rfft, rfftInto } from "./fft.js";

export const OCTAVE_BANDS: readonly number[] = [125, 250, 500, 1000, 2000, 4000, 8000];
export const THIRD_OCTAVE_BANDS: readonly number[] = [
  63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
  630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000,
  5000, 6300, 8000, 10000, 12500, 16000,
];

export interface EarlyTap {
  delayMs: number;
  gain: number;
}

export interface RoomProfile {
  sampleRate: number;
  rt60Bands: Record<number, number>;
  rt60SpeechMean: number;
  drrDb: number;
  c50Db: number;
  earlyToLateDb: number;
  ambientRms: number;
  ambientRmsDb: number;
  speechRms: number;
  ambientSnrDb: number;
  ltasFreqs: Float64Array;
  ltasDb: Float64Array;
  ambientFreqs: Float64Array;
  ambientPsd: Float64Array;
  nDecaySegments: number;
  cues: Record<string, number>;
  earlyHom16k?: Float64Array | null;
  earlyTaps?: EarlyTap[];
  modalFreqs?: Float64Array | null;
  modalDb?: Float64Array | null;
  ambientModDb?: [number, number, number];
  refActiveS?: number;
}

export function percentile(arr: ArrayLike<number>, q: number): number {
  const n = arr.length;
  if (n === 0) return 0;
  const s = new Float64Array(n);
  for (let i = 0; i < n; i++) s[i] = arr[i];
  s.sort();
  const idx = (q / 100) * (n - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(n - 1, lo + 1);
  const f = idx - lo;
  return s[lo] * (1 - f) + s[hi] * f;
}

export function median(arr: ArrayLike<number>): number {
  return percentile(arr, 50);
}

export function interp1d(
  xTarget: Float64Array,
  xp: Float64Array,
  fp: Float64Array,
  left?: number,
  right?: number
): Float64Array {
  const out = new Float64Array(xTarget.length);
  const m = xp.length;
  const lVal = left ?? fp[0];
  const rVal = right ?? fp[m - 1];
  for (let i = 0; i < xTarget.length; i++) {
    const x = xTarget[i];
    if (x <= xp[0]) {
      out[i] = lVal;
    } else if (x >= xp[m - 1]) {
      out[i] = rVal;
    } else {
      let lo = 0;
      let hi = m - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (xp[mid] <= x) lo = mid;
        else hi = mid;
      }
      const t = (x - xp[lo]) / Math.max(xp[hi] - xp[lo], 1e-18);
      out[i] = fp[lo] * (1 - t) + fp[hi] * t;
    }
  }
  return out;
}

export function rfftFreqs(nFft: number, sr: number): Float64Array {
  const bins = (nFft >> 1) + 1;
  const f = new Float64Array(bins);
  const scale = sr / nFft;
  for (let k = 0; k < bins; k++) f[k] = k * scale;
  return f;
}

export interface StftComplexResult {
  re: Float64Array; // flat [nFrames * nBins]
  im: Float64Array;
  nFrames: number;
  nBins: number;
}

export function sanitizeAudio(audio: Float64Array | Float32Array): Float64Array {
  const n = audio.length;
  let dirty = false;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(audio[i])) {
      dirty = true;
      break;
    }
  }
  if (!dirty && audio instanceof Float64Array) return audio;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = audio[i];
    out[i] = Number.isFinite(v) ? v : 0;
  }
  return out;
}

export function stftComplex(audio: Float64Array, nFft: number, hop: number): StftComplexResult {
  const clean = sanitizeAudio(audio);
  const x = clean.length < nFft ? padEnd(clean, nFft) : clean;
  const nFrames = 1 + Math.floor((x.length - nFft) / hop);
  const nBins = (nFft >> 1) + 1;
  const m = nFft >> 1;
  const win = getHann(nFft);
  const reOut = new Float64Array(nFrames * nBins);
  const imOut = new Float64Array(nFrames * nBins);
  const frameBuf = new Float64Array(nFft);
  const zRe = new Float64Array(m);
  const zIm = new Float64Array(m);
  const reRow = new Float64Array(nBins);
  const imRow = new Float64Array(nBins);

  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    for (let i = 0; i < nFft; i++) frameBuf[i] = x[start + i] * win[i];
    rfftInto(frameBuf, nFft, nFft, zRe, zIm, reRow, imRow);
    const row = f * nBins;
    reOut.set(reRow, row);
    imOut.set(imRow, row);
  }
  return { re: reOut, im: imOut, nFrames, nBins };
}

export function stftPower(audio: Float64Array, nFft: number, hop: number): { power: Float64Array; nFrames: number; nBins: number } {
  const clean = sanitizeAudio(audio);
  const x = clean.length < nFft ? padEnd(clean, nFft) : clean;
  const nFrames = 1 + Math.floor((x.length - nFft) / hop);
  const nBins = (nFft >> 1) + 1;
  const m = nFft >> 1;
  const win = getHann(nFft);
  let winNorm = 0;
  for (let i = 0; i < nFft; i++) winNorm += win[i] * win[i];
  const invNorm = 1 / Math.max(winNorm, 1e-12);
  const power = new Float64Array(nFrames * nBins);
  const frameBuf = new Float64Array(nFft);
  const zRe = new Float64Array(m);
  const zIm = new Float64Array(m);
  const reRow = new Float64Array(nBins);
  const imRow = new Float64Array(nBins);

  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    for (let i = 0; i < nFft; i++) frameBuf[i] = x[start + i] * win[i];
    rfftInto(frameBuf, nFft, nFft, zRe, zIm, reRow, imRow);
    const row = f * nBins;
    for (let k = 0; k < nBins; k++) {
      const rr = reRow[k];
      const ii = imRow[k];
      power[row + k] = (rr * rr + ii * ii) * invNorm;
    }
  }
  return { power, nFrames, nBins };
}

function padEnd(x: Float64Array, targetLen: number): Float64Array {
  const out = new Float64Array(targetLen);
  out.set(x);
  return out;
}

function nonTransientMask(
  power: Float64Array,
  nFrames: number,
  nBins: number,
  freqs: Float64Array,
  frameDb: Float64Array
): Uint8Array {
  const p90 = percentile(frameDb, 90);
  const fHi = Math.min(7000.0, freqs[nBins - 1] * 0.95);
  const bm: number[] = [];
  for (let k = 0; k < nBins; k++) if (freqs[k] >= 300.0 && freqs[k] <= fHi) bm.push(k);
  const keep = new Uint8Array(nFrames);
  let keepCnt = 0;
  const invB = bm.length > 0 ? 1 / bm.length : 0;
  for (let f = 0; f < nFrames; f++) {
    let isClap = frameDb[f] > p90 + 14.0;
    if (!isClap && bm.length > 0 && frameDb[f] > p90 + 6.0) {
      const row = f * nBins;
      let logSum = 0;
      let linSum = 0;
      for (let i = 0; i < bm.length; i++) {
        const v = power[row + bm[i]] + 1e-18;
        logSum += Math.log(v);
        linSum += v;
      }
      const sfm = Math.exp(logSum * invB) / (linSum * invB);
      if (sfm > 0.06) isClap = true;
    }
    if (!isClap) {
      keep[f] = 1;
      keepCnt++;
    }
  }
  if (keepCnt < 8) keep.fill(1);
  return keep;
}

function percentileMasked(arr: Float64Array, mask: Uint8Array, q: number): number {
  const vals: number[] = [];
  for (let i = 0; i < arr.length; i++) if (mask[i]) vals.push(arr[i]);
  return vals.length > 0 ? percentile(vals, q) : percentile(arr, q);
}

export function activeSpeechRms(audio: Float64Array, sr: number, ambientRms = 0): number {
  const frameLen = Math.max(64, Math.round(0.02 * sr));
  const nF = Math.floor(audio.length / frameLen);
  if (nF < 2) {
    let s = 0;
    for (let i = 0; i < audio.length; i++) s += audio[i] * audio[i];
    const meanP = s / Math.max(audio.length, 1);
    return Math.sqrt(Math.max(meanP - ambientRms * ambientRms, 1e-12));
  }
  const fPow = new Float64Array(nF);
  for (let f = 0; f < nF; f++) {
    const start = f * frameLen;
    let s = 0;
    for (let i = 0; i < frameLen; i++) {
      const v = audio[start + i];
      s += v * v;
    }
    fPow[f] = s / frameLen;
  }
  const p95 = percentile(fPow, 95);
  const hiCap = Math.max(p95 * 16.0, 1e-18);
  const thresh = Math.max(p95 * Math.pow(10, -18 / 10), ambientRms * ambientRms * 4);
  let sumAct = 0;
  let cntAct = 0;
  let sumAll = 0;
  for (let f = 0; f < nF; f++) {
    sumAll += fPow[f];
    if (fPow[f] >= thresh && fPow[f] <= hiCap) {
      sumAct += fPow[f];
      cntAct++;
    }
  }
  const meanP = cntAct > 0 ? sumAct / cntAct : sumAll / nF;
  return Math.sqrt(Math.max(meanP - ambientRms * ambientRms, meanP * 0.1, 1e-12));
}

export function estimateAmbientAndSpeech(audio: Float64Array, sr: number): {
  ambientPsd: Float64Array;
  freqs: Float64Array;
  ambientRms: number;
  speechMask: Uint8Array;
  speechRms: number;
  stft: { power: Float64Array; nFrames: number; nBins: number };
} {
  if (audio.length < Math.floor(0.4 * sr)) {
    throw new Error("Reference audio must be at least 0.4 s long");
  }
  const nFft = sr <= 24000 ? 1024 : 2048;
  const hop = nFft >> 2;
  const stft = stftPower(audio, nFft, hop);
  const { power, nFrames, nBins } = stft;
  const freqs = rfftFreqs(nFft, sr);
  const frameDb = new Float64Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    let s = 1e-18;
    const row = f * nBins;
    for (let k = 0; k < nBins; k++) s += power[row + k];
    frameDb[f] = 10 * Math.log10(s);
  }
  const p10 = percentile(frameDb, 10);
  const keepNt = nonTransientMask(power, nFrames, nBins, freqs, frameDb);
  const p95 = percentileMasked(frameDb, keepNt, 95);
  const speechThresh = Math.max(p10 + 7.5, p95 - 18.0);
  const speechMask = new Uint8Array(nFrames);
  for (let f = 0; f < nFrames; f++) speechMask[f] = frameDb[f] >= speechThresh && keepNt[f] ? 1 : 0;

  const order = Array.from({ length: nFrames }, (_, i) => i).sort((a, b) => frameDb[a] - frameDb[b]);
  const kLow = Math.max(3, Math.round(0.06 * nFrames));
  const psdQ6 = new Float64Array(nBins);
  for (let idx = 0; idx < kLow; idx++) {
    const row = order[idx] * nBins;
    for (let k = 0; k < nBins; k++) psdQ6[k] += power[row + k];
  }
  const invK = 1 / kLow;
  for (let k = 0; k < nBins; k++) psdQ6[k] *= invK;

  const ambientPsd = new Float64Array(nBins);
  if (nFrames >= 5) {
    const colSm = new Float64Array(nFrames);
    const invBias = 1 / 0.4141;
    for (let k = 0; k < nBins; k++) {
      for (let f = 0; f < nFrames; f++) {
        const f0 = f >= 2 ? f - 2 : 0;
        const f1 = f >= 1 ? f - 1 : 0;
        const f3 = f + 1 < nFrames ? f + 1 : nFrames - 1;
        const f4 = f + 2 < nFrames ? f + 2 : nFrames - 1;
        colSm[f] =
          0.1 * power[f0 * nBins + k] +
          0.2 * power[f1 * nBins + k] +
          0.4 * power[f * nBins + k] +
          0.2 * power[f3 * nBins + k] +
          0.1 * power[f4 * nBins + k];
      }
      const psdMs = percentile(colSm, 15.0) * invBias;
      ambientPsd[k] = psdQ6[k] < psdMs ? psdQ6[k] : psdMs;
    }
  } else {
    ambientPsd.set(psdQ6);
  }

  let ambVar = 0;
  for (let k = 0; k < nBins; k++) {
    const w = k === 0 || (nFft % 2 === 0 && k === nBins - 1) ? 1 : 2;
    ambVar += w * ambientPsd[k];
  }
  ambVar /= nFft;
  const ambientRms = Math.sqrt(Math.max(ambVar, 1e-14));
  const speechRms = activeSpeechRms(audio, sr, ambientRms);
  return { ambientPsd, freqs, ambientRms, speechMask, speechRms, stft };
}

export function computeThirdOctaveLtasWithDur(
  audio: Float64Array,
  sr: number,
  ambientPsd?: Float64Array,
  speechMask?: Uint8Array,
  precomputedStft?: { power: Float64Array; nFrames: number; nBins: number }
): { freqs: Float64Array; bandDb: Float64Array; activeS: number } {
  const nFft = sr <= 24000 ? 1024 : 2048;
  const hop = nFft >> 2;
  const { power, nFrames, nBins } = precomputedStft ?? stftPower(audio, nFft, hop);
  const freqs = rfftFreqs(nFft, sr);

  let mask = speechMask;
  if (!mask || mask.length !== nFrames) {
    const feDb = new Float64Array(nFrames);
    for (let f = 0; f < nFrames; f++) {
      let s = 1e-18;
      const row = f * nBins;
      for (let k = 0; k < nBins; k++) s += power[row + k];
      feDb[f] = 10 * Math.log10(s);
    }
    const keepL = nonTransientMask(power, nFrames, nBins, freqs, feDb);
    const th = percentileMasked(feDb, keepL, 95) - 18.0;
    mask = new Uint8Array(nFrames);
    for (let f = 0; f < nFrames; f++) mask[f] = feDb[f] >= th && keepL[f] ? 1 : 0;
  }

  const activeFrames: number[] = [];
  for (let f = 0; f < nFrames; f++) if (mask[f]) activeFrames.push(f);
  if (activeFrames.length === 0) {
    for (let f = 0; f < nFrames; f++) activeFrames.push(f);
  }
  const activeS = (activeFrames.length * hop) / sr;

  const fac = Math.pow(2, 1 / 6);
  const validFcs: number[] = [];
  for (const fc of THIRD_OCTAVE_BANDS) {
    if (fc * fac < sr * 0.47) validFcs.push(fc);
  }
  const bandDb = new Float64Array(validFcs.length);
  const hasAmb = ambientPsd && ambientPsd.length === nBins;
  const bandFrameDb = new Float64Array(activeFrames.length);
  const halfStart = activeFrames.length >> 1;
  const hiEnd = Math.max(halfStart + 1, Math.round(0.92 * activeFrames.length));
  const topCount = hiEnd - halfStart;

  for (let i = 0; i < validFcs.length; i++) {
    const fc = validFcs[i];
    const lo = fc / fac;
    const hi = fc * fac;
    const bins: number[] = [];
    for (let k = 0; k < nBins; k++) {
      if (freqs[k] >= lo && freqs[k] <= hi) bins.push(k);
    }
    if (bins.length === 0) {
      let bestK = 0;
      let bestD = Infinity;
      for (let k = 0; k < nBins; k++) {
        const d = Math.abs(freqs[k] - fc);
        if (d < bestD) {
          bestD = d;
          bestK = k;
        }
      }
      bins.push(bestK);
    }
    const invB = 1 / bins.length;
    for (let a = 0; a < activeFrames.length; a++) {
      const row = activeFrames[a] * nBins;
      let bp = 0;
      for (let bi = 0; bi < bins.length; bi++) {
        const k = bins[bi];
        let v = power[row + k];
        if (hasAmb) v = Math.max(v - 0.85 * ambientPsd![k], 0.05 * v + 1e-18);
        bp += v;
      }
      bp *= invB;
      bandFrameDb[a] = 10 * Math.log10(Math.max(bp, 1e-18));
    }
    bandFrameDb.sort();
    let dbSum = 0;
    for (let a = halfStart; a < hiEnd; a++) dbSum += bandFrameDb[a];
    bandDb[i] = dbSum / Math.max(topCount, 1);
  }

  return { freqs: Float64Array.from(validFcs), bandDb, activeS };
}

export function computeThirdOctaveLtas(
  audio: Float64Array,
  sr: number,
  ambientPsd?: Float64Array,
  speechMask?: Uint8Array,
  precomputedStft?: { power: Float64Array; nFrames: number; nBins: number }
): { freqs: Float64Array; bandDb: Float64Array } {
  const { freqs, bandDb } = computeThirdOctaveLtasWithDur(audio, sr, ambientPsd, speechMask, precomputedStft);
  return { freqs, bandDb };
}

function fitSubbandPostOffsetRt60(bandPower: Float64Array, noiseFloor: number, hopS: number): { rts: number[]; wts: number[] } {
  const n = bandPower.length;
  if (n < 24) return { rts: [], wts: [] };
  const kern = [0.1, 0.2, 0.4, 0.2, 0.1];
  const eDb = new Float64Array(n);
  const pDb = new Float64Array(n);
  const nDb = 10 * Math.log10(noiseFloor + 1e-18);

  for (let i = 0; i < n; i++) {
    let e = 0;
    for (let k = -2; k <= 2; k++) {
      const idx = Math.max(0, Math.min(n - 1, i + k));
      e += bandPower[idx] * kern[k + 2];
    }
    eDb[i] = 10 * Math.log10(e + 1e-18);
    pDb[i] = 10 * Math.log10(Math.max(e - 1.0 * noiseFloor, 0.02 * e + 1e-18));
  }

  const pkTh = Math.max(nDb + 13.0, percentile(eDb, 96) - 18.0);
  const skipFrames = Math.max(4, Math.round(0.032 / hopS));
  const rts: number[] = [];
  const wts: number[] = [];

  let i = 3;
  while (i < n - 16) {
    let locMax = -Infinity;
    for (let u = i - 3; u <= i + 3; u++) if (eDb[u] > locMax) locMax = eDb[u];
    if (eDb[i] >= pkTh && eDb[i] >= locMax - 0.1) {
      let j = i + 1;
      let mn = pDb[i];
      while (j < n) {
        if (eDb[j] < nDb + 6.5) break;
        if (pDb[j] < mn) {
          mn = pDb[j];
        } else if (pDb[j] > mn + 2.4) {
          while (j > i + 1 && pDb[j - 1] > mn + 0.5) j--;
          break;
        }
        if ((j - i) * hopS > 1.8) break;
        j++;
      }

      let s0 = i + skipFrames;
      while (s0 < j - 6 && pDb[s0] > pDb[i] - 5.0) s0++;

      const len = j - s0;
      if (len >= 7 && pDb[s0] - pDb[j - 1] >= 4.5) {
        const tMean = ((len - 1) * hopS) / 2;
        let yMean = 0;
        for (let k = s0; k < j; k++) yMean += pDb[k];
        yMean /= len;
        let num = 0;
        let denom = 0;
        let ssTot = 0;
        for (let k = 0; k < len; k++) {
          const dt = k * hopS - tMean;
          const dy = pDb[s0 + k] - yMean;
          num += dt * dy;
          denom += dt * dt;
          ssTot += dy * dy;
        }
        if (denom > 1e-10) {
          const sl = num / denom;
          if (sl < -12.0) {
            let ssRes = 0;
            for (let k = 0; k < len; k++) {
              const dt = k * hopS - tMean;
              const err = pDb[s0 + k] - (yMean + sl * dt);
              ssRes += err * err;
            }
            const r2 = 1 - ssRes / (ssTot + 1e-8);
            if (r2 > 0.66) {
              const rtV = Math.max(0.08, Math.min(2.8, -60.0 / sl));
              const durS = len * hopS;
              rts.push(rtV);
              wts.push(Math.pow(durS, 1.6) * r2 * (pDb[s0] - pDb[j - 1]));
            }
          }
        }
      }
      i = Math.max(i + 5, j);
    } else {
      i++;
    }
  }
  return { rts, wts };
}

function weightedQuantile(values: number[], weights: number[], q: number): number {
  const idx = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
  let tot = 0;
  for (const w of weights) tot += w;
  tot = Math.max(tot, 1e-12);
  let cum = 0;
  for (const k of idx) {
    cum += weights[k] / tot;
    if (cum >= q) return values[k];
  }
  return values[idx[idx.length - 1]];
}

/** Anti-aliased windowed-sinc resampler to 16 kHz for SR-invariant WPE & fine-ripple cues. */
export function resampleLinearSinc(x: Float64Array, origSr: number, targetSr: number): Float64Array {
  if (origSr === targetSr || x.length === 0) return x.slice();
  const ratio = targetSr / origSr;
  const outLen = Math.max(1, Math.round(x.length * ratio));
  const out = new Float64Array(outLen);
  const cutoff = Math.min(1.0, ratio) * 0.94;
  const halfK = ratio < 1 ? Math.min(64, Math.ceil(8 / ratio)) : 8;
  const invRatio = origSr / targetSr;

  // Fast exact integer decimation path (e.g., 48000 -> 16000): precompute kernel once!
  if (origSr > targetSr && origSr % targetSr === 0) {
    const step = origSr / targetSr;
    const kLen = 2 * halfK + 1;
    const kernel = new Float64Array(kLen);
    for (let m = -halfK; m <= halfK; m++) {
      const u = Math.PI * cutoff * m;
      const sinc = m === 0 ? 1 : Math.sin(u) / u;
      const win = 0.54 + 0.46 * Math.cos((Math.PI * m) / (halfK + 1));
      kernel[m + halfK] = sinc * win;
    }
    let fullWSum = 0;
    for (let k = 0; k < kLen; k++) fullWSum += kernel[k];
    const invFull = 1 / Math.max(fullWSum, 1e-12);
    const n = x.length;
    for (let i = 0; i < outLen; i++) {
      const center = i * step;
      if (center >= halfK && center + halfK < n) {
        let acc = 0;
        const base = center - halfK;
        for (let k = 0; k < kLen; k++) acc += x[base + k] * kernel[k];
        out[i] = acc * invFull;
      } else {
        let acc = 0;
        let wSum = 0;
        const j0 = Math.max(0, center - halfK);
        const j1 = Math.min(n - 1, center + halfK);
        for (let j = j0; j <= j1; j++) {
          const w = kernel[j - center + halfK];
          acc += x[j] * w;
          wSum += w;
        }
        out[i] = wSum > 1e-12 ? acc / wSum : 0;
      }
    }
    return out;
  }

  for (let i = 0; i < outLen; i++) {
    const center = i * invRatio;
    const cInt = Math.floor(center);
    let acc = 0;
    let wSum = 0;
    const j0 = Math.max(0, cInt - halfK);
    const j1 = Math.min(x.length - 1, cInt + halfK);
    for (let j = j0; j <= j1; j++) {
      const d = center - j;
      const u = Math.PI * cutoff * d;
      const sinc = Math.abs(u) < 1e-8 ? 1 : Math.sin(u) / u;
      const win = 0.54 + 0.46 * Math.cos((Math.PI * d) / (halfK + 1));
      const w = sinc * win;
      acc += x[j] * w;
      wSum += w;
    }
    out[i] = wSum > 1e-12 ? acc / wSum : 0;
  }
  return out;
}

let _cholCap = 0;
let _cholLRe = new Float64Array(0);
let _cholLIm = new Float64Array(0);
let _cholYRe = new Float64Array(0);
let _cholYIm = new Float64Array(0);

/** Solve Hermitian positive-definite system R * g = b (size m x m, stored flat in re/im) via Cholesky. */
export function solveHermitianCholesky(
  rRe: Float64Array,
  rIm: Float64Array,
  bRe: Float64Array,
  bIm: Float64Array,
  m: number,
  outRe: Float64Array,
  outIm: Float64Array
): void {
  if (m > _cholCap) {
    _cholCap = m;
    _cholLRe = new Float64Array(m * m);
    _cholLIm = new Float64Array(m * m);
    _cholYRe = new Float64Array(m);
    _cholYIm = new Float64Array(m);
  }
  const lRe = _cholLRe;
  const lIm = _cholLIm;
  const yRe = _cholYRe;
  const yIm = _cholYIm;

  for (let i = 0; i < m; i++) {
    const rowI = i * m;
    for (let j = 0; j <= i; j++) {
      const rowJ = j * m;
      let sRe = rRe[rowI + j];
      let sIm = rIm[rowI + j];
      for (let k = 0; k < j; k++) {
        const aRe = lRe[rowI + k];
        const aIm = lIm[rowI + k];
        const cRe = lRe[rowJ + k];
        const cIm = -lIm[rowJ + k]; // conj(L[j,k])
        sRe -= aRe * cRe - aIm * cIm;
        sIm -= aRe * cIm + aIm * cRe;
      }
      if (i === j) {
        lRe[rowI + i] = Math.sqrt(Math.max(sRe, 1e-18));
        lIm[rowI + i] = 0;
      } else {
        const invDiag = 1 / lRe[rowJ + j];
        lRe[rowI + j] = sRe * invDiag;
        lIm[rowI + j] = sIm * invDiag;
      }
    }
  }

  // Forward solve L * y = b
  for (let i = 0; i < m; i++) {
    const rowI = i * m;
    let sRe = bRe[i];
    let sIm = bIm[i];
    for (let k = 0; k < i; k++) {
      const aRe = lRe[rowI + k];
      const aIm = lIm[rowI + k];
      sRe -= aRe * yRe[k] - aIm * yIm[k];
      sIm -= aRe * yIm[k] + aIm * yRe[k];
    }
    const invDiag = 1 / lRe[rowI + i];
    yRe[i] = sRe * invDiag;
    yIm[i] = sIm * invDiag;
  }

  // Backward solve L^H * g = y
  for (let i = m - 1; i >= 0; i--) {
    let sRe = yRe[i];
    let sIm = yIm[i];
    for (let k = i + 1; k < m; k++) {
      const idx = k * m + i;
      const aRe = lRe[idx];
      const aIm = -lIm[idx]; // conj(L[k,i])
      sRe -= aRe * outRe[k] - aIm * outIm[k];
      sIm -= aRe * outIm[k] + aIm * outRe[k];
    }
    const invDiag = 1 / lRe[i * m + i];
    outRe[i] = sRe * invDiag;
    outIm[i] = sIm * invDiag;
  }
}

export function nakataniWpeFeatures(
  x16: Float64Array,
  sr16: number,
  delayMs = 48.0,
  spanMs = 192.0,
  iters = 3,
  precomputedY?: StftComplexResult
): { wpeDb: number; rtWpe: number } {
  const nFft = 512;
  const hop = 128;
  const hopMs = (1000 * hop) / sr16;
  const delay = Math.max(2, Math.round(delayMs / hopMs));
  const taps = Math.max(8, Math.min(24, Math.round(spanMs / hopMs)));

  const Y = precomputedY ?? stftComplex(x16, nFft, hop);
  const nF = Y.nFrames;
  const nBins = Y.nBins;
  const startT = delay + taps;
  if (nF <= startT + 16) return { wpeDb: 18.0, rtWpe: 0.65 };

  const freqs = rfftFreqs(nFft, sr16);
  const P = new Float64Array(nF * nBins);
  const fe = new Float64Array(nF);
  for (let f = 0; f < nF; f++) {
    let s = 0;
    const row = f * nBins;
    for (let k = 0; k < nBins; k++) {
      const p = Y.re[row + k] * Y.re[row + k] + Y.im[row + k] * Y.im[row + k];
      P[row + k] = p;
      s += p;
    }
    fe[f] = s;
  }

  const order = Array.from({ length: nF }, (_, i) => i).sort((a, b) => fe[a] - fe[b]);
  const kLow = Math.max(2, Math.round(0.02 * nF));
  const ambP = new Float64Array(nBins);
  for (let i = 0; i < kLow; i++) {
    const row = order[i] * nBins;
    for (let k = 0; k < nBins; k++) ambP[k] += P[row + k];
  }
  for (let k = 0; k < nBins; k++) ambP[k] /= kLow;

  const feDb = new Float64Array(nF);
  for (let f = 0; f < nF; f++) feDb[f] = 10 * Math.log10(fe[f] + 1e-18);
  let ambSum = 1e-18;
  for (let k = 0; k < nBins; k++) ambSum += ambP[k];
  const nDb = 10 * Math.log10(ambSum);
  const keepW = nonTransientMask(P, nF, nBins, freqs, feDb);
  const actTh = Math.max(percentileMasked(feDb, keepW, 95) - 16.0, nDb + 5.0);

  const nT = nF - startT;
  const actIdx: number[] = [];
  for (let t = 0; t < nT; t++) {
    if (feDb[startT + t] >= actTh && keepW[startT + t]) actIdx.push(t);
  }
  const nAct = actIdx.length;
  if (nAct < 8) return { wpeDb: 18.0, rtWpe: 0.65 };

  let exTot = 0;
  let erTot = 0;
  const tapE = new Float64Array(taps);

  // Reusable per-bin contiguous buffers (zero inner allocations, sequential cache-hot dot products!)
  const yRe = new Float64Array(nF);
  const yIm = new Float64Array(nF);
  const ytReArr = new Float64Array(nAct);
  const ytImArr = new Float64Array(nAct);
  const ylRe = new Float64Array(taps * nAct);
  const ylIm = new Float64Array(taps * nAct);
  const awRe = new Float64Array(nAct);
  const awIm = new Float64Array(nAct);
  const invLam = new Float64Array(nAct);
  const rRe = new Float64Array(taps * taps);
  const rIm = new Float64Array(taps * taps);
  const bRe = new Float64Array(taps);
  const bIm = new Float64Array(taps);
  const gRe = new Float64Array(taps);
  const gIm = new Float64Array(taps);
  const rhRe = new Float64Array(nAct);
  const rhIm = new Float64Array(nAct);

  for (let fi = 0; fi < nBins; fi++) {
    if (freqs[fi] < 250 || freqs[fi] > 4000) continue;
    let meanActP = 0;
    for (let a = 0; a < nAct; a++) meanActP += P[(startT + actIdx[a]) * nBins + fi];
    meanActP /= nAct;
    if (meanActP < ambP[fi] * 3.0) continue;

    for (let f = 0; f < nF; f++) {
      yRe[f] = Y.re[f * nBins + fi];
      yIm[f] = Y.im[f * nBins + fi];
    }

    const lamFloorInit = ambP[fi] * 1.5 + 1e-12;
    const lamFloorIter = ambP[fi] * 1.2 + 1e-12;
    for (let a = 0; a < nAct; a++) {
      const fIdx = startT + actIdx[a];
      const yr = yRe[fIdx];
      const yi = yIm[fIdx];
      ytReArr[a] = yr;
      ytImArr[a] = yi;
      invLam[a] = 1 / Math.max(yr * yr + yi * yi, lamFloorInit);
    }
    for (let l = 0; l < taps; l++) {
      const base = l * nAct;
      const shift = startT - delay - l;
      for (let a = 0; a < nAct; a++) {
        const idx = shift + actIdx[a];
        ylRe[base + a] = yRe[idx];
        ylIm[base + a] = yIm[idx];
      }
    }

    for (let it = 0; it < iters; it++) {
      for (let l1 = 0; l1 < taps; l1++) {
        const base1 = l1 * nAct;
        let br = 0;
        let bi = 0;
        for (let a = 0; a < nAct; a++) {
          const invL = invLam[a];
          const ar = ylRe[base1 + a] * invL;
          const ai = -ylIm[base1 + a] * invL; // conj(Yl[l1, a]) / lam[a]
          awRe[a] = ar;
          awIm[a] = ai;
          const yr = ytReArr[a];
          const yi = ytImArr[a];
          br += ar * yr - ai * yi;
          bi += ar * yi + ai * yr;
        }
        bRe[l1] = br;
        bIm[l1] = bi;

        const row = l1 * taps;
        // Diagonal (real only)
        let diag = 0;
        for (let a = 0; a < nAct; a++) {
          const yr = ylRe[base1 + a];
          const yi = ylIm[base1 + a];
          diag += (yr * yr + yi * yi) * invLam[a];
        }
        rRe[row + l1] = diag;
        rIm[row + l1] = 0;

        let l2 = l1 + 1;
        for (; l2 + 3 < taps; l2 += 4) {
          const b0 = l2 * nAct;
          const b1 = b0 + nAct;
          const b2 = b1 + nAct;
          const b3 = b2 + nAct;
          let sr0 = 0, si0 = 0, sr1 = 0, si1 = 0, sr2 = 0, si2 = 0, sr3 = 0, si3 = 0;
          for (let a = 0; a < nAct; a++) {
            const ar = awRe[a], ai = awIm[a];
            const c0r = ylRe[b0 + a], c0i = ylIm[b0 + a];
            const c1r = ylRe[b1 + a], c1i = ylIm[b1 + a];
            const c2r = ylRe[b2 + a], c2i = ylIm[b2 + a];
            const c3r = ylRe[b3 + a], c3i = ylIm[b3 + a];
            sr0 += ar * c0r - ai * c0i; si0 += ar * c0i + ai * c0r;
            sr1 += ar * c1r - ai * c1i; si1 += ar * c1i + ai * c1r;
            sr2 += ar * c2r - ai * c2i; si2 += ar * c2i + ai * c2r;
            sr3 += ar * c3r - ai * c3i; si3 += ar * c3i + ai * c3r;
          }
          rRe[l2 * taps + l1] = sr0; rIm[l2 * taps + l1] = -si0;
          rRe[(l2 + 1) * taps + l1] = sr1; rIm[(l2 + 1) * taps + l1] = -si1;
          rRe[(l2 + 2) * taps + l1] = sr2; rIm[(l2 + 2) * taps + l1] = -si2;
          rRe[(l2 + 3) * taps + l1] = sr3; rIm[(l2 + 3) * taps + l1] = -si3;
        }
        for (; l2 < taps; l2++) {
          const base2 = l2 * nAct;
          let sr = 0, si = 0;
          for (let a = 0; a < nAct; a++) {
            const ar = awRe[a], ai = awIm[a];
            const cr = ylRe[base2 + a], ci = ylIm[base2 + a];
            sr += ar * cr - ai * ci;
            si += ar * ci + ai * cr;
          }
          rRe[l2 * taps + l1] = sr;
          rIm[l2 * taps + l1] = -si;
        }
      }

      // Add diagonal regularization
      let tr = 0;
      for (let l = 0; l < taps; l++) tr += rRe[l * taps + l];
      const reg = 0.04 * (tr / taps) + 1e-12;
      for (let l = 0; l < taps; l++) rRe[l * taps + l] += reg;

      solveHermitianCholesky(rRe, rIm, bRe, bIm, taps, gRe, gIm);

      rhRe.fill(0);
      rhIm.fill(0);
      for (let l = 0; l < taps; l++) {
        const base = l * nAct;
        const gr = gRe[l];
        const gi = gIm[l];
        for (let a = 0; a < nAct; a++) {
          const yr = ylRe[base + a];
          const yi = ylIm[base + a];
          rhRe[a] += yr * gr - yi * gi;
          rhIm[a] += yr * gi + yi * gr;
        }
      }
      for (let a = 0; a < nAct; a++) {
        const xr = ytReArr[a] - rhRe[a];
        const xi = ytImArr[a] - rhIm[a];
        invLam[a] = 1 / Math.max(xr * xr + xi * xi, lamFloorIter);
      }
    }

    let px = 0;
    let prRaw = 0;
    for (let a = 0; a < nAct; a++) {
      const xr = ytReArr[a] - rhRe[a];
      const xi = ytImArr[a] - rhIm[a];
      px += Math.max(xr * xr + xi * xi - ambP[fi], 0);
      prRaw += rhRe[a] * rhRe[a] + rhIm[a] * rhIm[a];
    }
    const noiseBias = Math.min(0.45 * prRaw, ambP[fi] * taps * 0.8 + (taps / nAct) * px * 0.12);
    exTot += px;
    erTot += Math.max(0, prRaw - noiseBias);

    for (let l = 0; l < taps; l++) {
      const base = l * nAct;
      const g2 = gRe[l] * gRe[l] + gIm[l] * gIm[l];
      let acc = 0;
      for (let a = 0; a < nAct; a++) {
        const yr = ylRe[base + a];
        const yi = ylIm[base + a];
        acc += (yr * yr + yi * yi) * g2;
      }
      tapE[l] += acc;
    }
  }

  const wpeDb = 10 * Math.log10((exTot + 1e-12) / (erTot + 1e-12));
  const nFit = Math.min(14, taps);
  const hopS = hop / sr16;
  const tMean = ((nFit - 1) * hopS) / 2;
  let yMean = 0;
  const tapDb = new Float64Array(nFit);
  for (let l = 0; l < nFit; l++) {
    tapDb[l] = 10 * Math.log10(tapE[l] + 1e-18);
    yMean += tapDb[l];
  }
  yMean /= nFit;
  let num = 0;
  let den = 0;
  for (let l = 0; l < nFit; l++) {
    const dt = l * hopS - tMean;
    num += dt * (tapDb[l] - yMean);
    den += dt * dt;
  }
  const slope = den > 1e-12 ? num / den : -60;
  const rtWpe = Math.max(0.1, Math.min(4.0, -60.0 / Math.min(slope, -12.0)));
  return { wpeDb, rtWpe };
}

export function mtfAndMlDecay(
  x16: Float64Array,
  sr16: number,
  fallbackRt: number,
  precomputedY?: StftComplexResult
): { envCv: number; logStd: number; rtMl64: number; rtMl120: number; rtMl224: number } {
  const nFft = 512;
  const hop = 128;
  let P: Float64Array;
  let nF: number;
  let nBins: number;
  if (precomputedY) {
    nF = precomputedY.nFrames;
    nBins = precomputedY.nBins;
    const win = getHann(nFft);
    let winNorm = 0;
    for (let i = 0; i < nFft; i++) winNorm += win[i] * win[i];
    const invNorm = 1 / Math.max(winNorm, 1e-12);
    P = new Float64Array(nF * nBins);
    for (let i = 0; i < P.length; i++) {
      P[i] = (precomputedY.re[i] * precomputedY.re[i] + precomputedY.im[i] * precomputedY.im[i]) * invNorm;
    }
  } else {
    const st = stftPower(x16, nFft, hop);
    P = st.power;
    nF = st.nFrames;
    nBins = st.nBins;
  }
  const freqs = rfftFreqs(nFft, sr16);
  const fe = new Float64Array(nF);
  const feDb = new Float64Array(nF);
  for (let f = 0; f < nF; f++) {
    let s = 1e-18;
    const row = f * nBins;
    for (let k = 0; k < nBins; k++) s += P[row + k];
    fe[f] = s;
    feDb[f] = 10 * Math.log10(s);
  }
  const keepM = nonTransientMask(P, nF, nBins, freqs, feDb);
  const p95 = percentileMasked(feDb, keepM, 95);
  const actTh20 = p95 - 20.0;
  const actFrames20: number[] = [];
  for (let f = 0; f < nF; f++) if (feDb[f] >= actTh20 && keepM[f]) actFrames20.push(f);
  const useAct20 = actFrames20.length > 16;

  const th = p95 - 28.0;
  let i0 = -1;
  let i1 = -1;
  let nzCnt = 0;
  for (let f = 0; f < nF; f++) {
    if (feDb[f] >= th && keepM[f]) {
      if (i0 < 0) i0 = f;
      i1 = f + 1;
      nzCnt++;
    }
  }
  if (nzCnt <= 16) {
    i0 = 0;
    i1 = nF;
  }
  const nS = i1 - i0;

  const order = Array.from({ length: nF }, (_, i) => i).sort((a, b) => fe[a] - fe[b]);
  const k2 = Math.max(2, Math.round(0.02 * nF));
  const ambP = new Float64Array(nBins);
  for (let i = 0; i < k2; i++) {
    const row = order[i] * nBins;
    for (let k = 0; k < nBins; k++) ambP[k] += P[row + k];
  }
  for (let k = 0; k < nBins; k++) ambP[k] /= k2;

  const envCvs: number[] = [];
  const logStds: number[] = [];
  const ml64: number[] = [];
  const ml120: number[] = [];
  const ml224: number[] = [];
  const kern = [0.2, 0.3, 0.3, 0.2];
  const bands: [number, number][] = [
    [250, 600],
    [600, 1300],
    [1300, 2600],
    [2600, 4200],
  ];

  for (const [fl, fh] of bands) {
    const bins: number[] = [];
    for (let k = 0; k < nBins; k++) if (freqs[k] >= fl && freqs[k] <= fh) bins.push(k);
    if (bins.length === 0) continue;

    let iAmb = 0;
    for (const k of bins) iAmb += ambP[k];

    // Pause-invariant active log-envelope std with partial noise-floor subtraction
    const nLs = useAct20 ? actFrames20.length : nF;
    const lsVals = new Float64Array(nLs);
    let lsMean = 0;
    for (let idx = 0; idx < nLs; idx++) {
      const f = useAct20 ? actFrames20[idx] : idx;
      let s = 0;
      const row = f * nBins;
      for (const k of bins) s += P[row + k];
      const sClean = Math.max(s - 0.5 * iAmb, 0.2 * s + 1e-18);
      const v = 10 * Math.log10(sClean);
      lsVals[idx] = v;
      lsMean += v;
    }
    lsMean /= Math.max(nLs, 1);
    let lsVar = 0;
    for (let idx = 0; idx < nLs; idx++) {
      const d = lsVals[idx] - lsMean;
      lsVar += d * d;
    }
    logStds.push(Math.sqrt(lsVar / Math.max(nLs, 1)));

    if (nS < 40) continue;
    const iB = new Float64Array(nS);
    let meanI = 0;
    for (let t = 0; t < nS; t++) {
      let s = 0;
      const row = (i0 + t) * nBins;
      for (const k of bins) s += P[row + k];
      iB[t] = s;
      meanI += s;
    }
    meanI = meanI / nS + 1e-18;
    if (meanI < iAmb * 3.0) continue;

    let varSum = 0;
    const invM = 1 / meanI;
    for (let t = 0; t < nS; t++) {
      const d = iB[t] * invM - 1.0;
      varSum += d * d;
    }
    envCvs.push(Math.sqrt(varSum / nS));

    const iDbRaw = new Float64Array(nS);
    const iDb = new Float64Array(nS);
    for (let t = 0; t < nS; t++) {
      let sm = 0;
      for (let m = 0; m < 4; m++) {
        const idx = Math.max(0, Math.min(nS - 1, t + m - 2));
        sm += iB[idx] * kern[3 - m];
      }
      iDbRaw[t] = 10 * Math.log10(sm + 1e-18);
      iDb[t] = 10 * Math.log10(Math.max(sm - 0.9 * iAmb, 0.02 * sm + 1e-18));
    }
    const nBDb = 10 * Math.log10(iAmb + 1e-18);
    const pkB = percentile(iDbRaw, 92);

    const configs: [number, number, number[]][] = [
      [8, 2, ml64],
      [15, 3, ml120],
      [28, 4, ml224],
    ];
    for (const [stepF, subS, outList] of configs) {
      if (nS <= stepF + 4) continue;
      const durS = (stepF * hop) / sr16;
      const rts: number[] = [];
      const nDiff = nS - stepF;
      for (let t = 0; t < nDiff; t++) {
        const d = iDb[t + stepF] - iDb[t];
        if (iDbRaw[t] < pkB - 22.0 || iDbRaw[t + stepF] < nBDb + 4.5 || d >= -2.0) continue;
        let mono = true;
        for (let k = 0; k < stepF; k += subS) {
          const kEnd = Math.min(stepF, k + subS);
          if (iDb[t + kEnd] - iDb[t + k] >= 1.8) {
            mono = false;
            break;
          }
        }
        if (mono) {
          const sl = d / durS;
          rts.push(Math.max(0.1, Math.min(4.5, -60.0 / Math.min(sl, -8.0))));
        }
      }
      if (rts.length >= 3) outList.push(percentile(rts, 80));
    }
  }

  const envCv = envCvs.length > 0 ? envCvs.reduce((a, b) => a + b, 0) / envCvs.length : 1.5;
  const logStd = logStds.length > 0 ? logStds.reduce((a, b) => a + b, 0) / logStds.length : 6.0;
  const rtMl120 = ml120.length > 0 ? median(ml120) : fallbackRt;
  const rtMl64 = ml64.length > 0 ? median(ml64) : rtMl120;
  const rtMl224 = ml224.length > 0 ? median(ml224) : rtMl120;
  return { envCv, logStd, rtMl64, rtMl120, rtMl224 };
}

function cepstrumAndRipple4096(x16: Float64Array, sr16: number): {
  c4_14Db: number;
  c14Db: number;
  c32Db: number;
  c64Db: number;
  ripHiDb: number;
  ripUDb: number;
  earlyHom16k: Float64Array;
  earlyTaps: EarlyTap[];
  modalFreqs: Float64Array;
  modalDb: Float64Array;
} {
  const nFft = 4096;
  const hop = 1024;
  const { power: P, nFrames: nF, nBins } = stftPower(x16, nFft, hop);
  const freqs = rfftFreqs(nFft, sr16);
  const fe = new Float64Array(nF);
  const feDb = new Float64Array(nF);
  for (let f = 0; f < nF; f++) {
    let s = 0;
    const row = f * nBins;
    for (let k = 0; k < nBins; k++) s += P[row + k];
    fe[f] = s;
    feDb[f] = 10 * Math.log10(s + 1e-18);
  }
  const order = Array.from({ length: nF }, (_, i) => i).sort((a, b) => fe[a] - fe[b]);
  const k4 = Math.max(2, Math.round(0.04 * nF));
  const ambP = new Float64Array(nBins);
  for (let i = 0; i < k4; i++) {
    const row = order[i] * nBins;
    for (let k = 0; k < nBins; k++) ambP[k] += P[row + k];
  }
  for (let k = 0; k < nBins; k++) ambP[k] /= k4;

  const keepC = nonTransientMask(P, nF, nBins, freqs, feDb);
  const actTh = percentileMasked(feDb, keepC, 95) - 16.0;
  const actFrames: number[] = [];
  for (let f = 0; f < nF; f++) if (feDb[f] >= actTh && keepC[f]) actFrames.push(f);
  if (actFrames.length < 4) {
    actFrames.length = 0;
    for (let f = 0; f < nF; f++) actFrames.push(f);
  }

  const meanP = new Float64Array(nBins);
  const sLog = new Float64Array(nBins);
  const invA = 1 / actFrames.length;
  for (let k = 0; k < nBins; k++) {
    let ps = 0;
    let ls = 0;
    for (let a = 0; a < actFrames.length; a++) {
      const v = P[actFrames[a] * nBins + k];
      ps += v;
      ls += 10 * Math.log10(v + 1e-18);
    }
    meanP[k] = ps * invA;
    sLog[k] = ls * invA;
  }

  const wb = Math.max(7, Math.round(200.0 / (sr16 / nFft)) | 1);
  const halfWb = wb >> 1;
  const sm200 = new Float64Array(nBins);
  const res = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    let sm = 0;
    for (let u = -halfWb; u <= halfWb; u++) {
      sm += sLog[Math.max(0, Math.min(nBins - 1, k + u))];
    }
    sm200[k] = sm / wb;
    res[k] = sLog[k] - sm200[k];
  }

  let idx: number[] = [];
  for (let k = 0; k < nBins; k++) {
    if (freqs[k] >= 300 && freqs[k] <= 3600 && meanP[k] >= ambP[k] * 8.0) idx.push(k);
  }
  if (idx.length < 48) {
    idx = [];
    for (let k = 0; k < nBins; k++) if (freqs[k] >= 300 && freqs[k] <= 3600) idx.push(k);
  }

  const w = new Float64Array(nBins);
  let w2Sum = 0;
  if (idx.length > 1) {
    const f = (2 * Math.PI) / (idx.length - 1);
    for (let i = 0; i < idx.length; i++) {
      const wi = 0.5 - 0.5 * Math.cos(f * i);
      w[idx[i]] = wi;
      w2Sum += wi * wi;
    }
  }
  const normW = Math.sqrt(w2Sum / nBins + 1e-12);
  const specRe = new Float64Array(nBins);
  const zeroIm = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) specRe[k] = (res[k] * w[k]) / normW;
  const cep = irfft(specRe, zeroIm, nFft);

  const qDb = (ms0: number, ms1: number) => {
    const i0 = Math.round((ms0 * sr16) / 1000);
    const i1 = Math.round((ms1 * sr16) / 1000);
    if (i1 <= i0) return -20 * Math.log10(1e-4);
    let e = 0;
    for (let i = i0; i < i1; i++) e += cep[i] * cep[i];
    return -20 * Math.log10(Math.max(Math.sqrt(e / (i1 - i0)), 1e-6));
  };

  // High-band (1200..3400 Hz) fine ripple (80 Hz smooth) + split-half unbiased cross-variance
  const hiBins: number[] = [];
  for (let k = 0; k < nBins; k++) if (freqs[k] >= 1200 && freqs[k] <= 3400) hiBins.push(k);
  const sbHi = new Float64Array(hiBins.length);
  const okHi = new Uint8Array(hiBins.length);
  let okCnt = 0;
  for (let i = 0; i < hiBins.length; i++) {
    const k = hiBins[i];
    sbHi[i] = sLog[k];
    if (meanP[k] >= ambP[k] * 8.0) {
      okHi[i] = 1;
      okCnt++;
    }
  }
  if (okCnt < 16) okHi.fill(1);
  const wb80 = Math.max(5, Math.round(80.0 / (sr16 / nFft)) | 1);
  const half80 = wb80 >> 1;
  const rVals: number[] = [];
  for (let i = 0; i < sbHi.length; i++) {
    if (!okHi[i]) continue;
    let sm = 0;
    for (let u = -half80; u <= half80; u++) sm += sbHi[Math.max(0, Math.min(sbHi.length - 1, i + u))];
    rVals.push(sbHi[i] - sm / wb80);
  }
  let rMean = 0;
  for (const v of rVals) rMean += v;
  rMean /= Math.max(rVals.length, 1);
  let rVar = 0;
  for (const v of rVals) rVar += (v - rMean) * (v - rMean);
  rVar /= Math.max(rVals.length, 1);
  const ripHi = Math.sqrt(rVar);
  const ripHiDb = -20 * Math.log10(Math.max(ripHi, 1e-4));

  const idxA: number[] = [];
  const idxB: number[] = [];
  for (let a = 0; a < actFrames.length; a++) {
    if (((a >> 2) & 1) === 0) idxA.push(actFrames[a]);
    else idxB.push(actFrames[a]);
  }
  let ripUV = Math.max(rVar, 0.63);
  if (idxA.length >= 2 && idxB.length >= 2) {
    const sA = new Float64Array(hiBins.length);
    const sB = new Float64Array(hiBins.length);
    const invMA = 1 / idxA.length;
    const invMB = 1 / idxB.length;
    for (let i = 0; i < hiBins.length; i++) {
      const k = hiBins[i];
      let aSum = 0;
      for (let j = 0; j < idxA.length; j++) aSum += 10 * Math.log10(P[idxA[j] * nBins + k] + 1e-18);
      let bSum = 0;
      for (let j = 0; j < idxB.length; j++) bSum += 10 * Math.log10(P[idxB[j] * nBins + k] + 1e-18);
      sA[i] = aSum * invMA;
      sB[i] = bSum * invMB;
    }
    let crossSum = 0;
    let crossCnt = 0;
    for (let i = 0; i < hiBins.length; i++) {
      if (!okHi[i]) continue;
      let smA = 0;
      let smB = 0;
      for (let u = -half80; u <= half80; u++) {
        const jj = Math.max(0, Math.min(hiBins.length - 1, i + u));
        smA += sA[jj];
        smB += sB[jj];
      }
      crossSum += (sA[i] - smA / wb80) * (sB[i] - smB / wb80);
      crossCnt++;
    }
    ripUV = Math.max(crossSum / Math.max(crossCnt, 1), 0.63);
  }
  const ripUDb = -10 * Math.log10(ripUV);

  // Causal minimum-phase homomorphic early reflections (2.8..56 ms, SNR-gated 100..5800 Hz)
  const snrW = new Float64Array(nBins);
  const wBand = new Float64Array(nBins);
  let wb2Sum = 0;
  for (let k = 0; k < nBins; k++) {
    const sw = Math.max(0, Math.min(1, (meanP[k] / (ambP[k] + 1e-18) - 3.0) / 12.0));
    snrW[k] = sw;
    const f = freqs[k];
    const lo = Math.max(0, Math.min(1, (f - 100.0) / 60.0));
    const hi = Math.max(0, Math.min(1, (5800.0 - f) / 400.0));
    const wbv = lo * hi * sw;
    wBand[k] = wbv;
    wb2Sum += wbv * wbv;
  }
  const normWb = Math.max(Math.sqrt(wb2Sum / nBins + 1e-12), 1e-6);
  const lnScale = Math.LN10 / 20.0;
  const homRe = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) homRe[k] = (res[k] * lnScale * wBand[k]) / normWb;
  const cepHom = irfft(homRe, zeroIm, nFft);

  const q0 = Math.round((2.8 * sr16) / 1000);
  const q1 = Math.round((56.0 * sr16) / 1000);
  const segLen = Math.max(0, q1 - q0);
  const absSeg = new Float64Array(segLen);
  for (let i = 0; i < segLen; i++) absSeg[i] = Math.abs(cepHom[q0 + i]);
  const med = (segLen > 0 ? median(absSeg) : 0) + 1e-8;
  const thr = 0.1 * med;

  const nfL = Math.min(10, Math.floor(segLen / 6));
  const nfR = Math.min(32, Math.floor(segLen / 4));
  const cWin = new Float64Array(nFft);
  for (let i = 0; i < segLen; i++) {
    const v = cepHom[q0 + i];
    const av = Math.abs(v);
    const sh = av > thr ? (v >= 0 ? av - thr : -(av - thr)) : 0;
    let tw = 1.0;
    if (nfL > 1 && i < nfL) tw = i / (nfL - 1);
    else if (nfR > 1 && i >= segLen - nfR) tw = (segLen - 1 - i) / (nfR - 1);
    const cv = 2.0 * sh * tw;
    cWin[q0 + i] = cv < -0.65 ? -0.65 : cv > 0.65 ? 0.65 : cv;
  }
  const sHom = rfft(cWin, nFft);
  const expRe = new Float64Array(nBins);
  const expIm = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    const reClamped = sHom.re[k] < -1.6 ? -1.6 : sHom.re[k] > 1.6 ? 1.6 : sHom.re[k];
    const r = Math.exp(reClamped);
    expRe[k] = r * Math.cos(sHom.im[k]);
    expIm[k] = r * Math.sin(sHom.im[k]);
  }
  const hFull = irfft(expRe, expIm, nFft);
  const earlyHom16k = new Float64Array(q1);
  for (let i = q0; i < q1; i++) earlyHom16k[i] = hFull[i];
  if (nfR > 1 && earlyHom16k.length > nfR) {
    for (let i = 0; i < nfR; i++) earlyHom16k[q1 - nfR + i] *= 1 - i / (nfR - 1);
  }

  // Top-8 prominent specular early-reflection taps (3.2..55 ms)
  const t0 = Math.round((3.2 * sr16) / 1000);
  const t1 = Math.min(q1, Math.round((55.0 * sr16) / 1000));
  const earlyTaps: EarlyTap[] = [];
  if (t1 > t0) {
    const tLen = t1 - t0;
    let eMax = 0;
    for (let i = 0; i < tLen; i++) {
      const a = Math.abs(earlyHom16k[t0 + i]);
      if (a > eMax) eMax = a;
    }
    eMax += 1e-12;
    const minSep = Math.max(4, Math.round((2.0 * sr16) / 1000));
    const idxOrd = Array.from({ length: tLen }, (_, i) => i).sort(
      (a, b) => Math.abs(earlyHom16k[t0 + b]) - Math.abs(earlyHom16k[t0 + a])
    );
    const picked: Array<[number, number]> = [];
    for (const ri of idxOrd) {
      if (picked.length >= 8) break;
      if (Math.abs(earlyHom16k[t0 + ri]) < 0.22 * eMax) break;
      let tooClose = false;
      for (const [pi] of picked) {
        if (Math.abs(ri - pi) < minSep) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;
      picked.push([ri, earlyHom16k[t0 + ri] / eMax]);
    }
    picked.sort((a, b) => a[0] - b[0]);
    for (const [ri, g] of picked) {
      earlyTaps.push({
        delayMs: Math.round((((t0 + ri) * 1000) / sr16) * 100) / 100,
        gain: Math.round(g * 1000) / 1000,
      });
    }
  }

  // 100..940 Hz fine modal room profile (16 Hz vs 200 Hz smooth)
  const wb16 = Math.max(3, Math.round(16.0 / (sr16 / nFft)) | 1);
  const half16 = wb16 >> 1;
  const modalFull = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    let sm = 0;
    for (let u = -half16; u <= half16; u++) sm += sLog[Math.max(0, Math.min(nBins - 1, k + u))];
    const f = freqs[k];
    const fTap = Math.max(0, Math.min(1, (f - 95.0) / 35.0)) * Math.max(0, Math.min(1, (950.0 - f) / 130.0));
    const mv = (sm / wb16 - sm200[k]) * snrW[k] * fTap;
    modalFull[k] = mv < -6.0 ? -6.0 : mv > 6.0 ? 6.0 : mv;
  }
  const modalFreqs = new Float64Array(29);
  for (let i = 0; i < 29; i++) modalFreqs[i] = 100.0 + i * 30.0;
  const modalDb = interp1d(modalFreqs, freqs, modalFull);

  return {
    c4_14Db: qDb(4, 14),
    c14Db: qDb(14, 32),
    c32Db: qDb(32, 64),
    c64Db: qDb(64, 120),
    ripHiDb,
    ripUDb,
    earlyHom16k,
    earlyTaps,
    modalFreqs,
    modalDb,
  };
}

const RT60_PRIOR_RATIO: Record<number, number> = {
  125: 1.04,
  250: 1.07,
  500: 1.05,
  1000: 1.02,
  2000: 0.92,
  4000: 0.78,
  8000: 0.66,
};

export function estimateRoomProfile(refAudio: Float64Array | Float32Array, sr: number): RoomProfile {
  const x = sanitizeAudio(refAudio);
  const { ambientPsd, freqs: ambFreqs, ambientRms, speechMask, speechRms, stft: ambStft } = estimateAmbientAndSpeech(x, sr);
  const { freqs: ltasFreqs, bandDb: ltasDb, activeS: refActiveS } = computeThirdOctaveLtasWithDur(
    x,
    sr,
    ambientPsd,
    speechMask,
    ambStft
  );

  const nFftFast = sr <= 24000 ? 512 : 2048;
  const hopFast = Math.max(32, Math.round(0.004 * sr));
  const hopS = hopFast / sr;
  const { power: pFast, nFrames: nfFast, nBins: nbFast } = stftPower(x, nFftFast, hopFast);
  const freqsFast = rfftFreqs(nFftFast, sr);
  const ambFast = interp1d(freqsFast, ambFreqs, ambientPsd);

  const nyq = sr * 0.5;
  const rawRt60: Record<number, number> = {};
  const bandCounts: Record<number, number> = {};
  let totalSegs = 0;
  const sqrt2 = Math.SQRT2;
  const activeFcs: number[] = [];

  const midBins: number[] = [];
  for (let k = 0; k < nbFast; k++) if (freqsFast[k] >= 350 && freqsFast[k] <= 2800) midBins.push(k);
  let midPkDb = -20;
  if (midBins.length > 0) {
    const mpDb = new Float64Array(nfFast);
    for (let f = 0; f < nfFast; f++) {
      let s = 1e-18;
      const row = f * nbFast;
      for (const k of midBins) s += pFast[row + k];
      mpDb[f] = 10 * Math.log10(s);
    }
    midPkDb = percentile(mpDb, 96);
  }

  for (const fc of OCTAVE_BANDS) {
    const fLo = fc / sqrt2;
    const fHi = fc * sqrt2;
    if (fHi >= nyq * 0.96) continue;
    activeFcs.push(fc);
    const bins: number[] = [];
    for (let k = 0; k < nbFast; k++) if (freqsFast[k] >= fLo && freqsFast[k] <= fHi) bins.push(k);
    if (bins.length === 0) continue;
    const bp = new Float64Array(nfFast);
    let nf = 0;
    for (const k of bins) nf += ambFast[k];
    for (let f = 0; f < nfFast; f++) {
      let s = 0;
      const row = f * nbFast;
      for (const k of bins) s += pFast[row + k];
      bp[f] = s;
    }
    if (fc >= 6000) {
      const bDb = new Float64Array(nfFast);
      for (let f = 0; f < nfFast; f++) bDb[f] = 10 * Math.log10(bp[f] + 1e-18);
      const bandPkDb = percentile(bDb, 96);
      const bandNfDb = 10 * Math.log10(nf + 1e-18);
      if (bandPkDb < midPkDb - 24 || bandPkDb < bandNfDb + 13) continue;
    }
    const { rts, wts } = fitSubbandPostOffsetRt60(bp, nf, hopS);
    bandCounts[fc] = rts.length;
    totalSegs += rts.length;
    if (rts.length >= 2) rawRt60[fc] = weightedQuantile(rts, wts, 0.52);
    else if (rts.length === 1) rawRt60[fc] = rts[0];
  }

  const speechBands = [250, 500, 1000, 2000, 4000];
  const foundSpeech = speechBands.filter((fc) => fc in rawRt60).map((fc) => rawRt60[fc]);
  const anchor = foundSpeech.length > 0 ? median(foundSpeech) : 0.42;
  const midNorm = [500, 1000, 2000]
    .filter((fc) => fc in rawRt60)
    .map((fc) => rawRt60[fc] / (RT60_PRIOR_RATIO[fc] ?? 1.0));
  const rtMidEst = midNorm.length > 0 ? median(midNorm) : anchor;

  const ratios = new Float64Array(activeFcs.length);
  for (let i = 0; i < activeFcs.length; i++) {
    const fc = activeFcs[i];
    const priorR = RT60_PRIOR_RATIO[fc] ?? 1.0;
    if (fc in rawRt60) {
      const obsR = rawRt60[fc] / Math.max(rtMidEst, 0.08);
      const k0 = fc <= 250 || fc >= 4000 ? 6.0 : 3.0;
      const wObs = bandCounts[fc] / (bandCounts[fc] + k0);
      ratios[i] = Math.max(0.35, Math.min(1.45, wObs * obsR + (1 - wObs) * priorR));
    } else {
      ratios[i] = priorR;
    }
  }

  const smoothVals = new Float64Array(activeFcs.length);
  for (let i = 0; i < activeFcs.length; i++) {
    const lo = Math.max(0, i - 1);
    const hi = Math.min(activeFcs.length - 1, i + 1);
    const srR = 0.15 * ratios[lo] + 0.7 * ratios[i] + 0.15 * ratios[hi];
    smoothVals[i] = Math.max(0.08, Math.min(3.8, rtMidEst * srR));
  }

  let poSum = 0;
  let poCnt = 0;
  for (let i = 0; i < activeFcs.length; i++) {
    if (speechBands.includes(activeFcs[i])) {
      poSum += smoothVals[i];
      poCnt++;
    }
  }
  const poSpeech = poCnt > 0 ? poSum / poCnt : anchor;

  const x16 = sr > 18000 ? resampleLinearSinc(x, sr, 16000) : x;
  const sr16 = sr > 18000 ? 16000 : sr;
  const stft512 = stftComplex(x16, 512, 128);
  const { wpeDb: wpe48Db, rtWpe } = nakataniWpeFeatures(x16, sr16, 48.0, 192.0, 3, stft512);
  const { envCv, logStd, rtMl64, rtMl120, rtMl224 } = mtfAndMlDecay(x16, sr16, poSpeech, stft512);
  const { c4_14Db, c14Db, c32Db, c64Db, ripHiDb, ripUDb, earlyHom16k, earlyTaps, modalFreqs, modalDb } =
    cepstrumAndRipple4096(x16, sr16);

  const ambientRmsDb = 20 * Math.log10(Math.max(ambientRms, 1e-8));
  const ambientSnrDb = 20 * Math.log10(Math.max(speechRms, 1e-8) / Math.max(ambientRms, 1e-8));
  const snrConf = Math.max(0.0, Math.min(1.0, (ambientSnrDb - 8.0) / 10.0));
  const logStdEff = logStd + 2.2 * (1.0 - snrConf);
  const wpe48Eff = wpe48Db + 4.5 * (1.0 - snrConf);

  const lnMl64 = Math.log(Math.max(rtMl64, 0.05));
  const lnMl120 = Math.log(Math.max(rtMl120, 0.05));

  const c50Db = Math.max(
    -6.0,
    Math.min(
      26.0,
      -9.00604 +
        0.5553 * ripUDb -
        2.24959 * lnMl64 -
        2.64308 * lnMl120 +
        0.82776 * logStdEff +
        0.8516 * wpe48Eff
    )
  );
  const drrRaw =
    -8.83272 +
    0.73702 * ripUDb -
    1.06324 * lnMl64 -
    1.24711 * lnMl120 +
    1.46678 * logStdEff +
    0.22832 * wpe48Eff;
  const drrMinSnr = 2.0 * (1.0 - snrConf) - 11.0 * snrConf;
  const drrDb = Math.max(-11.0, Math.min(14.0, Math.max(Math.min(drrRaw, c50Db - 0.5), drrMinSnr)));

  const rtShort = 0.7 * poSpeech + 0.3 * (0.543 * rtWpe);
  const rtLong = 0.702 * rtMl224;
  const wHall = Math.max(0.0, Math.min(0.85, (8.0 - c50Db) / 7.5)) * Math.pow(snrConf, 1.5);
  const rtFusedMean = (1 - wHall) * rtShort + wHall * Math.max(rtShort, rtLong);
  const scaleRt = rtFusedMean / Math.max(poSpeech, 0.08);

  const rt60Bands: Record<number, number> = {};
  for (let i = 0; i < activeFcs.length; i++) {
    rt60Bands[activeFcs[i]] = Math.max(0.08, Math.min(3.8, smoothVals[i] * scaleRt));
  }
  const midPostVals = [500, 1000, 2000].filter((fc) => fc in rt60Bands).map((fc) => rt60Bands[fc]);
  const rtMidPost = midPostVals.length > 0 ? midPostVals.reduce((a, b) => a + b, 0) / midPostVals.length : rtFusedMean;
  if (4000 in rt60Bands) {
    const hiRef = Math.max(rt60Bands[1000] ?? rtMidPost, rt60Bands[2000] ?? rtMidPost);
    rt60Bands[4000] = Math.max(0.08, Math.min(3.8, Math.min(rt60Bands[4000], rtMidPost, hiRef)));
  }
  if (8000 in rt60Bands) {
    const rt4 = rt60Bands[4000] ?? rtMidPost;
    rt60Bands[8000] = Math.max(0.08, Math.min(3.8, Math.min(rt60Bands[8000], 0.92 * rt4, 0.84 * rtMidPost)));
  }

  const spVals = speechBands.filter((fc) => fc in rt60Bands).map((fc) => rt60Bands[fc]);
  const rt60Speech = spVals.reduce((a, b) => a + b, 0) / Math.max(spVals.length, 1);

  const eRevTot = Math.pow(10, -drrDb / 10);
  const eTot = 1 + eRevTot;
  const eLate = Math.min(eRevTot * 0.96, Math.max(eRevTot * 0.01, eTot / (1 + Math.pow(10, c50Db / 10))));
  const eEarly = Math.max(1e-8, eRevTot - eLate);
  const earlyToLateDb = Math.max(-12.0, Math.min(14.0, 10 * Math.log10(eEarly / Math.max(eLate, 1e-12))));

  // Measure natural temporal air modulation depth (low / mid / high) across quietest 15% frames
  const feAmb = new Float64Array(ambStft.nFrames);
  for (let f = 0; f < ambStft.nFrames; f++) {
    let s = 1e-18;
    const row = f * ambStft.nBins;
    for (let k = 0; k < ambStft.nBins; k++) s += ambStft.power[row + k];
    feAmb[f] = s;
  }
  const ambOrder = Array.from({ length: ambStft.nFrames }, (_, i) => i).sort((a, b) => feAmb[a] - feAmb[b]);
  const k15 = Math.max(4, Math.round(0.15 * ambStft.nFrames));
  const modBands: Array<[number, number, number]> = [
    [30.0, 250.0, 0.65],
    [250.0, 1800.0, 0.45],
    [1800.0, sr * 0.46, 0.55],
  ];
  const modVals: number[] = [];
  for (const [fLoM, fHiM, fbM] of modBands) {
    const bIdx: number[] = [];
    for (let k = 0; k < ambStft.nBins; k++) {
      if (ambFreqs[k] >= fLoM && ambFreqs[k] < fHiM) bIdx.push(k);
    }
    if (bIdx.length > 0 && k15 >= 4) {
      const subDb = new Float64Array(k15);
      let meanS = 0;
      for (let i = 0; i < k15; i++) {
        const row = ambOrder[i] * ambStft.nBins;
        let s = 1e-18;
        for (const k of bIdx) s += ambStft.power[row + k];
        const d = 10 * Math.log10(s);
        subDb[i] = d;
        meanS += d;
      }
      meanS /= k15;
      let varS = 0;
      for (let i = 0; i < k15; i++) {
        const dd = subDb[i] - meanS;
        varS += dd * dd;
      }
      const stdDb = Math.sqrt(varS / k15) * 0.38;
      modVals.push(Math.max(0.4, Math.min(1.5, stdDb)));
    } else {
      modVals.push(fbM);
    }
  }
  const ambientModDb: [number, number, number] = [modVals[0], modVals[1], modVals[2]];

  return {
    sampleRate: sr,
    rt60Bands,
    rt60SpeechMean: rt60Speech,
    drrDb,
    c50Db,
    earlyToLateDb,
    ambientRms,
    ambientRmsDb,
    speechRms,
    ambientSnrDb,
    ltasFreqs,
    ltasDb,
    ambientFreqs: ambFreqs,
    ambientPsd,
    nDecaySegments: totalSegs,
    cues: {
      wpe48Db,
      envCv,
      logStd,
      c4_14Db,
      c14Db,
      c32Db,
      c64Db,
      ripHiDb,
      ripUDb,
      rtMl64,
      rtMl120,
      rtMl224,
      rtWpe,
      rtPo: poSpeech,
    },
    earlyHom16k,
    earlyTaps,
    modalFreqs,
    modalDb,
    ambientModDb,
    refActiveS,
  };
}
