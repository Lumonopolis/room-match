import {
  OCTAVE_BANDS,
  activeSpeechRms,
  computeThirdOctaveLtasWithDur,
  estimateRoomProfile,
  interp1d,
  median,
  nakataniWpeFeatures,
  percentile,
  resampleLinearSinc,
  rfftFreqs,
  sanitizeAudio,
  solveHermitianCholesky,
  stftComplex,
  type RoomProfile,
} from "./acoustics.js";
import { fftConvolve, getHann, irfft, irfftInto, nextPow2, rfft, rfftInto } from "./fft.js";

export interface DereverbResult {
  audio: Float64Array;
  effectiveStrength: number;
  sourceWpeDb: number;
}

export function dereverbWpe(
  audio: Float64Array | Float32Array,
  sr: number,
  strength = 1.0,
  autoGate = true
): DereverbResult {
  const x = sanitizeAudio(audio);
  if (strength <= 1e-4 || x.length < Math.floor(0.35 * sr)) {
    return { audio: x.slice(), effectiveStrength: 0, sourceWpeDb: 40 };
  }

  const maxProbe = Math.round(5.0 * sr);
  const xProbe = x.length > maxProbe ? x.subarray((x.length - maxProbe) >> 1, ((x.length - maxProbe) >> 1) + maxProbe) : x;
  const sr16 = sr <= 18000 ? sr : 16000;
  const x16 = sr <= 18000 ? xProbe : resampleLinearSinc(xProbe, sr, 16000);
  const { wpeDb: srcWpeDb } = nakataniWpeFeatures(x16, sr16, 48.0, 160.0, 2);
  const gate = autoGate ? Math.max(0, Math.min(1, (25.5 - srcWpeDb) / 6.0)) : 1.0;
  const eff = Math.max(0, Math.min(1, strength * gate));
  if (eff <= 0.02) {
    return { audio: x.slice(), effectiveStrength: 0, sourceWpeDb: srcWpeDb };
  }

  const isHiSr = sr > 24000;
  const nFft = isHiSr ? 1024 : 512;
  const hop = isHiSr ? 512 : 128;
  const delay = 2;
  const taps = isHiSr ? 12 : 16;
  const hannWin = getHann(nFft);
  const win = isHiSr ? Float64Array.from(hannWin, (v) => Math.sqrt(v)) : hannWin;

  const xp = new Float64Array(x.length + 2 * nFft);
  xp.set(x, nFft);
  const nFrames = 1 + Math.floor((xp.length - nFft) / hop);
  const nBins = (nFft >> 1) + 1;
  const yReAll = new Float64Array(nFrames * nBins);
  const yImAll = new Float64Array(nFrames * nBins);
  const fBuf = new Float64Array(nFft);
  const halfF = nFft >> 1;
  const fzRe = new Float64Array(halfF);
  const fzIm = new Float64Array(halfF);
  const fReRow = new Float64Array(nBins);
  const fImRow = new Float64Array(nBins);
  for (let f = 0; f < nFrames; f++) {
    const s = f * hop;
    for (let i = 0; i < nFft; i++) fBuf[i] = xp[s + i] * win[i];
    rfftInto(fBuf, nFft, nFft, fzRe, fzIm, fReRow, fImRow);
    yReAll.set(fReRow, f * nBins);
    yImAll.set(fImRow, f * nBins);
  }
  const Y = { re: yReAll, im: yImAll, nFrames, nBins };
  const freqs = rfftFreqs(nFft, sr);

  const fe = new Float64Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    let s = 0;
    const row = f * nBins;
    for (let k = 0; k < nBins; k++) {
      const rr = Y.re[row + k];
      const ii = Y.im[row + k];
      s += rr * rr + ii * ii;
    }
    fe[f] = s;
  }
  const order = Array.from({ length: nFrames }, (_, i) => i).sort((a, b) => fe[a] - fe[b]);
  const kLow = Math.max(3, Math.round(0.06 * nFrames));
  const srcAmb = new Float64Array(nBins);
  for (let i = 0; i < kLow; i++) {
    const row = order[i] * nBins;
    for (let k = 0; k < nBins; k++) {
      const rr = Y.re[row + k];
      const ii = Y.im[row + k];
      srcAmb[k] += (rr * rr + ii * ii) / kLow;
    }
  }
  let ambTot = 1e-18;
  for (let k = 0; k < nBins; k++) ambTot += srcAmb[k];
  const srcSnrDb = 10 * Math.log10((percentile(fe, 92) + 1e-18) / ambTot);

  const xRe = Y.re.slice();
  const xIm = Y.im.slice();
  const startT = delay + taps;
  const nT = nFrames - startT;
  if (nT > 8) {
    const fMax = Math.min(7800, sr * 0.46);
    const yReCol = new Float64Array(nFrames);
    const yImCol = new Float64Array(nFrames);
    const powY = new Float64Array(nT);
    const lam = new Float64Array(nT);
    const invLam = new Float64Array(nT);
    const rRe = new Float64Array(taps * taps);
    const rIm = new Float64Array(taps * taps);
    const bRe = new Float64Array(taps);
    const bIm = new Float64Array(taps);
    const gRe = new Float64Array(taps);
    const gIm = new Float64Array(taps);
    const xfRe = new Float64Array(nT);
    const xfIm = new Float64Array(nT);
    const awRe = new Float64Array(nT);
    const awIm = new Float64Array(nT);

    for (let fi = 0; fi < nBins; fi++) {
      if (freqs[fi] < 70 || freqs[fi] > fMax) continue;
      for (let f = 0; f < nFrames; f++) {
        yReCol[f] = Y.re[f * nBins + fi];
        yImCol[f] = Y.im[f * nBins + fi];
      }
      let meanP = 0;
      for (let t = 0; t < nT; t++) {
        const rr = yReCol[startT + t];
        const ii = yImCol[startT + t];
        const p = rr * rr + ii * ii;
        powY[t] = p;
        meanP += p;
      }
      meanP /= nT;
      const floorF = Math.max(meanP * 1e-4, srcAmb[fi] * 1.2, 1e-12);
      for (let t = 0; t < nT; t++) lam[t] = Math.max(powY[t], floorF);

      for (let it = 0; it < 3; it++) {
        for (let t = 0; t < nT; t++) {
          const l0 = lam[t > 0 ? t - 1 : 0];
          const l1 = lam[t];
          const l2 = lam[t + 1 < nT ? t + 1 : nT - 1];
          invLam[t] = 1 / Math.max(0.25 * l0 + 0.5 * l1 + 0.25 * l2, floorF);
        }

        for (let l1 = 0; l1 < taps; l1++) {
          const off1 = startT - delay - l1;
          let sbR = 0;
          let sbI = 0;
          let diag = 0;
          for (let t = 0; t < nT; t++) {
            const w = invLam[t];
            const y1R = yReCol[off1 + t];
            const y1I = yImCol[off1 + t];
            const aR = y1R * w;
            const aI = -y1I * w;
            awRe[t] = aR;
            awIm[t] = aI;
            diag += (y1R * y1R + y1I * y1I) * w;
            const yR = yReCol[startT + t];
            const yI = yImCol[startT + t];
            sbR += aR * yR - aI * yI;
            sbI += aR * yI + aI * yR;
          }
          bRe[l1] = sbR;
          bIm[l1] = sbI;
          rRe[l1 * taps + l1] = diag;
          rIm[l1 * taps + l1] = 0;

          let l2 = l1 + 1;
          for (; l2 + 3 < taps; l2 += 4) {
            const o0 = startT - delay - l2;
            const o1 = o0 - 1;
            const o2 = o0 - 2;
            const o3 = o0 - 3;
            let sr0 = 0, si0 = 0, sr1 = 0, si1 = 0, sr2 = 0, si2 = 0, sr3 = 0, si3 = 0;
            for (let t = 0; t < nT; t++) {
              const aR = awRe[t], aI = awIm[t];
              const c0R = yReCol[o0 + t], c0I = yImCol[o0 + t];
              const c1R = yReCol[o1 + t], c1I = yImCol[o1 + t];
              const c2R = yReCol[o2 + t], c2I = yImCol[o2 + t];
              const c3R = yReCol[o3 + t], c3I = yImCol[o3 + t];
              sr0 += aR * c0R - aI * c0I; si0 += aR * c0I + aI * c0R;
              sr1 += aR * c1R - aI * c1I; si1 += aR * c1I + aI * c1R;
              sr2 += aR * c2R - aI * c2I; si2 += aR * c2I + aI * c2R;
              sr3 += aR * c3R - aI * c3I; si3 += aR * c3I + aI * c3R;
            }
            rRe[l2 * taps + l1] = sr0; rIm[l2 * taps + l1] = -si0;
            rRe[(l2 + 1) * taps + l1] = sr1; rIm[(l2 + 1) * taps + l1] = -si1;
            rRe[(l2 + 2) * taps + l1] = sr2; rIm[(l2 + 2) * taps + l1] = -si2;
            rRe[(l2 + 3) * taps + l1] = sr3; rIm[(l2 + 3) * taps + l1] = -si3;
          }
          for (; l2 < taps; l2++) {
            const off2 = startT - delay - l2;
            let srR = 0, srI = 0;
            for (let t = 0; t < nT; t++) {
              const aR = awRe[t], aI = awIm[t];
              const cR = yReCol[off2 + t], cI = yImCol[off2 + t];
              srR += aR * cR - aI * cI;
              srI += aR * cI + aI * cR;
            }
            rRe[l2 * taps + l1] = srR;
            rIm[l2 * taps + l1] = -srI;
          }
        }

        let tr = 0;
        for (let l = 0; l < taps; l++) tr += rRe[l * taps + l];
        const reg = 0.02 * (tr / taps) + 1e-12;
        for (let l = 0; l < taps; l++) rRe[l * taps + l] += reg;

        solveHermitianCholesky(rRe, rIm, bRe, bIm, taps, gRe, gIm);

        for (let t = 0; t < nT; t++) {
          xfRe[t] = yReCol[startT + t];
          xfIm[t] = yImCol[startT + t];
        }
        for (let l = 0; l < taps; l++) {
          const off = startT - delay - l;
          const gr = gRe[l];
          const gi = gIm[l];
          for (let t = 0; t < nT; t++) {
            const cR = yReCol[off + t];
            const cI = yImCol[off + t];
            xfRe[t] -= cR * gr - cI * gi;
            xfIm[t] -= cR * gi + cI * gr;
          }
        }
        for (let t = 0; t < nT; t++) {
          const xr = xfRe[t];
          const xi = xfIm[t];
          lam[t] = Math.max(xr * xr + xi * xi, floorF);
        }
      }

      const omEff = 1 - eff;
      for (let t = 0; t < nT; t++) {
        const magY = Math.sqrt(powY[t] + 1e-18);
        const magX = Math.hypot(xfRe[t], xfIm[t]);
        const ratio = Math.max(0.12, Math.min(1.0, magX / magY));
        const sc = (ratio * magY) / (magX + 1e-18);
        const pos = (startT + t) * nBins + fi;
        xRe[pos] = omEff * yReCol[startT + t] + eff * (xfRe[t] * sc);
        xIm[pos] = omEff * yImCol[startT + t] + eff * (xfIm[t] * sc);
      }
    }
  }

  if (srcSnrDb < 38.0) {
    const gPrev = new Float64Array(nBins).fill(1.0);
    const omEff = 1 - eff;
    for (let f = 0; f < nFrames; f++) {
      const row = f * nBins;
      for (let k = 0; k < nBins; k++) {
        const rr = xRe[row + k];
        const ii = xIm[row + k];
        const px = rr * rr + ii * ii;
        const gRaw = Math.max(0.1, Math.min(1.0, (px - 1.15 * srcAmb[k]) / (px + 1e-18)));
        const gSm = f === 0 ? gRaw : 0.6 * gPrev[k] + 0.4 * gRaw;
        gPrev[k] = gSm;
        const gEff = omEff + eff * Math.sqrt(gSm);
        xRe[row + k] = rr * gEff;
        xIm[row + k] = ii * gEff;
      }
    }
  }

  const w2 = new Float64Array(nFft);
  for (let i = 0; i < nFft; i++) w2[i] = win[i] * win[i];
  const out = new Float64Array(xp.length);
  const wAcc = new Float64Array(xp.length);
  const half = nFft >> 1;
  const reRow = new Float64Array(nBins);
  const imRow = new Float64Array(nBins);
  const zRe = new Float64Array(half);
  const zIm = new Float64Array(half);
  const frame = new Float64Array(nFft);

  for (let f = 0; f < nFrames; f++) {
    const row = f * nBins;
    reRow.set(xRe.subarray(row, row + nBins));
    imRow.set(xIm.subarray(row, row + nBins));
    irfftInto(reRow, imRow, nFft, zRe, zIm, frame);
    const s = f * hop;
    for (let i = 0; i < nFft; i++) {
      out[s + i] += frame[i] * win[i];
      wAcc[s + i] += w2[i];
    }
  }
  const result = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) {
    result[i] = out[nFft + i] / Math.max(wAcc[nFft + i], 1e-12);
  }
  return { audio: result, effectiveStrength: eff, sourceWpeDb: srcWpeDb };
}

export interface ParametricEqBand {
  freqHz: number;
  gainDb: number;
  q: number;
  type: "low_shelf" | "peaking" | "high_shelf";
}

export interface MatchOptions {
  eqStrength?: number;
  reverbStrength?: number;
  roomToneStrength?: number;
  rt60Scale?: number;
  drrOffsetDb?: number;
  roomToneDurationS?: number;
  seed?: number;
  cachedProfile?: RoomProfile;
  cachedDereverbed?: DereverbResult;
  deroomStrength?: number;
  deroomAuto?: boolean;
}

export interface MatchResult {
  matchedAudio: Float64Array;
  wetReverbOnly: Float64Array;
  roomIr: Float64Array;
  eqFir: Float64Array;
  eqFreqs: Float64Array;
  eqDeltaDb: Float64Array;
  parametricEq: ParametricEqBand[];
  roomToneBed: Float64Array;
  profile: RoomProfile;
  sampleRate: number;
  solveTimeMs: number;
  deroomApplied: number;
  sourceWpeDb: number;
  bedMixScale?: number;
}

function makeRng(seed: number): { uniform: () => number; gaussian: () => number } {
  let s = seed >>> 0;
  let spare: number | null = null;
  const uniform = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const gaussian = () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    while (u < 1e-12) u = uniform();
    v = uniform();
    const r = Math.sqrt(-2 * Math.log(u));
    const th = 2 * Math.PI * v;
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
  return { uniform, gaussian };
}

function allpassDiffuse(x: Float64Array, delay: number, gain: number): Float64Array {
  const n = x.length;
  const y = new Float64Array(n);
  const buf = new Float64Array(delay);
  let idx = 0;
  for (let i = 0; i < n; i++) {
    const delayed = buf[idx];
    const v = x[i] - gain * delayed;
    y[i] = delayed + gain * v;
    buf[idx] = v;
    idx++;
    if (idx === delay) idx = 0;
  }
  return y;
}

export function synthesizeRoomIr(profile: RoomProfile, sr?: number, seed = 1337): Float64Array {
  const sampleRate = Math.round(sr ?? profile.sampleRate);
  const rng = makeRng(seed);

  const rtVals = Object.values(profile.rt60Bands);
  const maxRt60 = rtVals.length > 0 ? Math.max(...rtVals) : profile.rt60SpeechMean;
  const irDur = Math.max(0.24, Math.min(3.6, maxRt60 * 1.15));
  const n = Math.max(512, Math.round(irDur * sampleRate));
  const nFft = nextPow2(n);
  const freqs = rfftFreqs(nFft, sampleRate);
  const bins = freqs.length;

  const activeFcs = OCTAVE_BANDS.filter((fc) => fc * Math.SQRT2 < sampleRate * 0.48);
  const fcs = activeFcs.length > 0 ? activeFcs : [500, 1000, 2000];
  const logC = fcs.map((fc) => Math.log2(fc));

  const lateTail = new Float64Array(n);
  const noiseBuf = new Float64Array(n);
  const bw = new Float64Array(bins);
  const logFreqs = new Float64Array(bins);
  for (let k = 0; k < bins; k++) logFreqs[k] = Math.log2(Math.max(freqs[k], 20));
  const lateRamp = new Float64Array(n);
  const r0 = Math.floor(0.044 * sampleRate);
  const r1 = Math.min(n, Math.ceil(0.062 * sampleRate));
  for (let i = r0; i < r1; i++) {
    const t = i / sampleRate;
    lateRamp[i] = t <= 0.044 ? 0 : t >= 0.062 ? 1 : Math.pow((t - 0.044) / 0.018, 1.3);
  }
  for (let i = r1; i < n; i++) lateRamp[i] = 1;

  const halfIr = nFft >> 1;
  const irZRe = new Float64Array(halfIr);
  const irZIm = new Float64Array(halfIr);
  const nRe = new Float64Array(bins);
  const nIm = new Float64Array(bins);
  const bandNoise = new Float64Array(nFft);

  for (let bi = 0; bi < fcs.length; bi++) {
    const fc = fcs[bi];
    const lc = logC[bi];
    if (bi === 0) {
      const hi = fcs.length > 1 ? logC[1] : lc + 1;
      const invSpan = Math.PI / (hi - lc);
      for (let k = 0; k < bins; k++) {
        const lf = logFreqs[k];
        bw[k] = lf <= lc ? 1 : lf < hi ? 0.5 * (1 + Math.cos((lf - lc) * invSpan)) : 0;
      }
    } else if (bi === fcs.length - 1) {
      const lo = logC[bi - 1];
      const invSpan = Math.PI / (lc - lo);
      for (let k = 0; k < bins; k++) {
        const lf = logFreqs[k];
        bw[k] = lf >= lc ? 1 : lf > lo ? 0.5 * (1 + Math.cos((lc - lf) * invSpan)) : 0;
      }
    } else {
      const lo = logC[bi - 1];
      const hi = logC[bi + 1];
      const invLo = Math.PI / (lc - lo);
      const invHi = Math.PI / (hi - lc);
      for (let k = 0; k < bins; k++) {
        const lf = logFreqs[k];
        if (lf > lo && lf <= lc) bw[k] = 0.5 * (1 + Math.cos((lc - lf) * invLo));
        else if (lf > lc && lf < hi) bw[k] = 0.5 * (1 + Math.cos((lf - lc) * invHi));
        else bw[k] = 0;
      }
    }

    for (let i = 0; i < n; i++) noiseBuf[i] = rng.gaussian();
    rfftInto(noiseBuf, n, nFft, irZRe, irZIm, nRe, nIm);
    for (let k = 0; k < bins; k++) {
      const w = bw[k];
      nRe[k] *= w;
      nIm[k] *= w;
    }
    irfftInto(nRe, nIm, nFft, irZRe, irZIm, bandNoise);
    const rtB = Math.max(0.06, Math.min(4.0, profile.rt60Bands[fc] ?? profile.rt60SpeechMean));
    const stepDec = Math.exp(-6.90775527898 / (rtB * sampleRate));
    let dec = Math.exp((-6.90775527898 * r0) / (rtB * sampleRate));
    for (let i = r0; i < n; i++) {
      lateTail[i] += bandNoise[i] * dec * lateRamp[i];
      dec *= stepDec;
    }
  }

  // Diffuse early reflections (2.6..48 ms) + band-split homomorphic specular reflections (100..5500 Hz)
  const tauE = Math.max(0.012, Math.min(0.038, profile.rt60SpeechMean * 0.055));
  const nGuard = Math.max(2, Math.round(0.0026 * sampleRate));
  let earlyDiff: Float64Array = new Float64Array(n);
  for (let i = nGuard; i < n; i++) {
    const t = i / sampleRate;
    const dec = Math.exp(-(t - 0.0026) / tauE);
    const tailCut = t <= 0.046 ? 1.0 : Math.exp(-(t - 0.046) / 0.006);
    earlyDiff[i] = rng.gaussian() * dec * tailCut;
  }
  earlyDiff = allpassDiffuse(earlyDiff, Math.max(9, Math.round(0.0013 * sampleRate)), 0.45);
  earlyDiff = allpassDiffuse(earlyDiff, Math.max(13, Math.round(0.0021 * sampleRate)), 0.4);
  for (let i = 0; i < nGuard; i++) earlyDiff[i] = 0;

  let early: Float64Array = earlyDiff;
  const rtGate = Math.max(0.0, Math.min(1.0, (1.65 - profile.rt60SpeechMean) / 0.6));
  if (profile.earlyHom16k && profile.earlyHom16k.length > 0 && rtGate > 0.01) {
    const hHom =
      sampleRate !== 16000 ? resampleLinearSinc(profile.earlyHom16k, 16000, sampleRate) : profile.earlyHom16k;
    const es = new Float64Array(n);
    const mLen = Math.min(n, hHom.length);
    for (let i = nGuard; i < mLen; i++) es[i] = hHom[i];
    let esEnergy = 0;
    for (let i = nGuard; i < mLen; i++) esEnergy += es[i] * es[i];
    if (esEnergy > 1e-12) {
      const wetW = Math.max(0.35, Math.min(1.0, (7.5 - profile.drrDb) / 11.0));
      const effMix = Math.max(0.0, Math.min(0.96, 0.92 * wetW * rtGate));
      const eDiffSpec = rfft(earlyDiff, nFft);
      const eSpec = rfft(es, nFft);
      let edB = 1e-15;
      let esB = 1e-15;
      const inB = new Float64Array(bins);
      for (let k = 0; k < bins; k++) {
        const f = freqs[k];
        const ib = Math.max(0, Math.min(1, (f - 100.0) / 60.0)) * Math.max(0, Math.min(1, (5500.0 - f) / 400.0));
        inB[k] = ib;
        if (ib > 0) {
          edB += (eDiffSpec.re[k] * eDiffSpec.re[k] + eDiffSpec.im[k] * eDiffSpec.im[k]) * ib;
          esB += (eSpec.re[k] * eSpec.re[k] + eSpec.im[k] * eSpec.im[k]) * ib;
        }
      }
      const specScale = Math.sqrt(edB / esB);
      const sq1 = Math.sqrt(1.0 - effMix);
      const sq2 = Math.sqrt(effMix) * specScale;
      const outRe = new Float64Array(bins);
      const outIm = new Float64Array(bins);
      for (let k = 0; k < bins; k++) {
        const ib = inB[k];
        const wd = 1.0 - ib + ib * sq1;
        const ws = ib * sq2;
        outRe[k] = eDiffSpec.re[k] * wd + eSpec.re[k] * ws;
        outIm[k] = eDiffSpec.im[k] * wd + eSpec.im[k] * ws;
      }
      early = irfft(outRe, outIm, nFft).subarray(0, n);
      for (let i = 0; i < nGuard; i++) early[i] = 0;
    }
  }

  // Exact physical (DRR, C50) split + speech-band (125..4000 Hz) SR-invariant DRR normalization
  const eRevTot = Math.pow(10, -Math.max(-12, Math.min(20, profile.drrDb)) / 10);
  const eTot = 1 + eRevTot;
  const eLateTgt = Math.min(
    eRevTot * 0.96,
    Math.max(eRevTot * 0.01, eTot / (1 + Math.pow(10, Math.max(-6, Math.min(28, profile.c50Db)) / 10)))
  );
  const eEarlyTgt = Math.max(1e-8, eRevTot - eLateTgt);

  let eEarly = 1e-15;
  let eLate = 1e-15;
  for (let i = 0; i < n; i++) {
    eEarly += early[i] * early[i];
    eLate += lateTail[i] * lateTail[i];
  }
  const earlyGain = Math.sqrt(eEarlyTgt / eEarly);
  const lateGain = Math.sqrt(eLateTgt / eLate);

  const reverb = new Float64Array(n);
  for (let i = nGuard; i < n; i++) reverb[i] = early[i] * earlyGain + lateTail[i] * lateGain;

  const nFade = Math.min(Math.floor(n / 5), Math.round(0.03 * sampleRate));
  if (nFade > 2) {
    for (let i = 0; i < nFade; i++) reverb[n - nFade + i] *= 1 - i / (nFade - 1);
  }

  // Normalize reverb power inside 125..4000 Hz against direct delta (|D(f)|^2 = 1) -> 48 kHz == 16 kHz!
  const R = rfft(reverb, nFft);
  let sbSum = 0;
  let sbCnt = 0;
  for (let k = 0; k < bins; k++) {
    if (freqs[k] >= 125 && freqs[k] <= 4000) {
      sbSum += R.re[k] * R.re[k] + R.im[k] * R.im[k];
      sbCnt++;
    }
  }
  const eRevSb = sbSum / Math.max(sbCnt, 1) + 1e-15;
  const revScale = Math.sqrt(eRevTot / eRevSb);

  const ir = new Float64Array(n);
  ir[0] = 1.0;
  let normE = 1.0;
  for (let i = 1; i < n; i++) {
    ir[i] = reverb[i] * revScale;
    normE += ir[i] * ir[i];
  }
  const invNorm = 1 / Math.sqrt(normE + 1e-15);
  for (let i = 0; i < n; i++) ir[i] *= invNorm;
  return ir;
}

function minimumPhaseFirFromMag(magHalf: Float64Array, nTaps: number): Float64Array {
  const nFft = (magHalf.length - 1) * 2;
  const logRe = new Float64Array(magHalf.length);
  const zeroIm = new Float64Array(magHalf.length);
  for (let k = 0; k < magHalf.length; k++) logRe[k] = Math.log(Math.max(magHalf[k], 1e-4));
  const cep = irfft(logRe, zeroIm, nFft);

  const half = nFft >> 1;
  cep[0] *= 1;
  for (let i = 1; i < half; i++) cep[i] *= 2;
  cep[half] *= 1;
  for (let i = half + 1; i < nFft; i++) cep[i] = 0;

  const S = rfft(cep, nFft);
  const expRe = new Float64Array(S.re.length);
  const expIm = new Float64Array(S.im.length);
  for (let k = 0; k < S.re.length; k++) {
    const r = Math.exp(S.re[k]);
    expRe[k] = r * Math.cos(S.im[k]);
    expIm[k] = r * Math.sin(S.im[k]);
  }
  const hFull = irfft(expRe, expIm, nFft);
  const h = hFull.slice(0, nTaps);
  const fade = Math.max(8, Math.floor(nTaps / 6));
  for (let i = 0; i < fade; i++) {
    h[nTaps - fade + i] *= 0.5 * (1 + Math.cos((Math.PI * i) / fade));
  }
  return h;
}

function fitParametricBands(freqs: Float64Array, gainDb: Float64Array): ParametricEqBand[] {
  const centers = [80, 160, 315, 630, 1250, 2500, 5000, 10000];
  const logF = new Float64Array(freqs.length);
  for (let i = 0; i < freqs.length; i++) logF[i] = Math.log2(freqs[i]);
  const maxF = freqs[freqs.length - 1];
  const bands: ParametricEqBand[] = [];
  for (let i = 0; i < centers.length; i++) {
    const fc = centers[i];
    if (fc > maxF * 0.95) continue;
    const g = interp1d(Float64Array.from([Math.log2(fc)]), logF, gainDb)[0];
    const type: ParametricEqBand["type"] =
      i === 0 ? "low_shelf" : fc >= 5000 && fc * 1.6 > maxF ? "high_shelf" : "peaking";
    bands.push({
      freqHz: Math.round(fc * 10) / 10,
      gainDb: Math.round(g * 100) / 100,
      q: type === "peaking" ? 1.1 : 0.71,
      type,
    });
  }
  return bands;
}

function solveSpdCholesky(aFlat: Float64Array, b: Float64Array, m: number): Float64Array {
  const L = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j <= i; j++) {
      let s = aFlat[i * m + j];
      for (let k = 0; k < j; k++) s -= L[i * m + k] * L[j * m + k];
      L[i * m + j] = i === j ? Math.sqrt(Math.max(s, 1e-18)) : s / L[j * m + j];
    }
  }
  const y = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i * m + k] * y[k];
    y[i] = s / L[i * m + i];
  }
  const x = new Float64Array(m);
  for (let i = m - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < m; k++) s -= L[k * m + i] * x[k];
    x[i] = s / L[i * m + i];
  }
  return x;
}

export function fitMinimumPhaseEq(
  refProfile: RoomProfile,
  adrAfterIr: Float64Array,
  sr: number,
  eqStrength = 1.0,
  maxGainDb = 18.0
): { eqFir: Float64Array; eqFreqs: Float64Array; eqDeltaDb: Float64Array; parametricEq: ParametricEqBand[] } {
  const { freqs: adrFreqs, bandDb: adrLtasDb, activeS: tAdr } = computeThirdOctaveLtasWithDur(adrAfterIr, sr);
  const logAdrF = Float64Array.from(adrFreqs, (f) => Math.log2(f));
  const logRefF = Float64Array.from(refProfile.ltasFreqs, (f) => Math.log2(f));
  const refLtasDb = interp1d(logAdrF, logRefF, refProfile.ltasDb);

  let midRefSum = 0;
  let midAdrSum = 0;
  let midCnt = 0;
  const hiLim = Math.min(4000, sr * 0.42);
  for (let i = 0; i < adrFreqs.length; i++) {
    if (adrFreqs[i] >= 250 && adrFreqs[i] <= hiLim) {
      midRefSum += refLtasDb[i];
      midAdrSum += adrLtasDb[i];
      midCnt++;
    }
  }
  let allRefSum = 0;
  let allAdrSum = 0;
  for (let i = 0; i < adrFreqs.length; i++) {
    allRefSum += refLtasDb[i];
    allAdrSum += adrLtasDb[i];
  }
  const refMid = midCnt > 0 ? midRefSum / midCnt : allRefSum / Math.max(adrFreqs.length, 1);
  const adrMid = midCnt > 0 ? midAdrSum / midCnt : allAdrSum / Math.max(adrFreqs.length, 1);

  const B = adrFreqs.length;
  const rawDelta = new Float64Array(B);
  const w = new Float64Array(B);
  for (let i = 0; i < B; i++) {
    rawDelta[i] = refLtasDb[i] - refMid - (adrLtasDb[i] - adrMid);
    const fc = adrFreqs[i];
    let wi = 1.0;
    if (fc < 90.0) wi = Math.max(0.0, Math.pow(fc / 90.0, 2.0)) * 0.25;
    else if (fc > 6300.0) wi = Math.max(0.0, Math.min(1.0, (9000.0 - fc) / 2700.0)) * Math.pow(6300.0 / fc, 1.2);
    const relMin = Math.min(refLtasDb[i] - refMid, adrLtasDb[i] - adrMid);
    if (relMin < -28.0) wi *= Math.max(0.0, Math.min(1.0, (relMin + 40.0) / 12.0));
    w[i] = wi;
  }

  const tEff = Math.min(Math.max(refProfile.refActiveS ?? 3.5, 0.4), Math.max(tAdr, 0.4));
  const durScale = Math.pow(3.0 / Math.max(tEff, 0.6), 1.5);
  const lamD2 = 2.5 * durScale;
  const lamR = 0.04 * durScale;

  let deltaDb: Float64Array;
  if (B >= 3) {
    const A = new Float64Array(B * B);
    const rhs = new Float64Array(B);
    for (let i = 0; i < B; i++) {
      A[i * B + i] = w[i] + lamR;
      rhs[i] = w[i] * rawDelta[i];
    }
    for (let i = 0; i < B - 1; i++) {
      const wPair = Math.min(w[i], w[i + 1]);
      if (wPair < 0.35) {
        const ld1 = 2.5 * durScale * (1.0 - wPair / 0.35);
        A[i * B + i] += ld1;
        A[i * B + (i + 1)] -= ld1;
        A[(i + 1) * B + i] -= ld1;
        A[(i + 1) * B + (i + 1)] += ld1;
      }
    }
    for (let i = 0; i < B - 2; i++) {
      A[i * B + i] += lamD2;
      A[i * B + (i + 1)] -= 2 * lamD2;
      A[i * B + (i + 2)] += lamD2;
      A[(i + 1) * B + i] -= 2 * lamD2;
      A[(i + 1) * B + (i + 1)] += 4 * lamD2;
      A[(i + 1) * B + (i + 2)] -= 2 * lamD2;
      A[(i + 2) * B + i] += lamD2;
      A[(i + 2) * B + (i + 1)] -= 2 * lamD2;
      A[(i + 2) * B + (i + 2)] += lamD2;
    }
    deltaDb = solveSpdCholesky(A, rhs, B);
  } else {
    deltaDb = rawDelta.slice();
  }

  if (midCnt > 0) {
    let mSum = 0;
    for (let i = 0; i < B; i++) if (adrFreqs[i] >= 250 && adrFreqs[i] <= hiLim) mSum += deltaDb[i];
    const mMean = mSum / midCnt;
    for (let i = 0; i < B; i++) deltaDb[i] -= mMean;
  }
  const cap = Math.min(maxGainDb, 12.0);
  const invCap = 1 / Math.max(cap, 1e-6);
  for (let i = 0; i < B; i++) {
    deltaDb[i] = cap * Math.tanh(deltaDb[i] * eqStrength * invCap);
  }

  const nFft = sr <= 24000 ? 2048 : 4096;
  const nTaps = sr <= 24000 ? 1024 : 2048;
  const fftFreqs = rfftFreqs(nFft, sr);
  const logFft = Float64Array.from(fftFreqs, (f) => Math.log2(Math.max(f, 20)));
  const interpDb = interp1d(logFft, logAdrF, deltaDb, deltaDb[0], deltaDb[deltaDb.length - 1]);
  const mag = new Float64Array(interpDb.length);
  for (let k = 0; k < mag.length; k++) mag[k] = Math.pow(10, interpDb[k] / 20);

  const eqFir = minimumPhaseFirFromMag(mag, nTaps);
  const parametricEq = fitParametricBands(adrFreqs, deltaDb);
  return { eqFir, eqFreqs: adrFreqs, eqDeltaDb: deltaDb, parametricEq };
}

export function synthesizeRoomTone(
  ambientPsd: Float64Array,
  ambientFreqs: Float64Array,
  ambientRms: number,
  durationS = 60.0,
  sr = 48000,
  seed = 42,
  modDepths: [number, number, number] = [0.65, 0.45, 0.55]
): Float64Array {
  const nFft = sr <= 24000 ? 2048 : 4096;
  const nTotal = Math.max(nFft, Math.round(durationS * sr));
  if (ambientRms <= 1e-8) return new Float64Array(nTotal);

  const rng = makeRng(seed);
  const hop = nFft >> 2;
  const freqs = rfftFreqs(nFft, sr);
  const psdGrid = interp1d(freqs, ambientFreqs, ambientPsd, 0, 0);
  psdGrid[0] = 0;
  for (let k = 0; k < psdGrid.length; k++) if (psdGrid[k] < 0) psdGrid[k] = 0;

  // 1. Separate narrowband tonal peaks (> +6 dB above local 15-bin median in 40..min(8000, 0.45*sr) Hz)
  const stochPsd = psdGrid.slice();
  const tonalCands: Array<[number, number, number, number]> = [];
  let meanPsd = 0;
  for (let k = 0; k < psdGrid.length; k++) meanPsd += psdGrid[k];
  meanPsd = meanPsd / psdGrid.length + 1e-18;
  const fTonalMax = Math.min(8000.0, 0.45 * sr);
  const tmpMed = new Float64Array(15);
  for (let k = 1; k < freqs.length - 1; k++) {
    const fk = freqs[k];
    if (fk >= 40 && fk <= fTonalMax && psdGrid[k] > meanPsd * 1e-3) {
      const lo = Math.max(1, k - 7);
      const hi = Math.min(freqs.length - 1, k + 8);
      const len = hi - lo;
      for (let j = 0; j < len; j++) tmpMed[j] = psdGrid[lo + j];
      const sub = tmpMed.subarray(0, len);
      sub.sort();
      const med = len % 2 === 1 ? sub[len >> 1] : 0.5 * (sub[(len >> 1) - 1] + sub[len >> 1]);
      if (psdGrid[k] > 4.0 * Math.max(med, 1e-18)) {
        const prom = psdGrid[k] / Math.max(med, 1e-18);
        tonalCands.push([prom, k, psdGrid[k] - med, med]);
      }
    }
  }
  tonalCands.sort((a, b) => (b[0] !== a[0] ? b[0] - a[0] : a[1] - b[1]));
  const tonalBins: Array<[number, number]> = [];
  const nSel = Math.min(16, tonalCands.length);
  for (let ti = 0; ti < nSel; ti++) {
    const [, k, tPow, med] = tonalCands[ti];
    tonalBins.push([k, tPow]);
    stochPsd[k] = med;
  }

  const magGrid = new Float64Array(freqs.length);
  for (let k = 0; k < freqs.length; k++) magGrid[k] = Math.sqrt(Math.max(stochPsd[k], 0));

  // 2. Strictly periodic multi-band living air drift (integer cycles over nTotal -> exact wrap!)
  const nFrames = Math.ceil(nTotal / hop);
  const durEff = nTotal / sr;
  const baseRates: readonly (readonly number[])[] = [
    [0.055, 0.11, 0.19, 0.29],
    [0.065, 0.13, 0.21, 0.31],
    [0.075, 0.15, 0.23, 0.34],
  ];
  const bandCurves: Float64Array[] = [];
  for (let b = 0; b < 3; b++) {
    const depthDb = Math.max(0, Math.min(2.0, modDepths[b]));
    const curve = new Float64Array(nFrames);
    if (depthDb > 1e-4) {
      const acc = new Float64Array(nFrames);
      for (const rate of baseRates[b]) {
        const cyc = Math.max(1, Math.round(durEff * rate));
        const ph = rng.uniform() * 2 * Math.PI;
        const w = 1 / Math.sqrt(rate / 0.055);
        for (let f = 0; f < nFrames; f++) {
          acc[f] += Math.sin((2 * Math.PI * cyc * f) / nFrames + ph) * w;
        }
      }
      let meanA = 0;
      for (let f = 0; f < nFrames; f++) meanA += acc[f];
      meanA /= Math.max(1, nFrames);
      let varA = 0;
      for (let f = 0; f < nFrames; f++) {
        const d = acc[f] - meanA;
        varA += d * d;
      }
      const stdA = Math.sqrt(varA / Math.max(1, nFrames)) + 1e-12;
      for (let f = 0; f < nFrames; f++) {
        curve[f] = Math.max(-2.5, Math.min(2.5, (acc[f] / stdA) * depthDb));
      }
    }
    bandCurves.push(curve);
  }

  const wLow = new Float64Array(freqs.length);
  const wMid = new Float64Array(freqs.length);
  const wHigh = new Float64Array(freqs.length);
  for (let k = 0; k < freqs.length; k++) {
    const f = freqs[k];
    const wl = Math.max(0, Math.min(1, (320 - f) / 140));
    const wh = Math.max(0, Math.min(1, (f - 1400) / 800));
    wLow[k] = wl;
    wHigh[k] = wh;
    wMid[k] = Math.max(0, Math.min(1, 1 - wl - wh));
  }

  const win = new Float64Array(nFft);
  const winSq = new Float64Array(nFft);
  for (let i = 0; i < nFft; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nFft);
    win[i] = w;
    winSq[i] = w * w;
  }

  const out = new Float64Array(nTotal);
  const wSqAcc = new Float64Array(nTotal);
  const half = nFft >> 1;
  const reHalf = new Float64Array(half + 1);
  const imHalf = new Float64Array(half + 1);
  const zRe = new Float64Array(half);
  const zIm = new Float64Array(half);
  const frame = new Float64Array(nFft);

  const phaseLutN = 4096;
  const phaseCos = new Float64Array(phaseLutN);
  const phaseSin = new Float64Array(phaseLutN);
  const phaseStep = (2 * Math.PI) / phaseLutN;
  for (let i = 0; i < phaseLutN; i++) {
    phaseCos[i] = Math.cos(phaseStep * i);
    phaseSin[i] = Math.sin(phaseStep * i);
  }

  const c0 = bandCurves[0];
  const c1 = bandCurves[1];
  const c2 = bandCurves[2];
  for (let f = 0; f < nFrames; f++) {
    const d0 = c0[f];
    const d1 = c1[f];
    const d2 = c2[f];
    const g0 = Math.pow(10, d0 / 20);
    const g1 = Math.pow(10, d1 / 20);
    const g2 = Math.pow(10, d2 / 20);
    reHalf[0] = 0;
    imHalf[0] = 0;
    reHalf[half] = magGrid[half] * g2;
    imHalf[half] = 0;
    for (let k = 1; k < half; k++) {
      const pIdx = (rng.uniform() * phaseLutN) & 4095;
      const gain = wLow[k] * g0 + wMid[k] * g1 + wHigh[k] * g2;
      const m = magGrid[k] * gain;
      reHalf[k] = m * phaseCos[pIdx];
      imHalf[k] = m * phaseSin[pIdx];
    }
    irfftInto(reHalf, imHalf, nFft, zRe, zIm, frame);
    const start = (f * hop) % nTotal;
    for (let i = 0; i < nFft; i++) {
      const dst = start + i < nTotal ? start + i : start + i - nTotal;
      out[dst] += frame[i] * win[i];
      wSqAcc[dst] += winSq[i];
    }
  }

  for (let i = 0; i < nTotal; i++) {
    out[i] /= Math.sqrt(Math.max(wSqAcc[i], 1e-12));
  }

  // 3. Sum phase-coherent circular sinusoids for narrowband hums (zero OLA flutter & zero loop click!)
  const maxTonal = Math.min(16, tonalBins.length);
  for (let ti = 0; ti < maxTonal; ti++) {
    const [k, tPow] = tonalBins[ti];
    const cyc = Math.max(1, Math.round(freqs[k] * durEff));
    const amp = (2.0 / nFft) * Math.sqrt(Math.max(tPow, 0));
    const ph = rng.uniform() * 2 * Math.PI;
    const stepRad = (2 * Math.PI * cyc) / nTotal;
    for (let i = 0; i < nTotal; i++) {
      out[i] += amp * Math.cos(stepRad * i + ph);
    }
  }

  let e = 0;
  for (let i = 0; i < nTotal; i++) e += out[i] * out[i];
  const curRms = Math.sqrt(e / nTotal) + 1e-12;
  const scale = ambientRms / curRms;
  for (let i = 0; i < nTotal; i++) out[i] *= scale;
  return out;
}

export function matchAdr(
  refAudio: Float64Array | Float32Array,
  adrAudio: Float64Array | Float32Array,
  sr: number,
  opts: MatchOptions = {}
): MatchResult {
  const t0 = performance.now();
  const ref = refAudio instanceof Float64Array ? refAudio : Float64Array.from(refAudio);
  const adrRaw = adrAudio instanceof Float64Array ? adrAudio : Float64Array.from(adrAudio);
  if (adrRaw.length < Math.floor(0.1 * sr)) throw new Error("ADR audio too short");

  const eqStrength = opts.eqStrength ?? 1.0;
  const reverbStrength = opts.reverbStrength ?? 1.0;
  const roomToneStrength = opts.roomToneStrength ?? 1.0;
  const rt60Scale = opts.rt60Scale ?? 1.0;
  const drrOffsetDb = opts.drrOffsetDb ?? 0.0;
  const seed = opts.seed ?? 1337;
  const deroomStrength = opts.deroomStrength ?? 1.0;
  const deroomAuto = opts.deroomAuto ?? true;

  const dr = opts.cachedDereverbed ?? dereverbWpe(adrRaw, sr, Math.max(0, Math.min(1, deroomStrength)), deroomAuto);
  const adr = dr.audio;

  const baseProfile = opts.cachedProfile ?? estimateRoomProfile(ref, sr);
  const effectiveProfile: RoomProfile =
    rt60Scale === 1.0 && drrOffsetDb === 0.0
      ? baseProfile
      : {
          ...baseProfile,
          rt60Bands: Object.fromEntries(
            Object.entries(baseProfile.rt60Bands).map(([k, v]) => [Number(k), Math.max(0.08, Math.min(3.6, v * rt60Scale))])
          ),
          rt60SpeechMean: Math.max(0.08, Math.min(3.6, baseProfile.rt60SpeechMean * rt60Scale)),
          drrDb: Math.max(-10, Math.min(18, baseProfile.drrDb + drrOffsetDb)),
        };

  const irEff = synthesizeRoomIr(effectiveProfile, sr, seed);
  if (reverbStrength !== 1.0) {
    const revMult = Math.max(0, Math.min(1.5, reverbStrength));
    let normE = irEff[0] * irEff[0];
    for (let i = 1; i < irEff.length; i++) {
      irEff[i] *= revMult;
      normE += irEff[i] * irEff[i];
    }
    const invN = 1 / Math.sqrt(normE + 1e-15);
    for (let i = 0; i < irEff.length; i++) irEff[i] *= invN;
  }

  // Real-packed OLA convolution avoids 1M-pt FFTs on 10s @ 48 kHz clips
  const adrWet = fftConvolve(adr, irEff, adr.length);
  const { eqFir, eqFreqs, eqDeltaDb, parametricEq } = fitMinimumPhaseEq(effectiveProfile, adrWet, sr, eqStrength);
  const adrEqWet = fftConvolve(adrWet, eqFir, adr.length);
  const adrEq = fftConvolve(adr, eqFir, adr.length);
  const wetOnly = new Float64Array(adr.length);
  const d0 = irEff[0];
  for (let i = 0; i < adr.length; i++) wetOnly[i] = adrEqWet[i] - d0 * adrEq[i];

  const adrSpRms = activeSpeechRms(adrEqWet, sr, 0);
  const gain = effectiveProfile.speechRms / Math.max(adrSpRms, 1e-8);
  for (let i = 0; i < adrEqWet.length; i++) {
    adrEqWet[i] *= gain;
    wetOnly[i] *= gain;
  }

  const bedDur = opts.roomToneDurationS ?? Math.max(adr.length / sr, 1.0);
  const targetAmbRms = effectiveProfile.ambientRms * Math.max(0, Math.min(2.0, roomToneStrength));
  const roomToneBed = synthesizeRoomTone(
    effectiveProfile.ambientPsd,
    effectiveProfile.ambientFreqs,
    targetAmbRms,
    bedDur,
    sr,
    seed + 17,
    effectiveProfile.ambientModDb ?? [0.65, 0.45, 0.55]
  );

  let bedMixScale = 1.0;
  const frameLenP = Math.max(64, Math.round(0.02 * sr));
  const nFp = Math.floor(adrEq.length / frameLenP);
  if (nFp >= 8 && targetAmbRms > 1e-8) {
    const dirScale = gain * d0;
    const fpSrc = new Float64Array(nFp);
    for (let f = 0; f < nFp; f++) {
      let s = 0;
      const base = f * frameLenP;
      for (let i = 0; i < frameLenP; i++) {
        const v = adrEq[base + i] * dirScale;
        s += v * v;
      }
      fpSrc[f] = s / frameLenP;
    }
    fpSrc.sort();
    const spP = percentile(fpSrc, 90);
    const kLow = Math.max(2, Math.round(0.04 * nFp));
    let pLowSrc = 0;
    for (let i = 0; i < kLow; i++) pLowSrc += fpSrc[i];
    pLowSrc /= kLow;
    const isStationaryFloor = fpSrc[kLow - 1] <= 4.0 * Math.max(fpSrc[0], 1e-18);
    if (
      isStationaryFloor &&
      pLowSrc < 0.04 * spP &&
      (effectiveProfile.ambientSnrDb < 26.0 || pLowSrc > 0.004 * spP)
    ) {
      const pTgt = targetAmbRms * targetAmbRms;
      bedMixScale = Math.max(0.35, Math.sqrt(Math.max(0.0, pTgt - pLowSrc) / Math.max(pTgt, 1e-18)));
    }
  }

  const matchedAudio = new Float64Array(adr.length);
  let pk = 0;
  for (let i = 0; i < adr.length; i++) {
    const v = adrEqWet[i] + roomToneBed[i % roomToneBed.length] * bedMixScale;
    matchedAudio[i] = v;
    const av = Math.abs(v);
    if (av > pk) pk = av;
  }
  if (pk > 0.98) {
    const s = 0.98 / pk;
    for (let i = 0; i < matchedAudio.length; i++) {
      matchedAudio[i] *= s;
      wetOnly[i] *= s;
    }
  }

  return {
    matchedAudio,
    wetReverbOnly: wetOnly,
    roomIr: irEff,
    eqFir,
    eqFreqs,
    eqDeltaDb,
    parametricEq,
    roomToneBed,
    profile: effectiveProfile,
    sampleRate: sr,
    solveTimeMs: performance.now() - t0,
    deroomApplied: dr.effectiveStrength,
    sourceWpeDb: dr.sourceWpeDb,
    bedMixScale,
  };
}

export interface MultichannelMatchResult {
  matchedChannels: Float64Array[];
  wetChannels: Float64Array[];
  irChannels: Float64Array[];
  roomToneChannels: Float64Array[];
  channelResults: MatchResult[];
  sampleRate: number;
  channels: number;
  solveTimeMs: number;
}

export function matchAdrMultichannel(
  refChannels: Float64Array[],
  adrChannels: Float64Array[],
  sr: number,
  opts: MatchOptions & { cachedProfiles?: RoomProfile[]; cachedDereverbedList?: DereverbResult[] } = {}
): MultichannelMatchResult {
  const t0 = performance.now();
  const cRef = refChannels.length;
  const cAdr = adrChannels.length;
  if (cRef === 0 || cAdr === 0) throw new Error("Empty channel list");
  const nCh = Math.max(cRef, cAdr);
  const baseSeed = opts.seed ?? 1337;

  const channelResults: MatchResult[] = [];
  // Pre-estimate unscaled base profile once for 1-ch ref so rt60Scale/drrOffsetDb never double-apply!
  let sharedBase: RoomProfile | undefined;
  if (cRef === 1) {
    sharedBase =
      opts.cachedProfiles && opts.cachedProfiles.length > 0
        ? opts.cachedProfiles[0]
        : opts.cachedProfile ?? estimateRoomProfile(refChannels[0], sr);
  }
  for (let ch = 0; ch < nCh; ch++) {
    const rCh = refChannels[ch < cRef ? ch : 0];
    const aCh = adrChannels[ch < cAdr ? ch : 0];
    const cached =
      cRef === 1
        ? sharedBase
        : opts.cachedProfiles && ch < opts.cachedProfiles.length
          ? opts.cachedProfiles[ch]
          : undefined;
    const cachedDr =
      opts.cachedDereverbedList && ch < opts.cachedDereverbedList.length
        ? opts.cachedDereverbedList[ch]
        : undefined;
    const res = matchAdr(rCh, aCh, sr, {
      ...opts,
      seed: baseSeed + ch * 101,
      cachedProfile: cached,
      cachedDereverbed: cachedDr,
    });
    channelResults.push(res);
  }

  let maxIr = 0;
  let maxBed = 0;
  for (const r of channelResults) {
    if (r.roomIr.length > maxIr) maxIr = r.roomIr.length;
    if (r.roomToneBed.length > maxBed) maxBed = r.roomToneBed.length;
  }
  const irChannels = channelResults.map((r) => {
    if (r.roomIr.length === maxIr) return r.roomIr;
    const padded = new Float64Array(maxIr);
    padded.set(r.roomIr);
    return padded;
  });
  const roomToneChannels = channelResults.map((r) => {
    if (r.roomToneBed.length === maxBed) return r.roomToneBed;
    const padded = new Float64Array(maxBed);
    padded.set(r.roomToneBed);
    return padded;
  });

  return {
    matchedChannels: channelResults.map((r) => r.matchedAudio),
    wetChannels: channelResults.map((r) => r.wetReverbOnly),
    irChannels,
    roomToneChannels,
    channelResults,
    sampleRate: sr,
    channels: nCh,
    solveTimeMs: performance.now() - t0,
  };
}
