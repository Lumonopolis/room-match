import {
  computeThirdOctaveLtas,
  decodeWavWithMeta,
  dereverbWpe,
  encodeWav,
  estimateRoomProfile,
  formatParametricEqJson,
  matchAdr,
  matchAdrMultichannel,
  resampleLinearSinc,
  rescaleBextChunk,
  synthesizeRoomTone,
  type DereverbResult,
  type MatchResult,
  type MultichannelMatchResult,
  type RoomProfile,
} from "@lumonopolis/room-match";
import { renderDrawings, drawWaveform, seekFraction } from "./drawings";
import { createRulers, selectSheet } from "./survey";
import "./style.css";

type MonitorMode = "raw_cut" | "matched_cut" | "dry" | "ref" | "matched" | "tone";
type PresetKey = "adr" | "boom_lav" | "doc";
type SpliceLayout = "insert" | "cut";

interface PresetConfig {
  refUrl: string;
  adrUrl: string;
  layout: SpliceLayout;
  splitSec: number | null;
  pauseSec: number;
}

interface SpliceInfo {
  layout: SpliceLayout;
  spliceStartSec: number;
  spliceEndSec: number;
  pauseEndSec: number | null;
  rawMono: Float64Array;
  matchedMono: Float64Array;
  rawChannels: Float64Array[];
  matchedChannels: Float64Array[];
}

const WORK_SR = 48000;

const PRESETS: Record<PresetKey, PresetConfig> = {
  adr: { refUrl: "./demos/adr_ref.mp3", adrUrl: "./demos/adr_adr.mp3", layout: "insert", splitSec: 2.7, pauseSec: 0 },
  boom_lav: {
    refUrl: "./demos/boom_lav_ref.mp3",
    adrUrl: "./demos/boom_lav_adr.mp3",
    layout: "cut",
    splitSec: null,
    pauseSec: 0.55,
  },
  doc: { refUrl: "./demos/doc_ref.mp3", adrUrl: "./demos/doc_adr.mp3", layout: "insert", splitSec: 2.31, pauseSec: 0 },
};

interface StudioState {
  preset: PresetKey | "custom";
  sr: number;
  refAudio: Float64Array | null;
  adrAudio: Float64Array | null;
  refChannels: Float64Array[] | null;
  adrChannels: Float64Array[] | null;
  adrBextChunk: Uint8Array | null;
  baseProfile: RoomProfile | null;
  baseProfiles: RoomProfile[] | null;
  cachedDereverbed: DereverbResult | null;
  cachedDereverbedList: DereverbResult[] | null;
  cachedDeroomStrength: number;
  result: MatchResult | null;
  multiResult: MultichannelMatchResult | null;
  splice: SpliceInfo | null;
  dryLtas: Float64Array | null;
  matchedLtas: Float64Array | null;
  mode: MonitorMode;
  playing: boolean;
  playOffset: number;
  playStartCtxTime: number;
  deroomStrength: number;
  eqStrength: number;
  reverbStrength: number;
  roomToneStrength: number;
  rt60Scale: number;
  drrOffsetDb: number;
}

const state: StudioState = {
  preset: "adr",
  sr: WORK_SR,
  refAudio: null,
  adrAudio: null,
  refChannels: null,
  adrChannels: null,
  adrBextChunk: null,
  baseProfile: null,
  baseProfiles: null,
  cachedDereverbed: null,
  cachedDereverbedList: null,
  cachedDeroomStrength: -1,
  result: null,
  multiResult: null,
  splice: null,
  dryLtas: null,
  matchedLtas: null,
  mode: "matched_cut",
  playing: false,
  playOffset: 0,
  playStartCtxTime: 0,
  deroomStrength: 1.0,
  eqStrength: 1.0,
  reverbStrength: 1.0,
  roomToneStrength: 1.0,
  rt60Scale: 1.0,
  drrOffsetDb: 0.0,
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const waveCanvas = $<HTMLCanvasElement>("wave-canvas");
const playBtn = $<HTMLButtonElement>("play-btn");
const timecodeEl = $("timecode");
const status = $("status");
const subtitle = status.textContent;
const modes = document.querySelectorAll<HTMLButtonElement>("[data-mode]");
let audioCtx: AudioContext | null = null;
let currentSource: AudioBufferSourceNode | null = null;
let rafId = 0;
let messageTimer = 0;
let sliderDebounce = 0;

function message(text: string) {
  window.clearTimeout(messageTimer);
  status.textContent = text;
  status.classList.add("message");
  messageTimer = window.setTimeout(() => {
    status.textContent = subtitle;
    status.classList.remove("message");
  }, 2500);
}

function setTransport(playing: boolean) {
  playBtn.setAttribute("aria-pressed", String(playing));
  playBtn.setAttribute("aria-label", playing ? "Pause" : "Play");
}

function getAudioContext(): AudioContext {
  if (!audioCtx) {
    const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    audioCtx = new Ctor({ sampleRate: WORK_SR });
  }
  if (audioCtx.state === "suspended") void audioCtx.resume();
  return audioCtx;
}

async function decodeAudioBytes(buf: ArrayBuffer): Promise<{
  samples: Float64Array;
  channels: Float64Array[];
  sampleRate: number;
  bextChunk: Uint8Array | null;
}> {
  const bytes = new Uint8Array(buf);
  // Fast native WAV path (zero codec dependency, exact 24-bit precision, preserves BWF bext + 2-ch Boom+Lav)
  if (
    bytes.length > 44 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46
  ) {
    try {
      const dec = decodeWavWithMeta(bytes);
      if (dec.sampleRate !== WORK_SR) {
        const chResamp = dec.channels.map((c) => resampleLinearSinc(c, dec.sampleRate, WORK_SR));
        return {
          samples: resampleLinearSinc(dec.samples, dec.sampleRate, WORK_SR),
          channels: chResamp,
          sampleRate: WORK_SR,
          bextChunk: rescaleBextChunk(dec.meta.bextChunk, dec.sampleRate, WORK_SR),
        };
      }
      return {
        samples: dec.samples,
        channels: dec.channels,
        sampleRate: WORK_SR,
        bextChunk: dec.meta.bextChunk,
      };
    } catch (err) {
      if (!(err instanceof Error && err.message.startsWith("Unsupported WAV format"))) throw err;
    }
  }

  // Browser native MP3/OGG/M4A/FLAC decoder via OfflineAudioContext (works even before user gesture)
  const offline = new OfflineAudioContext(1, 1, WORK_SR);
  const decoded = await offline.decodeAudioData(buf.slice(0));
  const n = decoded.length;
  const mono = new Float64Array(n);
  const nCh = decoded.numberOfChannels;
  const rawChs: Float64Array[] = [];
  for (let c = 0; c < nCh; c++) {
    const ch = decoded.getChannelData(c);
    const f64 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      f64[i] = ch[i];
      mono[i] += ch[i] / nCh;
    }
    rawChs.push(decoded.sampleRate !== WORK_SR ? resampleLinearSinc(f64, decoded.sampleRate, WORK_SR) : f64);
  }
  const samples = decoded.sampleRate !== WORK_SR ? resampleLinearSinc(mono, decoded.sampleRate, WORK_SR) : mono;
  return { samples, channels: rawChs, sampleRate: WORK_SR, bextChunk: null };
}

function xfadeConcat(parts: Float64Array[], sr: number, xfMs = 26): Float64Array {
  const xf = Math.round((xfMs * sr) / 1000);
  let out = parts[0].slice();
  for (let p = 1; p < parts.length; p++) {
    const nxt = parts[p];
    const rawN = Math.min(xf, Math.floor(out.length / 3), Math.floor(nxt.length / 3));
    const n = rawN > 2 ? rawN : 0;
    const merged = new Float64Array(out.length + nxt.length - n);
    if (n > 0) {
      merged.set(out.subarray(0, out.length - n), 0);
      const base = out.length - n;
      for (let i = 0; i < n; i++) {
        const ang = (0.5 * Math.PI * i) / (n - 1);
        merged[base + i] = out[base + i] * Math.cos(ang) + nxt[i] * Math.sin(ang);
      }
      merged.set(nxt.subarray(n), out.length);
    } else {
      merged.set(out, 0);
      merged.set(nxt, out.length);
    }
    out = merged;
  }
  return out;
}

function rmsOf(x: Float64Array): number {
  let e = 1e-18;
  for (let i = 0; i < x.length; i++) e += x[i] * x[i];
  return Math.sqrt(e / Math.max(1, x.length));
}

function findQuietMidpoint(ref: Float64Array, sr: number): number | null {
  const dur = ref.length / sr;
  if (dur < 2.2) return null;
  const lo = Math.floor(ref.length * 0.28);
  const hi = Math.floor(ref.length * 0.72);
  const win = Math.max(1, Math.round(0.08 * sr));
  const step = Math.max(1, Math.round(0.02 * sr));
  const fullRms = rmsOf(ref);
  let bestPos = -1;
  let bestRms = Infinity;
  for (let i = lo; i + win < hi; i += step) {
    let e = 0;
    for (let j = i; j < i + win; j++) e += ref[j] * ref[j];
    const r = Math.sqrt(e / win);
    if (r < bestRms) {
      bestRms = r;
      bestPos = i + (win >> 1);
    }
  }
  return bestPos > 0 && bestRms < fullRms * 0.35 ? bestPos / sr : null;
}

function buildSplicePreview(
  refChs: Float64Array[],
  adrChs: Float64Array[],
  matchedChs: Float64Array[],
  toneChs: Float64Array[],
  sr: number
): SpliceInfo {
  const nCh = Math.max(refChs.length, adrChs.length, matchedChs.length);
  const ref0 = refChs[0];
  let layout: SpliceLayout = "cut";
  let splitSec: number | null = null;
  let pauseSec = 0.55;

  if (state.preset !== "custom") {
    const cfg = PRESETS[state.preset];
    layout = cfg.layout;
    splitSec = cfg.splitSec;
    pauseSec = cfg.pauseSec;
  } else {
    const autoSplit = findQuietMidpoint(ref0, sr);
    if (autoSplit !== null) {
      layout = "insert";
      splitSec = autoSplit;
    } else {
      layout = "cut";
      pauseSec = 0.45;
    }
  }

  const rawChannels: Float64Array[] = [];
  const matchedChannels: Float64Array[] = [];
  let spliceStartSec = 0;
  let spliceEndSec = 0;
  let pauseEndSec: number | null = null;
  const xfMs = 26;

  for (let c = 0; c < nCh; c++) {
    const r = refChs[Math.min(c, refChs.length - 1)];
    const a = adrChs[Math.min(c, adrChs.length - 1)];
    const m = matchedChs[Math.min(c, matchedChs.length - 1)];
    const t = toneChs[Math.min(c, toneChs.length - 1)];

    // Match raw dry RMS to location RMS so A/B compares acoustics/EQ/tone honestly (zero loudness trick)
    const refLevel = layout === "insert" && splitSec !== null
      ? rmsOf(r.subarray(0, Math.min(r.length, Math.round(splitSec * sr))))
      : rmsOf(r);
    const scaleDry = Math.min(4.0, Math.max(0.25, refLevel / (rmsOf(a) + 1e-12)));
    const aNorm = new Float64Array(a.length);
    for (let i = 0; i < a.length; i++) aNorm[i] = Math.max(-0.96, Math.min(0.96, a[i] * scaleDry));

    if (layout === "insert" && splitSec !== null) {
      const sIdx = Math.max(Math.round(0.2 * sr), Math.min(r.length - Math.round(0.2 * sr), Math.round(splitSec * sr)));
      const pre = r.subarray(0, sIdx);
      const post = r.subarray(sIdx);
      const rawC = xfadeConcat([pre, aNorm, post], sr, xfMs);
      const matC = xfadeConcat([pre, m, post], sr, xfMs);
      rawChannels.push(rawC);
      matchedChannels.push(matC);
      if (c === 0) {
        const xfS = Math.min(Math.round((xfMs * sr) / 1000), Math.floor(pre.length / 3), Math.floor(aNorm.length / 3)) / sr;
        spliceStartSec = Math.max(0, pre.length / sr - xfS * 0.5);
        spliceEndSec = Math.min(rawC.length / sr, (pre.length + aNorm.length) / sr - xfS * 1.5);
        pauseEndSec = null;
      }
    } else {
      const pLen = Math.max(1, Math.round(pauseSec * sr));
      const deadGap = new Float64Array(pLen);
      const toneGap = new Float64Array(pLen);
      for (let i = 0; i < pLen; i++) toneGap[i] = t[i % t.length];
      const rawC = xfadeConcat([r, deadGap, aNorm], sr, xfMs);
      const matC = xfadeConcat([r, toneGap, m], sr, xfMs);
      rawChannels.push(rawC);
      matchedChannels.push(matC);
      if (c === 0) {
        const xfN = Math.min(Math.round((xfMs * sr) / 1000), Math.floor(r.length / 3), Math.floor(pLen / 3));
        const xfS = (xfN > 2 ? xfN : 0) / sr;
        spliceStartSec = Math.max(0, r.length / sr - xfS * 0.5);
        pauseEndSec = Math.min(rawC.length / sr, (r.length + pLen) / sr - xfS * 1.5);
        spliceEndSec = rawC.length / sr;
      }
    }
  }

  const mixMono = (chs: Float64Array[]): Float64Array => {
    if (chs.length === 1) return chs[0];
    const out = new Float64Array(chs[0].length);
    for (let i = 0; i < out.length; i++) {
      let s = 0;
      for (let c = 0; c < chs.length; c++) s += chs[c][i];
      out[i] = s / chs.length;
    }
    return out;
  };

  return {
    layout,
    spliceStartSec,
    spliceEndSec,
    pauseEndSec,
    rawMono: mixMono(rawChannels),
    matchedMono: mixMono(matchedChannels),
    rawChannels,
    matchedChannels,
  };
}

function getMonitorChannels(mode: MonitorMode): Float64Array[] | null {
  if (mode === "raw_cut") return state.splice?.rawChannels ?? null;
  if (mode === "matched_cut") return state.splice?.matchedChannels ?? null;
  if (mode === "dry") return state.adrChannels ?? (state.adrAudio ? [state.adrAudio] : null);
  if (mode === "ref") return state.refChannels ?? (state.refAudio ? [state.refAudio] : null);
  if (mode === "matched") {
    if (state.multiResult) return state.multiResult.matchedChannels;
    return state.result ? [state.result.matchedAudio] : null;
  }
  if (mode === "tone") {
    if (state.multiResult) return state.multiResult.roomToneChannels;
    return state.result ? [state.result.roomToneBed] : null;
  }
  return null;
}

function getMonitorSignal(mode: MonitorMode): Float64Array | null {
  if (mode === "raw_cut") return state.splice?.rawMono ?? null;
  if (mode === "matched_cut") return state.splice?.matchedMono ?? null;
  if (mode === "dry") return state.adrAudio;
  if (mode === "ref") return state.refAudio;
  if (mode === "matched") return state.result?.matchedAudio ?? null;
  if (mode === "tone") return state.result?.roomToneBed ?? null;
  return null;
}

function disconnect() {
  cancelAnimationFrame(rafId);
  if (!currentSource) return;
  currentSource.onended = null;
  currentSource.stop();
  currentSource.disconnect();
  currentSource = null;
}

function stopPlayback(resetPos = false) {
  state.playOffset = resetPos ? 0 : currentPlayTime();
  disconnect();
  state.playing = false;
  setTransport(false);
  updateTimecode();
}

function startPlayback(offsetSec?: number): void {
  const chs = getMonitorChannels(state.mode);
  if (!chs || chs.length === 0 || chs[0].length === 0) return;
  const ctx = getAudioContext();
  disconnect();
  const len = chs[0].length;
  const dur = len / state.sr;
  const position = offsetSec ?? state.playOffset;
  const off = position >= dur && offsetSec === undefined ? 0 : Math.max(0, Math.min(dur - 0.02, position));
  const ab = ctx.createBuffer(chs.length, len, state.sr);
  for (let c = 0; c < chs.length; c++) {
    const dst = ab.getChannelData(c);
    const srcArr = chs[c];
    for (let i = 0; i < len; i++) dst[i] = srcArr[i];
  }

  const src = ctx.createBufferSource();
  src.buffer = ab;
  src.loop = state.mode === "tone";
  src.connect(ctx.destination);
  src.onended = () => {
    if (currentSource === src) stopPlayback(true);
  };
  currentSource = src;
  state.playOffset = off;
  state.playStartCtxTime = ctx.currentTime - off;
  state.playing = true;
  setTransport(true);
  src.start(0, off);
  tickPlayback();
}

function currentPlayTime(): number {
  const sig = getMonitorSignal(state.mode);
  if (!sig) return 0;
  const dur = sig.length / state.sr;
  if (!state.playing || !audioCtx) return Math.min(state.playOffset, dur);
  const raw = audioCtx.currentTime - state.playStartCtxTime;
  return state.mode === "tone" ? raw % dur : Math.min(raw, dur);
}

function updateTimecode() {
  const t = currentPlayTime();
  const tenths = Math.round(t * 10);
  const secs = ((tenths % 600) / 10).toFixed(1).padStart(4, "0");
  timecodeEl.textContent = Math.floor(tenths / 600) + ":" + secs;
  waveCanvas.setAttribute("aria-valuenow", t.toFixed(2));
  waveCanvas.setAttribute("aria-valuetext", timecodeEl.textContent);
  if (state.result) drawWaveform(t);
}

function tickPlayback() {
  if (!state.playing) return;
  updateTimecode();
  rafId = requestAnimationFrame(tickPlayback);
}

function drawAll() {
  const signal = getMonitorSignal(state.mode);
  if (!signal || !state.result) return;
  waveCanvas.setAttribute("aria-valuemax", (signal.length / state.sr).toFixed(2));
  renderDrawings({
    result: state.result, dryLtas: state.dryLtas, matchedLtas: state.matchedLtas,
    dry: state.adrAudio, ref: state.refAudio, signal, sr: state.sr, preset: state.preset,
    mode: state.mode, splice: state.splice, posSec: currentPlayTime(),
  });
}

function runSolve(reanalyze: boolean): void {
  if (!state.refAudio || !state.adrAudio) return;
  const t0 = performance.now();
  const refChs = state.refChannels && state.refChannels.length > 0 ? state.refChannels : [state.refAudio];
  const adrChs = state.adrChannels && state.adrChannels.length > 0 ? state.adrChannels : [state.adrAudio];
  const isMulti = refChs.length > 1 || adrChs.length > 1;
  const bedDur = Math.max(4.5, state.adrAudio.length / state.sr);

  let res: MatchResult;
  if (isMulti) {
    if (reanalyze || !state.baseProfiles) {
      state.baseProfiles = refChs.map((c) => estimateRoomProfile(c, state.sr));
      state.baseProfile = state.baseProfiles[0];
      state.dryLtas = computeThirdOctaveLtas(adrChs[0], state.sr).bandDb;
    }
    const nOut = Math.max(refChs.length, adrChs.length);
    if (
      reanalyze ||
      !state.cachedDereverbedList ||
      state.cachedDereverbedList.length !== nOut ||
      Math.abs(state.cachedDeroomStrength - state.deroomStrength) > 1e-6
    ) {
      state.cachedDereverbedList = Array.from({ length: nOut }, (_, ch) =>
        dereverbWpe(adrChs[ch < adrChs.length ? ch : 0], state.sr, state.deroomStrength, true)
      );
      state.cachedDeroomStrength = state.deroomStrength;
    }
    const mres = matchAdrMultichannel(refChs, adrChs, state.sr, {
      deroomStrength: state.deroomStrength,
      deroomAuto: true,
      cachedDereverbedList: state.cachedDereverbedList,
      eqStrength: state.eqStrength,
      reverbStrength: state.reverbStrength,
      roomToneStrength: state.roomToneStrength,
      rt60Scale: state.rt60Scale,
      drrOffsetDb: state.drrOffsetDb,
      roomToneDurationS: bedDur,
      cachedProfiles: state.baseProfiles,
    });
    state.multiResult = mres;
    res = mres.channelResults[0];
  } else {
    state.multiResult = null;
    if (reanalyze || !state.baseProfile) {
      state.baseProfile = estimateRoomProfile(state.refAudio, state.sr);
      state.baseProfiles = [state.baseProfile];
      state.dryLtas = computeThirdOctaveLtas(state.adrAudio, state.sr).bandDb;
    }
    if (reanalyze || !state.cachedDereverbed || Math.abs(state.cachedDeroomStrength - state.deroomStrength) > 1e-6) {
      state.cachedDereverbed = dereverbWpe(state.adrAudio, state.sr, state.deroomStrength, true);
      state.cachedDeroomStrength = state.deroomStrength;
    }
    res = matchAdr(state.refAudio, state.adrAudio, state.sr, {
      deroomStrength: state.deroomStrength,
      deroomAuto: true,
      cachedDereverbed: state.cachedDereverbed,
      eqStrength: state.eqStrength,
      reverbStrength: state.reverbStrength,
      roomToneStrength: state.roomToneStrength,
      rt60Scale: state.rt60Scale,
      drrOffsetDb: state.drrOffsetDb,
      roomToneDurationS: bedDur,
      cachedProfile: state.baseProfile,
    });
  }
  const totalMs = performance.now() - t0;
  res.solveTimeMs = totalMs;
  state.result = res;
  state.matchedLtas = computeThirdOctaveLtas(res.matchedAudio, state.sr, res.profile.ambientPsd).bandDb;
  const matchedChs = state.multiResult ? state.multiResult.matchedChannels : [res.matchedAudio];
  const toneChs = state.multiResult ? state.multiResult.roomToneChannels : [res.roomToneBed];
  state.splice = buildSplicePreview(refChs, adrChs, matchedChs, toneChs, state.sr);

  const signed = (n: number) => (n >= 0 ? "+" : "−") + Math.abs(n).toFixed(1);
  $("m-rt60").textContent = res.profile.rt60SpeechMean.toFixed(2) + " S";
  $("m-drr").textContent = signed(res.profile.drrDb) + " DB";
  $("m-c50").textContent = signed(res.profile.c50Db);
  $("m-snr").textContent = res.profile.ambientSnrDb.toFixed(0) + " DB";
  const nOutCh = state.multiResult?.channels ?? 1;
  $("export-title").textContent = ["Export", "48 kHz", nOutCh > 1 && nOutCh + " CH", state.adrBextChunk && "BWF"]
    .filter(Boolean).join(" · ");
  rulers.deroom.title = res.deroomApplied < 0.01 ? "De-room bypassed" : "De-room applied " + Math.round(res.deroomApplied * 100) + "%";
  (window as unknown as Record<string, unknown>).__roomMatchState = {
    preset: state.preset,
    get mode() { return state.mode; },
    sr: state.sr,
    channels: nOutCh,
    hasBwf: Boolean(state.adrBextChunk),
    deroomApplied: Number(res.deroomApplied.toFixed(3)),
    sourceWpeDb: Number(res.sourceWpeDb.toFixed(2)),
    solveMs: Math.round(totalMs),
    rt60: Number(res.profile.rt60SpeechMean.toFixed(3)),
    drr: Number(res.profile.drrDb.toFixed(2)),
    c50: Number(res.profile.c50Db.toFixed(2)),
    snr: Number(res.profile.ambientSnrDb.toFixed(1)),
    earlyTaps: res.profile.earlyTaps?.length ?? 0,
    matchedLen: res.matchedAudio.length,
    spliceLen: state.splice?.matchedMono.length ?? 0,
    spliceLayout: state.splice?.layout ?? null,
    wetLen: res.wetReverbOnly.length,
    irLen: res.roomIr.length,
    eqBands: res.parametricEq.length,
  };

  drawAll();
  if (state.playing && (state.mode === "matched_cut" || state.mode === "matched" || state.mode === "tone")) {
    const sig = getMonitorSignal(state.mode);
    const dur = sig && sig.length > 0 ? sig.length / state.sr : 0;
    const pos = currentPlayTime();
    if (state.mode !== "tone" && dur > 0 && pos >= dur - 0.02) {
      stopPlayback(true);
    } else {
      startPlayback(pos);
    }
  }
}

const rulers = createRulers(() => {
  readRulers();
  window.clearTimeout(sliderDebounce);
  sliderDebounce = window.setTimeout(applyRulers, 60);
});

function applyRulers() {
  if (!sliderDebounce) return;
  window.clearTimeout(sliderDebounce);
  sliderDebounce = 0;
  runSolve(false);
}

function readRulers() {
  state.deroomStrength = Number(rulers.deroom.value) / 100;
  state.eqStrength = Number(rulers.eq.value) / 100;
  state.reverbStrength = Number(rulers.rev.value) / 100;
  state.roomToneStrength = Number(rulers.tone.value) / 100;
  state.rt60Scale = Number(rulers.rt60.value) / 100;
  state.drrOffsetDb = Number(rulers.drr.value);
}

function resetRulers() {
  window.clearTimeout(sliderDebounce);
  sliderDebounce = 0;
  for (const ruler of Object.values(rulers)) ruler.dispatchEvent(new Event("reset"));
  readRulers();
}

$("reset-btn").onclick = () => {
  resetRulers();
  runSolve(false);
};

const loads = { ref: 0, adr: 0 };
async function loadPreset(key: PresetKey, urls: Pick<PresetConfig, "refUrl" | "adrUrl"> = PRESETS[key]) {
  const refRequest = ++loads.ref, adrRequest = ++loads.adr;
  stopPlayback(true);
  const decode = async (url: string) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Cannot load " + key + " (" + response.status + ")");
    return decodeAudioBytes(await response.arrayBuffer());
  };
  const [ref, adr] = await Promise.all([decode(urls.refUrl), decode(urls.adrUrl)]);
  if (refRequest !== loads.ref || adrRequest !== loads.adr) return;
  stopPlayback(true);
  state.preset = key;
  state.refAudio = ref.samples;
  state.adrAudio = adr.samples;
  state.refChannels = [ref.samples];
  state.adrChannels = [adr.samples];
  state.adrBextChunk = null;
  for (const source of ["ref", "adr"]) {
    const button = $("load-" + source);
    button.removeAttribute("title");
    button.dispatchEvent(new Event("dragleave"));
  }
  resetRulers();
  runSolve(true);
  selectSheet(key);
}

document.querySelectorAll<HTMLButtonElement>("[data-preset]").forEach(button => {
  button.onclick = () => {
    const key = button.dataset.preset as StudioState["preset"];
    if (key === "custom") $("ref-file").click();
    else void loadPreset(key).catch(error => message(error.message));
  };
});

function showMode(mode: MonitorMode) {
  state.mode = mode;
  modes.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.mode === mode)));
  const solo = { dry: "dry pickup", matched: "matched pickup", ref: "location", tone: "room tone" };
  $("section-caption").textContent = "· " + (mode === "raw_cut" || mode === "matched_cut"
    ? (innerWidth < 400 ? "splice" : "splice in context") : solo[mode]);
  drawAll();
}

modes.forEach(button => {
  button.onclick = () => {
    const next = button.dataset.mode as MonitorMode;
    const prev = state.mode;
    if (next === prev) return;
    const pair = (mode: MonitorMode) => mode.endsWith("_cut") ? "cut"
      : mode === "dry" || mode === "matched" ? "pickup" : mode;
    const offset = pair(next) === pair(prev) ? currentPlayTime() : 0;
    const playing = state.playing;
    if (playing) stopPlayback();
    state.playOffset = offset;
    showMode(next);
    if (playing) startPlayback(offset);
    else updateTimecode();
  };
});

playBtn.onclick = () => state.playing ? stopPlayback() : startPlayback();
window.addEventListener("keydown", e => {
  if (e.code === "Space" && !e.repeat && !(e.target instanceof HTMLButtonElement)) {
    e.preventDefault();
    playBtn.click();
  }
});

function seek(seconds: number) {
  const signal = getMonitorSignal(state.mode);
  if (!signal) return;
  const pos = Math.max(0, Math.min(signal.length / state.sr, seconds));
  if (state.playing) startPlayback(pos);
  else {
    state.playOffset = pos;
    updateTimecode();
  }
}
waveCanvas.onclick = e => seek(seekFraction(e.clientX) * (getMonitorSignal(state.mode)?.length ?? 0) / state.sr);
waveCanvas.onkeydown = e => {
  const t = currentPlayTime();
  const positions: Record<string, number> = {
    ArrowLeft: t - .1, ArrowRight: t + .1, ArrowDown: t - .1, ArrowUp: t + .1,
    PageDown: t - 1, PageUp: t + 1, Home: 0, End: Infinity,
  };
  if (e.key in positions) {
    e.preventDefault();
    seek(positions[e.key]);
  }
};

for (const source of ["ref", "adr"] as const) {
  const input = $<HTMLInputElement>(source + "-file");
  const button = $("load-" + source);
  const label = button.textContent!;
  let feedback = 0;
  function reset() {
    button.classList.remove("over");
    button.textContent = label;
  }
  async function load(file: File) {
    const request = ++loads[source];
    window.clearTimeout(feedback);
    reset();
    button.textContent = "Reading...";
    try {
      const dec = await decodeAudioBytes(await file.arrayBuffer());
      if (request !== loads[source]) return;
      const minimum = source === "ref" ? .4 : .1;
      if (dec.samples.length < minimum * state.sr) throw new Error("Needs at least " + minimum + " s");
      stopPlayback(true);
      const before = { ...state };
      if (source === "ref") {
        state.refAudio = dec.samples;
        state.refChannels = dec.channels;
        state.preset = "custom";
      } else {
        state.adrAudio = dec.samples;
        state.adrChannels = dec.channels;
        state.adrBextChunk = dec.bextChunk;
      }
      try {
        runSolve(true);
      } catch (error) {
        Object.assign(state, before);
        throw error;
      }
      selectSheet(state.preset);
      button.title = file.name;
      button.textContent = source.toUpperCase() + " loaded";
      message(source.toUpperCase() + " · " + file.name);
    } catch (error) {
      if (request !== loads[source]) return;
      const reason = error instanceof Error ? error.message : String(error);
      button.textContent = reason.startsWith("Needs") ? reason : "Unreadable audio";
      message(source.toUpperCase() + " · " + reason);
    } finally {
      if (request === loads[source]) feedback = window.setTimeout(reset, 2500);
    }
  }
  button.onclick = () => input.click();
  input.onchange = () => {
    if (input.files?.[0]) void load(input.files[0]);
    input.value = "";
  };
  button.ondragover = e => {
    e.preventDefault();
    window.clearTimeout(feedback);
    button.classList.add("over");
    button.textContent = "Release to load";
  };
  button.ondragleave = reset;
  button.ondrop = e => {
    e.preventDefault();
    reset();
    if (e.dataTransfer?.files[0]) void load(e.dataTransfer.files[0]);
  };
}

function triggerDownload(bytes: Uint8Array | string, filename: string, mime: string): void {
  const part = typeof bytes === "string" ? bytes : new Uint8Array(bytes);
  const blob = new Blob([part], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 4000);
  message(`Saved ${filename}`);
}

$("transmittal").addEventListener("click", applyRulers, true);
$("transmittal").addEventListener("click", event => {
  if (!(event.target instanceof HTMLButtonElement)) return;
  const row = event.target;
  row.classList.add("sent");
  window.setTimeout(() => row.classList.remove("sent"), 600);
});

$("dl-wav").addEventListener("click", () => {
  if (!state.result) return;
  const sig = state.multiResult ? state.multiResult.matchedChannels : state.result.matchedAudio;
  const wav = encodeWav(sig, state.sr, 24, { bextChunk: state.adrBextChunk });
  triggerDownload(wav, `room-match-${state.preset}-48k24b.wav`, "audio/wav");
});

$("dl-wet").addEventListener("click", () => {
  if (!state.result) return;
  const sig = state.multiResult ? state.multiResult.wetChannels : state.result.wetReverbOnly;
  const wav = encodeWav(sig, state.sr, 24, { bextChunk: state.adrBextChunk });
  triggerDownload(wav, `room-match-${state.preset}-wet.wav`, "audio/wav");
});

$("dl-ir").addEventListener("click", () => {
  if (!state.result) return;
  const sig = state.multiResult ? state.multiResult.irChannels : state.result.roomIr;
  const wav = encodeWav(sig, state.sr, 24);
  triggerDownload(wav, `room-match-${state.preset}-ir.wav`, "audio/wav");
});

$("dl-eq").addEventListener("click", () => {
  if (!state.result) return;
  const json = formatParametricEqJson(state.result.parametricEq);
  triggerDownload(json, `room-match-${state.preset}-eq.json`, "application/json");
});

$("dl-tone").addEventListener("click", () => {
  if (!state.result) return;
  if (state.multiResult) {
    const beds = state.multiResult.channelResults.map((r, ch) =>
      synthesizeRoomTone(
        r.profile.ambientPsd,
        r.profile.ambientFreqs,
        r.profile.ambientRms * state.roomToneStrength,
        60.0,
        state.sr,
        1354 + ch * 101,
        r.profile.ambientModDb
      )
    );
    const wav = encodeWav(beds, state.sr, 24);
    triggerDownload(wav, `room-match-${state.preset}-tone-60s.wav`, "audio/wav");
    return;
  }
  const p = state.result.profile;
  const bed60 = synthesizeRoomTone(
    p.ambientPsd,
    p.ambientFreqs,
    p.ambientRms * state.roomToneStrength,
    60.0,
    state.sr,
    1354,
    p.ambientModDb
  );
  const wav = encodeWav(bed60, state.sr, 24);
  triggerDownload(wav, `room-match-${state.preset}-tone-60s.wav`, "audio/wav");
});

(window as unknown as Record<string, unknown>).__ROOM_MATCH_DEMO__ = {
  async loadPresetWavUrls(cfg: { preset: PresetKey; refUrl: string; adrUrl: string }) {
    await loadPreset(cfg.preset, cfg);
    return {
      spliceStartSec: state.splice?.spliceStartSec ?? 0,
      pauseEndSec: state.splice?.pauseEndSec ?? null,
      spliceEndSec: state.splice?.spliceEndSec ?? 0,
      durSec: (state.splice?.matchedMono.length ?? 0) / state.sr,
    };
  },
  setFrame(opts: { posSec: number; mode: MonitorMode; playing: boolean }) {
    state.playOffset = opts.posSec;
    if (state.mode !== opts.mode) showMode(opts.mode);
    setTransport(opts.playing);
    updateTimecode();
  },
};

window.addEventListener("resize", () => showMode(state.mode));
resetRulers();
showMode(state.mode);
void document.fonts.ready.then(drawAll);
if (!new URLSearchParams(location.search).has("headless")) {
  void loadPreset("adr").catch(error => message(error.message));
}
