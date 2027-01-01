import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

import {
  decodeWav,
  decodeWavWithMeta,
  dereverbWpe,
  encodeWav,
  estimateRoomProfile,
  fitMinimumPhaseEq,
  formatParametricEqCsv,
  formatParametricEqJson,
  makeBextChunk,
  matchAdr,
  matchAdrMultichannel,
  parseBextTimeReference,
  rescaleBextChunk,
  synthesizeRoomTone,
} from "../dist/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = resolve(__dirname, "../../..");

function makeSpeechLike(durS, sr, seed) {
  let s = seed >>> 0;
  const rand = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const n = Math.round(durS * sr);
  const out = new Float64Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const f0 = 135 + 22 * Math.sin(2 * Math.PI * 0.9 * t);
    phase += (2 * Math.PI * f0) / sr;
    let v = 0;
    for (let k = 1; k <= 10; k++) v += Math.sin(k * phase + k * 0.7) / Math.pow(k, 1.15);
    out[i] = v;
  }
  const env = new Float64Array(n);
  let pos = Math.round(0.15 * sr);
  while (pos < n - Math.round(0.45 * sr)) {
    const syll = Math.round((0.15 + 0.18 * rand()) * sr);
    const end = Math.min(n - Math.round(0.35 * sr), pos + syll);
    const amp = 0.55 + 0.45 * rand();
    for (let i = pos; i < end; i++) {
      const w = Math.max(0, Math.sin((Math.PI * (i - pos)) / Math.max(end - pos - 1, 1)));
      env[i] = Math.pow(w, 1.3) * amp;
    }
    pos = end + Math.round((0.1 + 0.3 * rand()) * sr);
  }
  let e = 0;
  for (let i = 0; i < n; i++) {
    out[i] *= env[i];
    e += out[i] * out[i];
  }
  const scale = 0.12 / (Math.sqrt(e / n) + 1e-12);
  for (let i = 0; i < n; i++) out[i] = out[i] * scale + (rand() - 0.5) * 0.006;
  return out;
}

test("Python <-> TypeScript exact numerical parity on acoustics & minimum-phase EQ", () => {
  const sr = 16000;
  const ref = makeSpeechLike(4.2, sr, 42);
  const adr = makeSpeechLike(4.0, sr, 99);

  const tsProf = estimateRoomProfile(ref, sr);
  const tsEq = fitMinimumPhaseEq(tsProf, adr, sr, 1.0);

  // Encode inputs as 24-bit WAV and run Python reference on the exact same samples
  const refWav = encodeWav(ref, sr, 24);
  const adrWav = encodeWav(adr, sr, 24);
  const pyScript = `
import base64, io, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(resolve(PROJECT_ROOT, "python"))})
from room_match import estimate_room_profile, fit_minimum_phase_eq, load_wav

payload = json.loads(sys.stdin.read())
with tempfile.TemporaryDirectory() as td:
    rp = Path(td) / "ref.wav"
    ap = Path(td) / "adr.wav"
    rp.write_bytes(base64.b64decode(payload["ref_b64"]))
    ap.write_bytes(base64.b64decode(payload["adr_b64"]))
    ref_x, sr = load_wav(rp)
    adr_x, _ = load_wav(ap)
    prof = estimate_room_profile(ref_x, sr)
    eq_fir, eq_freqs, eq_delta, _ = fit_minimum_phase_eq(prof, adr_x, sr=sr)
    print(json.dumps({
        "rt60_speech": prof.rt60_speech_mean,
        "rt60_bands": {str(int(k)): v for k, v in prof.rt60_bands.items()},
        "drr_db": prof.drr_db,
        "c50_db": prof.c50_db,
        "ambient_rms": prof.ambient_rms,
        "speech_rms": prof.speech_rms,
        "wpe48_db": prof.cues["wpe48_db"],
        "env_cv": prof.cues["env_cv"],
        "log_std": prof.cues["log_std"],
        "c4_14_db": prof.cues["c4_14_db"],
        "c32_db": prof.cues["c32_db"],
        "c64_db": prof.cues["c64_db"],
        "rip_hi_db": prof.cues["rip_hi_db"],
        "rip_u_db": prof.cues["rip_u_db"],
        "rt_ml120": prof.cues["rt_ml120"],
        "rt_ml224": prof.cues["rt_ml224"],
        "ltas_db": prof.ltas_db.tolist(),
        "early_hom_16k": prof.early_hom_16k.tolist(),
        "modal_db": prof.modal_db.tolist(),
        "early_taps": [[d, g] for d, g in prof.early_taps],
        "eq_delta": eq_delta.tolist(),
        "eq_fir": eq_fir.tolist(),
    }))
`;
  const raw = execFileSync("python3", ["-c", pyScript], {
    input: JSON.stringify({
      ref_b64: Buffer.from(refWav).toString("base64"),
      adr_b64: Buffer.from(adrWav).toString("base64"),
    }),
    encoding: "utf8",
  });
  const py = JSON.parse(raw);

  // Also compare on decoded 24-bit WAV samples so quantization is bit-identical
  const { samples: refQ } = decodeWav(refWav);
  const { samples: adrQ } = decodeWav(adrWav);
  const pQ = estimateRoomProfile(refQ, sr);
  const eqQ = fitMinimumPhaseEq(pQ, adrQ, sr, 1.0);

  assert.ok(Math.abs(pQ.cues.wpe48Db - py.wpe48_db) < 1e-10, `WPE mismatch: TS=${pQ.cues.wpe48Db} PY=${py.wpe48_db}`);
  assert.ok(Math.abs(pQ.cues.envCv - py.env_cv) < 1e-10, `envCv mismatch: TS=${pQ.cues.envCv} PY=${py.env_cv}`);
  assert.ok(Math.abs(pQ.cues.logStd - py.log_std) < 1e-10, `logStd mismatch: TS=${pQ.cues.logStd} PY=${py.log_std}`);
  assert.ok(Math.abs(pQ.cues.c4_14Db - py.c4_14_db) < 1e-10, `c4_14Db mismatch: TS=${pQ.cues.c4_14Db} PY=${py.c4_14_db}`);
  assert.ok(Math.abs(pQ.cues.c32Db - py.c32_db) < 1e-10, `c32Db mismatch: TS=${pQ.cues.c32Db} PY=${py.c32_db}`);
  assert.ok(Math.abs(pQ.cues.c64Db - py.c64_db) < 1e-10, `c64Db mismatch: TS=${pQ.cues.c64Db} PY=${py.c64_db}`);
  assert.ok(Math.abs(pQ.cues.ripHiDb - py.rip_hi_db) < 1e-10, `ripHiDb mismatch: TS=${pQ.cues.ripHiDb} PY=${py.rip_hi_db}`);
  assert.ok(Math.abs(pQ.cues.ripUDb - py.rip_u_db) < 1e-10, `ripUDb mismatch: TS=${pQ.cues.ripUDb} PY=${py.rip_u_db}`);
  assert.ok(Math.abs(pQ.cues.rtMl120 - py.rt_ml120) < 1e-10, `rtMl120 mismatch: TS=${pQ.cues.rtMl120} PY=${py.rt_ml120}`);
  assert.ok(Math.abs(pQ.cues.rtMl224 - py.rt_ml224) < 1e-10, `rtMl224 mismatch: TS=${pQ.cues.rtMl224} PY=${py.rt_ml224}`);
  assert.ok(Math.abs(pQ.rt60SpeechMean - py.rt60_speech) < 1e-10, `RT60 mismatch: TS=${pQ.rt60SpeechMean} PY=${py.rt60_speech}`);
  assert.ok(Math.abs(pQ.drrDb - py.drr_db) < 1e-10, `DRR mismatch: TS=${pQ.drrDb} PY=${py.drr_db}`);
  assert.ok(Math.abs(pQ.c50Db - py.c50_db) < 1e-10, `C50 mismatch: TS=${pQ.c50Db} PY=${py.c50_db}`);
  assert.ok(Math.abs(pQ.ambientRms - py.ambient_rms) < 1e-6, `ambRms mismatch`);
  assert.ok(Math.abs(pQ.speechRms - py.speech_rms) < 1e-6, `speechRms mismatch`);

  // v5 homomorphic early IR (896 samples @ 16 kHz = 56 ms) & 100..940 Hz modal profile (< 1e-10 parity!)
  assert.equal(pQ.earlyHom16k.length, py.early_hom_16k.length);
  let maxHomDiff = 0;
  for (let i = 0; i < py.early_hom_16k.length; i++) {
    maxHomDiff = Math.max(maxHomDiff, Math.abs(pQ.earlyHom16k[i] - py.early_hom_16k[i]));
  }
  assert.ok(maxHomDiff < 1e-10, `earlyHom16k max diff=${maxHomDiff}`);

  assert.equal(pQ.modalDb.length, py.modal_db.length);
  let maxModDiff = 0;
  for (let i = 0; i < py.modal_db.length; i++) {
    maxModDiff = Math.max(maxModDiff, Math.abs(pQ.modalDb[i] - py.modal_db[i]));
  }
  assert.ok(maxModDiff < 1e-10, `modalDb max diff=${maxModDiff}`);
  assert.equal(pQ.earlyTaps.length, py.early_taps.length);

  let maxLtasDiff = 0;
  for (let i = 0; i < py.ltas_db.length; i++) maxLtasDiff = Math.max(maxLtasDiff, Math.abs(pQ.ltasDb[i] - py.ltas_db[i]));
  assert.ok(maxLtasDiff < 1e-10, `LTAS max diff=${maxLtasDiff}`);

  let maxFirDiff = 0;
  assert.equal(eqQ.eqFir.length, py.eq_fir.length);
  for (let i = 0; i < py.eq_fir.length; i++) maxFirDiff = Math.max(maxFirDiff, Math.abs(eqQ.eqFir[i] - py.eq_fir[i]));
  assert.ok(maxFirDiff < 1e-10, `EQ FIR max diff across all 1024 taps=${maxFirDiff}`);
});

test("10s clip solves in <1000ms, WAV 24-bit roundtrips cleanly, 60s room tone is seamless", () => {
  const sr = 48000;
  const ref = makeSpeechLike(4.5, sr, 7);
  const adr10 = makeSpeechLike(10.0, sr, 8);
  // Warm V8 JIT + FFT plans (including WPE De-Room hot path) on a 1 s slice before timing steady-state 10 s solve
  matchAdr(ref.subarray(0, sr), adr10.subarray(0, sr), sr, { roomToneDurationS: 1.0, deroomAuto: false });

  // 1. Dry 10 s @ 48 kHz solve: strictly < 1000 ms BOTH wall and multi-thread Node CPU
  const cpuDry0 = process.cpuUsage();
  const resDry = matchAdr(ref, adr10, sr, { roomToneDurationS: 10.0, deroomStrength: 0.0 });
  const uDry = process.cpuUsage(cpuDry0);
  const dryCpuMs = (uDry.user + uDry.system) / 1000;
  assert.equal(resDry.matchedAudio.length, adr10.length);
  assert.ok(resDry.solveTimeMs < 1000 && dryCpuMs < 1000,
    `Dry 10s @ 48kHz solve took ${dryCpuMs.toFixed(1)} ms CPU (${resDry.solveTimeMs.toFixed(1)} ms wall)`);

  // 2. Full boxy De-Room -> Re-Room 10 s @ 48 kHz solve: < 1000 ms wall!
  const res = matchAdr(ref, adr10, sr, { roomToneDurationS: 10.0, deroomStrength: 1.0 });
  assert.equal(res.matchedAudio.length, adr10.length);
  assert.ok(res.solveTimeMs < 1000, `Full De-Room 10s @ 48kHz solve took ${res.solveTimeMs.toFixed(1)} ms wall`);

  // Cached-profile slider re-render should stay well under 500 ms CPU
  const cachedDr = dereverbWpe(adr10, sr, 1.0, true);
  const cpu1 = process.cpuUsage();
  const fast = matchAdr(ref, adr10, sr, {
    cachedProfile: res.profile,
    cachedDereverbed: cachedDr,
    rt60Scale: 1.2,
    drrOffsetDb: -2.0,
    roomToneDurationS: 10.0,
  });
  const u1 = process.cpuUsage(cpu1);
  const cachedCpuMs = (u1.user + u1.system) / 1000;
  assert.ok(cachedCpuMs < 500, `Cached slider render took ${cachedCpuMs.toFixed(1)} ms CPU (${fast.solveTimeMs.toFixed(1)} ms wall)`);

  // 24-bit 48 kHz WAV roundtrip
  const wavBytes = encodeWav(res.matchedAudio, sr, 24);
  const dec = decodeWav(wavBytes);
  assert.equal(dec.sampleRate, sr);
  let maxErr = 0;
  for (let i = 0; i < 4096; i++) maxErr = Math.max(maxErr, Math.abs(dec.samples[i] - res.matchedAudio[i]));
  assert.ok(maxErr < 1e-6, `24-bit WAV roundtrip error=${maxErr}`);

  // 60s room tone seam continuity & 48 kHz COLA RMS flatness (nTotal = 2,880,000, rem 512 mod hop 1024)
  const bed60 = synthesizeRoomTone(res.profile.ambientPsd, res.profile.ambientFreqs, 0.004, 60.0, 48000, 55);
  assert.equal(bed60.length, 60 * 48000);
  let stepE = 0;
  for (let i = 1; i < 4096; i++) {
    const d = bed60[i] - bed60[i - 1];
    stepE += d * d;
  }
  const stepRms = Math.sqrt(stepE / 4095);
  assert.ok(Math.abs(bed60[bed60.length - 1] - bed60[0]) < 2.5 * stepRms);
  // Check RMS flatness across the 48 kHz wrap boundary (last 4096 vs first 4096 samples: zero seam jump!)
  let ePre = 0;
  let ePost = 0;
  const winChk = 4096;
  for (let i = 0; i < winChk; i++) {
    ePre += bed60[bed60.length - winChk + i] * bed60[bed60.length - winChk + i];
    ePost += bed60[i] * bed60[i];
  }
  const wrapDiffDb = Math.abs(10 * Math.log10((ePost + 1e-18) / (ePre + 1e-18)));
  assert.ok(wrapDiffDb < 0.5, `48 kHz living room tone wrap RMS jump too large: ${wrapDiffDb.toFixed(2)} dB`);

  // EQ export formatting
  const eqJson = JSON.parse(formatParametricEqJson(res.parametricEq));
  assert.equal(eqJson.format, "room-match-eq-v1");
  assert.ok(eqJson.bands.length >= 6);
  assert.ok(formatParametricEqCsv(res.parametricEq).includes("freq_hz,gain_db,q,type"));
});

test("decodeWav edge cases & short 48 kHz room tone guard", () => {
  // Short/invalid buffer throws clean Error (not RangeError)
  assert.throws(() => decodeWav(new Uint8Array(12)), /Invalid WAV header/);

  // Zero-channel / malformed fmt chunk rejected cleanly
  const bad = encodeWav(new Float64Array(64), 48000, 16);
  const badView = new DataView(bad.buffer, bad.byteOffset, bad.byteLength);
  badView.setUint16(22, 0, true);
  assert.throws(() => decodeWav(bad), /Invalid WAV format header/);

  // WAVE_FORMAT_EXTENSIBLE (0xFFFE) 32-bit IEEE float WAV decodes identically
  const n = 16;
  const buf = new ArrayBuffer(12 + 8 + 40 + 8 + n * 4);
  const v = new DataView(buf);
  const bytes = new Uint8Array(buf);
  const wrStr = (o, s) => {
    for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i));
  };
  wrStr(0, "RIFF");
  v.setUint32(4, buf.byteLength - 8, true);
  wrStr(8, "WAVE");
  wrStr(12, "fmt ");
  v.setUint32(16, 40, true);
  v.setUint16(20, 0xfffe, true); // WAVE_FORMAT_EXTENSIBLE
  v.setUint16(22, 1, true); // mono
  v.setUint32(24, 48000, true);
  v.setUint32(28, 48000 * 4, true);
  v.setUint16(32, 4, true);
  v.setUint16(34, 32, true);
  v.setUint16(36, 22, true); // cbSize
  v.setUint16(38, 32, true); // valid bits
  v.setUint32(40, 4, true); // channel mask
  v.setUint16(44, 3, true); // SubFormat = IEEE float (3)
  wrStr(60, "data");
  v.setUint32(64, n * 4, true);
  for (let i = 0; i < n; i++) v.setFloat32(68 + i * 4, (i - 8) / 16, true);
  const decExt = decodeWav(bytes);
  assert.equal(decExt.sampleRate, 48000);
  assert.equal(decExt.samples.length, n);
  assert.ok(Math.abs(decExt.samples[0] - -0.5) < 1e-6);
  assert.ok(Math.abs(decExt.samples[12] - 0.25) < 1e-6);

  // Short duration (< nFft samples at 48 kHz) pads to nFft=4096 cleanly with finite output
  const freqs = new Float64Array([0, 24000]);
  const psd = new Float64Array([0, 1]);
  const shortBed = synthesizeRoomTone(psd, freqs, 0.004, 0.02, 48000, 7);
  assert.equal(shortBed.length, 4096);
  for (let i = 0; i < shortBed.length; i++) assert.ok(Number.isFinite(shortBed[i]));
});

test("BWF bext TimeReference preservation, 2-ch Boom+Lav matching, and interleaved 24-bit WAV", () => {
  const sr = 48000;
  const tc = 172800000n; // 01:00:00:00 @ 48 kHz
  const bext = makeBextChunk(tc, "Boom+Lav ADR", "ProTools");
  assert.equal(parseBextTimeReference(bext), tc);
  const rescaled = rescaleBextChunk(bext, 48000, 16000);
  assert.equal(parseBextTimeReference(rescaled), 57600000n);

  // Exact uint64 precision above 2^53 & overflow clamp (zero wrap-to-0!)
  const bigRescaled = rescaleBextChunk(makeBextChunk(9007199254740993n), 48000, 44100);
  assert.equal(parseBextTimeReference(bigRescaled), 8275364315293287n);
  const ovfRescaled = rescaleBextChunk(makeBextChunk(0xffffffffffffffffn), 48000, 96000);
  assert.equal(parseBextTimeReference(ovfRescaled), 0xffffffffffffffffn);

  const ref0 = makeSpeechLike(2.4, sr, 101);
  const ref1 = makeSpeechLike(2.4, sr, 102);
  const adr0 = makeSpeechLike(1.8, sr, 103);
  const adr1 = makeSpeechLike(1.8, sr, 104);

  const mres = matchAdrMultichannel([ref0, ref1], [adr0, adr1], sr, { roomToneDurationS: 2.0 });
  assert.equal(mres.channels, 2);
  assert.equal(mres.matchedChannels[0].length, adr0.length);
  assert.equal(mres.wetChannels[1].length, adr1.length);

  // Regression test: 1-ch ref + 2-ch ADR with rt60Scale/drrOffsetDb must NOT double-scale ch1!
  const mres12 = matchAdrMultichannel([ref0], [adr0, adr1], sr, {
    rt60Scale: 1.5,
    drrOffsetDb: -3.0,
    roomToneDurationS: 1.5,
  });
  assert.ok(Math.abs(mres12.channelResults[0].profile.rt60SpeechMean - mres12.channelResults[1].profile.rt60SpeechMean) < 1e-12);
  assert.ok(Math.abs(mres12.channelResults[0].profile.drrDb - mres12.channelResults[1].profile.drrDb) < 1e-12);

  const wav2ch = encodeWav(mres.matchedChannels, sr, 24, { bextChunk: bext });
  const dec = decodeWavWithMeta(wav2ch);
  assert.equal(dec.sampleRate, sr);
  assert.equal(dec.meta.channels, 2);
  assert.equal(dec.meta.bitDepth, 24);
  assert.equal(dec.meta.timeReference, tc);
  assert.equal(dec.channels.length, 2);
  assert.equal(dec.channels[0].length, adr0.length);
  let maxErr = 0;
  for (let i = 0; i < 1024; i++) {
    maxErr = Math.max(maxErr, Math.abs(dec.channels[0][i] - mres.matchedChannels[0][i]));
    maxErr = Math.max(maxErr, Math.abs(dec.channels[1][i] - mres.matchedChannels[1][i]));
  }
  assert.ok(maxErr < 1e-6, `2-ch 24-bit WAV roundtrip error=${maxErr}`);

  // 48 kHz Python <-> TS parity check (bounded by resample_poly vs resampleLinearSinc downsampling tolerance)
  const wav48 = encodeWav(ref0, sr, 24);
  const { samples: ref48Q } = decodeWav(wav48);
  const ts48 = estimateRoomProfile(ref48Q, sr);
  const py48 = JSON.parse(
    execFileSync(
      "python3",
      [
        "-c",
        `import base64, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(resolve(PROJECT_ROOT, "python"))})
from room_match import estimate_room_profile, load_wav
p_in = json.loads(sys.stdin.read())
with tempfile.TemporaryDirectory() as td:
    fp = Path(td) / "r48.wav"
    fp.write_bytes(base64.b64decode(p_in["b64"]))
    x, s = load_wav(fp)
    pr = estimate_room_profile(x, s)
    print(json.dumps({"rt60": pr.rt60_speech_mean, "drr": pr.drr_db, "c50": pr.c50_db, "wpe": pr.cues["wpe48_db"]}))`,
      ],
      { input: JSON.stringify({ b64: Buffer.from(wav48).toString("base64") }), encoding: "utf8" }
    )
  );
  assert.ok(Math.abs(ts48.rt60SpeechMean - py48.rt60) < 0.01, `48k RT60 drift=${ts48.rt60SpeechMean - py48.rt60}`);
  assert.ok(Math.abs(ts48.drrDb - py48.drr) < 0.05, `48k DRR drift=${ts48.drrDb - py48.drr}`);
  assert.ok(Math.abs(ts48.c50Db - py48.c50) < 0.05, `48k C50 drift=${ts48.c50Db - py48.c50}`);
  assert.ok(Math.abs(ts48.cues.wpe48Db - py48.wpe) < 0.05, `48k WPE drift=${ts48.cues.wpe48Db - py48.wpe}`);
});

test("v4 De-Room WPE & ambientModDb exact <1e-10 Python <-> TypeScript parity", () => {
  const sr = 16000;
  const dry = makeSpeechLike(3.2, sr, 51);
  // Create deterministic boxy reverberant speech (exponential tail + direct)
  const boxy = new Float64Array(dry.length);
  const tailLen = 6400;
  const ir = new Float64Array(tailLen);
  let s = 1234567 >>> 0;
  const nxt = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
  let eIr = 0;
  for (let i = 1; i < tailLen; i++) {
    ir[i] = nxt() * Math.exp((-6.907755 * i) / (0.55 * sr));
    eIr += ir[i] * ir[i];
  }
  const scIr = 1 / Math.sqrt(eIr + 1e-15);
  for (let i = 1; i < tailLen; i++) ir[i] *= scIr;
  ir[0] = 0.7;
  // Convolve short boxy tail via direct sum on first 1600 samples + noise
  for (let i = 0; i < dry.length; i++) {
    let acc = ir[0] * dry[i];
    const lim = Math.min(i, 1600);
    for (let j = 1; j <= lim; j++) acc += ir[j] * dry[i - j];
    boxy[i] = acc * 0.5 + nxt() * 0.002;
  }

  const wavBoxy = encodeWav(boxy, sr, 24);
  const { samples: boxyQ } = decodeWav(wavBoxy);
  const tsDr = dereverbWpe(boxyQ, sr, 1.0, true);
  const tsProf = estimateRoomProfile(boxyQ, sr);
  assert.ok(tsDr.effectiveStrength > 0.3, `Expected De-Room trigger on boxy clip, got ${tsDr.effectiveStrength}`);

  const pyRes = JSON.parse(
    execFileSync(
      "python3",
      [
        "-c",
        `import base64, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(resolve(PROJECT_ROOT, "python"))})
from room_match import dereverb_wpe, estimate_room_profile, load_wav
p_in = json.loads(sys.stdin.read())
with tempfile.TemporaryDirectory() as td:
    fp = Path(td) / "boxy.wav"
    fp.write_bytes(base64.b64decode(p_in["b64"]))
    x, s = load_wav(fp)
    y, eff, swpe = dereverb_wpe(x, s, strength=1.0, auto_gate=True)
    pr = estimate_room_profile(x, s)
    print(json.dumps({
        "eff": eff,
        "swpe": swpe,
        "sample": y[::41].tolist(),
        "mod": list(pr.ambient_mod_db),
    }))`,
      ],
      { input: JSON.stringify({ b64: Buffer.from(wavBoxy).toString("base64") }), encoding: "utf8" }
    )
  );
  assert.ok(Math.abs(tsDr.effectiveStrength - pyRes.eff) < 1e-10, `De-Room eff drift=${tsDr.effectiveStrength - pyRes.eff}`);
  assert.ok(Math.abs(tsDr.sourceWpeDb - pyRes.swpe) < 1e-10, `De-Room swpe drift=${tsDr.sourceWpeDb - pyRes.swpe}`);
  let maxAud = 0;
  for (let i = 0; i < pyRes.sample.length; i++) {
    maxAud = Math.max(maxAud, Math.abs(tsDr.audio[i * 41] - pyRes.sample[i]));
  }
  assert.ok(maxAud < 1e-10, `De-Room audio parity drift=${maxAud}`);
  for (let b = 0; b < 3; b++) {
    assert.ok(Math.abs((tsProf.ambientModDb?.[b] ?? 0) - pyRes.mod[b]) < 1e-10, `ambientModDb[${b}] drift`);
  }

  // NaN / Inf sanitization: must never crash or emit non-finite output
  const badRef = dry.slice();
  badRef[50] = Number.NaN;
  badRef[150] = Number.POSITIVE_INFINITY;
  badRef[250] = Number.NEGATIVE_INFINITY;
  const badAdr = boxyQ.slice();
  badAdr[80] = Number.NaN;
  badAdr[180] = Number.POSITIVE_INFINITY;
  const safeRes = matchAdr(badRef, badAdr, sr, { roomToneDurationS: 2.0 });
  assert.ok(Number.isFinite(safeRes.profile.rt60SpeechMean) && Number.isFinite(safeRes.profile.drrDb));
  for (let i = 0; i < safeRes.matchedAudio.length; i += 17) {
    assert.ok(Number.isFinite(safeRes.matchedAudio[i]), `Non-finite matched sample at ${i}`);
  }
});

test("v6 real-dialogue fixes: low-SNR, noisy-ADR pause conservation, clap LTAS, 5.85 kHz whine & <1e-10 Py parity", () => {
  const sr = 16000;
  const sp = makeSpeechLike(4.0, sr, 201);
  const adrBase = makeSpeechLike(3.8, sr, 202);
  let s = 88881 >>> 0;
  const rnd = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
  const lowSnrRef = new Float64Array(sp.length);
  const noisyAdr = new Float64Array(adrBase.length);
  for (let i = 0; i < sp.length; i++) lowSnrRef[i] = sp[i] + rnd() * 0.21;
  for (let i = 0; i < adrBase.length; i++) noisyAdr[i] = adrBase[i] + rnd() * 0.15;
  // Add a broadband table-clap impulse into ref
  const clapPos = Math.round(1.4 * sr);
  for (let i = 0; i < 64; i++) lowSnrRef[clapPos + i] += rnd() * 1.8 * Math.exp(-i / 14);

  const refWav = encodeWav(lowSnrRef, sr, 24);
  const adrWav = encodeWav(noisyAdr, sr, 24);
  const { samples: refQ } = decodeWav(refWav);
  const { samples: adrQ } = decodeWav(adrWav);
  const tsRes = matchAdr(refQ, adrQ, sr, { roomToneDurationS: 4.0, deroomStrength: 0.0 });
  assert.ok(tsRes.profile.rt60SpeechMean < 0.70, `Low-SNR RT60=${tsRes.profile.rt60SpeechMean}`);
  assert.ok(tsRes.profile.drrDb >= 0.0, `Low-SNR DRR=${tsRes.profile.drrDb}`);
  assert.ok(tsRes.bedMixScale >= 0.35 && tsRes.bedMixScale < 0.96, `bedMixScale=${tsRes.bedMixScale}`);

  const pyRes = JSON.parse(
    execFileSync(
      "python3",
      [
        "-c",
        `import base64, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(resolve(PROJECT_ROOT, "python"))})
from room_match import match_adr, load_wav
p_in = json.loads(sys.stdin.read())
with tempfile.TemporaryDirectory() as td:
    rp, ap = Path(td) / "r.wav", Path(td) / "a.wav"
    rp.write_bytes(base64.b64decode(p_in["r"]))
    ap.write_bytes(base64.b64decode(p_in["a"]))
    rx, sr = load_wav(rp)
    ax, _ = load_wav(ap)
    res = match_adr(rx, ax, sr=sr, room_tone_duration_s=4.0, deroom_strength=0.0)
    print(json.dumps({
        "rt60": res.profile.rt60_speech_mean,
        "drr": res.profile.drr_db,
        "c50": res.profile.c50_db,
        "ltas": res.profile.ltas_db.tolist(),
        "bed_mix_scale": res.bed_mix_scale,
    }))`,
      ],
      {
        input: JSON.stringify({
          r: Buffer.from(refWav).toString("base64"),
          a: Buffer.from(adrWav).toString("base64"),
        }),
        encoding: "utf8",
      }
    )
  );
  assert.ok(Math.abs(tsRes.profile.rt60SpeechMean - pyRes.rt60) < 1e-10, `v6 RT60 drift=${tsRes.profile.rt60SpeechMean - pyRes.rt60}`);
  assert.ok(Math.abs(tsRes.profile.drrDb - pyRes.drr) < 1e-10, `v6 DRR drift=${tsRes.profile.drrDb - pyRes.drr}`);
  assert.ok(Math.abs(tsRes.profile.c50Db - pyRes.c50) < 1e-10, `v6 C50 drift=${tsRes.profile.c50Db - pyRes.c50}`);
  assert.ok(Math.abs(tsRes.bedMixScale - pyRes.bed_mix_scale) < 0.03, `v6 bedMixScale drift=${tsRes.bedMixScale - pyRes.bed_mix_scale}`);
  let maxLtas = 0;
  for (let i = 0; i < pyRes.ltas.length; i++) maxLtas = Math.max(maxLtas, Math.abs(tsRes.profile.ltasDb[i] - pyRes.ltas[i]));
  assert.ok(maxLtas < 1e-10, `v6 clap LTAS drift=${maxLtas}`);

  // 5.85 kHz narrowband whine behind 60 Hz HVAC rumble must be synthesized into bed
  const freqs = new Float64Array(1025);
  const psd = new Float64Array(1025);
  for (let k = 0; k < 1025; k++) {
    freqs[k] = (sr * 0.5 * k) / 1024;
    psd[k] = freqs[k] >= 40 && freqs[k] <= 120 ? 5e-4 : 1e-7;
  }
  psd[Math.round((5850 / (sr * 0.5)) * 1024)] = 5e-5;
  const bed = synthesizeRoomTone(psd, freqs, 0.01, 4.0, sr, 99);
  // Goertzel power check at 5850 Hz vs 5600 Hz neighbor
  const goertzel = (fHz) => {
    const w = (2 * Math.PI * fHz) / sr;
    let c = 0, sAcc = 0;
    for (let i = 0; i < 4096; i++) {
      c += bed[i] * Math.cos(w * i);
      sAcc += bed[i] * Math.sin(w * i);
    }
    return c * c + sAcc * sAcc;
  };
  const promDb = 10 * Math.log10((goertzel(5850) + 1e-18) / (goertzel(5600) + 1e-18));
  assert.ok(promDb > 10.0, `TS 5.85 kHz whine missing (prom=${promDb.toFixed(2)} dB)`);
});
