import type { MatchResult } from "@lumonopolis/room-match";

export interface DrawingInput {
  result: MatchResult;
  dryLtas: Float64Array | null;
  matchedLtas: Float64Array | null;
  signal: Float64Array;
  dry?: Float64Array | null;
  ref?: Float64Array | null;
  preset?: string;
  sr: number;
  mode: "raw_cut" | "matched_cut" | "dry" | "ref" | "matched" | "tone";
  splice: {
    layout: "insert" | "cut";
    spliceStartSec: number;
    spliceEndSec: number;
    pauseEndSec: number | null;
    rawMono: Float64Array;
    matchedMono: Float64Array;
  } | null;
  posSec: number;
}

type Pen = CanvasRenderingContext2D;
type Material = "stone" | "raw" | "tone" | "void";
type Segment = { start: number; end: number; label: string; material: Material };
const ink = "#1B1A17", grey = "#77736B", grid = "#D4CCBB", terra = "#B4532E";
const film = new URLSearchParams(location.search).has("headless");
const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v));

function prepare(id: string) {
  const canvas = document.getElementById(id) as HTMLCanvasElement;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const scale = Math.max(devicePixelRatio, film ? 3 : 1);
  canvas.width = Math.round(w * scale);
  canvas.height = Math.round(h * scale);
  const c = canvas.getContext("2d")!;
  c.setTransform(scale, 0, 0, scale, 0, 0);
  const small = innerWidth <= 840 || w < 365;
  const fs = small ? clamp(w / 28, 10.5, 13) : 16;
  c.font = fs + "px ISO";
  c.letterSpacing = "0.6px";
  c.lineJoin = "round";
  return { c, w, h, fs, small };
}

function stroke(c: Pen, color: string, width: number, dash: number[] = []) {
  c.strokeStyle = color;
  c.lineWidth = width;
  c.setLineDash(dash);
  c.stroke();
  c.setLineDash([]);
}

function line(c: Pen, x: number, y: number, x1: number, y1: number, color = ink, width = 1, dash?: number[]) {
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(x1, y1);
  stroke(c, color, width, dash);
}

function label(c: Pen, text: string, x: number, y: number, color = ink, align: CanvasTextAlign = "center") {
  c.fillStyle = color;
  c.textAlign = align;
  c.fillText(text, x, y);
}

function dimension(c: Pen, x: number, end: number, y: number) {
  line(c, x, y, end, y, ink, 0.9);
  for (const t of [x, end]) line(c, t - 4, y + 4, t + 4, y - 4, ink, 1.4);
}

function hatch(c: Pen, material: Exclude<Material, "void"> | "eq", w: number, h: number) {
  c.save();
  c.clip();
  c.beginPath();
  if (material === "tone") {
    const tile = document.createElement("canvas");
    tile.width = tile.height = 56;
    const p = tile.getContext("2d")!;
    p.fillStyle = grey;
    let seed = 7;
    const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
    for (let i = 0; i < 26; i++) {
      p.beginPath();
      p.arc(rnd() * 56, rnd() * 56, 1.8 + rnd() * 1.4, 0, Math.PI * 2);
      p.fill();
    }
    const dots = c.createPattern(tile, "repeat")!;
    dots.setTransform(new DOMMatrix().scale(0.25));
    c.fillStyle = dots;
    c.fillRect(0, 0, w, h);
  } else if (material === "raw") {
    for (let x = 0.5; x < w; x += 4) { c.moveTo(x, 0); c.lineTo(x, h); }
    for (let y = 0.5; y < h; y += 4) { c.moveTo(0, y); c.lineTo(w, y); }
    stroke(c, grey, 0.7);
  } else {
    const eq = material === "eq";
    c.globalAlpha = eq ? 0.8 : 0.75;
    for (let x = 0; x < w + h; x += Math.SQRT2 * (eq ? 4 : 5)) {
      c.moveTo(x, 0);
      c.lineTo(x - h, h);
    }
    stroke(c, eq ? terra : ink, eq ? 0.9 : 0.8);
  }
  c.restore();
}

function cloud(c: Pen, x: number, y: number, right: number, bottom: number, r: number) {
  c.beginPath();
  c.moveTo(x, y);
  function edge(a: number, b: number, dx: number, dy: number) {
    const n = Math.max(2, Math.round(Math.hypot(dx, dy) / (1.6 * r)));
    for (let i = 0; i < n; i++) {
      c.quadraticCurveTo(a + ((i + 0.5) * dx + dy / 2) / n, b + ((i + 0.5) * dy - dx / 2) / n,
        a + (i + 1) * dx / n, b + (i + 1) * dy / n);
    }
  }
  edge(x, y, right - x, 0);
  edge(right, y, 0, bottom - y);
  edge(right, bottom, x - right, 0);
  edge(x, bottom, 0, y - bottom);
  stroke(c, terra, 1.7);
}

function sections({ mode, splice, preset }: DrawingInput, duration: number): Segment[] {
  if (mode !== "raw_cut" && mode !== "matched_cut") {
    const names = { dry: "DRY", ref: "REF", matched: "MATCH", tone: "TONE" };
    const material = mode === "dry" ? "raw" : mode === "tone" ? "tone" : "stone";
    return [{ start: 0, end: duration, label: names[mode], material }];
  }
  if (!splice) return [];
  const raw = mode === "raw_cut";
  const { spliceStartSec: a, spliceEndSec: b, pauseEndSec: p } = splice;
  const classroom = preset !== "custom" && splice.layout === "cut";
  const pickup = classroom ? (raw ? "LAV · DRY" : "LAV · MATCHED") : (raw ? "ADR PICKUP · RAW" : "ADR · MATCHED");
  const parts: Segment[] = [{ start: 0, end: a, label: classroom ? "BOOM" : "LOCATION", material: "stone" }];
  if (p !== null) parts.push({ start: a, end: p, label: raw ? "DEAD AIR" : "ROOM TONE", material: raw ? "void" : "tone" });
  parts.push({ start: p ?? a, end: b, label: pickup, material: raw ? "raw" : "stone" });
  if (b < duration) parts.push({ start: b, end: duration, label: "LOCATION", material: "stone" });
  return parts.filter(s => s.end > s.start);
}

const peaks = new WeakMap<Float64Array, number>();
function peak(samples?: Float64Array | null) {
  if (!samples) return 0;
  const cached = peaks.get(samples);
  if (cached !== undefined) return cached;
  let max = 0;
  for (let i = 0; i < samples.length; i++) max = Math.max(max, Math.abs(samples[i]));
  peaks.set(samples, max);
  return max;
}

function envelope(samples: Float64Array, bins: number) {
  const values = new Float64Array(bins);
  for (let i = 0; i < bins; i++) {
    const start = Math.floor(i * samples.length / bins);
    const end = Math.max(start + 1, Math.floor((i + 1) * samples.length / bins));
    for (let j = start; j < end; j++) values[i] = Math.max(values[i], Math.abs(samples[j] ?? 0));
  }
  return values.map((_, i) => {
    const start = Math.max(0, i - 2), end = Math.min(bins, i + 3);
    let sum = 0;
    for (let j = start; j < end; j++) sum += values[j];
    return sum / (end - start);
  });
}

function stripLabels(c: Pen, w: number, y: number, labels: { text: string; x: number; color: string }[]) {
  if (!labels.length) return;
  const gap = 9;
  const widths = labels.map(l => c.measureText(l.text).width);
  const factor = Math.min(1, (w - gap * labels.length) / widths.reduce((a, b) => a + b));
  let edge = 4;
  for (let i = 0; i < labels.length; i++) {
    widths[i] *= factor;
    labels[i].x = Math.max(labels[i].x, edge + widths[i] / 2);
    edge = labels[i].x + widths[i] / 2 + gap;
  }
  edge = w - 4;
  c.save();
  c.scale(factor, 1);
  for (let i = labels.length - 1; i >= 0; i--) {
    const l = labels[i], x = Math.min(l.x, edge - widths[i] / 2);
    label(c, l.text, x / factor, y, l.color);
    edge = x - widths[i] / 2 - gap;
  }
  c.restore();
}

let strip: { c: Pen; base: HTMLCanvasElement; left: number; width: number; duration: number; top: number; ground: number } | undefined;

function section(data: DrawingInput) {
  const { c, w, h, small, fs } = prepare("wave-canvas");
  if (!w || !h || !data.signal.length) { strip = undefined; return; }
  const { sr, signal, result, splice } = data;
  const duration = signal.length / sr;
  const left = small ? 12 : 18, width = w - 2 * left;
  const ground = h - (small ? 48 : 51), top = small ? 47 : 56;
  const height = ground - top - 10;
  const maximum = Math.max(1e-9, peak(signal), peak(splice?.rawMono), peak(splice?.matchedMono),
    peak(result.roomToneBed), peak(result.matchedAudio), peak(data.dry), peak(data.ref));
  const parts = sections(data, duration);
  const x = (s: number) => left + width * s / duration;
  const dim = top - 18;
  const raw = data.mode === "raw_cut";
  const border = (t: number) => line(c, x(t), dim - 6, x(t), ground, grey, 0.6, [2, 3]);
  border(0);
  const outlines: Segment[] = [];
  for (const part of parts) {
    border(part.end);
    dimension(c, x(part.start), x(part.end), dim);
    const previous = outlines.at(-1);
    if (previous?.material === part.material) previous.end = part.end;
    else outlines.push({ ...part });
  }
  for (const { start, end, material } of outlines) {
    const a = x(start), b = x(end);
    if (material === "void") {
      const inset = Math.min((b - a) / 5, small ? 4 : 6);
      c.beginPath();
      c.rect(a + inset, ground - height * 0.22, b - a - inset * 2, height * 0.22);
      stroke(c, grey, 1.15, [4, 3]);
      continue;
    }
    const samples = signal.subarray(Math.round(start * sr), Math.round(end * sr));
    const bins = Math.max(2, Math.ceil((b - a) / (small ? 1.1 : 1.8)));
    const values = envelope(samples, bins);
    c.beginPath();
    c.moveTo(a, ground);
    values.forEach((v, i) => c.lineTo(a + (b - a) * i / (bins - 1), ground - height * Math.sqrt(v / maximum)));
    c.lineTo(b, ground);
    c.closePath();
    stroke(c, ink, 1.2);
    hatch(c, material, w, h);
    if (raw && material === "raw") {
      const margin = small ? 5 : 8;
      cloud(c, a - (splice?.layout === "cut" ? 0 : margin), top - 4, b + margin, ground + 8, small ? 6 : 9);
    }
  }
  line(c, left - 6, ground, w - left + 6, ground, ink, 2.2);
  c.beginPath();
  for (let i = left + 1; i < w - left - 4; i += 7) { c.moveTo(i, ground + 2); c.lineTo(i + 5, ground + 8); }
  stroke(c, ink, 0.8);
  const captionX = (s: Segment) => {
    const center = x((s.start + s.end) / 2);
    if (small || parts.length !== 3 || data.preset !== "boom_lav") return center;
    const inset = Math.min(w * .05, (x(s.end) - x(s.start)) * .12);
    return center + (s === parts[0] ? inset : s === parts[2] ? -inset : 0);
  };
  stripLabels(c, w, dim - 7, parts.map(s => ({ text: (s.end - s.start).toFixed(2) + " s", x: captionX(s), color: ink })));
  c.letterSpacing = small ? "0.6px" : "1px";
  const captions = parts.map(s => {
    const center = x((s.start + s.end) / 2);
    const lower = c.measureText(s.label).width > x(s.end) - x(s.start);
    if (lower) line(c, center, ground, center, ground + 26, grey, 0.6);
    return {
      text: s.label, x: lower ? center : captionX(s), lower,
      color: raw && s.material === "raw" ? terra : ink,
    };
  });
  stripLabels(c, w, ground + 14 + fs, captions.filter(s => !s.lower));
  stripLabels(c, w, ground + 30 + fs, captions.filter(s => s.lower));
  const base = document.createElement("canvas");
  base.width = c.canvas.width;
  base.height = c.canvas.height;
  base.getContext("2d")!.drawImage(c.canvas, 0, 0);
  strip = { c, base, left, width, duration, top, ground };
  drawWaveform(data.posSec);
}

export function drawWaveform(posSec: number) {
  if (!strip) return;
  const { c, base, left, width, duration, top, ground } = strip;
  const x = left + width * clamp(posSec / duration, 0, 1);
  c.save();
  c.resetTransform();
  c.globalCompositeOperation = "copy";
  c.drawImage(base, 0, 0);
  c.restore();
  line(c, x, top - 4, x, ground, terra, 1.6);
  c.beginPath();
  c.moveTo(x - 6, top - 12);
  c.lineTo(x + 6, top - 12);
  c.lineTo(x, top - 3);
  c.fillStyle = terra;
  c.fill();
}

export function seekFraction(clientX: number) {
  if (!strip) return 0;
  const { c, left, width } = strip, rect = c.canvas.getBoundingClientRect();
  return clamp(((clientX - rect.left) * c.canvas.clientWidth / rect.width - left) / width, 0, 1);
}

const bandName = (hz: number) => hz >= 1000 ? hz / 1000 + "K" : hz.toString();

function spectrum({ result, dryLtas, matchedLtas }: DrawingInput) {
  const { c, w, h, fs } = prepare("ltas-canvas");
  if (!dryLtas || !matchedLtas || !w || !h) return;
  const { eqFreqs, profile } = result;
  const dbLabel = (db: number) => (db < 0 ? "−" : db > 0 ? "+" : "") + Math.abs(db);
  const dBLabelWidth = c.measureText("−24").width;
  const left = Math.ceil(dBLabelWidth + 9);
  const right = w - Math.ceil(c.measureText("MATCH").width + 18);
  const top = 11, bottom = h - fs - 12;
  const x = (hz: number) => left + Math.log2(hz / 62.5) / 8 * (right - left);
  function centered(values: Float64Array, freqs: Float64Array) {
    const mid = values.filter((_, i) => freqs[i] >= 250 && freqs[i] <= 4000).sort();
    const center = mid[mid.length >> 1] ?? 0;
    return Array.from(values, (v, i) => ({ x: x(freqs[i]), db: v - center }));
  }
  const ref = centered(profile.ltasDb, profile.ltasFreqs);
  const dry = centered(dryLtas, eqFreqs), matched = centered(matchedLtas, eqFreqs);
  const hi = 24, lo = -48;
  const y = (db: number) => top + (hi - clamp(db, lo, hi)) * (bottom - top) / (hi - lo);
  for (let i = 1; i < 24; i++) {
    const px = left + (right - left) * i / 24;
    line(c, px, top, px, bottom, grid, i % 3 ? 0.5 : 0.9);
  }
  const tick = 12 * Math.ceil((fs + 2) * (hi - lo) / (bottom - top) / 12);
  for (let db = lo; db <= hi; db += 3) {
    const py = y(db);
    line(c, left, py, right, py, grid, db % 12 ? 0.5 : 0.9);
    if (!(db % tick)) {
      c.fillStyle = grey;
      c.textAlign = "right";
      c.fillText(dbLabel(db), left - 6, py + fs * 0.36, dBLabelWidth);
    }
  }
  for (const f of [125, 500, 2000, 8000]) label(c, bandName(f), x(f), bottom + fs + 4, grey);
  c.beginPath();
  c.rect(left, top, right - left, bottom - top);
  stroke(c, ink, 1);
  c.save();
  c.clip();
  c.beginPath();
  for (const pt of dry) c.lineTo(pt.x, y(pt.db));
  for (let i = matched.length - 1; i >= 0; i--) c.lineTo(matched[i].x, y(matched[i].db));
  hatch(c, "eq", w, h);
  function trace(values: typeof ref, name: string, color: string, width: number, dash?: number[]) {
    c.beginPath();
    for (const pt of values) c.lineTo(pt.x, y(pt.db));
    stroke(c, color, width, dash);
    return { name, color, py: y(values.at(-1)!.db) };
  }
  const ends = [trace(ref, "REF", ink, 1.5), trace(dry, "DRY", grey, 1.3, [5, 3]),
    trace(matched, "MATCH", terra, 2.2)].sort((a, b) => a.py - b.py);
  c.restore();
  const gap = fs + 2;
  let last = top - gap;
  ends.forEach(({ py, color, name }, i) => {
    last = clamp(py, last + gap, bottom - (ends.length - i - 1) * gap);
    line(c, right + 1, py, right + 11, last, color, 0.9);
    label(c, name, right + 15, last + fs * 0.36, color, "left");
  });
}

function reverb({ result, sr }: DrawingInput) {
  const { c, w, h, fs } = prepare("rt60-canvas");
  if (!w || !h) return;
  const { roomIr, profile: { rt60Bands, rt60SpeechMean: rt } } = result;
  const left = 14, right = w - 14, base = Math.round(h * 0.5);
  const bands = Object.keys(rt60Bands).map(Number).sort((a, b) => a - b);
  const slot = (right - left) / bands.length;
  const max = Math.max(0.01, rt, ...Object.values(rt60Bands));
  const y = (v: number) => base - (base - fs - 13) * v / max;
  const mean = y(rt);
  bands.forEach((hz, i) => {
    const value = rt60Bands[hz], x = left + slot * (i + 0.5), top = y(value);
    c.beginPath();
    c.rect(x - slot * 0.3, top, slot * 0.6, base - top);
    stroke(c, ink, 1.1);
    hatch(c, "stone", w, h);
    label(c, value.toFixed(2), x, top - 6);
    label(c, bandName(hz), x, base + fs + 3, grey);
  });
  c.save();
  c.beginPath();
  c.rect(0, 0, w, h);
  bands.forEach((hz, i) => {
    const top = y(rt60Bands[hz]);
    const width = c.measureText(rt60Bands[hz].toFixed(2)).width + 4;
    c.rect(left + (i + 0.5) * slot - width / 2, top - fs - 6, width, fs + 3);
  });
  c.clip("evenodd");
  line(c, left, mean, right, mean, terra, 1.2, [6, 4]);
  c.restore();
  line(c, left - 4, base, right + 4, base, ink, 2);

  const top = base + fs + 17, bottom = h - fs - 21;
  const irRight = right - c.measureText("−60 DB").width - 6;
  const cols = Math.round(irRight - left);
  const tMax = Math.max(0.01, rt * 1.2);
  const energy = new Float64Array(cols + 1);
  let total = 0, sample = roomIr.length - 1;
  for (let i = cols; i >= 0; i--) {
    const target = Math.round(tMax * sr * i / cols);
    while (sample >= target) {
      total += roomIr[sample] ** 2;
      sample--;
    }
    energy[i] = total;
  }
  const yDb = (db: number) => top - db / 70 * (bottom - top);
  c.beginPath();
  energy.forEach((e, i) => {
    const db = total > 0 ? Math.max(-70, 10 * Math.log10(e / total)) : -70;
    c.lineTo(left + i, yDb(db));
  });
  stroke(c, ink, 1.3);
  c.lineTo(irRight, bottom);
  c.lineTo(left, bottom);
  hatch(c, "tone", w, h);
  line(c, left, yDb(-60), irRight, yDb(-60), grey, 0.8, [2, 3]);
  label(c, "−60 DB", right, yDb(-60) + fs * 0.36, grey, "right");
  const rtEnd = left + (irRight - left) * rt / tMax;
  const dim = h - 10;
  line(c, rtEnd, yDb(-60), rtEnd, dim + 4, grey, 0.6);
  dimension(c, left, rtEnd, dim);
  label(c, "RT60 " + rt.toFixed(2) + " S", (left + rtEnd) / 2, dim - 6);
}

export function renderDrawings(input: DrawingInput) {
  section(input);
  spectrum(input);
  reverb(input);
}
