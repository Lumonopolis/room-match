async ({ fps, marks, duration_s, anchors }) => {
  const studio = window.__ROOM_MATCH_DEMO__;
  const frame = t => Math.round(t * fps);
  const shots = [
    [0, "metrics"], [1.1, "pull"], [1.6, "index"], [2.8, "monitor"],
    [3.3, "push"], [5.3, "strip"], [7.87, "monitor"], [8.37, "spectrum"],
    [10.2, "strip"], [12.9, "reverb"], [14.3, "sheet"], [15.58, "index"],
    [16.78, "monitor"], [17.2, "gap"], [22.68, "monitor"], [23.18, "gap"],
    [27, "metrics"], [29.07, "index"], [30.27, "monitor"], [30.7, "strip"],
    [35.27, "monitor"], [35.77, "spectrum"], [37.4, "strip"], [40.6, "export"], [42.2, "sheet"],
  ];
  const scenes = [
    [0, "adr", "c1"], [1.6, "adr", "c1"], [15.58, "boom_lav", "c2"], [29.07, "doc", "c3"],
  ];
  const stamps = [
    [0, "matched_cut"], [2.85, "raw_cut"], [7.95, "matched_cut"],
    [16.78, "raw_cut"], [22.76, "matched_cut"], [30.27, "raw_cut"], [35.35, "matched_cut"],
  ];
  const load = preset => studio.loadPresetWavUrls({
    preset, refUrl: `/scenes/${preset}_ref.wav`, adrUrl: `/scenes/${preset}_adr.wav`,
  });
  let info = await load(scenes[0][1]);
  const app = document.querySelector("#app");
  const box = selector => document.querySelector(selector).getBoundingClientRect();
  const sheet = box("#app"), title = box("#title-block"), index = box("#index");
  const key = box("#key-plan"), monitor = box("#monitor"), tx = box("#transmittal");
  const strip = box("#wave-canvas"), metrics = box("#metrics");
  const center = r => r.x + r.width / 2;
  const indexTop = key.top - 8;
  const indexBottom = box("#index [data-preset=doc]").bottom + 12;
  const indexScale = 720 / (indexBottom - indexTop);
  const cameras = {
    sheet: [center(sheet), sheet.y + sheet.height / 2, .92 * Math.min(1280 / sheet.width, 720 / sheet.height)],
    index: [index.left - 14 + 640 / indexScale, (indexTop + indexBottom) / 2, indexScale],
    monitor: [center(monitor), monitor.top + 98, 3.54],
    strip: [center(strip) - 10, strip.y + strip.height / 2 + 1, 3.31],
    gap: [center(strip) + 13, strip.y + strip.height / 2, 2.74],
    spectrum: [218, 514, 2.7],
    reverb: [664, 516, 2.85],
    metrics: [center(title), metrics.top + 8, 3.55],
    export: [center(tx), tx.top - 48, 3.55],
  };
  app.style.transformOrigin = "0 0";
  const shoot = i => {
    const [start, key] = shots.findLast(([t]) => i >= frame(t));
    const [x, y, z] = cameras[key === "pull" ? "metrics" : key === "push" ? "sheet" : key];
    let scale = z, cx = x * z, cy = y * z;
    if (key === "pull" || key === "push") {
      const push = key === "push";
      const [u, v, end] = push ? cameras.strip : cameras.sheet;
      const first = push ? frame(start) : frame(start) - 1;
      const last = push ? frame(5.3) : frame(1.6) - 1;
      const t = (i - first) / (last - first);
      const eased = t * t * (3 - 2 * t);
      scale = z * (end / z) ** eased;
      const f = (scale - z) / (end - z);
      cx += f * (u * end - cx);
      cy += f * (v * end - cy);
    }
    const dx = 640 - cx + (scale - 1) * sheet.x;
    const dy = 360 - cy + (scale - 1) * sheet.y;
    app.style.transform = `translate(${dx}px,${dy}px) scale(${scale})`;
    return i === frame(start) || !["spectrum", "reverb", "metrics"].includes(key);
  };
  const position = (clip, t) => {
    const source = anchors[clip];
    const target = [0, info.spliceStartSec, info.pauseEndSec ?? info.spliceEndSec, info.durSec];
    const j = Math.min(2, source.findLastIndex(s => s <= t));
    const f = (t - source[j]) / (source[j + 1] - source[j]);
    return target[j] + f * (target[j + 1] - target[j]);
  };
  const starts = new WeakMap();
  const advance = (i, hold = 0) => {
    for (const a of app.getAnimations({subtree: true})) {
      if (a.playState === "finished") continue;
      if (!starts.has(a)) {
        starts.set(a, i + hold);
        a.pause();
      }
      a.currentTime = Math.max(0, i - starts.get(a)) * 1000 / fps;
      if (a.currentTime >= a.effect.getComputedTiming().endTime) a.finish();
    }
  };
  window.captureFrame = async i => {
    const [at, preset, id] = scenes.findLast(([t]) => i >= frame(t));
    if (i && frame(at) === i) {
      const loading = load(preset);
      advance(i, 3);
      info = await loading;
    }
    const clip = id + (i < frame(marks[id + "_mid"][0]) ? "_raw" : "_mat");
    const [start, end] = marks[clip];
    const mode = stamps.findLast(([t]) => i >= frame(t))[1];
    const playing = i >= frame(start) && i < frame(end);
    const posSec = position(clip, Math.max(0, Math.min(end, i / fps) - start));
    studio.setFrame({posSec, mode, playing});
    if (i === frame(41)) document.querySelector("#dl-wav").click();
    advance(i, i && i === frame(at) ? 3 : 0);
    return shoot(i);
  };
  const review = shots.map(([at], j) => frame((at + (shots[j + 1]?.[0] ?? duration_s)) / 2));
  for (const [j, clip] of [[5,"c1_raw"], [8,"c1_mat"], [13,"c2_raw"], [15,"c2_mat"], [19,"c3_raw"], [22,"c3_mat"]]) {
    review[j] = frame(marks[clip][0] + (anchors[clip][1] + anchors[clip][2]) / 2);
  }
  review[1] = frame(1.6) - 1;
  review[24] = frame(44.1);
  const actions = [...scenes, ...stamps, [41]].map(([t]) => frame(t));
  return {review, actions};
}
