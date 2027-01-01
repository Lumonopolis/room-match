from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import socketserver
import struct
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
DIST_DIR = ROOT / "web" / "dist"
ASSETS_DIR = ROOT / "docs" / "assets"
QA_OUT = ROOT / "web" / "qa" / "frontend-review.json"
BWF_TC = 172_800_000
CHROME_PATH = os.environ.get("PLAYWRIGHT_CHROMIUM_PATH") or None


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass


def start_server(directory: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(directory))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def inspect_wav_header(path: Path) -> dict:
    raw = path.read_bytes()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE", f"Invalid WAV header in {path}"
    sr = 0
    bits = 0
    channels = 1
    data_size = 0
    time_ref = None
    pos = 12
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = struct.unpack_from("<I", raw, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt ":
            channels = struct.unpack_from("<H", raw, body + 2)[0]
            sr = struct.unpack_from("<I", raw, body + 4)[0]
            bits = struct.unpack_from("<H", raw, body + 14)[0]
        elif cid == b"bext" and csize >= 346:
            time_ref = int(struct.unpack_from("<Q", raw, body + 338)[0])
        elif cid == b"data":
            data_size = csize
        pos = body + csize + (csize & 1)
    n_frames = data_size // max(1, (bits // 8) * channels)
    return {
        "bytes": len(raw),
        "channels": channels,
        "sample_rate": sr,
        "bit_depth": bits,
        "duration_s": round(n_frames / max(1, sr), 3),
        "bwf_time_reference": time_ref,
    }


def make_inputs(directory: Path) -> tuple[Path, Path]:
    sys.path.insert(0, str(ROOT / "python"))
    from room_match.io import make_bext_chunk, save_wav

    sr = 48_000
    t = np.arange(int(1.2 * sr)) / float(sr)
    sig = np.column_stack([0.12 * np.sin(2 * np.pi * 180 * t), 0.10 * np.sin(2 * np.pi * 240 * t)])
    bext = make_bext_chunk(time_reference=BWF_TC, description="QA Boom+Lav BWF")
    bwf, short = directory / "adr_2ch_bwf.wav", directory / "short.wav"
    save_wav(bwf, sig, sample_rate=sr, bit_depth=24, bext_chunk=bext)
    save_wav(short, sig[:2400, 0], sample_rate=sr, bit_depth=24)
    return bwf, short


def layout_probe(page: Page, mobile: bool) -> dict:
    result = page.evaluate("""() => {
      const doc = document.documentElement
      const controls = [...document.querySelectorAll('button, [role=slider]')].filter(el => el.checkVisibility())
      const clippedButtons = [], blocked = [], sizes = {}
      for (const el of controls) {
        el.scrollIntoView({block: 'center', behavior: 'instant'})
        const {x,y,width,height,right,bottom} = el.getBoundingClientRect()
        const name = el.id || el.dataset.mode || el.dataset.preset
        sizes[name] = [Math.floor(width), Math.floor(height)]
        if (right > innerWidth || x < 0 || bottom > innerHeight || y < 0) clippedButtons.push(name)
        const dx = Math.min(21, width / 2 - 1), dy = Math.min(21, height / 2 - 1)
        if ([[0,0],[dx,0],[-dx,0],[0,dy],[0,-dy]].some(([a,b]) =>
          !el.contains(document.elementFromPoint(x+width/2+a, y+height/2+b)))) blocked.push(name)
      }
      scrollTo(0,0)
      return {overflowX: doc.scrollWidth > innerWidth, scrollW: doc.scrollWidth, innerW: innerWidth,
              height: doc.scrollHeight, clippedButtons, blocked, sizes}
    }""")
    assert not (result["overflowX"] or result["clippedButtons"] or result["blocked"]), result
    assert len(result["sizes"]) == 26, result
    if mobile:
        assert min(min(size) for size in result["sizes"].values()) >= 44, result
        assert all(size[1] >= 48 for k, size in result["sizes"].items() if k.startswith("s-")), result
    else:
        assert result["height"] <= page.viewport_size["height"], result
    return result


def drag_ruler(page: Page, selector: str, mobile: bool) -> None:
    ruler = page.locator(selector)
    ruler.evaluate("el => el.scrollIntoView({block:'center', behavior:'instant'})")
    box = ruler.bounding_box()
    y = box["y"] + box["height"] / 2
    xs = [box["x"] + box["width"] * f for f in (0.82, 0.65, 0.5, 0.4, 0.3, 0.2, 0.1)]
    if mobile:
        cdp = page.context.new_cdp_session(page)
        for i, x in enumerate(xs):
            cdp.send("Input.dispatchTouchEvent", {
                "type": "touchMove" if i else "touchStart", "touchPoints": [{"x": x, "y": y}]
            })
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        cdp.detach()
    else:
        page.mouse.move(xs[0], y)
        page.mouse.down()
        page.mouse.move(xs[-1], y, steps=6)
        page.mouse.up()


def drop_file(page: Page, selector: str, path: Path) -> None:
    frame = page.locator(selector)
    box = frame.bounding_box()
    cdp = page.context.new_cdp_session(page)
    for event in ("dragEnter", "dragOver", "drop"):
        cdp.send("Input.dispatchDragEvent", {
            "type": event, "x": box["x"] + box["width"] / 2, "y": box["y"] + box["height"] / 2,
            "data": {"items": [], "files": [str(path)], "dragOperationsMask": 1},
        })
        if event == "dragOver":
            assert "RELEASE TO LOAD" in frame.inner_text().upper(), frame.inner_text()
    cdp.detach()


def exercise(page: Page, url: str, mobile: bool, directory: Path) -> tuple[dict, dict, dict]:
    device = "mobile" if mobile else "desktop"
    steps, captures, console_errors, page_errors = [], [], [], []
    downloads, presets = {}, {}
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda error: page_errors.append(str(error)))
    page.set_default_timeout(15_000)
    activate = page.tap if mobile else page.click

    def record(action, *assertions, **evidence):
        steps.append(dict(action=action, status="pass", assertions=list(assertions), **evidence))

    def capture(suffix="", full=False):
        canonical = (device == "desktop" and suffix == "-adr") or (device == "mobile" and suffix == "-first")
        path = (ASSETS_DIR if canonical else directory) / f"studio-{device}{suffix}.png"
        page.evaluate("scrollTo(0,0)")
        page.screenshot(path=path, full_page=full, animations="disabled")
        if canonical:
            captures.append(path.relative_to(ROOT).as_posix())

    def preset(name):
        if name != "adr":
            activate(f"button[data-preset={name}]")
        page.wait_for_function("name => window.__roomMatchState?.preset === name", arg=name)
        state = page.evaluate("window.__roomMatchState")
        assert page.locator("button[data-preset][aria-pressed=true]").get_attribute("data-preset") == name
        assert state["spliceLen"] > state["matchedLen"] > 0, state
        assert state["spliceLayout"] == ("cut" if name == "boom_lav" else "insert"), state
        if name == "adr":
            assert state["deroomApplied"] > 0.5, state
        else:
            assert state["deroomApplied"] == 0, state
        presets[name] = state
        record(f"Open {name}", "Splice exceeds pickup duration", "Expected layout and De-Room strength")
        return state

    def monitor(name):
        activate(f"button[data-mode={name}]")
        current = page.locator('button[data-mode][aria-pressed=true]')
        assert current.count() == 1 and current.get_attribute("data-mode") == name, name

    def choose(selector, file_id, path):
        with page.expect_file_chooser() as chooser:
            activate(selector)
        assert chooser.value.element.get_attribute("id") == file_id
        chooser.value.set_files(path)

    def export(control, key, bwf=False):
        with page.expect_download() as event:
            activate(f"#dl-{control}")
        dl = event.value
        path = dl.path()
        if key == "eq_json":
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data["format"] == "room-match-eq-v1" and len(data["bands"]) == 8
            info = {"bands": len(data["bands"])}
        else:
            info = inspect_wav_header(path)
            assert info["sample_rate"] == 48000 and info["bit_depth"] == 24, info
            if key == "tone60_wav":
                assert abs(info["duration_s"] - 60.0) < 0.05
            if bwf:
                assert info["channels"] == 2 and info["bwf_time_reference"] == BWF_TC, info
                assert info["duration_s"] == 1.2
        downloads[key] = dict(filename=dl.suggested_filename, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **info)
        if key == "matched_wav":
            dl.save_as(directory / "reference.wav")

    page.goto(url, wait_until="networkidle")
    page.evaluate("document.fonts.ready")
    assert preset("adr")["mode"] == "matched_cut"
    layout = layout_probe(page, mobile)
    record("Inspect all actions", "No overflow or blocked targets", "44 px minimum" if mobile else "Sheet fits viewport")
    if mobile:
        plan = page.locator("#key-plan").bounding_box()
        assert plan["y"] + plan["height"] <= page.viewport_size["height"], plan
        capture("-first")
        capture(full=True)
    else:
        capture("-adr")

    drag_ruler(page, "#s-deroom", mobile)
    page.wait_for_function("window.__roomMatchState.deroomApplied === 0")
    activate("#reset-btn")
    page.wait_for_function("window.__roomMatchState.deroomApplied > 0.5")
    record("Drag De-Room to zero and reset", "Solver bypasses then restores De-Room")

    wave = page.locator("#wave-canvas")
    timecode = page.locator("#timecode")
    play = page.locator("#play-btn")
    box = wave.bounding_box()
    activate("#wave-canvas", position={"x": box["width"] * 0.45, "y": box["height"] / 2})
    scrub = timecode.inner_text()
    assert scrub != "0:00.0", scrub
    monitor("raw_cut")
    assert timecode.inner_text() == scrub
    activate("#play-btn")
    assert play.get_attribute("aria-pressed") == "true"
    page.wait_for_function("tc => document.querySelector('#timecode').textContent !== tc", arg=scrub)
    if not mobile:
        capture("-adr-raw")
    monitor("matched_cut")
    switched = timecode.inner_text()
    assert switched >= scrub and play.get_attribute("aria-pressed") == "true"
    activate("#play-btn")
    assert play.get_attribute("aria-pressed") == "false"
    wave.press("Home")
    assert timecode.inner_text() == "0:00.0"
    wave.press("ArrowRight")
    assert timecode.inner_text() != "0:00.0"
    record("Seek, select raw, play, switch to matched, pause, Home, ArrowRight",
           "Paused position retained", "Playback advances across switch", "Keyboard seeks", scrub=scrub, switched=switched)

    preset("boom_lav")
    monitor("raw_cut")
    capture("-boom-lav-raw", mobile)
    monitor("matched_cut")
    capture("-boom-lav", mobile)
    record("Compare classroom gap", "Raw and matched stamps activate exclusively")

    rt_before = preset("doc")["rt60"]
    modes = ["raw_cut", "matched_cut", "dry", "ref", "matched", "tone", "matched_cut"]
    strips = set()
    for mode in modes:
        monitor(mode)
        strips.add(hashlib.sha256(wave.screenshot()).digest())
    assert len(strips) == 6
    record("Select all six sources", "Exactly one stamp pressed", "Six distinct strips rendered", modes=modes)
    if not mobile:
        capture("-doc")

    def value(id):
        return float(page.get_attribute(f"#s-{id}", "aria-valuenow"))

    defaults = dict(deroom=100, eq=100, rev=100, tone=100, rt60=100, drr=0)
    for name in ("eq", "rev", "tone", "drr"):
        slider = page.locator(f"#s-{name}")
        bounds = slider.bounding_box()
        activate(f"#s-{name}", position={"x": bounds["width"] * 0.35, "y": bounds["height"] / 2})
        changed = value(name)
        assert changed < defaults[name], (name, changed)
        slider.press("ArrowRight")
        assert value(name) == changed + (0.5 if name == "drr" else 5)
    rt = page.locator("#s-rt60")
    if not mobile:
        rt.hover()
        page.mouse.wheel(0, -100)
        page.wait_for_function("document.querySelector('#s-rt60').value === '105'")
        record("Wheel up on RT60", "One 5% step")
        rt.press("ArrowLeft")
    rt.press("PageUp")
    assert value("rt60") == 150
    page.wait_for_function("rt => Math.abs(window.__roomMatchState.rt60 - 1.5 * rt) < .02", arg=rt_before)
    rt_scaled = page.evaluate("window.__roomMatchState.rt60")
    assert rt_scaled > rt_before * 1.3
    activate("#reset-btn")
    page.wait_for_function("rt => Math.abs(window.__roomMatchState.rt60 - rt) < .02", arg=rt_before)
    assert {name: value(name) for name in defaults} == defaults
    record("Jump and step EQ, reverb, tone, DRR. Scale RT60 to 150% and reset",
           "Arrows move one step", "Recomputed decay follows scale", "All six controls restored")

    for control, key in [("wav", "matched_wav"), ("wet", "wet_wav"), ("ir", "ir_wav"),
                         ("eq", "eq_json"), ("tone", "tone60_wav")]:
        export(control, key)
    record("Download five office exports", "48 kHz / 24-bit WAV", "60 s tone", "Eight-band EQ v1")

    bwf, short = make_inputs(directory)
    choose("#load-ref", "ref-file", short)
    page.wait_for_function("document.querySelector('#status').textContent.includes('0.4')")
    assert page.evaluate("window.__roomMatchState.preset") == "doc"
    choose("#load-adr", "adr-file", short)
    page.wait_for_function("document.querySelector('#status').textContent.includes('0.1')")
    assert page.evaluate("window.__roomMatchState.preset") == "doc"
    record("Submit a 50 ms clip to each picker", "Both minimum durations announced", "Office retained")

    if mobile:
        choose("#load-adr", "adr-file", bwf)
    else:
        drop_file(page, "#load-adr", bwf)
    page.wait_for_function("window.__roomMatchState.channels === 2 && window.__roomMatchState.hasBwf")
    assert "BWF" in page.inner_text("#export-title").upper()
    export("wav", "bwf_2ch_wav_verified", bwf=True)
    export("wet", "bwf_2ch_wet_verified", bwf=True)
    record("Load stereo BWF pickup and export matched and wet", "Two 48 kHz / 24-bit channels",
           "TimeReference preserved at 172800000 samples")

    choose("button[data-preset=custom]", "ref-file", directory / "reference.wav")
    page.wait_for_function("window.__roomMatchState.preset === 'custom'")
    custom = page.evaluate("window.__roomMatchState")
    assert custom["hasBwf"] and custom["channels"] == 2 and custom["spliceLen"] > 0
    assert "YOUR ROOM" in page.inner_text("#key-plan").upper()
    assert not layout_probe(page, mobile)["overflowX"]
    if mobile:
        capture("-bwf", full=True)
    record("Select User and load exported reference", "Custom room and live splice", "BWF retained")
    if not mobile:
        drop_file(page, "#load-ref", short)
        page.wait_for_function("document.querySelector('#status').textContent.includes('0.4')")
        record("Drop files on both frames", "Release to load", "Reference duration check applies on drop")
    activate("button[data-preset=adr]")
    page.wait_for_function("window.__roomMatchState.preset === 'adr' && !window.__roomMatchState.hasBwf")
    record("Return to lecture hall", "Custom BWF cleared")
    assert not page_errors and not console_errors, (page_errors, console_errors)
    summary = dict(layout=layout, presets=presets, custom=custom,
                   rt60_slider_verified=dict(before=rt_before, scaled_150pct=rt_scaled),
                   console_errors=console_errors, page_errors=page_errors)
    flow = dict(name=device, route="/", viewport=page.viewport_size, dpr=page.evaluate("devicePixelRatio"),
                input="touch and keyboard" if mobile else "mouse, keyboard and file drop",
                steps=steps, screenshots=captures, status="pass")
    return summary, flow, downloads


def main() -> None:
    assert DIST_DIR.exists(), f"Missing {DIST_DIR}. Run npm run build first."
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    httpd, port = start_server(DIST_DIR)
    report = dict(schema_version=1, runner="playwright", target="local-static-dist", flows=[], errors=[])
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME_PATH, headless=True, args=["--disable-gpu"])
            for device, width, height in [("desktop", 1280, 900), ("mobile", 390, 844)]:
                mobile = device == "mobile"
                page = browser.new_page(viewport=dict(width=width, height=height), is_mobile=mobile,
                                        has_touch=mobile, device_scale_factor=3 if mobile else 1, accept_downloads=True)
                with tempfile.TemporaryDirectory() as td:
                    summary, flow, downloads = exercise(page, f"http://127.0.0.1:{port}/", mobile, Path(td))
                assert report.setdefault("downloads", downloads) == downloads, downloads
                report[device] = summary
                report["flows"].append(flow)
                page.close()
            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
    report["identical_downloads_across_viewports"] = True
    QA_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified desktop, touch and seven identical exports. See {QA_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
