from __future__ import annotations

import json
import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import numpy as np
from scipy.io import wavfile
from playwright.sync_api import Browser, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "web" / "dist"
QA = ROOT / "qa"
sys.path.insert(0, str(ROOT / "python"))
from synth_match import dump_vced, dump_vmem, fit_patch, parse_syx

MIDI = """
window.port = {};
navigator.requestMIDIAccess = async ({sysex}) => ({
  sysexEnabled: sysex, inputs: new Map([["in", port]]),
  outputs: new Map([["out", {send: data => window.sent = [...data]}]])
});
"""

PROBE = """({selector, touch}) => {
  const scroll = scrollY, targets = [], misses = [];
  for (const el of document.querySelectorAll(selector)) {
    if (!el.getBoundingClientRect().width) continue;
    const rect = el.getBoundingClientRect();
    if (rect.top < 72 || rect.bottom > innerHeight)
      el.scrollIntoView({block:'center', behavior:'instant'});
    const {left, right, width, height, top, bottom} = el.getBoundingClientRect();
    const name = el.id || Object.entries(el.dataset)[0]?.join('-') || el.tagName;
    const white = el.classList.contains('key-white');
    const x = left + width / 2, y = white ? bottom - 23 : top + height / 2;
    const offsets = touch ? [-19.5, 0, 19.5] : [0];
    const hit = offsets.every(dx => offsets.every(dy =>
      el.contains(document.elementFromPoint(x + dx, y + dy))));
    if (!hit || left < 0 || right > innerWidth) misses.push([name, left, top, width, height]);
    const extra = el.classList.contains("key-black") ? getComputedStyle(el, "::before") : null;
    const hitWidth = extra?.content === '""' ?
      width - parseFloat(extra.left) - parseFloat(extra.right) : width;
    if (touch && (hitWidth < 40 || height < 40)) misses.push([name, hitWidth, height]);
    targets.push({name, faceWidth: width, hitWidth, height});
  }
  if (scrollY !== scroll) window.scrollTo({top: scroll, behavior:'instant'});
  return {overflow: document.documentElement.scrollWidth - innerWidth, scrollX, targets, misses};
}"""


def probe(page: Page, selector: str, touch: bool) -> dict:
    result = page.evaluate(PROBE, dict(selector=selector, touch=touch))
    assert result["targets"] and not result["misses"], (selector, result["misses"])
    assert result["overflow"] == result["scrollX"] == 0, result
    return result


def exercise(browser: Browser, url: str, mobile: bool) -> tuple[dict, dict]:
    name = "mobile" if mobile else "desktop"
    viewport = dict(width=390, height=844) if mobile else dict(width=1280, height=900)
    scale = 3 if mobile else 1
    ctx = browser.new_context(viewport=viewport, has_touch=mobile, is_mobile=mobile, device_scale_factor=scale)
    ctx.add_init_script(MIDI)
    ctx.add_init_script("""const start = AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start = function(...args) {
        window.lastBuffer = this.buffer;
        return start.apply(this, args);
      };""")
    page = ctx.new_page()
    page.set_default_timeout(8000)
    cdp = ctx.new_cdp_session(page)
    errors, shots, steps = [], [], []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
    get = page.locator

    def step(action: str, *checks: str):
        steps.append(dict(action=action, status="pass", assertions=list(checks)))

    def shot(suffix="", full=False):
        path = QA / f"studio-{name}{suffix}.png"
        page.screenshot(path=path, full_page=full)
        shots.append(str(path.relative_to(ROOT)))

    def press(selector):
        el = get(selector)
        el.tap() if mobile else el.click()

    def state():
        return page.evaluate("window.__synthMatchState()")

    def solved(preset, mode="standard"):
        page.wait_for_function("""([preset,mode]) => {
          const s = window.__synthMatchState?.();
          return s?.algorithm && !s.solving && s.presetId === preset && s.mode === mode;
        }""", arg=[preset, mode], timeout=25000)
        page.wait_for_function("!document.getAnimations().some(a => a.playState === 'running')")
        s = state()
        assert s["score"] > 0 and s["f0Hz"] > 0, s
        return {k: s[k] for k in ("algorithm", "feedback", "score", "f0Hz", "solveMs")}

    def value(selector="#fader"):
        return int(get(selector).get_attribute("aria-valuenow"))

    def touch(event, points):
        cdp.send("Input.dispatchTouchEvent", dict(type=event, touchPoints=points))

    def drag(selector, distance):
        get(selector).scroll_into_view_if_needed()
        page.wait_for_function("!document.getAnimations().some(a => a.playState === 'running')")
        rect = get(selector).bounding_box()
        x, y = (rect[k] + rect[d] / 2 for k, d in (("x", "width"), ("y", "height")))
        if mobile:
            touch("touchStart", [dict(x=x, y=y)])
            for i in range(1, 7):
                touch("touchMove", [dict(x=x + i * distance / 6, y=y)])
            touch("touchEnd", [])
        else:
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x, y - distance, steps=6)
            page.mouse.up()

    def download(selector):
        with page.expect_download() as event:
            press(selector)
        assert event.value.suggested_filename.lower().endswith(".syx")
        return event.value.path().read_bytes()

    page.goto(url)
    page.evaluate("document.fonts.ready")
    idle = solved("epiano")
    shot()
    if mobile:
        shot("-full", full=True)
    else:
        (ROOT / "docs/assets/studio-dark.png").write_bytes((QA / "studio-desktop.png").read_bytes())
    layout = probe(page, "button, [role=slider], .op-node, input[type=range], select", mobile)
    layout["hit_probe"] = "40×40 CSS px, nine points per control" if mobile else "Center of each control"
    layout["min_hit_width"] = min(t["hitWidth"] for t in layout["targets"])
    layout["min_hit_height"] = min(t["height"] for t in layout["targets"])
    layout["lit_scope_pixels"] = page.evaluate("""() => [...document.querySelectorAll('.scope canvas')].map(c => {
      const data = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let count = 0;
      for (let i = 3; i < data.length; i += 4) if (data[i] > 80) count++;
      return count;
    })""")
    assert len(layout["lit_scope_pixels"]) == 2 and min(layout["lit_scope_pixels"]) > 100
    assert get("#piano").bounding_box()["width"] > 280
    assert get("[data-midi='36']").is_visible() != mobile
    assert get(".key-black:visible").count() == (5 if mobile else 15)
    assert page.evaluate("""() => {
      const keys = [...document.querySelectorAll('[data-preset]')].map(b => b.getBoundingClientRect());
      const p = document.querySelector('#piano').getBoundingClientRect();
      return keys.length === 6 && keys.every(k => k.top === keys[0].top) && p.bottom <= innerHeight &&
        [...document.querySelectorAll('.key-black')].every(k => {
          const r = k.getBoundingClientRect();
          return !r.width || r.left >= p.left && r.right <= p.right;
        });
    }""")
    step("Open Studio", "E.Piano solved", "Both scope panes lit", "Six presets share one row", "Keyboard fits first screen",
         "All visible controls pass hit tests", "Zero horizontal overflow")

    if not mobile:
        data = page.evaluate_handle("""() => {
          const transfer = new DataTransfer();
          transfer.items.add(new File(['wave'], 'note.wav', {type:'audio/wav'}));
          return transfer;
        }""")
        get("#drop-zone").dispatch_event("dragover", {"dataTransfer": data})
        assert "DROP" in get("#lcd-text").text_content()
        shot("-drag")
        get("#drop-zone").dispatch_event("dragleave", {"dataTransfer": data})
        step("Drag an audio file over Studio", "LCD prompts for the drop")

    press("[data-preset=harp]")
    harp = solved("harp")
    assert 430 < harp["f0Hz"] < 450, harp
    step("Choose Harp", "CC0 WAV solved at A4")
    for side in ("target", "match"):
        button = f"#btn-play-{side}"
        press(button)
        get(button + ".active-play").wait_for()
        get(button + ".active-play").wait_for(state="detached")
        step(f"Audition {side}", "Playback starts and ends")

    rate, pcm = wavfile.read(DIST / "presets/concert-harp.wav")
    reference = fit_patch(pcm / 32768, rate, patch_name="HARP")
    samples = page.evaluate("Array.from(lastBuffer.getChannelData(0))")
    error = float(np.max(np.abs(reference.rendered_audio - samples)))
    assert error < 1e-6, error
    assert download("#btn-syx") == dump_vced(reference.patch)
    harp["max_sample_error"] = error
    step("Compare actual DX7 audition and download with Python", "Samples within 1e-6", "Identical voice bytes")

    press("[data-preset=bass]")
    bass = solved("bass")
    assert bass["feedback"] >= 5 and bass["solveMs"] < 5000, bass
    step("Choose Moog Bass", "Feedback ≥5", "Warm solve under 5 s")
    press("#btn-master")
    page.wait_for_function("window.__synthMatchState().solving")
    if not mobile:
        page.wait_for_timeout(220)
        assert "MASTER SOLVE" in get("#lcd-text").text_content()
        assert get("#alg-graph[inert] .op-node").count() == 6
        assert get("#led").get_attribute("data-digits") == "--"
        shot("-solving")
    master = solved("bass", "master")
    assert "MASTER" in get("#lcd-text").text_content()
    shot("-bass")
    step("Press Master", "Solving state entered", "Master patch displayed")
    press("#btn-match")
    page.wait_for_function("window.__synthMatchState().solving")
    solved("bass")
    step("Press Match", "Standard solve replaces Master")
    press("#btn-play-phrase")
    page.wait_for_function("window.__synthMatchState().phrasePlaying")
    press("#btn-play-phrase")
    assert not state()["phrasePlaying"]
    step("Start and stop Phrase", "Playback toggled twice")

    press("#btn-master")
    page.wait_for_function("window.__synthMatchState().solving")
    press("[data-preset=epiano]")
    latest = solved("epiano")
    assert latest["algorithm"] == idle["algorithm"] and latest["f0Hz"] == idle["f0Hz"]
    step("Switch from bass to E.Piano during Master", "Latest preset wins", "Initial algorithm and pitch restored")
    press(".op-node[data-op='2']")
    assert state()["selectedOp"] == 2
    press("[data-param=ol]")
    assert state()["parameter"] == "ol"
    before = value()
    drag("#fader .cap", 65 if mobile else 38)
    after = value()
    assert before < after < 99, (before, after)
    press("#step-up")
    assert value() == after + 1
    press("#step-down")
    assert value() == after
    assert "OP2" in get("#lcd-text").text_content()
    page.wait_for_function("!document.getAnimations().some(a => a.playState === 'running')")
    if mobile:
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        assert page.evaluate("""() => document.querySelector(".lcd-case").getBoundingClientRect().bottom
            <= document.querySelector(".kleft").getBoundingClientRect().top""")
    shot("-edit")
    step("Select OP2 and OUT LVL, drag the cap, then press +1 and −1",
         f"Output level changed from {before} to {after}", "Both steps correct", "LCD shows OP2")
    if not mobile:
        for key, expected in (("ArrowDown", after - 1), ("PageDown", after - 11),
                              ("PageUp", after - 1), ("ArrowUp", after)):
            get("#fader").press(key)
            assert value() == expected
        step("Focus fader and use arrow and page keys", "Steps of one and ten restore original level")
    changes = {}
    for param in ("kvs", "kls"):
        press(f"[data-param={param}]")
        assert state()["parameter"] == param
        direction = -1 if value() else 1
        dest = value() + direction
        press("#step-down" if direction < 0 else "#step-up")
        assert value() == dest
        changes[param] = dest

    voice = download("#btn-syx")
    bank = download("#btn-bank")
    patch, = parse_syx(voice)
    voices = parse_syx(bank)
    assert len(voice) == 163 and dump_vced(patch) == voice
    assert len(bank) == 4104 and len(voices) == 32 and voices[0] == patch and dump_vmem(voices) == bank
    op = patch.operators[1]
    assert (op.output_level, op.key_vel_sens, op.kbd_right_depth) == (after, changes["kvs"], changes["kls"])
    step("Edit VEL and KLS, then download .SYX and BANK 32",
         "163-byte VCED and 4104-byte VMEM round-trip exactly", "OP2 edits persisted in both downloads")

    velocity = value("#play-vel")
    drag("#play-vel", -34)
    assert value("#play-vel") < velocity
    step("Drag VEL wheel", "Velocity decreases")
    if mobile:
        for button, note in (("down", 36), ("up", 48), ("up", 60), ("down", 48)):
            press("#oct-" + button)
            assert get(f"[data-midi='{note}']").is_visible()
            probe(page, ".key-white, .key-black", True)
        step("Use OCT − and OCT +", "C2, C3 and C4 ranges reachable", "Each key has a 40×40 hit area")

    get("#piano").scroll_into_view_if_needed()
    if mobile:
        notes = [get(f"[data-midi='{m}']").bounding_box() for m in (48, 52, 55)]
        touch("touchStart", [dict(id=i, x=r["x"]+r["width"]/2, y=r["y"]+r["height"]-25)
                             for i, r in enumerate(notes)])
        assert get(".key-white.active").count() == 3
        touch("touchEnd", [])
    else:
        for key in "zcb":
            page.keyboard.down(key)
        assert get(".key-white.active").count() == 3
        for key in "zcb":
            page.keyboard.up(key)
    get(".key-white.active").first.wait_for(state="detached")
    sharp = get("[data-midi='49']")
    rect = sharp.bounding_box()
    x, y = rect["x"] + rect["width"] / 2, rect["y"] + 20
    if mobile:
        touch("touchStart", [dict(x=x, y=y)])
    else:
        page.mouse.move(x, y)
        page.mouse.down()
    get("[data-midi='49'].active").wait_for()
    if mobile:
        touch("touchEnd", [])
    else:
        page.mouse.up()
    step("Play C3, E3, G3 together, then C♯3", "Three white keys active then released", "Black key active")

    press("#btn-midi")
    get("#btn-midi.active").wait_for()
    assert bytes(page.evaluate("window.sent")) == voice
    page.evaluate("port.onmidimessage({data:[144, 55, 96]})")
    assert get("[data-midi='55'].active").count() == 1
    if not mobile:
        shot("-midi")
    page.evaluate("port.onmidimessage({data:[128, 55, 0]})")
    assert not get("[data-midi='55'].active").count()
    step("Connect simulated WebMIDI and send G3 on/off", "MIDI SysEx equals downloaded VCED", "G3 toggles")

    press("[data-param=ol]")
    track = get("#fader")
    track.scroll_into_view_if_needed()
    rect = track.bounding_box()
    center = dict(x=rect["width"] / 2, y=rect["height"] / 2)
    if mobile:
        track.tap(position=center)
    else:
        track.click(position=center)
    middle = value()
    assert 47 <= middle <= 52, middle
    if not mobile:
        for delta, expected in ((-100, middle+1), (100, middle)):
            page.mouse.wheel(0, delta)
            page.wait_for_function("n => +document.querySelector('#fader').ariaValueNow === n", arg=expected)
        step("Wheel up and down over fader", "Exactly one increment per event")
    btn = get("#step-up").bounding_box()
    pt = dict(x=btn["x"] + btn["width"]/2, y=btn["y"] + btn["height"]/2)
    if mobile:
        touch("touchStart", [pt])
    else:
        page.mouse.move(**pt)
        page.mouse.down()
    page.wait_for_function("n => +document.querySelector('#fader').ariaValueNow >= n", arg=middle+3)
    if mobile:
        touch("touchEnd", [])
    else:
        page.mouse.up()
    released = value()
    page.wait_for_timeout(180)
    assert value() == released
    step("Press track center, then hold +1", "Cap jumps to midpoint", "Steps repeat until released")

    press("[data-param=alg]")
    press("[data-param=alg]")
    sheet = get("#alg-sheet")
    sheet.wait_for()
    assert sheet.evaluate("""el => {
        const panel = el.getBoundingClientRect();
        const chart = document.querySelector("#alg-graph").getBoundingClientRect();
        const lcd = document.querySelector(".lcd-case").getBoundingClientRect();
        return getComputedStyle(el,"::backdrop").backgroundColor === "rgba(0, 0, 0, 0)" &&
            Math.abs(chart.left-panel.left) < 1 && Math.abs(chart.right-panel.right) < 1 &&
            panel.top < chart.bottom && panel.bottom > chart.top && panel.top >= lcd.bottom;
    }""")
    shot("-sheet")
    page.keyboard.press("Escape")
    sheet.wait_for(state="hidden")
    press("[data-param=alg]")
    sheet.wait_for()
    if mobile:
        page.touchscreen.tap(6, 36)
    else:
        page.mouse.click(6, 36)
    sheet.wait_for(state="hidden")
    assert state()["algorithm"] == latest["algorithm"]
    step("Open the algorithm sheet and dismiss with Escape and an outside press",
         "Transparent backdrop", "Panel aligned with chart and clears LCD", "Selection unchanged")
    press("[data-param=alg]")
    choices = probe(page, "#alg-sheet [data-alg]", mobile)
    assert len(choices["targets"]) == 32
    press("#alg-sheet [data-alg='1']")
    if mobile:
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        anchor = track.bounding_box()["y"]
        plus = get("#step-up").bounding_box()
        fixed = (plus["x"] + plus["width"]/2, plus["y"] + plus["height"]/2)
    for alg in range(1, 33):
        if alg > 1:
            if mobile:
                page.touchscreen.tap(*fixed)
            else:
                press("#step-up")
        if mobile:
            assert abs(track.bounding_box()["y"] - anchor) < 2, (alg, anchor, track.bounding_box())
        assert state()["algorithm"] == alg, (alg, state()["algorithm"], get("#step-up").bounding_box(), page.evaluate("scrollY"))
        nodes = probe(page, ".op-node", mobile)
        assert len(nodes["targets"]) == 6
    if mobile:
        step("Tap +1 at a fixed screen position across all 32 algorithms", "Data entry stays under the finger")
    layout["algorithm_choices"] = len(choices["targets"])
    layout["operator_hit_tests"] = 32 * len(nodes["targets"])
    page.evaluate("window.scrollTo(0, 0)")
    shot("-alg32", full=mobile)
    step("Choose ALG 01 from the sheet and advance through ALG 32",
         "All 32 choices are reachable", "All 192 operator targets pass hit tests", "Zero horizontal overflow")

    with page.expect_file_chooser() as event:
        press("#btn-upload")
    event.value.set_files(dict(name="bad.wav", mimeType="audio/wav", buffer=b"bad"))
    page.wait_for_function("document.getElementById('lcd-text').textContent.includes('LOAD FAILED')")
    assert state()["algorithm"] == 32
    with page.expect_file_chooser() as event:
        press("#btn-upload")
    event.value.set_files(DIST / "presets/concert-harp.wav")
    recovered = solved("custom")
    assert 430 < recovered["f0Hz"] < 450
    step("Load invalid WAV then retry with concert harp", "Error on LCD", "Previous patch retained", "A4 restored")
    if mobile:
        page.evaluate("""async () => {
          const ctx = new AudioContext();
          const wav = await fetch("presets/concert-harp.wav");
          const audio = await ctx.decodeAudioData(await wav.arrayBuffer());
          navigator.mediaDevices.getUserMedia = async () => {
            await ctx.resume();
            const out = ctx.createMediaStreamDestination();
            const src = ctx.createBufferSource();
            src.buffer = audio;
            src.connect(out);
            src.start(ctx.currentTime + .04);
            return out.stream;
          };
        }""")
        press("#btn-mic")
        get("#btn-mic.active").wait_for()
        page.wait_for_function("""() => document.querySelector("#lcd-text").textContent.includes("MIC-CLIP") &&
            !window.__synthMatchState().solving""")
        assert 430 < state()["f0Hz"] < 450
        page.evaluate("() => { navigator.mediaDevices.getUserMedia = () => Promise.reject(new Error('Denied')); }")
        press("#btn-mic")
        page.wait_for_function("document.querySelector('#lcd-text').textContent.includes('MIC UNAVAILABLE')")
        assert get("#btn-mic").is_enabled()
        step("Record harp through simulated mic and retry with permission denied",
             "MediaRecorder decoded A4", "Microphone re-enabled after denial")
    assert not errors, errors
    ctx.close()
    return (dict(**viewport, device_scale_factor=scale, errors=errors, layout=layout, idle=idle,
                 vced_bytes=len(voice), vmem_bytes=len(bank),
                 harp_cc0_match=harp, bass_match=bass, bass_master=master, screenshots=shots),
            dict(name=f"Studio {name}", viewport=viewport, status="pass", steps=steps, route="/",
                 input="touch" if mobile else "mouse and keyboard"))


def main() -> None:
    QA.mkdir(exist_ok=True)
    handler = partial(SimpleHTTPRequestHandler, directory=str(DIST))
    with ThreadingHTTPServer(("127.0.0.1", 4179), handler) as server, sync_playwright() as p:
        Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/"
        report = dict(schema_version=1, runner="playwright", url=url, viewports={}, flows=[])
        try:
            browser = p.chromium.launch(executable_path=os.getenv("PLAYWRIGHT_CHROMIUM_PATH"))
            for name in ("desktop", "mobile"):
                detail, flow = exercise(browser, url, name == "mobile")
                report["viewports"][name] = detail
                report["flows"].append(flow)
                print(name, len(flow["steps"]), "steps passed", flush=True)
            browser.close()
        finally:
            server.shutdown()
    (QA / "frontend-review.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
