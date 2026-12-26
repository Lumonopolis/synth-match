from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
from argparse import ArgumentParser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "web" / "dist"
DOCS_ASSETS = ROOT / "docs" / "assets"
CHROMIUM_BIN = os.environ.get("PLAYWRIGHT_CHROMIUM_PATH")

sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import build_in_domain_corpus, build_out_of_model_corpus
from synth_match.features import analyze_target, load_wav
from synth_match.patch import DX7Patch
from synth_match.solver import fit_patch
from synth_match.sysex import dump_vced, parse_syx
from synth_match.synth import render_sequence

FPS = 30
SR = 44100
WIDTH = 1280
HEIGHT = 720
CLIP = {"x": 0, "y": 0, "width": WIDTH, "height": HEIGHT}


def _normalize(x: np.ndarray, peak_target: float = 0.88) -> np.ndarray:
    pk = float(np.max(np.abs(x))) + 1e-9
    return x * (peak_target / pk)


def _soft_limit(x: np.ndarray, drive: float = 1.05, ceiling: float = 0.90) -> np.ndarray:
    pk = float(np.max(np.abs(x))) + 1e-9
    scaled = x * (ceiling / pk) * drive
    return np.tanh(scaled) * (ceiling / np.tanh(drive))


def _fade_edges(x: np.ndarray, sr: int, in_ms: float = 4.0, out_ms: float = 20.0) -> np.ndarray:
    y = x.copy()
    ni = min(y.size, max(1, int(round(sr * in_ms / 1000.0))))
    no = min(y.size, max(1, int(round(sr * out_ms / 1000.0))))
    y[:ni] *= np.linspace(0.0, 1.0, ni)
    y[-no:] *= np.linspace(1.0, 0.0, no)
    return y


def _roundtrip_syx(patch: DX7Patch) -> tuple[DX7Patch, bytes]:
    raw = dump_vced(patch)
    assert len(raw) == 163 and raw[0] == 0xF0 and raw[-1] == 0xF7
    voice = parse_syx(raw, verify_checksum=True)[0]
    assert dump_vced(voice) == raw
    return voice, raw


def _boost_single_modulator(patch: DX7Patch, op_num: int = 2, delta_ol: int = 38) -> tuple[DX7Patch, list[tuple[int, int, int]]]:
    """Boost exactly ONE active modulator operator (1-indexed) for an honest single-slider live FM brightness demo."""
    p = copy.deepcopy(patch)
    orig = p.operators[op_num - 1].output_level
    nxt = min(99, orig + delta_ol)
    p.operators[op_num - 1].output_level = nxt
    return p, [(op_num, orig, nxt)]


def build_showcase_assets() -> tuple[np.ndarray, dict]:
    """Solve all 3 sounds via Studio Master, round-trip 163 B .syx, and build synced audio + scene script."""
    in_dom_16k = {t.id: t for t in build_in_domain_corpus(sample_rate=16000)}
    in_dom_hi = {t.id: t for t in build_in_domain_corpus(sample_rate=SR)}
    oom_16k = {t.id: t for t in build_out_of_model_corpus(sample_rate=16000)}
    oom_hi = {t.id: t for t in build_out_of_model_corpus(sample_rate=SR)}

    bass_16k = oom_16k["oom_sub_moog_bass"]
    bass_src_hi = _fade_edges(_normalize(oom_hi["oom_sub_moog_bass"].audio, 0.82), SR)
    bass_fit = fit_patch(bass_16k.audio, bass_16k.sample_rate, patch_name="MOOG BASS", use_bank=True, mode="master", expressive=True)
    bass_patch, bass_syx = _roundtrip_syx(bass_fit.patch)
    bass_ana = analyze_target(bass_16k.audio, bass_16k.sample_rate)

    bass_notes = [
        (0.00, 45, 0.36, 0.90),
        (0.40, 45, 0.16, 0.30),
        (0.60, 57, 0.26, 1.00),
        (0.90, 55, 0.22, 0.72),
        (1.16, 52, 0.24, 0.84),
        (1.44, 48, 0.20, 0.42),
        (1.68, 50, 0.28, 0.92),
        (2.00, 52, 0.22, 0.76),
        (2.26, 43, 0.26, 0.64),
        (2.56, 45, 0.44, 0.96),
        (3.10, 45, 0.20, 0.34),
        (3.34, 48, 0.20, 0.48),
        (3.58, 50, 0.22, 0.64),
        (3.84, 51, 0.20, 0.78),
        (4.08, 52, 0.34, 0.92),
        (4.48, 55, 0.26, 0.86),
        (4.78, 57, 0.34, 1.00),
        (5.18, 55, 0.20, 0.70),
        (5.42, 52, 0.22, 0.80),
        (5.68, 48, 0.24, 0.74),
        (5.96, 45, 0.44, 0.96),
        (6.48, 43, 0.24, 0.68),
        (6.76, 45, 1.00, 1.00),
    ]
    bass_phrase = _fade_edges(
        _soft_limit(render_sequence(bass_patch, bass_notes, sample_rate=SR, normalize_peak=False), 1.08, 0.88),
        SR,
        in_ms=3.0,
        out_ms=35.0,
    )

    harp_wav_path = ROOT / "bench" / "real_cc0" / "real_concert_harp_a4.wav"
    harp_16k_full, _ = load_wav(harp_wav_path, target_sr=16000)
    harp_16k = harp_16k_full[: int(1.30 * 16000)]
    harp_hi, _ = load_wav(harp_wav_path, target_sr=SR)
    harp_src_hi = _fade_edges(_normalize(harp_hi[: int(1.15 * SR)], 0.82), SR, in_ms=3.0, out_ms=30.0)
    harp_fit = fit_patch(harp_16k, 16000, patch_name="HARP", use_bank=True, mode="master", expressive=True)
    harp_patch, harp_syx = _roundtrip_syx(harp_fit.patch)
    harp_ana = analyze_target(harp_16k, 16000)

    harp_notes = [
        (0.00, 45, 1.65, 0.56),
        (0.14, 52, 1.55, 0.60),
        (0.28, 57, 1.45, 0.66),
        (0.42, 59, 1.40, 0.70),
        (0.56, 60, 1.35, 0.76),
        (0.70, 64, 1.30, 0.80),
        (0.84, 69, 1.25, 0.84),
        (0.98, 72, 1.25, 0.88),
        (1.55, 41, 1.60, 0.62),
        (1.69, 48, 1.50, 0.68),
        (1.83, 53, 1.45, 0.72),
        (1.97, 57, 1.40, 0.78),
        (2.11, 60, 1.35, 0.82),
        (2.25, 64, 1.30, 0.88),
        (2.39, 69, 1.25, 0.92),
        (3.10, 50, 1.50, 0.70),
        (3.24, 57, 1.40, 0.76),
        (3.38, 60, 1.35, 0.82),
        (3.52, 64, 1.30, 0.88),
        (3.66, 69, 1.25, 0.94),
        (3.80, 72, 1.25, 0.98),
        (4.55, 40, 1.45, 0.76),
        (4.69, 47, 1.35, 0.82),
        (4.83, 52, 1.30, 0.86),
        (4.97, 57, 1.25, 0.92),
        (5.11, 64, 1.20, 0.96),
        (5.25, 68, 1.20, 1.00),
        (6.00, 45, 2.05, 0.90),
        (6.07, 52, 1.98, 0.92),
        (6.14, 57, 1.91, 0.95),
        (6.21, 60, 1.84, 0.97),
        (6.28, 64, 1.77, 0.99),
        (6.35, 69, 1.70, 1.00),
        (6.42, 71, 1.63, 1.00),
    ]
    harp_phrase = _fade_edges(
        _soft_limit(render_sequence(harp_patch, harp_notes, sample_rate=SR, normalize_peak=False), 1.06, 0.88),
        SR,
        in_ms=4.0,
        out_ms=55.0,
    )

    ep_16k = in_dom_16k["dx7_ep_01"]
    ep_src_hi = _fade_edges(_normalize(in_dom_hi["dx7_ep_01"].audio, 0.82), SR)
    ep_fit = fit_patch(ep_16k.audio, ep_16k.sample_rate, patch_name="E.PIANO", use_bank=True, mode="master", expressive=True)
    ep_patch, ep_syx = _roundtrip_syx(ep_fit.patch)
    ep_ana = analyze_target(ep_16k.audio, ep_16k.sample_rate)
    ep_bright, ep_tweaked_ops = _boost_single_modulator(ep_patch, op_num=2, delta_ol=38)

    cmaj9_chord = [
        (0.00, 48, 1.85, 0.92),
        (0.05, 55, 1.80, 0.94),
        (0.10, 59, 1.75, 0.96),
        (0.15, 62, 1.70, 0.98),
        (0.20, 64, 1.65, 1.00),
        (0.26, 67, 1.59, 1.00),
    ]
    ep_base_notes = [
        (0.00, 48, 1.15, 0.30),
        (0.03, 55, 1.12, 0.30),
        (0.06, 59, 1.09, 0.32),
        (0.09, 62, 1.06, 0.34),
        (0.12, 64, 1.03, 0.36),
        (1.28, 45, 1.15, 0.64),
        (1.31, 55, 1.12, 0.66),
        (1.34, 59, 1.09, 0.68),
        (1.37, 60, 1.06, 0.70),
        (1.40, 64, 1.03, 0.72),
        (2.58, 50, 0.88, 0.92),
        (2.61, 57, 0.85, 0.94),
        (2.64, 60, 0.82, 0.96),
        (2.67, 64, 0.79, 0.98),
    ] + [(st + 3.60, m, 1.05, v) for st, m, _, v in cmaj9_chord]
    tweak_rel_start = 4.78
    tweak_rel_end = 5.58
    tweak_chord_offset = 5.62
    ep_tweak_notes = cmaj9_chord
    y_ep_a = render_sequence(ep_patch, ep_base_notes, sample_rate=SR, normalize_peak=False)
    y_ep_b = render_sequence(ep_bright, ep_tweak_notes, sample_rate=SR, normalize_peak=False)
    tweak_idx = int(round(tweak_chord_offset * SR))
    ep_total = max(y_ep_a.size, tweak_idx + y_ep_b.size)
    y_ep_mix = np.zeros(ep_total, dtype=np.float64)
    y_ep_mix[: y_ep_a.size] += y_ep_a
    y_ep_mix[tweak_idx : tweak_idx + y_ep_b.size] += y_ep_b
    ep_phrase = _fade_edges(_soft_limit(y_ep_mix, 1.06, 0.88), SR, in_ms=4.0, out_ms=65.0)
    ep_all_notes = ep_base_notes + [(st + tweak_chord_offset, m, g, v) for st, m, g, v in ep_tweak_notes]

    intro_gap = np.zeros(round(2 * SR))
    select_gap = np.zeros(round(1.30 * SR))
    solve_gap = np.zeros(round(2 * SR))
    tail_pad = np.zeros(round(1.80 * SR))
    blocks = [
        ("intro", intro_gap),
        ("bass_select", select_gap),
        ("bass_src", bass_src_hi),
        ("bass_solve", solve_gap),
        ("bass_phrase", bass_phrase),
        ("harp_select", select_gap),
        ("harp_src", harp_src_hi),
        ("harp_solve", solve_gap),
        ("harp_phrase", harp_phrase),
        ("ep_select", select_gap),
        ("ep_src", ep_src_hi),
        ("ep_solve", solve_gap),
        ("ep_phrase", ep_phrase),
        ("tail", tail_pad),
    ]

    full_audio = np.clip(np.concatenate([b for _, b in blocks]), -0.96, 0.96)
    marks: dict[str, tuple[float, float]] = {}
    cursor = 0
    for name, seg in blocks:
        marks[name] = (cursor / SR, (cursor + seg.size) / SR)
        cursor += seg.size

    scenes = []
    for key, target, fit, syx, notes in [
        ("bass", bass_ana, bass_fit, bass_syx, bass_notes),
        ("harp", harp_ana, harp_fit, harp_syx, harp_notes),
        ("ep", ep_ana, ep_fit, ep_syx, ep_all_notes),
    ]:
        assert fit.patch.algorithm in fit.algorithm_scores
        scenes.append({
            "key": key,
            "presetId": "epiano" if key == "ep" else key,
            "label": fit.patch.name.strip(),
            "targetAudio": target.audio.tolist(),
            "sampleRate": int(target.sample_rate),
            "syxBytes": list(syx),
            "f0Hz": float(fit.f0_hz),
            "durationS": float(fit.duration_s),
            "noteOffS": float(fit.note_off_s),
            "solveMs": float(fit.solve_time_ms),
            "scored": list(fit.algorithm_scores),
            "notes": notes,
        })
    return full_audio, {
        "duration_s": cursor / SR,
        "fps": FPS,
        "marks": marks,
        "scenes": scenes,
        "tweak": {"operator": ep_tweaked_ops[0], "start": tweak_rel_start, "end": tweak_rel_end},
    }


def step(page, plan, index):
    height = plan["heights"].get(str(index))
    if height and height != page.viewport_size["height"]:
        page.set_viewport_size({"width": WIDTH, "height": height})
        page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
    return page.evaluate("i => captureFrame(i)", index)


def capture(url: str, script: dict, output, poster: Path) -> list[int]:
    camera = Path(__file__).with_name("showcase_camera.js").read_text(encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=CHROMIUM_BIN, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url + "?headless=1")
        page.wait_for_function("Boolean(window.__synthMatchStudio)", timeout=10000)
        page.evaluate("document.fonts.ready")
        plan = page.evaluate(camera, script)
        midpoints = plan["midpoints"]
        frame_count = int(np.ceil(script["duration_s"] * FPS))
        png = None
        for index in range(frame_count):
            if step(page, plan, index) or png is None:
                png = page.screenshot(type="png", clip=CLIP)
            if errors:
                raise RuntimeError(f"Capture failed on frame {index}: {errors}")
            if index == midpoints[10]:
                poster.write_bytes(png)
            output.write(png)
        browser.close()
        return midpoints


def review(video: Path, midpoints: list[int], dest: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    dest.mkdir(parents=True, exist_ok=True)
    pullback = [33, 39, 45, 49, 51, 55, 59, 60]
    fader = list(range(1086, 1111))
    frames = sorted(set(midpoints + pullback + fader))
    select = "+".join(f"eq(n,{index})" for index in frames)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select='{select}'",
            "-fps_mode", "passthrough", "-start_number", "0", f"{tmp}/%03d.png",
        ], check=True)
        paths = {frame: Path(tmp) / f"{index:03d}.png" for index, frame in enumerate(frames)}

        def shot(frame: int) -> Image.Image:
            with Image.open(paths[frame]) as img:
                return img.convert("RGB")

        pair = Image.new("RGB", (WIDTH, HEIGHT * 2 + 4))
        for row, frame in enumerate((midpoints[29], midpoints[31])):
            pair.paste(shot(frame), (0, row * (HEIGHT + 4)))
        pair.save(dest / "op2.png")

        font = ImageFont.load_default(size=15)
        for name, samples, columns, width in (
            ("shots", midpoints, 5, 390), ("pullback", pullback, 2, 630), ("fader", fader, 5, 200)
        ):
            height = 247 if name == "fader" else round(width * HEIGHT / WIDTH)
            grid = Image.new("RGB", ((width + 6) * columns, (height + 28) * (len(samples) // columns)), "#130f0d")
            draw = ImageDraw.Draw(grid)
            for i, frame in enumerate(samples):
                image = shot(frame)
                label = f"Frame {frame}    {frame / FPS:.2f} s"
                if name == "fader":
                    image = image.crop((986, 473, 1186, 720))
                else:
                    number = i + 1 if name == "shots" else (2 if frame < 60 else 3)
                    label = f"Shot {number:02}   |   {frame / FPS:05.2f} s   |   Frame {frame}"
                x, y = i % columns * (width + 6), i // columns * (height + 28)
                grid.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y))
                draw.text((x + 4, y + height + 4), label, font=font, fill="#f0ebd7")
            grid.save(dest / f"{name}.jpg", quality=95, subsampling=0)


def main() -> None:
    parser = ArgumentParser(description="Film the production Studio and retime the silence between the six performances.")
    parser.add_argument("--review-dir", type=Path, help="Write timed contact sheets and the OP2 comparison here")
    args = parser.parse_args()
    assert (DIST_DIR / "index.html").exists(), "Build the web Studio first"
    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    audio, script = build_showcase_assets()
    serve = partial(SimpleHTTPRequestHandler, directory=str(DIST_DIR))
    with tempfile.TemporaryDirectory(dir=DOCS_ASSETS) as tmp, ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
        wav = Path(tmp) / "showcase.wav"
        video = Path(tmp) / "synth-match-showcase.mp4"
        poster = Path(tmp) / "synth-match-poster.png"
        wavfile.write(wav, SR, (audio * 32767).astype(np.int16))
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with subprocess.Popen([
                "ffmpeg", "-v", "error", "-f", "image2pipe", "-vcodec", "png", "-framerate", str(FPS),
                "-i", "-", "-i", str(wav), "-c:v", "libx264", "-profile:v", "main", "-level:v", "4.0",
                "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium", "-c:a", "aac", "-b:a", "192k",
                "-ar", str(SR), "-ac", "1", "-movflags", "+faststart", str(video),
            ], stdin=subprocess.PIPE) as encoder:
                midpoints = capture(f"http://127.0.0.1:{server.server_port}/", script, encoder.stdin, poster)
                encoder.stdin.close()
                if encoder.wait(timeout=120):
                    raise RuntimeError(f"FFmpeg exited with status {encoder.returncode}")
        finally:
            server.shutdown()
        if args.review_dir:
            review(video, midpoints, args.review_dir)
        video.replace(DOCS_ASSETS / video.name)
        poster.replace(DOCS_ASSETS / poster.name)
    print(json.dumps({"seconds": script["duration_s"], "midpoint_frames": midpoints, "marks": script["marks"]}, indent=2))


if __name__ == "__main__":
    main()
