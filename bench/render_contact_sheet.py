from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import build_in_domain_corpus, build_out_of_model_corpus, build_real_cc0_corpus
from synth_match import analyze_target, fit_patch
from synth_match.features import stft_mag
from synth_match.solver import _get_bank_index


def _viridis_lut() -> np.ndarray:
    stops = np.array(
        [
            [0.00, 12, 14, 22],
            [0.25, 42, 24, 78],
            [0.50, 128, 38, 92],
            [0.75, 224, 112, 52],
            [1.00, 252, 236, 152],
        ],
        dtype=np.float64,
    )
    xs = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(xs, stops[:, 0], stops[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


def _mel_image(
    audio: np.ndarray, mel_fb: np.ndarray, width: int, height: int, bounds: tuple[float, float] | None = None
) -> tuple[Image.Image, tuple[float, float]]:
    mag = stft_mag(audio, n_fft=1024, hop=256)
    mel = np.log(np.maximum(mag @ mel_fb.T, 1e-8) + 1e-5)
    if bounds is None:
        lo, hi = float(np.percentile(mel, 5)), float(np.percentile(mel, 99.5))
    else:
        lo, hi = bounds
    norm = np.clip((mel - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    grid = np.flipud(norm.T)
    idx = np.clip(np.round(grid * 255.0), 0, 255).astype(np.int64)
    rgb = _viridis_lut()[idx]
    return Image.fromarray(rgb, mode="RGB").resize((width, height), Image.Resampling.BILINEAR), (lo, hi)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_hero_compare(out_path: Path) -> Path:
    _get_bank_index()
    corpus = {t.id: t for t in build_in_domain_corpus() + build_out_of_model_corpus() + build_real_cc0_corpus()}
    picks = [
        ("dx7_ep_01", "Held-Out DX7 E.Piano"),
        ("oom_sub_moog_bass", "Analog Moog Bass (Out-of-Model)"),
        ("real_steinway_c3", "Real Steinway B Piano (CC0 44.1 kHz)"),
        ("real_concert_harp_a4", "Real Concert Harp (CC0 44.1 kHz)"),
    ]

    pad = 24
    col_w = 560
    spec_w = 256
    spec_h = 144
    row_h = 205
    header_h = 56
    w = pad * 3 + col_w * 2
    h = header_h + pad * 2 + row_h * 2

    canvas = Image.new("RGB", (w, h), (11, 13, 20))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_sub = _load_font(13)
    f_small = _load_font(11)

    draw.text((pad, 18), "synth-match — Audio to Yamaha DX7 .syx Inverse Synthesis", fill=(240, 244, 250), font=f_title)

    for idx, (tid, title) in enumerate(picks):
        t = corpus[tid]
        ana = analyze_target(t.audio, t.sample_rate)
        res = fit_patch(t.audio, t.sample_rate, use_bank=True, mode="master")

        col = idx % 2
        row = idx // 2
        x0 = pad + col * (col_w + pad)
        y0 = header_h + row * (row_h + 14)

        draw.rounded_rectangle([x0, y0, x0 + col_w, y0 + row_h - 6], radius=10, fill=(18, 22, 33), outline=(42, 50, 72))
        draw.text((x0 + 14, y0 + 10), title, fill=(236, 240, 248), font=f_sub)
        stat = (
            f"Alg {res.patch.algorithm} · FB {res.patch.feedback} · "
            f"MR {res.metrics['mr_stft']:.3f} · MFCC {res.metrics['mfcc_cosine']:.3f} · "
            f"Env {res.metrics['env_corr']:.2f} · {res.solve_time_ms:.0f} ms"
        )
        draw.text((x0 + 14, y0 + 28), stat, fill=(142, 186, 245), font=f_small)

        # RMS-align match to target and share target color scale so luminance compares apples-to-apples
        tgt_rms = float(np.sqrt(np.mean(ana.audio * ana.audio) + 1e-12))
        fit_rms = float(np.sqrt(np.mean(res.rendered_audio * res.rendered_audio) + 1e-12))
        fit_aligned = res.rendered_audio * (tgt_rms / fit_rms)
        im_tgt, bounds = _mel_image(ana.audio, ana.mel_fb, spec_w, spec_h)
        im_fit, _ = _mel_image(fit_aligned, ana.mel_fb, spec_w, spec_h, bounds=bounds)

        sx1 = x0 + 14
        sx2 = x0 + 14 + spec_w + 18
        sy = y0 + 48
        canvas.paste(im_tgt, (sx1, sy))
        canvas.paste(im_fit, (sx2, sy))
        draw.rectangle([sx1, sy, sx1 + spec_w, sy + spec_h], outline=(62, 74, 102))
        draw.rectangle([sx2, sy, sx2 + spec_w, sy + spec_h], outline=(62, 74, 102))
        draw.text((sx1 + 6, sy + 6), "TARGET", fill=(255, 255, 255), font=f_small)
        draw.text((sx2 + 6, sy + 6), "DX7 .SYX MATCH", fill=(252, 236, 152), font=f_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


if __name__ == "__main__":
    p = render_hero_compare(ROOT / "docs" / "assets" / "hero-compare.png")
    print(f"Saved {p}")
