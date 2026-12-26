from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import build_in_domain_corpus, build_out_of_model_corpus, build_real_cc0_corpus
from synth_match import fit_patch, load_wav, render_patch, save_wav
from synth_match.features import trim_and_normalize
from synth_match.solver import _get_bank_index

DEMO_SR = 44100


def _loudness_match(x: np.ndarray, target_rms: float = 0.16, peak_limit: float = 0.88) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64).copy()
    rms = float(np.sqrt(np.mean(y * y))) + 1e-8
    y *= target_rms / rms
    peak = float(np.max(np.abs(y)))
    if peak > peak_limit:
        y *= peak_limit / peak
    # Gentle 4 ms edge fades to eliminate any clicks
    fade = min(int(0.004 * DEMO_SR), y.size // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    return y


def _render_pair_44k(target_id: str, label: str, source_44k: np.ndarray | None, target_16k: np.ndarray) -> tuple[np.ndarray, dict]:
    res = fit_patch(target_16k, 16000, use_bank=True)
    if source_44k is not None:
        tgt_hi, dur_hi = trim_and_normalize(source_44k, DEMO_SR, max_duration_s=1.25)
        dur = min(dur_hi, res.duration_s)
        tgt_hi = tgt_hi[: int(round(dur * DEMO_SR))]
    else:
        # High-SR render or clean 44.1k resampled target
        from scipy.signal import resample_poly
        import math
        g = math.gcd(16000, DEMO_SR)
        tgt_hi = resample_poly(target_16k, DEMO_SR // g, 16000 // g).astype(np.float64)
        tgt_hi, dur = trim_and_normalize(tgt_hi, DEMO_SR, max_duration_s=res.duration_s)

    # Render matched DX7 .syx natively at 44.1 kHz
    dx7_hi = render_patch(
        res.patch,
        f0_hz=res.f0_hz,
        duration_s=dur,
        note_off_s=min(res.note_off_s, dur),
        sample_rate=DEMO_SR,
        normalize_peak=True,
    )
    a_seg = _loudness_match(tgt_hi)
    b_seg = _loudness_match(dx7_hi)
    ab_gap = np.zeros(int(round(0.28 * DEMO_SR)), dtype=np.float64)
    pair = np.concatenate([a_seg, ab_gap, b_seg])
    info = {
        "id": target_id,
        "label": label,
        "algorithm": res.patch.algorithm,
        "feedback": res.patch.feedback,
        "f0_hz": round(res.f0_hz, 2),
        "mr_stft": round(res.metrics["mr_stft"], 4),
        "perceptual_mel_l1": round(res.metrics["perceptual_mel_l1"], 4),
        "mfcc_cosine": round(res.metrics["mfcc_cosine"], 4),
        "env_corr": round(res.metrics["env_corr"], 4),
        "solve_time_ms": round(res.solve_time_ms, 1),
        "a_dur_s": round(a_seg.size / DEMO_SR, 3),
        "b_dur_s": round(b_seg.size / DEMO_SR, 3),
    }
    return pair, info


def main() -> None:
    _get_bank_index()
    in_dom = {t.id: t for t in build_in_domain_corpus()}
    oom = {t.id: t for t in build_out_of_model_corpus()}
    real = {t.id: t for t in build_real_cc0_corpus()}
    real_dir = ROOT / "bench" / "real_cc0"

    # Load native 44.1 kHz for real CC0 targets & render held-out DX7 natively at 44.1 kHz
    ep = in_dom["dx7_ep_01"]
    ep_44k = render_patch(ep.source_patch, f0_hz=ep.true_f0_hz, duration_s=ep.duration_s, note_off_s=ep.note_off_s, sample_rate=DEMO_SR, normalize_peak=True)
    bell = in_dom["dx7_bell_01"]
    bell_44k = render_patch(bell.source_patch, f0_hz=bell.true_f0_hz, duration_s=bell.duration_s, note_off_s=bell.note_off_s, sample_rate=DEMO_SR, normalize_peak=True)
    moog = oom["oom_sub_moog_bass"]
    stein_44k, _ = load_wav(real_dir / "real_steinway_c3.wav", target_sr=DEMO_SR)
    harp_44k, _ = load_wav(real_dir / "real_concert_harp_a4.wav", target_sr=DEMO_SR)

    showcases = [
        ("dx7_ep_01", "Held-Out DX7 E.Piano", ep_44k, ep.audio),
        ("dx7_bell_01", "Held-Out DX7 Bell", bell_44k, bell.audio),
        ("oom_sub_moog_bass", "Analog Moog Bass (Out-of-Model)", None, moog.audio),
        ("real_steinway_c3", "Real Steinway B Grand Piano (CC0)", stein_44k, real["real_steinway_c3"].audio),
        ("real_concert_harp_a4", "Real Concert Harp (CC0)", harp_44k, real["real_concert_harp_a4"].audio),
    ]

    chunks: list[np.ndarray] = [np.zeros(int(0.15 * DEMO_SR), dtype=np.float64)]
    between_gap = np.zeros(int(round(0.75 * DEMO_SR)), dtype=np.float64)
    timeline: list[dict] = []
    cursor_s = 0.15

    for idx, (tid, label, src_44k, tgt_16k) in enumerate(showcases):
        pair, info = _render_pair_44k(tid, label, src_44k, tgt_16k)
        info["start_s"] = round(cursor_s, 2)
        info["dx7_start_s"] = round(cursor_s + info["a_dur_s"] + 0.28, 2)
        info["end_s"] = round(cursor_s + pair.size / DEMO_SR, 2)
        timeline.append(info)
        chunks.append(pair)
        cursor_s += pair.size / DEMO_SR
        if idx < len(showcases) - 1:
            chunks.append(between_gap)
            cursor_s += between_gap.size / DEMO_SR

    chunks.append(np.zeros(int(0.25 * DEMO_SR), dtype=np.float64))
    full_audio = np.concatenate(chunks)

    assets = ROOT / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    wav_path = assets / "ab-demo.wav"
    mp3_path = assets / "ab-demo.mp3"
    save_wav(wav_path, full_audio, sample_rate=DEMO_SR)

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Remove bulky uncompressed wav copy from docs/assets so repo stays lean (keep 192 kbps mp3)
    wav_path.unlink(missing_ok=True)

    manifest_path = assets / "ab-demo-manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "sample_rate": DEMO_SR,
                "duration_s": round(full_audio.size / DEMO_SR, 2),
                "peak": round(float(np.max(np.abs(full_audio))), 4),
                "format": "Target -> 0.28s gap -> DX7 .syx Match",
                "tracks": timeline,
            },
            indent=2,
        )
    )
    print(f"Rendered {mp3_path} ({mp3_path.stat().st_size / 1024:.1f} kB, {full_audio.size / DEMO_SR:.2f}s)")
    for t in timeline:
        print(
            f"  [{t['start_s']:5.2f}s -> {t['dx7_start_s']:5.2f}s] {t['label']:<36s} "
            f"Alg {t['algorithm']:2d} FB={t['feedback']} MR={t['mr_stft']:.4f} MFCC={t['mfcc_cosine']:.3f} Env={t['env_corr']:.2f}"
        )


if __name__ == "__main__":
    main()
