from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.corpus import build_in_domain_corpus, build_out_of_model_corpus
from synth_match.algorithms import get_algorithm
from synth_match.features import load_wav
from synth_match.patch import DX7Patch
from synth_match.solver import fit_patch
from synth_match.sysex import dump_vced, parse_syx
from synth_match.synth import midi_to_hz, render_patch, render_sequence


def _normalize(x: np.ndarray, peak_target: float = 0.88) -> np.ndarray:
    pk = float(np.max(np.abs(x))) + 1e-9
    return x * (peak_target / pk)


def _soft_limit(x: np.ndarray, drive: float = 1.05, ceiling: float = 0.90) -> np.ndarray:
    pk = float(np.max(np.abs(x))) + 1e-9
    scaled = x * (ceiling / pk) * drive
    return np.tanh(scaled) * (ceiling / np.tanh(drive))


def _fade_edges(x: np.ndarray, sr: int, in_ms: float = 4.0, out_ms: float = 18.0) -> np.ndarray:
    y = x.copy()
    ni = min(y.size, max(1, int(round(sr * in_ms / 1000.0))))
    no = min(y.size, max(1, int(round(sr * out_ms / 1000.0))))
    y[:ni] *= np.linspace(0.0, 1.0, ni)
    y[-no:] *= np.linspace(1.0, 0.0, no)
    return y


def _boost_modulator_brightness(patch: DX7Patch, delta_ol: int = 9) -> DX7Patch:
    """Live DX7 timbre tweak: raise active modulator output level for sparkling brightness."""
    p = copy.deepcopy(patch)
    alg = get_algorithm(p.algorithm)
    carriers = set(alg.carriers)
    for idx, op in enumerate(p.operators):
        if (idx + 1) not in carriers and op.output_level >= 35:
            op.output_level = min(99, op.output_level + delta_ol)
    return p


def _roundtrip_syx(patch: DX7Patch) -> DX7Patch:
    raw = dump_vced(patch)
    assert len(raw) == 163 and raw[0] == 0xF0 and raw[-1] == 0xF7
    return parse_syx(raw)[0]


def main() -> None:
    sr = 44100
    in_dom = {t.id: t for t in build_in_domain_corpus(sample_rate=16000)}
    oom = {t.id: t for t in build_out_of_model_corpus(sample_rate=16000)}
    oom_hi = {t.id: t for t in build_out_of_model_corpus(sample_rate=sr)}
    in_dom_hi = {t.id: t for t in build_in_domain_corpus(sample_rate=sr)}

    # --- Cut 1: Analog Moog Bass (1 static note -> funky octave & velocity DX7 bassline) ---
    bass_16k = oom["oom_sub_moog_bass"]
    bass_src_hi = _fade_edges(_normalize(oom_hi["oom_sub_moog_bass"].audio, 0.80), sr)
    bass_fit = fit_patch(
        bass_16k.audio, bass_16k.sample_rate, use_bank=True, mode="master", expressive=True
    )
    bass_patch = _roundtrip_syx(bass_fit.patch)

    # Groovy 2-bar A-minor funk/synth bassline with pp ghost notes -> ff octave pops
    bass_notes = [
        # Bar 1: punchy syncopated riff
        (0.00, 45, 0.36, 0.90),
        (0.40, 45, 0.16, 0.30),  # pp ghost note
        (0.60, 57, 0.26, 1.00),  # ff octave pop
        (0.90, 55, 0.22, 0.72),
        (1.16, 52, 0.24, 0.84),
        (1.44, 48, 0.20, 0.42),  # soft passing tone
        (1.68, 50, 0.28, 0.92),
        (2.00, 52, 0.22, 0.76),
        (2.26, 43, 0.26, 0.64),
        (2.56, 45, 0.44, 0.96),
        # Bar 2: dynamic pp->ff chromatic walkup + octave climb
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
        (6.76, 45, 1.05, 1.00),
    ]
    bass_phrase = _fade_edges(
        _soft_limit(render_sequence(bass_patch, bass_notes, sample_rate=sr, normalize_peak=False), 1.08, 0.88),
        sr,
        in_ms=3.0,
        out_ms=35.0,
    )

    # --- Cut 2: Real CC0 Studio Concert Harp (1 recorded VCSL note -> lush 2-octave arpeggios) ---
    harp_wav_path = ROOT / "bench" / "real_cc0" / "real_concert_harp_a4.wav"
    harp_16k, _ = load_wav(harp_wav_path, target_sr=16000)
    harp_hi, _ = load_wav(harp_wav_path, target_sr=sr)
    harp_src_hi = _fade_edges(_normalize(harp_hi[: int(1.20 * sr)], 0.82), sr, in_ms=3.0, out_ms=30.0)
    harp_fit = fit_patch(
        harp_16k[: int(1.30 * 16000)], 16000, use_bank=True, mode="master", expressive=True
    )
    harp_patch = _roundtrip_syx(harp_fit.patch)

    harp_notes = [
        # Am9 sweeping 2-octave arpeggio (pp -> mf)
        (0.00, 45, 1.65, 0.56),
        (0.14, 52, 1.55, 0.60),
        (0.28, 57, 1.45, 0.66),
        (0.42, 59, 1.40, 0.70),
        (0.56, 60, 1.35, 0.76),
        (0.70, 64, 1.30, 0.80),
        (0.84, 69, 1.25, 0.84),
        (0.98, 72, 1.25, 0.88),
        # Fmaj7 lush cascade
        (1.55, 41, 1.60, 0.62),
        (1.69, 48, 1.50, 0.68),
        (1.83, 53, 1.45, 0.72),
        (1.97, 57, 1.40, 0.78),
        (2.11, 60, 1.35, 0.82),
        (2.25, 64, 1.30, 0.88),
        (2.39, 69, 1.25, 0.92),
        # Dm9 rising shimmer
        (3.10, 50, 1.50, 0.70),
        (3.24, 57, 1.40, 0.76),
        (3.38, 60, 1.35, 0.82),
        (3.52, 64, 1.30, 0.88),
        (3.66, 69, 1.25, 0.94),
        (3.80, 72, 1.25, 0.98),
        # E7sus4 -> E7 tension
        (4.55, 40, 1.45, 0.76),
        (4.69, 47, 1.35, 0.82),
        (4.83, 52, 1.30, 0.86),
        (4.97, 57, 1.25, 0.92),
        (5.11, 64, 1.20, 0.96),
        (5.25, 68, 1.20, 1.00),
        # Final resolving rolled Am9 chord (ff)
        (6.00, 45, 2.20, 0.90),
        (6.07, 52, 2.13, 0.92),
        (6.14, 57, 2.06, 0.95),
        (6.21, 60, 1.99, 0.97),
        (6.28, 64, 1.92, 0.99),
        (6.35, 69, 1.85, 1.00),
        (6.42, 71, 1.78, 1.00),
    ]
    harp_phrase = _fade_edges(
        _soft_limit(render_sequence(harp_patch, harp_notes, sample_rate=sr, normalize_peak=False), 1.06, 0.88),
        sr,
        in_ms=4.0,
        out_ms=60.0,
    )

    # --- Cut 3: Held-Out FM E.Piano (1 note -> pp/mf/ff velocity chords + live DX7 brightness tweak) ---
    ep_16k = in_dom["dx7_ep_01"]
    ep_src_hi = _fade_edges(_normalize(in_dom_hi["dx7_ep_01"].audio, 0.80), sr)
    ep_fit = fit_patch(
        ep_16k.audio, ep_16k.sample_rate, use_bank=True, mode="master", expressive=True
    )
    ep_patch = _roundtrip_syx(ep_fit.patch)
    ep_bright = _boost_modulator_brightness(ep_patch, delta_ol=10)

    ep_base_notes = [
        # Soft pp Cmaj9 whisper
        (0.00, 48, 1.35, 0.30),
        (0.03, 55, 1.32, 0.30),
        (0.06, 59, 1.29, 0.32),
        (0.09, 62, 1.26, 0.34),
        (0.12, 64, 1.23, 0.36),
        # Warm mf Am9 bloom
        (1.45, 45, 1.30, 0.64),
        (1.48, 55, 1.27, 0.66),
        (1.51, 59, 1.24, 0.68),
        (1.54, 60, 1.21, 0.70),
        (1.57, 64, 1.18, 0.72),
        # Expressive ff Dm9 -> G13 tine bark
        (2.85, 50, 0.95, 0.92),
        (2.88, 57, 0.92, 0.94),
        (2.91, 60, 0.89, 0.96),
        (2.94, 64, 0.86, 0.98),
        (3.85, 43, 1.05, 0.94),
        (3.88, 53, 1.02, 0.96),
        (3.91, 57, 0.99, 0.98),
        (3.94, 59, 0.96, 1.00),
        (3.97, 64, 0.93, 1.00),
    ]
    # Live modulator brightness tweak (+10 OL) on final sparkling Cmaj9 arpeggio chord
    ep_tweak_notes = [
        (0.00, 48, 2.35, 0.96),
        (0.06, 55, 2.29, 0.98),
        (0.12, 59, 2.23, 0.98),
        (0.18, 62, 2.17, 1.00),
        (0.24, 64, 2.11, 1.00),
        (0.32, 67, 2.03, 1.00),
        (0.42, 71, 1.93, 1.00),
    ]
    y_ep_a = render_sequence(ep_patch, ep_base_notes, sample_rate=sr, normalize_peak=False)
    y_ep_b = render_sequence(ep_bright, ep_tweak_notes, sample_rate=sr, normalize_peak=False)
    # Place tweaked chord smoothly right at t = 4.95s
    tweak_start = int(4.95 * sr)
    ep_total = max(y_ep_a.size, tweak_start + y_ep_b.size)
    y_ep_mix = np.zeros(ep_total, dtype=np.float64)
    y_ep_mix[: y_ep_a.size] += y_ep_a
    y_ep_mix[tweak_start : tweak_start + y_ep_b.size] += y_ep_b
    ep_phrase = _fade_edges(_soft_limit(y_ep_mix, 1.06, 0.88), sr, in_ms=4.0, out_ms=65.0)

    gap_intra = np.zeros(int(0.38 * sr), dtype=np.float64)
    gap_inter = np.zeros(int(0.85 * sr), dtype=np.float64)

    segments = [
        ("bass_source", bass_src_hi),
        ("gap", gap_intra),
        ("bass_dx7_phrase", bass_phrase),
        ("gap", gap_inter),
        ("harp_cc0_source", harp_src_hi),
        ("gap", gap_intra),
        ("harp_dx7_phrase", harp_phrase),
        ("gap", gap_inter),
        ("epiano_source", ep_src_hi),
        ("gap", gap_intra),
        ("epiano_dx7_phrase", ep_phrase),
    ]

    timeline = []
    cur_t = 0.0
    for name, seg in segments:
        dur = seg.size / sr
        if name != "gap":
            timeline.append({"segment": name, "start_s": round(cur_t, 2), "end_s": round(cur_t + dur, 2)})
        cur_t += dur

    full = np.concatenate([seg for _, seg in segments])
    full = np.clip(full, -0.96, 0.96)

    out_dir = ROOT / "docs" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / "showcase-demo.wav"
    mp3_path = out_dir / "showcase-demo.mp3"
    wavfile.write(wav_path, sr, (full * 32767.0).astype(np.int16))
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wav_path.unlink(missing_ok=True)

    meta = {
        "duration_s": round(cur_t, 2),
        "sample_rate": sr,
        "timeline": timeline,
        "patches": {
            "moog_bass": {
                "algorithm": bass_patch.algorithm,
                "feedback": bass_patch.feedback,
                "mr_stft": round(bass_fit.metrics["mr_stft"], 4),
                "match_score": round(bass_fit.metrics["match_score"], 1),
                "solve_ms": round(bass_fit.solve_time_ms, 1),
            },
            "concert_harp_cc0": {
                "algorithm": harp_patch.algorithm,
                "feedback": harp_patch.feedback,
                "mr_stft": round(harp_fit.metrics["mr_stft"], 4),
                "match_score": round(harp_fit.metrics["match_score"], 1),
                "solve_ms": round(harp_fit.solve_time_ms, 1),
            },
            "epiano": {
                "algorithm": ep_patch.algorithm,
                "feedback": ep_patch.feedback,
                "mr_stft": round(ep_fit.metrics["mr_stft"], 4),
                "match_score": round(ep_fit.metrics["match_score"], 1),
                "solve_ms": round(ep_fit.solve_time_ms, 1),
            },
        },
    }
    print(json.dumps(meta, indent=2))
    print(f"Wrote {mp3_path} ({mp3_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
