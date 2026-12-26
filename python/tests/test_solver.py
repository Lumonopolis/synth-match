from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from synth_match import (
    DX7Operator,
    DX7Patch,
    ExpressiveLayer,
    canonical_archetype_bank,
    fit_expressive_patch,
    fit_patch,
    load_syx,
    midi_to_hz,
    render_patch,
    render_sequence,
    save_wav,
)
from synth_match.cli import main as cli_main


def test_solver_recovers_unseen_fm_epiano_with_high_fidelity() -> None:
    gt = DX7Patch(
        name="UNSEEN EP ",
        algorithm=3,
        feedback=3,
        operators=[
            DX7Operator(output_level=99, freq_coarse=1, eg_rates=(97, 56, 36, 62), eg_levels=(99, 86, 54, 0)),
            DX7Operator(output_level=64, freq_coarse=2, eg_rates=(96, 68, 48, 66), eg_levels=(99, 76, 22, 0)),
            DX7Operator(output_level=56, freq_coarse=12, eg_rates=(99, 84, 68, 76), eg_levels=(99, 46, 0, 0)),
            DX7Operator(output_level=84, freq_coarse=1, detune=10, eg_rates=(97, 54, 34, 62), eg_levels=(99, 84, 48, 0)),
            DX7Operator(output_level=58, freq_coarse=1, detune=4, eg_rates=(96, 66, 46, 66), eg_levels=(99, 70, 20, 0)),
            DX7Operator(output_level=62, freq_coarse=7, eg_rates=(99, 82, 66, 74), eg_levels=(99, 44, 0, 0)),
        ],
    )
    f0 = 329.627557  # E4
    audio = render_patch(gt, f0_hz=f0, duration_s=0.95, note_off_s=0.74, sample_rate=16000, normalize_peak=True)
    res = fit_patch(audio, sample_rate=16000, use_bank=True)

    cents = abs(1200.0 * math.log2(res.f0_hz / f0))
    assert cents < 12.0, f"Pitch error too large: {cents:.2f} cents"
    assert res.metrics["mfcc_cosine"] > 0.90
    assert res.metrics["env_corr"] > 0.90
    assert res.n_evals <= 450
    assert res.solve_time_ms < 10000.0


def test_solver_handles_non_dx7_sawtooth_target() -> None:
    sr = 16000
    t = np.arange(int(0.8 * sr)) / sr
    f0 = 220.0
    sig = sum(((-1.0) ** (k + 1)) * np.sin(2.0 * math.pi * k * f0 * t) / k for k in range(1, 14))
    env = np.minimum(1.0, t / 0.02) * np.exp(-1.5 * t)
    audio = (sig * env) / (np.max(np.abs(sig * env)) + 1e-8) * 0.92
    res = fit_patch(audio, sample_rate=sr, use_bank=False)
    assert res.metrics["mfcc_cosine"] > 0.85
    assert res.metrics["env_corr"] > 0.88


def test_solver_recovers_high_feedback_analog_moog_bass_fast() -> None:
    sr = 16000
    n = int(0.9 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f0 = 110.0
    sig = 0.4 * np.sin(2.0 * math.pi * 0.5 * f0 * t) + sum(
        ((-1.0) ** (k + 1)) * np.sin(2.0 * math.pi * k * f0 * t) / k for k in range(1, 24)
    )
    # 1-pole resonant lowpass sweep 1800 -> 220 Hz
    a_env = np.minimum(1.0, t / 0.006) * (0.55 + 0.45 * np.exp(-t / 0.08))
    a_env[int(0.78 * n) :] *= np.exp(-np.arange(n - int(0.78 * n)) / (0.04 * sr))
    f_env = np.exp(-t / 0.09)
    y = np.zeros(n, dtype=np.float64)
    low = band = 0.0
    for i in range(n):
        cut = 220.0 + 1580.0 * f_env[i]
        fc = 2.0 * math.sin(math.pi * cut / sr)
        low += fc * band
        band += fc * (sig[i] - low - (1.0 / 2.2) * band)
        y[i] = low * a_env[i]
    y *= 0.92 / (np.max(np.abs(y)) + 1e-8)

    # Warm-up bank descriptor cache then measure warm solve
    fit_patch(y, sample_rate=sr, use_bank=True, fast_mode=True)
    res = fit_patch(y, sample_rate=sr, use_bank=True, fast_mode=False)
    assert res.patch.feedback >= 5, f"Expected high-feedback sawtooth (FB>=5), got FB={res.patch.feedback}"
    assert res.metrics["mr_stft"] < 0.16, f"Moog Bass MR-STFT too high: {res.metrics['mr_stft']:.4f}"
    assert res.metrics["mfcc_cosine"] > 0.93
    assert res.metrics["env_corr"] > 0.90
    import os
    assert res.solve_time_ms < (4000.0 if os.environ.get("CI") else 1500.0)


def test_real_cc0_studio_recordings_hold_pitch_and_envelope() -> None:
    real_dir = Path(__file__).resolve().parents[2] / "bench" / "real_cc0"
    if not (real_dir / "real_steinway_c3.wav").exists():
        pytest.skip("Real CC0 corpus not present")
    from synth_match import load_wav

    for fname, true_hz in [
        ("real_steinway_c3.wav", 130.81),
        ("real_concert_harp_a4.wav", 437.50),
        ("real_tenor_sax_c3.wav", 261.63),
    ]:
        wav, sr = load_wav(real_dir / fname, target_sr=16000)
        res = fit_patch(wav, sample_rate=sr, use_bank=True)
        cents = abs(1200.0 * math.log2(res.f0_hz / true_hz))
        assert cents < 30.0, f"{fname} pitch slipped: {res.f0_hz:.1f} Hz vs {true_hz:.1f} Hz ({cents:.1f}c)"
        assert res.metrics["mfcc_cosine"] > 0.90, f"{fname} MFCC cosine {res.metrics['mfcc_cosine']:.3f}"
        assert res.metrics["env_corr"] > 0.85, f"{fname} env_corr {res.metrics['env_corr']:.3f}"


def test_cli_end_to_end_fit_inspect_render_and_error_path(tmp_path: Path) -> None:
    patch = canonical_archetype_bank()[0]
    in_wav = tmp_path / "target.wav"
    out_syx = tmp_path / "matched.syx"
    out_bank = tmp_path / "matched_bank.syx"
    out_wav = tmp_path / "rendered.wav"
    out_json = tmp_path / "diag.json"

    audio = render_patch(patch, f0_hz=261.63, duration_s=0.7, sample_rate=16000, normalize_peak=True)
    save_wav(in_wav, audio, sample_rate=16000)

    assert cli_main(["fit", str(in_wav), "-o", str(out_syx), "--fast", "--json", str(out_json)]) == 0
    assert out_syx.stat().st_size == 163
    assert len(load_syx(out_syx)) == 1
    assert out_json.exists()

    assert cli_main(["fit", str(in_wav), "-o", str(out_bank), "--bank", "--fast"]) == 0
    assert out_bank.stat().st_size == 4104
    assert len(load_syx(out_bank)) == 32

    assert cli_main(["inspect", str(out_syx)]) == 0
    assert cli_main(["render", str(out_syx), "-o", str(out_wav), "--midi", "64", "--velocity", "0.45", "--duration", "0.5"]) == 0
    assert out_wav.exists() and out_wav.stat().st_size > 1000

    # Expressive multi-layer CLI (--layer includes primary input + soft layer cleanly)
    soft_wav = tmp_path / "soft.wav"
    save_wav(
        soft_wav,
        render_patch(patch, f0_hz=261.63, duration_s=0.7, sample_rate=16000, velocity=0.35, normalize_peak=False),
        sample_rate=16000,
    )
    out_exp = tmp_path / "expr.syx"
    out_exp_json = tmp_path / "expr.json"
    assert (
        cli_main(
            [
                "fit",
                str(in_wav),
                "-o",
                str(out_exp),
                "--fast",
                "--layer",
                f"{soft_wav}:0.35:60",
                "--json",
                str(out_exp_json),
            ]
        )
        == 0
    )
    assert out_exp.stat().st_size == 163
    import json
    diag = json.loads(out_exp_json.read_text())
    assert diag["expressive"]["n_layers"] == 2
    assert "mean_mr_stft" in diag["expressive"] and "mean_level_err_db" in diag["expressive"]
    assert diag["n_evals"] >= 2

    # Invalid --layer specs rejected cleanly with exit code 1
    assert cli_main(["fit", str(in_wav), "-o", str(out_exp), "--layer", f"{soft_wav}:60"]) == 1
    assert cli_main(["fit", str(in_wav), "-o", str(out_exp), "--layer", f"{soft_wav}:0.35:200"]) == 1
    assert cli_main(["fit", str(in_wav), "-o", str(out_exp), "--no-expressive", "--layer", f"{soft_wav}:0.35"]) == 1

    # Failure path: missing file returns non-zero exit code
    assert cli_main(["fit", str(tmp_path / "missing.wav"), "-o", str(out_syx)]) == 1


def test_two_gear_master_mode_and_pitch_eg_transient_fitting() -> None:
    # Fast-attack percussive bass/pluck with a genuine +3.5 semitone initial pitch transient
    gt = DX7Patch(
        name="PEG PLUCK ",
        algorithm=5,
        feedback=6,
        pitch_eg_rates=(99, 88, 72, 80),
        pitch_eg_levels=(58, 50, 50, 50),
        operators=[
            DX7Operator(output_level=99, freq_coarse=1, eg_rates=(99, 64, 46, 68), eg_levels=(99, 82, 42, 0)),
            DX7Operator(output_level=78, freq_coarse=2, eg_rates=(99, 76, 58, 72), eg_levels=(99, 68, 12, 0)),
            DX7Operator(output_level=86, freq_coarse=1, detune=10, eg_rates=(99, 62, 44, 68), eg_levels=(99, 80, 38, 0)),
            DX7Operator(output_level=72, freq_coarse=3, eg_rates=(99, 82, 64, 76), eg_levels=(99, 54, 0, 0)),
            DX7Operator(output_level=0),
            DX7Operator(output_level=0),
        ],
    )
    audio = render_patch(gt, f0_hz=220.0, duration_s=0.85, note_off_s=0.66, sample_rate=16000, normalize_peak=True)
    res_std = fit_patch(audio, sample_rate=16000, mode="standard")
    res_mst = fit_patch(audio, sample_rate=16000, mode="master")
    assert res_std.mode == "standard" and res_mst.mode == "master"
    assert res_mst.metrics["loss"] <= res_std.metrics["loss"] + 0.015
    assert res_mst.metrics["mr_stft"] < 0.08
    assert res_mst.patch.pitch_eg_levels[0] > 50, f"Expected Pitch EG onset lift (>50), got {res_mst.patch.pitch_eg_levels}"
    assert res_mst.solve_time_ms < 10000.0


def test_expressive_multi_velocity_and_multi_octave_fitting() -> None:
    gt = DX7Patch(
        name="EXPR RHODE",
        algorithm=5,
        feedback=3,
        operators=[
            DX7Operator(
                output_level=99, freq_coarse=1, eg_rates=(98, 58, 38, 62), eg_levels=(99, 86, 50, 0),
                kbd_break_point=39, kbd_right_depth=12, kbd_right_curve=0, kbd_rate_scaling=3, key_vel_sens=2,
            ),
            DX7Operator(
                output_level=80, freq_coarse=2, eg_rates=(98, 72, 54, 68), eg_levels=(99, 72, 16, 0),
                kbd_break_point=39, kbd_right_depth=46, kbd_right_curve=1, kbd_rate_scaling=3, key_vel_sens=6,
            ),
            DX7Operator(
                output_level=84, freq_coarse=1, detune=10, eg_rates=(98, 56, 36, 62), eg_levels=(99, 84, 46, 0),
                kbd_break_point=39, kbd_right_depth=10, kbd_right_curve=0, kbd_rate_scaling=3, key_vel_sens=2,
            ),
            DX7Operator(
                output_level=72, freq_coarse=7, eg_rates=(99, 82, 66, 74), eg_levels=(99, 52, 0, 0),
                kbd_break_point=39, kbd_right_depth=52, kbd_right_curve=1, kbd_rate_scaling=3, key_vel_sens=7,
            ),
            DX7Operator(output_level=0),
            DX7Operator(output_level=0),
        ],
    )
    specs = [(60, 1.0), (60, 0.30), (48, 0.85), (72, 0.85)]
    layers = []
    for idx, (m, v) in enumerate(specs):
        wav = render_patch(gt, f0_hz=midi_to_hz(m), duration_s=0.85, note_off_s=0.66, sample_rate=16000, velocity=v)
        # Pad soft pp layer with 0.6s leading + 1.0s trailing silence to verify untrimmed-silence immunity
        if idx == 1:
            wav = np.concatenate([np.zeros(9600, dtype=np.float64), wav, np.zeros(16000, dtype=np.float64)])
        layers.append(ExpressiveLayer(audio=wav, sample_rate=16000, velocity=v, midi_note=float(m)))
    exp = fit_expressive_patch(layers, mode="standard", patch_name="EXPR FIT  ")
    # Static baseline: single-note fit with expressive disabled (all KVS=0, KLS=0, KRS=0)
    static_fit = fit_patch(layers[0].audio, sample_rate=16000, mode="standard", expressive=False)
    # Verify expressive multi-layer fit beats static single-note fit on soft velocity and octave spread
    y_pp_static = render_patch(static_fit.patch, f0_hz=midi_to_hz(60), duration_s=0.85, note_off_s=0.66, sample_rate=16000, velocity=0.30)
    y_pp_exp = render_patch(exp.patch, f0_hz=midi_to_hz(60), duration_s=0.85, note_off_s=0.66, sample_rate=16000, velocity=0.30)
    from synth_match import analyze_target, compute_audio_metrics
    ana_pp = analyze_target(layers[1].audio, 16000)
    m_stat = compute_audio_metrics(ana_pp, y_pp_static)
    m_exp = compute_audio_metrics(ana_pp, y_pp_exp)
    assert m_exp["perceptual_mel_l1"] < m_stat["perceptual_mel_l1"], (
        f"Expected expressive pp pMel {m_exp['perceptual_mel_l1']:.4f} < static {m_stat['perceptual_mel_l1']:.4f}"
    )
    assert exp.mean_level_err_db < 3.5, f"Mean multi-layer level err too high: {exp.mean_level_err_db:.2f} dB"

    # Also verify polyphonic render_sequence outputs finite non-silent audio
    seq = render_sequence(exp.patch, [(0.0, 60, 0.35, 0.5), (0.2, 64, 0.35, 0.8), (0.4, 67, 0.45, 1.0)], sample_rate=16000)
    assert seq.size > 8000 and np.all(np.isfinite(seq)) and float(np.max(np.abs(seq))) > 0.5
