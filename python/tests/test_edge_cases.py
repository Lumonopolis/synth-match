from __future__ import annotations

import math

import numpy as np
import pytest

from synth_match import (
    DX7Operator,
    DX7Patch,
    canonical_archetype_bank,
    dump_vmem,
    fit_patch,
    parse_syx,
    render_patch,
)


def test_silent_and_empty_audio_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        fit_patch(np.array([], dtype=np.float64), sample_rate=16000)
    with pytest.raises(ValueError, match="silent"):
        fit_patch(np.zeros(4096, dtype=np.float64), sample_rate=16000)


def test_short_clip_and_extreme_pitches_stay_finite_and_valid() -> None:
    sr = 16000
    for f0, dur in [(65.41, 0.45), (1046.5, 0.30), (261.63, 0.12)]:
        t = np.arange(int(dur * sr)) / sr
        y = 0.8 * np.sin(2.0 * math.pi * f0 * t) * np.exp(-3.0 * t)
        res = fit_patch(y, sample_rate=sr, fast_mode=True)
        assert np.all(np.isfinite(res.rendered_audio))
        assert 1 <= res.patch.algorithm <= 32
        assert 0 <= res.patch.feedback <= 7
        assert res.metrics["env_corr"] > 0.70


def test_headerless_4096_byte_vintage_vmem_parses_cleanly() -> None:
    bank = canonical_archetype_bank()
    full_vmem = dump_vmem(bank)
    raw_4096 = full_vmem[6:4102]
    assert len(raw_4096) == 4096
    parsed = parse_syx(raw_4096)
    assert len(parsed) == 32
    assert parsed[0] == bank[0].clamped()
    assert parsed[-1] == bank[-1].clamped()


def test_pitch_eg_transient_drop_detected_and_rendered() -> None:
    kick = DX7Patch(
        name="KICK TEST ",
        algorithm=5,
        feedback=4,
        pitch_eg_rates=(99, 82, 70, 80),
        pitch_eg_levels=(84, 50, 50, 50),
        operators=[
            DX7Operator(output_level=99, freq_coarse=1, eg_rates=(99, 72, 58, 74), eg_levels=(99, 70, 0, 0)),
            DX7Operator(output_level=66, freq_coarse=1, eg_rates=(99, 86, 74, 82), eg_levels=(99, 40, 0, 0)),
            DX7Operator(output_level=0),
            DX7Operator(output_level=0),
            DX7Operator(output_level=0),
            DX7Operator(output_level=0),
        ],
    )
    audio = render_patch(kick, f0_hz=98.0, duration_s=0.6, note_off_s=0.45, sample_rate=16000, normalize_peak=True)
    res = fit_patch(audio, sample_rate=16000, fast_mode=True)
    assert res.metrics["env_corr"] > 0.90
    assert res.metrics["mfcc_cosine"] > 0.92


def test_patch_json_dict_roundtrip() -> None:
    p = canonical_archetype_bank()[7]
    d = p.to_dict()
    rebuilt = DX7Patch.from_dict(d)
    assert rebuilt == p.clamped()


def test_pitch_estimator_handles_suboctave_carrier_pitch_eg_and_missing_fund_chime() -> None:
    from synth_match.features import estimate_pitch

    sr = 16000
    t = np.arange(int(1.0 * sr)) / sr

    # 1. Sub-octave sine carrier (0.5x sine + bright 1x harmonic body)
    f_true = 164.81  # E3
    y_sub = (0.35 * np.sin(2.0 * math.pi * (0.5 * f_true) * t)
             + 1.0 * np.sin(2.0 * math.pi * f_true * t)
             + 0.45 * np.sin(2.0 * math.pi * (2.0 * f_true) * t)
             + 0.20 * np.sin(2.0 * math.pi * (3.0 * f_true) * t)) * np.exp(-2.0 * t)
    f_est, _, _ = estimate_pitch(y_sub, sr)
    assert abs(1200.0 * math.log2(f_est / f_true)) < 20.0

    # 2. Fast percussive Pitch-EG drop settling into quiet sustained tail
    pluck = DX7Patch(
        name="PEG PLUCK ",
        algorithm=5,
        feedback=3,
        pitch_eg_rates=(99, 86, 70, 80),
        pitch_eg_levels=(74, 50, 50, 50),
        operators=[
            DX7Operator(output_level=99, freq_coarse=1, eg_rates=(99, 68, 52, 70), eg_levels=(99, 68, 12, 0)),
            DX7Operator(output_level=72, freq_coarse=2, eg_rates=(99, 82, 66, 74), eg_levels=(99, 44, 0, 0)),
            DX7Operator(output_level=0), DX7Operator(output_level=0),
            DX7Operator(output_level=0), DX7Operator(output_level=0),
        ],
    )
    y_plk = render_patch(pluck, f0_hz=329.63, duration_s=0.9, note_off_s=0.72, sample_rate=sr, normalize_peak=True)
    f_plk, _, _ = estimate_pitch(y_plk, sr)
    assert abs(1200.0 * math.log2(f_plk / 329.63)) < 20.0

    # 3. Missing-fundamental 8-mode tubular chime (zero energy at 1x, strike tone from 2:3:4 modes)
    f_chime = 293.66  # D4
    modes = [(1.22, 0.25), (2.002, 0.85), (2.98, 1.0), (4.06, 0.72), (5.35, 0.45), (6.75, 0.25)]
    y_chime = sum(a * np.sin(2.0 * math.pi * (r * f_chime) * t) * np.exp(-(1.2 + 0.3 * r) * t) for r, a in modes)
    f_ch, _, _ = estimate_pitch(y_chime / np.max(np.abs(y_chime)), sr)
    assert abs(1200.0 * math.log2(f_ch / f_chime)) < 25.0


def test_native_fastcore_and_numpy_fallback_parity() -> None:
    import synth_match._native as nat
    from synth_match import dump_vced

    sr = 16000
    src = canonical_archetype_bank()[0]
    y = render_patch(src, f0_hz=261.625565, duration_s=0.65, note_off_s=0.50, sample_rate=sr, normalize_peak=True)
    r_native = fit_patch(y, sample_rate=sr, mode="standard", patch_name="PARITY")

    saved_lib = nat._LIB
    try:
        nat._LIB = None
        r_numpy = fit_patch(y, sample_rate=sr, mode="standard", patch_name="PARITY")
    finally:
        nat._LIB = saved_lib

    assert dump_vced(r_native.patch) == dump_vced(r_numpy.patch)
    assert float(np.max(np.abs(r_native.rendered_audio - r_numpy.rendered_audio))) < 1e-6
