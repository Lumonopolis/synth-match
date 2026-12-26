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
