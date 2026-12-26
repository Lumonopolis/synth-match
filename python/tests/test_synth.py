from __future__ import annotations

import numpy as np
import pytest

from synth_match import DX7_ALGORITHMS, DX7Operator, DX7Patch, get_algorithm, render_patch


def test_all_32_algorithms_render_finite_nonzero_audio() -> None:
    assert len(DX7_ALGORITHMS) == 32
    for alg_id in range(1, 33):
        alg = get_algorithm(alg_id)
        assert alg.id == alg_id
        assert len(alg.carriers) >= 1
        for src, dst in alg.modulators:
            assert src > dst, f"Algorithm {alg_id} edge {src}->{dst} violates topological order"

        ops = [
            DX7Operator(
                eg_rates=(98, 65, 45, 70),
                eg_levels=(99, 85, 65, 0),
                output_level=95 if (i + 1) in alg.carriers else 72,
                freq_coarse=1 + (i % 3),
            )
            for i in range(6)
        ]
        patch = DX7Patch(name=f"ALG {alg_id:02d}    ", algorithm=alg_id, feedback=5, operators=ops)
        y = render_patch(patch, f0_hz=261.63, duration_s=0.35, sample_rate=16000)
        assert y.shape == (5600,)
        assert np.all(np.isfinite(y))
        assert float(np.max(np.abs(y))) > 0.05


def test_feedback_increases_harmonic_richness_without_instability() -> None:
    base = DX7Patch(
        algorithm=32,
        feedback=0,
        operators=[DX7Operator(output_level=0) for _ in range(5)]
        + [DX7Operator(output_level=99, freq_coarse=1, eg_rates=(99, 80, 70, 70), eg_levels=(99, 95, 90, 0))],
    )
    fb7 = DX7Patch(**{**base.__dict__, "feedback": 7})
    y0 = render_patch(base, f0_hz=220.0, duration_s=0.4, sample_rate=16000)
    y7 = render_patch(fb7, f0_hz=220.0, duration_s=0.4, sample_rate=16000)
    assert np.all(np.isfinite(y7))
    # Pure sine has almost all energy near fundamental; fb=7 produces strong upper harmonics
    win = np.hanning(4096)
    s0 = np.abs(np.fft.rfft(y0[1000:5096] * win))
    s7 = np.abs(np.fft.rfft(y7[1000:5096] * win))
    hf_ratio0 = float(np.sum(s0[90:]) / (np.sum(s0) + 1e-8))
    hf_ratio7 = float(np.sum(s7[90:]) / (np.sum(s7) + 1e-8))
    assert hf_ratio0 < 0.02
    assert hf_ratio7 > 0.25


def test_fixed_frequency_mode_ignores_note_pitch() -> None:
    patch = DX7Patch(
        algorithm=32,
        operators=[DX7Operator(output_level=99, osc_mode=1, freq_coarse=2, freq_fine=50)]  # 10^2.5 = 316.2 Hz
        + [DX7Operator(output_level=0) for _ in range(5)],
    )
    y_lo = render_patch(patch, f0_hz=110.0, duration_s=0.3, sample_rate=16000)
    y_hi = render_patch(patch, f0_hz=880.0, duration_s=0.3, sample_rate=16000)
    assert float(np.max(np.abs(y_lo - y_hi))) < 1e-12


def test_invalid_algorithm_raises() -> None:
    with pytest.raises(ValueError):
        get_algorithm(0)
    with pytest.raises(ValueError):
        get_algorithm(33)
