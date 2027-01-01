from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np

from .algorithms import get_algorithm
from .bank import canonical_archetype_bank
from .features import (
    FastEvalTarget,
    FullLossTarget,
    TargetAnalysis,
    _yin_f0_frame,
    analyze_target,
    build_fast_eval_target,
    build_full_loss_target,
    compute_audio_metrics,
    compute_fast_loss_ds,
    compute_full_loss_fast,
)
from .patch import DX7Operator, DX7Patch
from .synth import FastDX7Engine, hz_to_midi, keyboard_rate_scaling_offset, midi_to_hz, render_patch


def _clone_patch(p: DX7Patch) -> DX7Patch:
    """Fast shallow-field clone of a DX7Patch (~20x faster than copy.deepcopy)."""
    return DX7Patch(
        name=p.name,
        algorithm=p.algorithm,
        feedback=p.feedback,
        osc_sync=p.osc_sync,
        transpose=p.transpose,
        pitch_eg_rates=p.pitch_eg_rates,
        pitch_eg_levels=p.pitch_eg_levels,
        lfo_speed=p.lfo_speed,
        lfo_delay=p.lfo_delay,
        lfo_pmd=p.lfo_pmd,
        lfo_amd=p.lfo_amd,
        lfo_sync=p.lfo_sync,
        lfo_wave=p.lfo_wave,
        pitch_mod_sens=p.pitch_mod_sens,
        operators=[
            DX7Operator(
                eg_rates=op.eg_rates,
                eg_levels=op.eg_levels,
                kbd_break_point=op.kbd_break_point,
                kbd_left_depth=op.kbd_left_depth,
                kbd_right_depth=op.kbd_right_depth,
                kbd_left_curve=op.kbd_left_curve,
                kbd_right_curve=op.kbd_right_curve,
                kbd_rate_scaling=op.kbd_rate_scaling,
                amp_mod_sens=op.amp_mod_sens,
                key_vel_sens=op.key_vel_sens,
                output_level=op.output_level,
                osc_mode=op.osc_mode,
                freq_coarse=op.freq_coarse,
                freq_fine=op.freq_fine,
                detune=op.detune,
            )
            for op in p.operators
        ],
    )


@dataclass
class FitResult:
    patch: DX7Patch
    f0_hz: float
    midi_note: int
    cents_offset: float
    duration_s: float
    note_off_s: float
    sample_rate: int
    metrics: dict[str, float]
    rendered_audio: np.ndarray
    solve_time_ms: float
    n_evals: int
    algorithm_scores: dict[int, float]
    mode: str = "standard"


@dataclass
class ExpressiveLayer:
    audio: np.ndarray
    sample_rate: int = 16000
    velocity: float = 1.0
    midi_note: float | None = None


@dataclass
class ExpressiveFitResult:
    patch: DX7Patch
    anchor_result: FitResult
    layer_metrics: list[dict[str, float]]
    mean_mr_stft: float
    mean_perceptual_mel_l1: float
    mean_level_err_db: float
    solve_time_ms: float
    n_evals: int


def _slope_to_rate(slope_units_per_s: float, rising: bool) -> int:
    s = max(0.2, float(slope_units_per_s))
    base = s / 3.0 if rising else s
    r = 6.8 * math.log2(max(base / 0.8, 1e-4))
    return max(0, min(99, int(round(r))))


def _amp_to_dx7_level(rel_amp: float) -> int:
    if rel_amp <= 1e-4:
        return 0
    lv = 99.0 + 8.0 * math.log2(min(1.0, max(rel_amp, 1e-4)))
    return max(0, min(99, int(round(lv))))


def fit_carrier_eg(target: TargetAnalysis) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Analytically invert target RMS envelope into a DX7 4-stage Rate/Level EG."""
    env = target.rms_env
    n = env.size
    hop_s = 128.0 / float(target.sample_rate)

    # First crossing of 85% peak avoids false late peaks caused by detuned-carrier beating on pads
    hit85 = np.flatnonzero(env >= 0.85)
    atk_idx = int(hit85[0]) if hit85.size else int(np.argmax(env))
    t_atk = max(0.002, atk_idx * hop_s)

    # Convert RMS curve to DX7 log-level units (0..99)
    lv_curve = np.clip(99.0 + 8.0 * np.log2(np.maximum(env, 1e-4)), 0.0, 99.0)
    l1 = 99
    # Align DX7 log-level exponential rise with acoustic 50%-amplitude crossing (L=91) on non-percussive attacks
    hit50 = np.flatnonzero(env >= 0.50)
    if t_atk > 0.020 and hit50.size:
        t50 = max(0.004, int(hit50[0]) * hop_s)
        r1 = _slope_to_rate(91.0 / t50, rising=True)
    else:
        r1 = _slope_to_rate(99.0 / t_atk, rising=True)

    off_idx = max(atk_idx + 2, min(n - 1, int(round(target.note_off_s / hop_s))))
    mid_idx = max(atk_idx + 1, min(off_idx - 1, atk_idx + max(2, (off_idx - atk_idx) // 3)))
    sus_lo = max(mid_idx, off_idx - max(2, (off_idx - atk_idx) // 4))

    l2 = int(round(float(np.mean(lv_curve[max(0, mid_idx - 1) : min(n, mid_idx + 2)]))))
    l3 = int(round(float(np.mean(lv_curve[sus_lo : max(sus_lo + 1, off_idx)]))))
    l2 = max(0, min(99, l2))
    l3 = max(0, min(99, l3))
    if l2 < l3 and (l3 - l2) <= 3:
        l2 = l3
    l4 = 0

    dt2 = max(0.015, (mid_idx - atk_idx) * hop_s)
    r2 = _slope_to_rate(max(1.0, abs(l1 - l2)) / dt2, rising=(l2 > l1)) if abs(l1 - l2) > 1 else 80

    dt3 = max(0.025, (off_idx - mid_idx) * hop_s)
    r3 = _slope_to_rate(max(1.0, abs(l2 - l3)) / dt3, rising=(l3 > l2)) if abs(l2 - l3) > 1 else 65

    tail_end = lv_curve[-1]
    dt4 = max(0.02, (n - 1 - off_idx) * hop_s)
    r4 = _slope_to_rate(max(5.0, l3 - float(tail_end)) / dt4, rising=False)
    r4 = max(35, min(92, r4))

    return (r1, r2, r3, r4), (l1, l2, l3, l4)


def fit_modulator_eg(
    target: TargetAnalysis,
    carrier_rates: tuple[int, int, int, int],
    carrier_levels: tuple[int, int, int, int],
    fast_transient: bool = False,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Derive modulator EG from target spectral centroid trajectory (Chowning bandwidth law)."""
    r1, r2, r3, r4 = carrier_rates
    _, l2, l3, _ = carrier_levels
    b_decay = target.brightness_decay

    if fast_transient:
        return (min(99, r1 + 4), min(95, max(72, r2 + 16)), min(92, max(62, r3 + 16)), min(92, r4 + 8)), (
            99,
            max(20, min(70, int(round(55 * min(1.0, b_decay))))),
            0,
            0,
        )

    if b_decay < 0.65:
        # Bright attack collapsing to darker sustain (plucks, slap bass, filter sweep)
        ml2 = max(30, min(88, int(round(l2 * (0.65 + 0.35 * b_decay)))))
        ml3 = max(0, min(78, int(round(l3 * b_decay * 0.85))))
        return (min(99, r1 + 2), min(94, r2 + 8), min(90, r3 + 10), min(92, r4 + 6)), (99, ml2, ml3, 0)
    elif b_decay > 1.05:
        # Swelling brightness (brass bloom / evolving pad)
        mr1 = max(25, r1 - 10)
        return (mr1, max(35, r2 - 4), max(30, r3 - 4), r4), (99, max(82, l2), max(72, l3), 0)
    else:
        ml2 = max(45, min(94, l2))
        ml3 = max(20, min(88, int(round(l3 * 0.92))))
        return (r1, r2, r3, r4), (99, ml2, ml3, 0)


def fit_pitch_eg(target: TargetAnalysis) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Detect initial attack pitch drops or scoops (synth kick, pluck, brass scoop) -> DX7 Pitch EG."""
    sr = target.sample_rate
    f0 = target.f0_hz
    if f0 <= 30.0:
        return (99, 99, 99, 99), (50, 50, 50, 50)

    # 1. Short-window onset pitch tracker (32–48 ms) catches fast transient scoops/drops
    x = target.audio
    w_len = 512 if f0 >= 95.0 else 768
    hop = 192
    if x.size >= w_len + 3 * hop:
        f_min = max(45.0, f0 * 0.45)
        f_max = min(2200.0, f0 * 3.2)
        f_init, c_init = _yin_f0_frame(x[:w_len], sr, fmin=f_min, fmax=f_max)
        f_mid, c_mid = _yin_f0_frame(x[hop : hop + w_len], sr, fmin=f_min, fmax=f_max)
        f_late, c_late = _yin_f0_frame(x[3 * hop : 3 * hop + w_len], sr, fmin=f_min, fmax=f_max)
        if c_init >= 0.72 and 0.52 * f0 <= f_init <= 2.8 * f0:
            semi_init = 12.0 * math.log2(f_init / f0)
            semi_late = 12.0 * math.log2(f_late / f0) if (c_late >= 0.55 and f_late > 30.0) else 0.0
            if 0.85 <= abs(semi_init) <= 18.0 and abs(semi_late) < 0.60 * abs(semi_init):
                pl1 = max(0, min(99, int(round(50.0 + semi_init / 0.48))))
                semi_mid = 12.0 * math.log2(f_mid / f0) if (c_mid >= 0.55 and f_mid > 30.0) else 0.0
                # Estimate pitch decay rate from how much excursion vanished by 12 ms
                rem_frac = abs(semi_mid) / max(abs(semi_init), 1e-4)
                pr2 = 91 if rem_frac < 0.35 else (84 if rem_frac < 0.68 else 76)
                return (99, pr2, 72, 80), (pl1, 50, 50, 50)

    # 2. Fallback to coarse contour for deep low-frequency kick/tom drops
    contour = target.pitch_contour_hz
    if contour.size < 3:
        return (99, 99, 99, 99), (50, 50, 50, 50)
    init_f0 = float(contour[0])
    if init_f0 <= 30.0 or init_f0 > f0 * 4.5 or init_f0 < f0 * 0.35:
        return (99, 99, 99, 99), (50, 50, 50, 50)
    delta_semis = 12.0 * math.log2(init_f0 / f0)
    if abs(delta_semis) < 2.0:
        return (99, 99, 99, 99), (50, 50, 50, 50)
    pl1 = max(0, min(99, int(round(50.0 + delta_semis / 0.48))))
    return (99, 82, 70, 80), (pl1, 50, 50, 50)


def _estimate_brightness_ol(target: TargetAnalysis) -> int:
    """Estimate primary modulator output level (50..88) from mean spectral centroid / f0."""
    # Mean harmonic spread above fundamental
    weights = target.harmonic_amps
    idx = np.arange(1, 17, dtype=np.float64)
    spread = float(np.sum(weights * idx) / (np.sum(weights) + 1e-6))
    # spread=1.0 -> pure sine (~0..45); spread=2.5 -> warm (~64); spread=5.5+ -> bright (~82)
    if spread < 1.15 and not target.inharmonic_ratios:
        return 42
    ol = 54.0 + 18.0 * math.log2(max(1.0, spread))
    return max(48, min(86, int(round(ol))))


def _build_analytic_seeds(target: TargetAnalysis) -> list[DX7Patch]:
    """Generate 10 complementary physics-guided DX7 seeds directly from TargetAnalysis."""
    c_rates, c_levels = fit_carrier_eg(target)
    m_rates, m_levels = fit_modulator_eg(target, c_rates, c_levels, fast_transient=False)
    t_rates, t_levels = fit_modulator_eg(target, c_rates, c_levels, fast_transient=True)
    p_rates, p_levels = fit_pitch_eg(target)
    mod_ol = _estimate_brightness_ol(target)

    # Primary modulator ratio from odd/even harmonic symmetry
    prim_mod_coarse = 2 if target.odd_even_ratio > 1.85 else 1
    # Top detected inharmonic ratio (if bell/metallic/percussive)
    inharm_r = target.inharmonic_ratios[0][0] if target.inharmonic_ratios else None
    inharm_cf = DX7Operator.coarse_fine_from_ratio(inharm_r) if inharm_r else (7, 0)
    inharm_r2 = target.inharmonic_ratios[1][0] if len(target.inharmonic_ratios) > 1 else None
    inharm_cf2 = DX7Operator.coarse_fine_from_ratio(inharm_r2) if inharm_r2 else (3, 50)

    seeds: list[DX7Patch] = []

    # 1) Alg 32: 6-op Additive directly mapped to top 6 measured spectral partials (harmonic + inharmonic)
    partials: list[tuple[float, float, float]] = []  # (ratio, amp, sustain_ratio)
    for k in range(1, 17):
        amp = float(target.harmonic_amps[k - 1])
        if amp >= 0.04 or k == 1:
            atk_a = max(float(target.harmonic_attack_amps[k - 1]), 1e-4)
            sus_a = float(target.harmonic_sustain_amps[k - 1])
            partials.append((float(k), amp, min(1.5, sus_a / atk_a)))
    for r_val, amp in target.inharmonic_ratios[:4]:
        partials.append((r_val, amp * 0.95, target.brightness_decay))
    partials.sort(key=lambda t: t[1], reverse=True)
    # Always keep fundamental 1.0 if present
    selected: list[tuple[float, float, float]] = []
    for p_item in partials:
        if all(abs(p_item[0] - s[0]) > 0.12 for s in selected):
            selected.append(p_item)
        if len(selected) == 6:
            break
    while len(selected) < 6:
        selected.append((float(len(selected) + 1), 0.0, 0.5))

    ops32: list[DX7Operator] = []
    for ratio, amp, sus_r in selected:
        c, f = DX7Operator.coarse_fine_from_ratio(ratio)
        ol = _amp_to_dx7_level(amp) if amp > 0.015 else 0
        # Adjust per-partial sustain level using measured sustain-to-attack ratio
        pl2 = max(0, min(99, int(round(c_levels[1] * min(1.0, 0.55 + 0.45 * sus_r)))))
        pl3 = max(0, min(99, int(round(c_levels[2] * min(1.0, 0.35 + 0.65 * sus_r)))))
        ops32.append(
            DX7Operator(
                eg_rates=c_rates,
                eg_levels=(99, pl2, pl3, 0),
                output_level=ol,
                freq_coarse=c,
                freq_fine=f,
            )
        )
    seeds.append(
        DX7Patch(
            name="ADDITIVE  ",
            algorithm=32,
            feedback=2 if mod_ol > 68 else 0,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=ops32,
        )
    )

    # 2) Alg 5: 3x 2-op parallel stacks ((6->5) + (4->3) + (2->1))
    second_c = 2 if target.harmonic_amps[1] > 0.35 else 1
    third_c = inharm_cf[0] if (inharm_r and inharm_r < 6.0) else 1
    third_cf = inharm_cf if (inharm_r and inharm_r < 6.0) else (1, 0)
    shimmer_mod = inharm_cf2 if inharm_r else (14 if target.brightness_decay < 0.7 else 3, 0)
    if isinstance(shimmer_mod[0], int) and len(shimmer_mod) == 2:
        sm_c, sm_f = shimmer_mod
    else:
        sm_c, sm_f = 7, 0
    seeds.append(
        DX7Patch(
            name="FM STACK5 ",
            algorithm=5,
            feedback=5 if mod_ol >= 72 else 3,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=99, freq_coarse=1, freq_fine=0),
                DX7Operator(eg_rates=m_rates, eg_levels=m_levels, output_level=mod_ol, freq_coarse=prim_mod_coarse),
                DX7Operator(
                    eg_rates=c_rates, eg_levels=c_levels, output_level=86, freq_coarse=second_c, detune=9
                ),
                DX7Operator(
                    eg_rates=m_rates, eg_levels=m_levels, output_level=max(0, mod_ol - 6), freq_coarse=1, detune=5
                ),
                DX7Operator(
                    eg_rates=c_rates,
                    eg_levels=c_levels,
                    output_level=78 if inharm_r or target.brightness_decay < 0.75 else 72,
                    freq_coarse=third_cf[0],
                    freq_fine=third_cf[1],
                ),
                DX7Operator(
                    eg_rates=t_rates,
                    eg_levels=t_levels,
                    output_level=min(88, mod_ol + 4) if inharm_r else max(45, mod_ol - 4),
                    freq_coarse=sm_c,
                    freq_fine=sm_f,
                ),
            ],
        )
    )

    # 3) Alg 16: Single carrier OP1 modulated by 3 branches (2, 4->3, 6->5)
    seeds.append(
        DX7Patch(
            name="FM RICH16 ",
            algorithm=16,
            feedback=6 if mod_ol >= 74 else 4,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=99, freq_coarse=1),
                DX7Operator(eg_rates=m_rates, eg_levels=m_levels, output_level=mod_ol, freq_coarse=prim_mod_coarse),
                DX7Operator(
                    eg_rates=m_rates,
                    eg_levels=m_levels,
                    output_level=max(45, mod_ol - 6),
                    freq_coarse=inharm_cf[0] if inharm_r else (3 if prim_mod_coarse == 1 else 1),
                    freq_fine=inharm_cf[1] if inharm_r else 0,
                ),
                DX7Operator(eg_rates=t_rates, eg_levels=t_levels, output_level=max(40, mod_ol - 12), freq_coarse=1),
                DX7Operator(
                    eg_rates=t_rates,
                    eg_levels=t_levels,
                    output_level=max(48, mod_ol - 4),
                    freq_coarse=inharm_cf2[0] if inharm_r else 2,
                    freq_fine=inharm_cf2[1] if inharm_r else 0,
                ),
                DX7Operator(eg_rates=t_rates, eg_levels=t_levels, output_level=max(45, mod_ol - 8), freq_coarse=1),
            ],
        )
    )

    # 4) Alg 19: Shared modulator 6->{4,5} + 3->2->1 (bells, strings, glass keys)
    seeds.append(
        DX7Patch(
            name="FM BELL19 ",
            algorithm=19,
            feedback=4,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=98, freq_coarse=1),
                DX7Operator(eg_rates=m_rates, eg_levels=m_levels, output_level=max(45, mod_ol - 4), freq_coarse=prim_mod_coarse),
                DX7Operator(eg_rates=t_rates, eg_levels=t_levels, output_level=max(35, mod_ol - 14), freq_coarse=3),
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=84, freq_coarse=2, detune=9),
                DX7Operator(
                    eg_rates=c_rates,
                    eg_levels=c_levels,
                    output_level=76,
                    freq_coarse=inharm_cf[0] if inharm_r else 3,
                    freq_fine=inharm_cf[1] if inharm_r else 0,
                    detune=5,
                ),
                DX7Operator(
                    eg_rates=m_rates,
                    eg_levels=m_levels,
                    output_level=mod_ol,
                    freq_coarse=inharm_cf2[0] if inharm_r else 1,
                    freq_fine=inharm_cf2[1] if inharm_r else 0,
                ),
            ],
        )
    )

    # 5) Alg 1: Deep 4-op cascade 6->5->4->3 + 2->1 (saw/brass/acid bass)
    seeds.append(
        DX7Patch(
            name="FM DEEP 1 ",
            algorithm=1,
            feedback=6 if mod_ol >= 70 else 4,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=96, freq_coarse=1),
                DX7Operator(eg_rates=m_rates, eg_levels=m_levels, output_level=mod_ol, freq_coarse=prim_mod_coarse),
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=92, freq_coarse=1, detune=9),
                DX7Operator(eg_rates=m_rates, eg_levels=m_levels, output_level=max(50, mod_ol - 2), freq_coarse=1),
                DX7Operator(eg_rates=t_rates, eg_levels=t_levels, output_level=max(45, mod_ol - 10), freq_coarse=2),
                DX7Operator(eg_rates=t_rates, eg_levels=t_levels, output_level=max(48, mod_ol - 8), freq_coarse=1),
            ],
        )
    )

    # 6) Alg 22: 4-carrier shimmer (6->{3,4,5} + 2->1)
    seeds.append(
        DX7Patch(
            name="FM SHIM22 ",
            algorithm=22,
            feedback=4,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=96, freq_coarse=1),
                DX7Operator(eg_rates=m_rates, eg_levels=m_levels, output_level=max(44, mod_ol - 4), freq_coarse=prim_mod_coarse),
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=84, freq_coarse=2, detune=9),
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=78, freq_coarse=3, detune=5),
                DX7Operator(
                    eg_rates=c_rates,
                    eg_levels=c_levels,
                    output_level=72,
                    freq_coarse=inharm_cf[0] if inharm_r else 4,
                    freq_fine=inharm_cf[1] if inharm_r else 0,
                ),
                DX7Operator(eg_rates=m_rates, eg_levels=m_levels, output_level=max(48, mod_ol - 4), freq_coarse=1),
            ],
        )
    )

    # 7) Chowning FM Formant Seed (Alg 5): places secondary carriers directly at the top 2 upper harmonic formant peaks
    upper_peaks = sorted(
        [(k + 1, float(target.harmonic_amps[k])) for k in range(1, 16)],
        key=lambda pair: pair[1],
        reverse=True,
    )
    f1_k, f1_amp = upper_peaks[0]
    f2_k, f2_amp = next(((k, a) for k, a in upper_peaks[1:] if abs(k - f1_k) >= 2), upper_peaks[1])
    f1_ol = max(62, min(99, _amp_to_dx7_level(max(f1_amp, 0.08))))
    f2_ol = max(55, min(96, _amp_to_dx7_level(max(f2_amp, 0.05))))
    fund_ol = max(72, min(99, _amp_to_dx7_level(max(float(target.harmonic_amps[0]), 0.12))))
    seeds.append(
        DX7Patch(
            name="FORMANT 5 ",
            algorithm=5,
            feedback=5 if mod_ol >= 70 else 3,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=fund_ol, freq_coarse=1),
                DX7Operator(eg_rates=m_rates, eg_levels=m_levels, output_level=max(48, mod_ol - 6), freq_coarse=1),
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=f1_ol, freq_coarse=min(31, f1_k)),
                DX7Operator(eg_rates=m_rates, eg_levels=m_levels, output_level=max(52, mod_ol - 4), freq_coarse=1),
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=f2_ol, freq_coarse=min(31, f2_k)),
                DX7Operator(eg_rates=m_rates, eg_levels=m_levels, output_level=max(50, mod_ol - 6), freq_coarse=1),
            ],
        )
    )

    # 8) Classic 3-layer DX7 Minimoog / Fat Analog Saw Seed (Alg 5, FB=7):
    # Sub (or warm body) + solid 1x body (avoids Bessel J0 notch) + FB=7 sawtooth filter sweep
    has_sub = target.sub_octave_amp > 0.14
    sub_ol = max(84, min(94, _amp_to_dx7_level(target.sub_octave_amp))) if has_sub else 99
    body_mod_ol = max(72, min(84, mod_ol + 4))
    saw_mod_ol = max(80, min(92, mod_ol + 10))
    saw_l2 = 95 if target.brightness_decay >= 0.45 else 92
    saw_l3 = 89 if target.brightness_decay >= 0.55 else 82
    saw_r = (min(99, m_rates[0] + 4), max(56, min(82, m_rates[1])), max(42, min(70, m_rates[2])), m_rates[3])
    seeds.append(
        DX7Patch(
            name="ANALOG 5  ",
            algorithm=5,
            feedback=7,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(
                    eg_rates=c_rates,
                    eg_levels=c_levels,
                    output_level=sub_ol,
                    freq_coarse=0 if has_sub else 1,
                    detune=7,
                ),
                DX7Operator(
                    eg_rates=saw_r,
                    eg_levels=(99, 94, 88, 0),
                    output_level=0 if has_sub else body_mod_ol,
                    freq_coarse=prim_mod_coarse,
                ),
                DX7Operator(
                    eg_rates=c_rates,
                    eg_levels=c_levels,
                    output_level=98 if has_sub else 92,
                    freq_coarse=1,
                    detune=7 if has_sub else 10,
                ),
                DX7Operator(
                    eg_rates=saw_r,
                    eg_levels=(99, 94, 88, 0),
                    output_level=body_mod_ol if has_sub else min(88, body_mod_ol + 4),
                    freq_coarse=1 if has_sub else prim_mod_coarse,
                ),
                DX7Operator(
                    eg_rates=c_rates,
                    eg_levels=c_levels,
                    output_level=96 if has_sub else 94,
                    freq_coarse=1,
                    detune=8 if has_sub else 4,
                ),
                DX7Operator(
                    eg_rates=saw_r,
                    eg_levels=(99, saw_l2, saw_l3, 0),
                    output_level=saw_mod_ol,
                    freq_coarse=1,
                ),
            ],
        )
    )

    # 9) Calibrated Analog Resonant-Sweep Cascade Seed (Alg 14, FB=7): (2->1) clean sub/body + ((6+5)->4->3)
    casc_ol4 = max(84, min(92, mod_ol + 12))
    casc_ol5 = max(70, min(80, mod_ol))
    casc_ol6 = max(74, min(82, mod_ol + 2))
    seeds.append(
        DX7Patch(
            name="ANALOG 14 ",
            algorithm=14,
            feedback=7,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(
                    eg_rates=c_rates,
                    eg_levels=c_levels,
                    output_level=max(82, min(90, sub_ol - 2)) if has_sub else 92,
                    freq_coarse=0 if has_sub else 1,
                    detune=7 if has_sub else 10,
                ),
                DX7Operator(
                    eg_rates=saw_r,
                    eg_levels=(99, 92, 84, 0),
                    output_level=0 if has_sub else body_mod_ol,
                    freq_coarse=prim_mod_coarse,
                ),
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=99, freq_coarse=1),
                DX7Operator(eg_rates=saw_r, eg_levels=(99, 94, 88, 0), output_level=casc_ol4, freq_coarse=1),
                DX7Operator(
                    eg_rates=(min(99, saw_r[0]), max(64, saw_r[1] + 6), max(48, saw_r[2] + 6), saw_r[3]),
                    eg_levels=(99, 84, 60, 0),
                    output_level=casc_ol5,
                    freq_coarse=2,
                ),
                DX7Operator(eg_rates=saw_r, eg_levels=(99, 92, 84, 0), output_level=casc_ol6, freq_coarse=1),
            ],
        )
    )

    # 10) Analog Deep Cascade Seed (Alg 1, FB=7): clean sub/detune + (6->5->4->3) sawtooth pluck/bass sweep
    c1_ol4 = max(72, min(84, mod_ol + 2))
    c1_ol5 = max(62, min(74, mod_ol - 8))
    c1_ol6 = max(70, min(82, mod_ol))
    seeds.append(
        DX7Patch(
            name="MOOG SAW1 ",
            algorithm=1,
            feedback=7,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(
                    eg_rates=c_rates,
                    eg_levels=c_levels,
                    output_level=sub_ol if has_sub else 94,
                    freq_coarse=0 if has_sub else 1,
                    detune=7 if has_sub else 10,
                ),
                DX7Operator(
                    eg_rates=saw_r,
                    eg_levels=(99, 94, 86, 0),
                    output_level=0 if has_sub else max(68, c1_ol4 - 4),
                    freq_coarse=prim_mod_coarse,
                ),
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=99, freq_coarse=1),
                DX7Operator(eg_rates=saw_r, eg_levels=(99, 94, 86, 0), output_level=c1_ol4, freq_coarse=1),
                DX7Operator(eg_rates=saw_r, eg_levels=(99, 90, 80, 0), output_level=c1_ol5, freq_coarse=1),
                DX7Operator(eg_rates=saw_r, eg_levels=(99, 94, 86, 0), output_level=c1_ol6, freq_coarse=1),
            ],
        )
    )

    # 11) Acoustic Piano / Harp / Harpsichord Dual-Stack + Hammer Click (Alg 7, FB=5):
    # (2->1) warm body + (4 + (6->5))->3 layered hammer/pluck transient branch
    ham_c, ham_f = inharm_cf if inharm_r else (min(14, max(3, f1_k)), 0)
    seeds.append(
        DX7Patch(
            name="ACOUSTIC 7",
            algorithm=7,
            feedback=5 if mod_ol >= 65 else 3,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=99, freq_coarse=1),
                DX7Operator(
                    eg_rates=m_rates,
                    eg_levels=m_levels,
                    output_level=max(50, mod_ol - 4),
                    freq_coarse=prim_mod_coarse,
                ),
                DX7Operator(
                    eg_rates=c_rates,
                    eg_levels=c_levels,
                    output_level=88,
                    freq_coarse=1 if target.harmonic_amps[1] < 0.45 else 2,
                    detune=9,
                ),
                DX7Operator(
                    eg_rates=m_rates,
                    eg_levels=m_levels,
                    output_level=max(54, mod_ol),
                    freq_coarse=1,
                ),
                DX7Operator(
                    eg_rates=t_rates,
                    eg_levels=t_levels,
                    output_level=min(84, mod_ol + 2),
                    freq_coarse=ham_c,
                    freq_fine=ham_f,
                ),
                DX7Operator(
                    eg_rates=t_rates,
                    eg_levels=t_levels,
                    output_level=max(48, mod_ol - 8),
                    freq_coarse=2 if not inharm_r else inharm_cf2[0],
                    freq_fine=0 if not inharm_r else inharm_cf2[1],
                ),
            ],
        )
    )

    # 12) Dual-Detuned Brass / Pad / Wind Formant Swarm (Alg 20, FB=6):
    # 3->{1, 2} detuned dual carrier pair + (5 + 6)->4 upper formant resonance carrier
    seeds.append(
        DX7Patch(
            name="SWARM 20  ",
            algorithm=20,
            feedback=6 if mod_ol >= 68 else 4,
            pitch_eg_rates=p_rates,
            pitch_eg_levels=p_levels,
            operators=[
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=96, freq_coarse=1, detune=7),
                DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=92, freq_coarse=1, detune=11),
                DX7Operator(
                    eg_rates=m_rates,
                    eg_levels=m_levels,
                    output_level=max(56, mod_ol + 2),
                    freq_coarse=prim_mod_coarse,
                ),
                DX7Operator(
                    eg_rates=c_rates,
                    eg_levels=c_levels,
                    output_level=f1_ol,
                    freq_coarse=min(31, f1_k),
                    detune=4,
                ),
                DX7Operator(
                    eg_rates=m_rates,
                    eg_levels=m_levels,
                    output_level=max(52, mod_ol - 4),
                    freq_coarse=1,
                ),
                DX7Operator(
                    eg_rates=t_rates,
                    eg_levels=t_levels,
                    output_level=max(48, mod_ol - 8),
                    freq_coarse=2,
                ),
            ],
        )
    )

    return seeds


def _adapt_bank_patch_envelope(
    patch: DX7Patch,
    c_rates: tuple[int, int, int, int],
    c_levels: tuple[int, int, int, int],
    p_rates: tuple[int, int, int, int],
    p_levels: tuple[int, int, int, int],
) -> DX7Patch:
    """Adapt a canonical bank patch's carrier envelopes to match target amplitude envelope."""
    p = copy.deepcopy(patch)
    alg = get_algorithm(p.algorithm)
    for c_idx in alg.carriers:
        op = p.operators[c_idx - 1]
        if op.output_level > 0:
            op.eg_rates = c_rates
            op.eg_levels = c_levels
    if p_levels != (50, 50, 50, 50):
        p.pitch_eg_rates = p_rates
        p.pitch_eg_levels = p_levels
    return p


class _BudgetEvaluator:
    def __init__(self, target: TargetAnalysis) -> None:
        self.target = target
        self.fast = build_fast_eval_target(target)
        self.engine_fast = FastDX7Engine(
            f0_hz=self.fast.f0_hz,
            duration_s=self.fast.duration_s,
            note_off_s=self.fast.note_off_s,
            sample_rate=self.fast.sample_rate,
            max_branch_cache=64,
        )
        self._engine_full: FastDX7Engine | None = None
        self._full_loss_target: FullLossTarget | None = None
        self.n_evals = 0

    def _ensure_full(self) -> tuple[FastDX7Engine, FullLossTarget]:
        if self._engine_full is None:
            self._engine_full = FastDX7Engine(
                f0_hz=self.target.f0_hz,
                duration_s=self.target.duration_s,
                note_off_s=self.target.note_off_s,
                sample_rate=self.target.sample_rate,
                max_branch_cache=32,
            )
            self._full_loss_target = build_full_loss_target(self.target)
        return self._engine_full, self._full_loss_target  # type: ignore[return-value]

    def eval_fast(self, patch: DX7Patch) -> float:
        self.n_evals += 1
        fused = self.engine_fast.eval_fast_loss_fused(patch, self.fast.c_args)
        if fused is not None:
            return fused
        y = self.engine_fast.render(patch, normalize_peak=False, copy_out=False)
        return compute_fast_loss_ds(self.fast, y)

    def eval_full_loss(self, patch: DX7Patch) -> float:
        """Exact 16 kHz dual-res STFT loss without DCT/dict overhead (for polish loops)."""
        self.n_evals += 1
        eng, flt = self._ensure_full()
        fused = eng.eval_full_loss_fused(patch, flt.c_args)
        if fused is not None:
            return fused
        y = eng.render(patch, normalize_peak=False, copy_out=False)
        return compute_full_loss_fast(flt, y)

    def eval_full(self, patch: DX7Patch) -> tuple[dict[str, float], np.ndarray]:
        self.n_evals += 1
        eng, _ = self._ensure_full()
        y = eng.render(patch, normalize_peak=True, copy_out=True)
        return compute_audio_metrics(self.target, y), y


def _ratio_sweep(
    patch: DX7Patch,
    best_loss: float,
    evaluator: _BudgetEvaluator,
    target: TargetAnalysis,
    max_ops: int = 3,
    deep: bool = False,
) -> tuple[DX7Patch, float]:
    """Discrete sweep over feedback and active modulator frequency ratios to escape Bessel local minima."""
    p = _clone_patch(patch)
    alg = get_algorithm(p.algorithm)
    carriers = set(alg.carriers)

    # 1. Feedback sweep across full analog-to-clean range (skip if feedback op is muted)
    if p.operators[alg.feedback_src - 1].output_level > 0:
        orig_fb = p.feedback
        best_fb = orig_fb
        fb_grid = (0, 2, 4, 5, 6, 7) if deep else (0, 3, 5, 6, 7)
        for fb in fb_grid:
            if fb == orig_fb:
                continue
            p.feedback = fb
            loss = evaluator.eval_fast(p)
            if loss < best_loss:
                best_loss = loss
                best_fb = fb
        p.feedback = best_fb

    # 2. Active modulator (plus top secondary non-sub carrier) ratio sweep
    cand_ratios: list[tuple[int, int]] = (
        [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (9, 0), (14, 0)]
        if deep
        else [(1, 0), (2, 0), (3, 0), (4, 0), (7, 0), (14, 0)]
    )
    has_sub_carrier = any(
        p.operators[c - 1].output_level >= 40 and p.operators[c - 1].freq_coarse == 0 for c in alg.carriers
    )
    if target.sub_octave_amp > 0.12 and not has_sub_carrier:
        cand_ratios.insert(0, (0, 0))
    if target.inharmonic_ratios:
        for r_val, _ in target.inharmonic_ratios[: (4 if deep else 2)]:
            cf = DX7Operator.coarse_fine_from_ratio(r_val)
            if cf not in cand_ratios:
                cand_ratios.append(cf)
    else:
        for cf in ((1, 41), (3, 50)):
            if cf not in cand_ratios:
                cand_ratios.append(cf)

    # Prioritize active modulators first, plus top secondary carrier (never sweeping a locked 0.5x sub or main 1x body)
    active_mods = [i for i in range(6) if (i + 1) not in carriers and p.operators[i].output_level >= 25]
    active_mods.sort(key=lambda i: p.operators[i].output_level, reverse=True)
    sweep_ops = active_mods[:max_ops]
    sec_carriers = [
        c - 1
        for c in alg.carriers[1:]
        if p.operators[c - 1].output_level >= 40
        and p.operators[c - 1].freq_coarse != 0
        and not (has_sub_carrier and p.operators[c - 1].freq_coarse == 1)
    ]
    if sec_carriers and len(sweep_ops) < max_ops + 1:
        sweep_ops.append(sec_carriers[0])
    if not sweep_ops:
        sweep_ops = [i for i in range(1, 5) if p.operators[i].output_level >= 25][:2]

    for op_i in sweep_ops:
        op = p.operators[op_i]
        orig_cf = (op.freq_coarse, op.freq_fine)
        best_cf = orig_cf
        for cf in cand_ratios:
            if cf == orig_cf:
                continue
            if cf == (0, 0) and (op_i + 1) not in carriers:
                continue
            op.freq_coarse, op.freq_fine = cf
            loss = evaluator.eval_fast(p)
            if loss < best_loss:
                best_loss = loss
                best_cf = cf
        op.freq_coarse, op.freq_fine = best_cf

        # In Studio Master mode, micro-tune freq_fine around non-integer inharmonic locks
        if deep and best_cf[1] > 0:
            base_f = best_cf[1]
            best_f = base_f
            for delta in (-4, -2, 2, 4):
                nf = max(0, min(99, base_f + delta))
                if nf == base_f:
                    continue
                op.freq_fine = nf
                loss = evaluator.eval_fast(p)
                if loss < best_loss - 1e-4:
                    best_loss = loss
                    best_f = nf
            op.freq_fine = best_f

    return p, best_loss


_BANK_INDEX_CACHE: list[tuple[DX7Patch, np.ndarray, np.ndarray]] | None = None


def _get_bank_index() -> list[tuple[DX7Patch, np.ndarray, np.ndarray]]:
    """Lazy-cache compact acoustic descriptors of the 32 canonical bank archetypes for <0.5 ms pre-filtering."""
    global _BANK_INDEX_CACHE
    if _BANK_INDEX_CACHE is not None:
        return _BANK_INDEX_CACHE
    idx: list[tuple[DX7Patch, np.ndarray, np.ndarray]] = []
    for bp in canonical_archetype_bank():
        y = render_patch(bp, f0_hz=261.625565, duration_s=0.62, note_off_s=0.48, sample_rate=16000, normalize_peak=True)
        ana = analyze_target(y, sample_rate=16000)
        idx.append((bp, ana.mfcc_mean / (float(np.linalg.norm(ana.mfcc_mean)) + 1e-8), ana.rms_env))
    _BANK_INDEX_CACHE = idx
    return idx


def _top_bank_seeds(target: TargetAnalysis, top_k: int = 6) -> list[DX7Patch]:
    """Select top_k nearest canonical bank patches in <0.5 ms without rendering all 32."""
    t_mfcc = target.mfcc_mean / (float(np.linalg.norm(target.mfcc_mean)) + 1e-8)
    t_env = np.interp(np.linspace(0.0, 1.0, 24), np.linspace(0.0, 1.0, target.rms_env.size), target.rms_env)
    scored: list[tuple[float, DX7Patch]] = []
    for bp, b_mfcc, b_env_raw in _get_bank_index():
        cos_d = 1.0 - float(np.dot(t_mfcc, b_mfcc))
        b_env = np.interp(np.linspace(0.0, 1.0, 24), np.linspace(0.0, 1.0, b_env_raw.size), b_env_raw)
        env_d = float(np.mean(np.abs(t_env - b_env)))
        scored.append((cos_d + 0.35 * env_d, bp))
    scored.sort(key=lambda pair: pair[0])
    chosen: list[DX7Patch] = []
    seen_algs: set[int] = set()
    for _, bp in scored:
        if bp.algorithm not in seen_algs or len(chosen) < 2:
            chosen.append(bp)
            seen_algs.add(bp.algorithm)
        if len(chosen) >= top_k:
            break
    for _, bp in scored:
        if len(chosen) >= top_k:
            break
        if bp not in chosen:
            chosen.append(bp)
    return chosen


def _extract_param_vector(patch: DX7Patch) -> tuple[list[int], list[tuple[str, int, int]]]:
    """Pack tunable DX7 parameters (OLs, active modulator & carrier EG rates/levels) into an int vector."""
    alg = get_algorithm(patch.algorithm)
    carriers = set(alg.carriers)
    vals: list[int] = []
    specs: list[tuple[str, int, int]] = []  # (kind, op_idx, sub_idx)

    # Protect clean 0.5x sub-carriers from waking up a muted modulator (avoids 1.5x/2.5x half-integer buzz)
    muted_sub_mods: set[int] = set()
    for src, dst in alg.modulators:
        if dst in carriers and patch.operators[dst - 1].freq_coarse == 0 and patch.operators[src - 1].output_level == 0:
            muted_sub_mods.add(src - 1)

    for i in range(6):
        if i in muted_sub_mods:
            continue
        if (i + 1) in carriers or patch.operators[i].output_level > 0:
            vals.append(patch.operators[i].output_level)
            specs.append(("ol", i, 0))

    # Active modulators' EG decay rates & sustain levels (controls spectral evolution)
    for i in range(6):
        if (i + 1) not in carriers and patch.operators[i].output_level >= 20:
            op = patch.operators[i]
            vals.extend([op.eg_rates[1], op.eg_rates[2], op.eg_levels[1], op.eg_levels[2]])
            specs.extend([("rate", i, 1), ("rate", i, 2), ("level", i, 1), ("level", i, 2)])

    # Shared carrier EG adjustments (including release rate R4)
    first_c = next((c - 1 for c in alg.carriers if patch.operators[c - 1].output_level > 0), alg.carriers[0] - 1)
    cop = patch.operators[first_c]
    vals.extend([cop.eg_rates[0], cop.eg_rates[1], cop.eg_rates[2], cop.eg_rates[3], cop.eg_levels[1], cop.eg_levels[2]])
    specs.extend(
        [
            ("c_rate", -1, 0),
            ("c_rate", -1, 1),
            ("c_rate", -1, 2),
            ("c_rate", -1, 3),
            ("c_level", -1, 1),
            ("c_level", -1, 2),
        ]
    )

    return vals, specs


def _set_param_inplace(p: DX7Patch, carriers: list[int], spec: tuple[str, int, int], val: int) -> None:
    iv = 0 if val < 0 else (99 if val > 99 else val)
    kind, op_i, sub_i = spec
    if kind == "ol":
        p.operators[op_i].output_level = iv
    elif kind == "rate":
        r = p.operators[op_i].eg_rates
        if sub_i == 0:
            p.operators[op_i].eg_rates = (iv, r[1], r[2], r[3])
        elif sub_i == 1:
            p.operators[op_i].eg_rates = (r[0], iv, r[2], r[3])
        elif sub_i == 2:
            p.operators[op_i].eg_rates = (r[0], r[1], iv, r[3])
        else:
            p.operators[op_i].eg_rates = (r[0], r[1], r[2], iv)
    elif kind == "level":
        lv = p.operators[op_i].eg_levels
        if sub_i == 0:
            p.operators[op_i].eg_levels = (iv, lv[1], lv[2], lv[3])
        elif sub_i == 1:
            p.operators[op_i].eg_levels = (lv[0], iv, lv[2], lv[3])
        elif sub_i == 2:
            p.operators[op_i].eg_levels = (lv[0], lv[1], iv, lv[3])
        else:
            p.operators[op_i].eg_levels = (lv[0], lv[1], lv[2], iv)
    elif kind == "c_rate":
        for ci in carriers:
            if p.operators[ci].output_level > 0:
                r = p.operators[ci].eg_rates
                if sub_i == 0:
                    p.operators[ci].eg_rates = (iv, r[1], r[2], r[3])
                elif sub_i == 1:
                    p.operators[ci].eg_rates = (r[0], iv, r[2], r[3])
                elif sub_i == 2:
                    p.operators[ci].eg_rates = (r[0], r[1], iv, r[3])
                else:
                    p.operators[ci].eg_rates = (r[0], r[1], r[2], iv)
    elif kind == "c_level":
        for ci in carriers:
            if p.operators[ci].output_level > 0:
                lv = p.operators[ci].eg_levels
                if sub_i == 1:
                    p.operators[ci].eg_levels = (lv[0], iv, lv[2], lv[3])
                else:
                    p.operators[ci].eg_levels = (lv[0], lv[1], iv, lv[3])


def _apply_param_vector(patch: DX7Patch, vals: list[int], specs: list[tuple[str, int, int]]) -> DX7Patch:
    p = _clone_patch(patch)
    carriers = [c - 1 for c in get_algorithm(p.algorithm).carriers]
    for v, spec in zip(vals, specs):
        _set_param_inplace(p, carriers, spec, int(round(v)))
    return p


def _hooke_jeeves_refine(
    patch: DX7Patch,
    best_loss: float,
    evaluator: _BudgetEvaluator,
    steps: tuple[int, ...] = (14, 7, 3),
    max_evals: int = 130,
    dominance_cutoff: float | None = None,
) -> tuple[DX7Patch, float]:
    """Multi-scale Hooke-Jeeves pattern search directly in exact DX7 integer space (zero-deepcopy in-place)."""
    vals, specs = _extract_param_vector(patch)
    base_vals = list(vals)
    base_loss = best_loss
    start_evals = evaluator.n_evals
    work = _clone_patch(patch)
    carriers = [c - 1 for c in get_algorithm(work.algorithm).carriers]
    seen: dict[tuple[int, ...], float] = {tuple(base_vals): base_loss}

    def _eval_vec(vec: list[int]) -> float:
        key = tuple(vec)
        cached = seen.get(key)
        if cached is not None:
            return cached
        l_val = evaluator.eval_fast(work)
        seen[key] = l_val
        return l_val

    for step in steps:
        if evaluator.n_evals - start_evals >= max_evals:
            break
        if dominance_cutoff is not None and step <= 4 and base_loss > dominance_cutoff:
            break
        improved_round = True
        round_count = 0
        while improved_round and round_count < 2:
            improved_round = False
            round_count += 1
            trial = list(base_vals)
            trial_loss = base_loss

            for d in range(len(trial)):
                if evaluator.n_evals - start_evals >= max_evals:
                    break
                spec = specs[d]
                orig = trial[d]
                best_d = orig
                if orig + step <= 99:
                    trial[d] = orig + step
                    _set_param_inplace(work, carriers, spec, orig + step)
                    cand_loss = _eval_vec(trial)
                    if cand_loss < trial_loss - 1e-4:
                        trial_loss = cand_loss
                        best_d = orig + step
                if best_d == orig and orig - step >= 0:
                    trial[d] = orig - step
                    _set_param_inplace(work, carriers, spec, orig - step)
                    cand_loss = _eval_vec(trial)
                    if cand_loss < trial_loss - 1e-4:
                        trial_loss = cand_loss
                        best_d = orig - step
                trial[d] = best_d
                _set_param_inplace(work, carriers, spec, best_d)

            if trial_loss < base_loss - 1e-4:
                improved_round = True
                pattern = [max(0, min(99, 2 * t - b)) for t, b in zip(trial, base_vals)]
                if pattern != trial and (evaluator.n_evals - start_evals) < max_evals:
                    for d, pv in enumerate(pattern):
                        if pv != trial[d]:
                            _set_param_inplace(work, carriers, specs[d], pv)
                    pat_loss = _eval_vec(pattern)
                    if pat_loss < trial_loss - 1e-4:
                        base_vals = pattern
                        base_loss = pat_loss
                        continue
                    for d, tv in enumerate(trial):
                        if tv != pattern[d]:
                            _set_param_inplace(work, carriers, specs[d], tv)
                base_vals = trial
                base_loss = trial_loss

    return work, base_loss


def calibrate_expressive_patch(patch: DX7Patch, target: TargetAnalysis, midi_note: float) -> DX7Patch:
    """Assign authentic DX7 velocity sensitivity, KLS anti-aliasing rolloff, and KRS playability.

    Anchors kbd_break_point at midi_note and compensates KRS at midi_note so single-note accuracy
    at (midi_note, vel=1.0) is preserved while multi-octave chords and velocity dynamics come alive.
    """
    p = _clone_patch(patch)
    alg = get_algorithm(p.algorithm)
    carriers = set(alg.carriers)
    bp = max(0, min(99, int(round(midi_note - 21.0))))
    is_decaying = target.decay_ratio < 0.72 and target.attack_time_s < 0.06
    krs_val = 3 if (is_decaying and target.decay_ratio < 0.35) else (2 if is_decaying else 0)
    krs_boost = keyboard_rate_scaling_offset(krs_val, midi_note) if krs_val > 0 else 0

    for idx in range(6):
        op = p.operators[idx]
        if op.output_level <= 0:
            continue
        is_carrier = (idx + 1) in carriers
        op.kbd_break_point = bp
        if is_carrier:
            op.key_vel_sens = 1 if op.freq_coarse == 0 else 2
            op.kbd_right_depth = 8
            op.kbd_right_curve = 0  # -LIN gentle treble balance
            op.kbd_left_depth = 0
            op.kbd_left_curve = 0
        else:
            # Modulators drive brightness bloom: transient modulators respond hardest to velocity
            if op.eg_levels[2] <= 22:
                op.key_vel_sens = 6
            elif op.output_level >= 58 or target.brightness_decay < 0.85:
                op.key_vel_sens = 5
            else:
                op.key_vel_sens = 4
            # Roll off modulator index smoothly above breakpoint to prevent upper-octave FM harshness
            op.kbd_right_depth = 34 if (op.freq_ratio >= 3.0 or op.output_level >= 74) else 22
            op.kbd_right_curve = 1  # -EXP
            op.kbd_left_depth = 14 if midi_note >= 54.0 else 0
            op.kbd_left_curve = 0  # -LIN

        # Apply KRS on decaying/percussive voices with exact rate compensation at the target pitch
        if krs_val > 0 and krs_boost > 0:
            r1, r2, r3, r4 = op.eg_rates
            if r2 >= krs_boost + 10 and r3 >= krs_boost + 10 and r4 >= krs_boost + 10:
                op.kbd_rate_scaling = krs_val
                nr1 = r1 if r1 >= 95 else max(0, r1 - krs_boost)
                op.eg_rates = (nr1, r2 - krs_boost, r3 - krs_boost, r4 - krs_boost)

    return p.clamped()


def _full_res_master_polish(
    patch: DX7Patch,
    best_loss: float,
    evaluator: _BudgetEvaluator,
    target: TargetAnalysis,
    max_evals: int = 56,
) -> tuple[DX7Patch, float]:
    """Direct 16 kHz dual-res STFT coordinate polish for 4-8 kHz air, detune, and Pitch-EG transients."""
    p = _clone_patch(patch)
    alg = get_algorithm(p.algorithm)
    carriers = set(alg.carriers)
    start_e = evaluator.n_evals

    # 1. Feedback sweep across 0, 2, 4, 5, 6, 7 on 16 kHz dual-res objective
    orig_fb = p.feedback
    best_fb = orig_fb
    for fb in (0, 2, 4, 5, 6, 7):
        if fb == orig_fb or evaluator.n_evals - start_e >= max_evals:
            continue
        p.feedback = fb
        l_val = evaluator.eval_full_loss(p)
        if l_val < best_loss - 1e-4:
            best_loss = l_val
            best_fb = fb
    p.feedback = best_fb

    # 2. Multi-carrier detune polish on active secondary carriers
    for c_idx in alg.carriers[1:]:
        ci = c_idx - 1
        if p.operators[ci].output_level < 45 or evaluator.n_evals - start_e >= max_evals:
            continue
        orig_det = p.operators[ci].detune
        best_det = orig_det
        for det in (3, 5, 7, 9, 11):
            if det == orig_det or evaluator.n_evals - start_e >= max_evals:
                continue
            p.operators[ci].detune = det
            l_val = evaluator.eval_full_loss(p)
            if l_val < best_loss - 1e-4:
                best_loss = l_val
                best_det = det
        p.operators[ci].detune = best_det

    # 3. Direct 16 kHz OL polish (captures 4-8 kHz treble invisible at 8 kHz)
    active_ops = [i for i in range(6) if (i + 1) in carriers or p.operators[i].output_level > 0]
    moved_ops: set[int] = set()
    for step in (4, 2, 1):
        for op_i in active_ops:
            if evaluator.n_evals - start_e >= max_evals:
                break
            if step == 1 and op_i not in moved_ops:
                continue
            orig_ol = p.operators[op_i].output_level
            best_ol = orig_ol
            for delta in (step, -step):
                nv = orig_ol + delta
                if not (0 <= nv <= 99) or evaluator.n_evals - start_e >= max_evals:
                    continue
                p.operators[op_i].output_level = nv
                l_val = evaluator.eval_full_loss(p)
                if l_val < best_loss - 2e-4:
                    best_loss = l_val
                    best_ol = nv
                    moved_ops.add(op_i)
                    break
            p.operators[op_i].output_level = best_ol

    # 3b. Direct 16 kHz modulator decay/sustain (R2, L2, L3) polish on top 2 active modulators
    top_mods = [i for i in range(6) if (i + 1) not in carriers and p.operators[i].output_level >= 35]
    top_mods.sort(key=lambda i: p.operators[i].output_level, reverse=True)
    for op_i in top_mods[:2]:
        op = p.operators[op_i]
        for step in (10, 4):
            if evaluator.n_evals - start_e >= max_evals:
                break
            # R2 decay rate
            orig_r2 = op.eg_rates[1]
            best_r2 = orig_r2
            for delta in (step, -step):
                nv = orig_r2 + delta
                if not (0 <= nv <= 99) or evaluator.n_evals - start_e >= max_evals:
                    continue
                r = op.eg_rates
                op.eg_rates = (r[0], nv, r[2], r[3])
                l_val = evaluator.eval_full_loss(p)
                if l_val < best_loss - 2e-4:
                    best_loss = l_val
                    best_r2 = nv
                    break
            r = op.eg_rates
            op.eg_rates = (r[0], best_r2, r[2], r[3])
            # L3 sustain level
            orig_l3 = op.eg_levels[2]
            best_l3 = orig_l3
            for delta in (step, -step):
                nv = orig_l3 + delta
                if not (0 <= nv <= 99) or evaluator.n_evals - start_e >= max_evals:
                    continue
                lv = op.eg_levels
                op.eg_levels = (lv[0], lv[1], nv, lv[3])
                l_val = evaluator.eval_full_loss(p)
                if l_val < best_loss - 2e-4:
                    best_loss = l_val
                    best_l3 = nv
                    break
            lv = op.eg_levels
            op.eg_levels = (lv[0], lv[1], best_l3, lv[3])

    # 3c. Direct 16 kHz shared carrier EG (R1, R2, L2, L3) polish (captures breath/attack & sustain body)
    c_ops = [c - 1 for c in alg.carriers if p.operators[c - 1].output_level > 0]
    if c_ops and evaluator.n_evals - start_e + 8 <= max_evals:
        first_c = p.operators[c_ops[0]]
        for kind, sub_i, step in (("r", 0, 8), ("r", 1, 8), ("l", 1, 8), ("l", 2, 8)):
            if evaluator.n_evals - start_e >= max_evals:
                break
            orig_v = first_c.eg_rates[sub_i] if kind == "r" else first_c.eg_levels[sub_i]
            best_v = orig_v
            for delta in (step, -step):
                nv = orig_v + delta
                if not (0 <= nv <= 99) or evaluator.n_evals - start_e >= max_evals:
                    continue
                for ci in c_ops:
                    if kind == "r":
                        r = p.operators[ci].eg_rates
                        p.operators[ci].eg_rates = (
                            nv if sub_i == 0 else r[0],
                            nv if sub_i == 1 else r[1],
                            r[2],
                            r[3],
                        )
                    else:
                        lv = p.operators[ci].eg_levels
                        p.operators[ci].eg_levels = (
                            lv[0],
                            nv if sub_i == 1 else lv[1],
                            nv if sub_i == 2 else lv[2],
                            lv[3],
                        )
                l_val = evaluator.eval_full_loss(p)
                if l_val < best_loss - 2e-4:
                    best_loss = l_val
                    best_v = nv
                    break
            for ci in c_ops:
                if kind == "r":
                    r = p.operators[ci].eg_rates
                    p.operators[ci].eg_rates = (
                        best_v if sub_i == 0 else r[0],
                        best_v if sub_i == 1 else r[1],
                        r[2],
                        r[3],
                    )
                else:
                    lv = p.operators[ci].eg_levels
                    p.operators[ci].eg_levels = (
                        lv[0],
                        best_v if sub_i == 1 else lv[1],
                        best_v if sub_i == 2 else lv[2],
                        lv[3],
                    )

    # 4. Pitch-EG attack transient polish for percussive/plucked/brass onsets
    if target.attack_time_s < 0.09 and evaluator.n_evals - start_e + 4 <= max_evals:
        orig_pl = p.pitch_eg_levels
        orig_pr = p.pitch_eg_rates
        best_pl = orig_pl
        best_pr = orig_pr
        orig_pl1 = orig_pl[0]
        peg_cands = [53, 56, 47] if orig_pl1 == 50 else [50, max(0, orig_pl1 - 3), min(99, orig_pl1 + 3)]
        for pl1 in peg_cands:
            if pl1 == orig_pl1 or evaluator.n_evals - start_e >= max_evals:
                continue
            cand_pl = (pl1, 50, 50, 50)
            cand_pr = (99, 88 if pl1 != 50 else 99, 72, 80)
            p.pitch_eg_levels = cand_pl
            p.pitch_eg_rates = cand_pr
            l_val = evaluator.eval_full_loss(p)
            if l_val < best_loss - 0.004:
                best_loss = l_val
                best_pl = cand_pl
                best_pr = cand_pr
        p.pitch_eg_levels = best_pl
        p.pitch_eg_rates = best_pr

    return p, best_loss


def fit_patch(
    audio: np.ndarray,
    sample_rate: int = 16000,
    use_bank: bool = True,
    patch_name: str = "SYNTHMATCH",
    fast_mode: bool = False,
    mode: str | None = None,
    expressive: bool = True,
) -> FitResult:
    """Invert a mono audio clip into an editable Yamaha DX7 6-operator FM patch on CPU.

    mode:
      - "fast": ~18-30 ms rapid preview
      - "standard" (default): ~25-45 ms instant high-accuracy live solve
      - "master": ~75-120 ms Studio Master deep topology + Alternating BCD + 16 kHz dual-STFT polish
    """
    t0 = time.perf_counter()
    eff_mode = mode if mode is not None else ("fast" if fast_mode else "standard")
    if eff_mode not in ("fast", "standard", "master"):
        raise ValueError(f"Unsupported solve mode '{eff_mode}'; expected 'fast', 'standard', or 'master'")
    is_fast = eff_mode == "fast"
    is_master = eff_mode == "master"

    target = analyze_target(audio, sample_rate=sample_rate)
    evaluator = _BudgetEvaluator(target)

    # Stage 1 & 2: 12 physics-guided analytic seeds + pre-filtered envelope-adapted bank seeds
    analytic_seeds = _build_analytic_seeds(target)
    candidates: list[DX7Patch] = analytic_seeds[:10] if is_fast else analytic_seeds
    if use_bank:
        c_rates, c_levels = fit_carrier_eg(target)
        p_rates, p_levels = fit_pitch_eg(target)
        bank_k = 5 if is_fast else (10 if is_master else 6)
        for bp in _top_bank_seeds(target, top_k=bank_k):
            candidates.append(_adapt_bank_patch_envelope(bp, c_rates, c_levels, p_rates, p_levels))

    scored: list[tuple[float, DX7Patch]] = []
    alg_best: dict[int, float] = {}
    for cand in candidates:
        loss = evaluator.eval_fast(cand)
        scored.append((loss, cand))
        if cand.algorithm not in alg_best or loss < alg_best[cand.algorithm]:
            alg_best[cand.algorithm] = loss

    scored.sort(key=lambda pair: pair[0])

    # Keep top 2 (fast), 3 (standard), or 5 (master) distinct topologies
    top_k_algs = 2 if is_fast else (5 if is_master else 3)
    top_seeds: list[tuple[float, DX7Patch]] = []
    seen_algs: set[int] = set()
    for loss, cand in scored:
        if cand.algorithm not in seen_algs or len(top_seeds) < 2:
            top_seeds.append((loss, cand))
            seen_algs.add(cand.algorithm)
        if len(top_seeds) >= top_k_algs:
            break

    # Stage 3A: Clean pre-OL discrete ratio & feedback sweep across top topologies
    swept: list[tuple[float, DX7Patch]] = []
    for loss, seed in top_seeds:
        p_sw, l_sw = _ratio_sweep(
            seed, loss, evaluator, target, max_ops=3 if is_master else 2, deep=False
        )
        swept.append((l_sw, p_sw))
    swept.sort(key=lambda pair: pair[0])

    # Stage 3B: Multi-scale Hooke-Jeeves pattern search across top topologies
    refined: list[tuple[float, DX7Patch]] = []
    n_refine = 1 if is_fast else (4 if is_master else 2)
    for rank, (loss, seed) in enumerate(swept[:n_refine]):
        if is_fast:
            steps: tuple[int, ...] = (16, 8, 4)
            budget = 72
        elif is_master:
            steps = (16, 8, 4, 2, 1) if rank == 0 else (16, 8, 4, 2)
            budget = 190 if rank == 0 else (130 if rank == 1 else 110)
        else:
            steps = (16, 8, 4, 2) if rank == 0 else (14, 7, 3)
            budget = 130 if rank == 0 else 72
        p_ref, l_ref = _hooke_jeeves_refine(seed, loss, evaluator, steps=steps, max_evals=budget)
        refined.append((l_ref, p_ref))
        if p_ref.algorithm not in alg_best or l_ref < alg_best[p_ref.algorithm]:
            alg_best[p_ref.algorithm] = l_ref

    refined.sort(key=lambda pair: pair[0])

    # Stage 3C (Master): Alternating Block Coordinate Descent — deep ratio & micro-fine sweep
    # AFTER OLs & EGs have converged, followed by targeted OL/EG re-fit when ratios improve!
    if is_master:
        bcd_refined: list[tuple[float, DX7Patch]] = []
        for rank, (l_cur, p_cur) in enumerate(refined):
            if rank < 2:
                p_sw2, l_sw2 = _ratio_sweep(p_cur, l_cur, evaluator, target, max_ops=4, deep=True)
                if l_sw2 < l_cur - 1e-4:
                    p_ref2, l_ref2 = _hooke_jeeves_refine(
                        p_sw2, l_sw2, evaluator, steps=(8, 4, 2, 1), max_evals=96
                    )
                    bcd_refined.append((l_ref2, p_ref2))
                    if p_ref2.algorithm not in alg_best or l_ref2 < alg_best[p_ref2.algorithm]:
                        alg_best[p_ref2.algorithm] = l_ref2
                    continue
            bcd_refined.append((l_cur, p_cur))
        refined = sorted(bcd_refined, key=lambda pair: pair[0])

    # Stage 4: Full-duration 16 kHz scoring + fine polish on winner (fast loss-only during search, full metrics once at end)
    best_patch = _clone_patch(refined[0][1])
    best_full_loss = evaluator.eval_full_loss(best_patch)
    for alt_idx in range(1, min(len(refined), 4 if is_master else 2)):
        alt_loss = evaluator.eval_full_loss(refined[alt_idx][1])
        if alt_loss < best_full_loss:
            best_patch = _clone_patch(refined[alt_idx][1])
            best_full_loss = alt_loss

    if is_master:
        best_patch, best_full_loss = _full_res_master_polish(
            best_patch, best_full_loss, evaluator, target, max_evals=96
        )
    else:
        orig_fb = best_patch.feedback
        best_fb = orig_fb
        for fb in (max(0, orig_fb - 1), min(7, orig_fb + 1)):
            if fb == orig_fb:
                continue
            best_patch.feedback = fb
            l_val = evaluator.eval_full_loss(best_patch)
            if l_val < best_full_loss - 1e-4:
                best_full_loss = l_val
                best_fb = fb
        best_patch.feedback = best_fb

        alg = get_algorithm(best_patch.algorithm)
        if len(alg.carriers) >= 2:
            sec_c = alg.carriers[1] - 1
            if best_patch.operators[sec_c].output_level >= 50:
                orig_det = best_patch.operators[sec_c].detune
                best_det = orig_det
                for det in (4, 7, 10):
                    if det == orig_det:
                        continue
                    best_patch.operators[sec_c].detune = det
                    l_val = evaluator.eval_full_loss(best_patch)
                    if l_val < best_full_loss - 1e-4:
                        best_full_loss = l_val
                        best_det = det
                best_patch.operators[sec_c].detune = best_det

    midi_float = hz_to_midi(target.f0_hz)
    midi_note = int(round(midi_float))
    cents = (midi_float - midi_note) * 100.0

    if expressive:
        best_patch = calibrate_expressive_patch(best_patch, target, midi_float)

    best_patch.name = patch_name
    best_patch = best_patch.clamped()
    # Final honest 16 kHz metrics + rendered audio (exactly once)
    best_metrics, best_audio = evaluator.eval_full(best_patch)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return FitResult(
        patch=best_patch,
        f0_hz=target.f0_hz,
        midi_note=midi_note,
        cents_offset=cents,
        duration_s=target.duration_s,
        note_off_s=target.note_off_s,
        sample_rate=target.sample_rate,
        metrics=best_metrics,
        rendered_audio=best_audio,
        solve_time_ms=elapsed_ms,
        n_evals=evaluator.n_evals,
        algorithm_scores=alg_best,
        mode=eff_mode,
    )


def fit_expressive_patch(
    layers: list[ExpressiveLayer],
    mode: str = "standard",
    patch_name: str = "SYNTHMATCH",
    use_bank: bool = True,
) -> ExpressiveFitResult:
    """Fit a single expressive DX7 patch jointly across multiple velocity and/or pitch recordings.

    Optimizes per-operator key_vel_sens (0..7) across soft/hard velocity layers and
    kbd_left_depth/kbd_right_depth/kbd_left_curve/kbd_right_curve/kbd_rate_scaling across octaves.
    """
    if not layers:
        raise ValueError("fit_expressive_patch requires at least one ExpressiveLayer")
    t0 = time.perf_counter()

    # Pre-analyze each layer cleanly (using onset-trimmed pre-normalization RMS so silence padding never skews dB)
    analyzed: list[tuple[ExpressiveLayer, TargetAnalysis, float, float]] = []
    for lay in layers:
        raw = np.asarray(lay.audio, dtype=np.float64).ravel()
        ana = analyze_target(raw, sample_rate=lay.sample_rate)
        midi_val = float(lay.midi_note) if lay.midi_note is not None else hz_to_midi(ana.f0_hz)
        analyzed.append((lay, ana, midi_val, ana.raw_trimmed_rms))

    # Pick loudest (highest-velocity) mid-register layer as base anchor
    mid_midi = float(np.median([m for _, _, m, _ in analyzed]))
    anchor_idx = max(
        range(len(analyzed)),
        key=lambda i: (analyzed[i][0].velocity, -abs(analyzed[i][2] - mid_midi)),
    )
    anchor_lay, anchor_ana, anchor_midi, anchor_raw_rms = analyzed[anchor_idx]

    anchor_res = fit_patch(
        anchor_lay.audio,
        sample_rate=anchor_lay.sample_rate,
        use_bank=use_bank,
        patch_name=patch_name,
        mode=mode,
        expressive=True,
    )
    patch = _clone_patch(anchor_res.patch)
    alg = get_algorithm(patch.algorithm)
    carriers = set(alg.carriers)
    n_evals = anchor_res.n_evals

    # Build cached 16 kHz FastDX7Engine + FullLossTarget per layer (124 us/eval in C99 -> exact 0-8 kHz fidelity!)
    full_layers: list[tuple[FullLossTarget, FastDX7Engine, float]] = []
    for lay, ana, midi_v, raw_rms in analyzed:
        flt = build_full_loss_target(ana)
        f0_full = midi_to_hz(midi_v) if lay.midi_note is not None else ana.f0_hz
        eng = FastDX7Engine(
            f0_hz=f0_full,
            duration_s=ana.duration_s,
            note_off_s=ana.note_off_s,
            sample_rate=ana.sample_rate,
            velocity=lay.velocity,
            max_branch_cache=6,
        )
        tgt_db = 20.0 * math.log10((raw_rms + 1e-8) / (anchor_raw_rms + 1e-8))
        full_layers.append((flt, eng, tgt_db))

    def _anchor_rms(p: DX7Patch) -> float:
        ya = full_layers[anchor_idx][1].render(p, normalize_peak=False, copy_out=False)
        return math.sqrt(float(np.dot(ya, ya)) / float(ya.size) + 1e-12)

    def _eval_layers_fast(p: DX7Patch, indices: list[int], cached_anchor_rms: float | None = None) -> float:
        nonlocal n_evals
        ref_rms_syn = _anchor_rms(p) if cached_anchor_rms is None else cached_anchor_rms
        total = 0.0
        for idx in indices:
            flt, eng, target_db = full_layers[idx]
            n_evals += 1
            y = eng.render(p, normalize_peak=False, copy_out=False)
            syn_rms = math.sqrt(float(np.dot(y, y)) / float(y.size) + 1e-12)
            syn_db = 20.0 * math.log10((syn_rms + 1e-8) / (ref_rms_syn + 1e-8))
            lvl_err_db = abs(syn_db - target_db)
            total += compute_full_loss_fast(flt, y) + 0.08 * lvl_err_db
        return total / max(1, len(indices))

    active_ops = [i for i in range(6) if patch.operators[i].output_level > 0]
    vel_indices = [i for i in range(len(analyzed)) if abs(analyzed[i][0].velocity - anchor_lay.velocity) > 0.08]
    pitch_indices = [i for i in range(len(analyzed)) if abs(analyzed[i][2] - anchor_midi) >= 3.0]
    anchor_vel_fixed = anchor_lay.velocity >= 1.0 - 1e-6

    # 1. Fit per-operator key_vel_sens (0..7) directly against multi-velocity recordings
    if vel_indices:
        a_rms = _anchor_rms(patch) if anchor_vel_fixed else None
        v_eval_set = vel_indices if anchor_vel_fixed else ([anchor_idx] + vel_indices)
        best_v_loss = _eval_layers_fast(patch, v_eval_set, a_rms)
        ordered_ops = [i for i in active_ops if (i + 1) not in carriers] + [i for i in active_ops if (i + 1) in carriers]
        for _ in range(2):
            improved = False
            for op_i in ordered_ops:
                orig_k = patch.operators[op_i].key_vel_sens
                best_k = orig_k
                for kvs in range(0, 8):
                    if kvs == orig_k:
                        continue
                    patch.operators[op_i].key_vel_sens = kvs
                    l_val = _eval_layers_fast(patch, v_eval_set, a_rms)
                    if l_val < best_v_loss - 1e-4:
                        best_v_loss = l_val
                        best_k = kvs
                        improved = True
                patch.operators[op_i].key_vel_sens = best_k
            if not improved:
                break

    # 2. Fit Keyboard Level Scaling (left/right depths & curves) + Keyboard Rate Scaling across octaves
    if pitch_indices:
        bp = max(0, min(99, int(round(anchor_midi - 21.0))))
        for op_i in active_ops:
            patch.operators[op_i].kbd_break_point = bp
        hi_indices = [i for i in pitch_indices if analyzed[i][2] > anchor_midi + 2.5]
        lo_indices = [i for i in pitch_indices if analyzed[i][2] < anchor_midi - 2.5]
        bp_exact = abs(anchor_midi - (bp + 21.0)) < 1e-6
        a_rms_p = _anchor_rms(patch) if bp_exact else None

        if hi_indices:
            hi_set = hi_indices if bp_exact else ([anchor_idx] + hi_indices)
            best_hi = _eval_layers_fast(patch, hi_set, a_rms_p)
            for op_i in active_ops:
                op = patch.operators[op_i]
                best_rc = (op.kbd_right_depth, op.kbd_right_curve)
                for curve in (0, 1, 3):
                    for depth in (0, 14, 28, 44, 62, 82):
                        if depth == 0 and curve != 0:
                            continue
                        op.kbd_right_depth, op.kbd_right_curve = depth, curve
                        l_val = _eval_layers_fast(patch, hi_set, a_rms_p)
                        if l_val < best_hi - 1e-4:
                            best_hi = l_val
                            best_rc = (depth, curve)
                op.kbd_right_depth, op.kbd_right_curve = best_rc

        if lo_indices:
            lo_set = lo_indices if bp_exact else ([anchor_idx] + lo_indices)
            best_lo = _eval_layers_fast(patch, lo_set, a_rms_p)
            for op_i in active_ops:
                op = patch.operators[op_i]
                best_lc = (op.kbd_left_depth, op.kbd_left_curve)
                for curve in (0, 1, 3):
                    for depth in (0, 14, 28, 44, 62, 82):
                        if depth == 0 and curve != 0:
                            continue
                        op.kbd_left_depth, op.kbd_left_curve = depth, curve
                        l_val = _eval_layers_fast(patch, lo_set, a_rms_p)
                        if l_val < best_lo - 1e-4:
                            best_lo = l_val
                            best_lc = (depth, curve)
                op.kbd_left_depth, op.kbd_left_curve = best_lc

        # Optimize shared KRS across active operators with exact anchor rate preservation
        eval_set = [anchor_idx] + pitch_indices
        best_p_loss = _eval_layers_fast(patch, eval_set, None)
        orig_rates = [op.eg_rates for op in patch.operators]
        orig_krs = [op.kbd_rate_scaling for op in patch.operators]
        best_krs_state = (orig_rates, orig_krs)
        for krs_cand in (0, 1, 2, 3, 4, 5):
            cand_p = _clone_patch(patch)
            for op_i in active_ops:
                op = cand_p.operators[op_i]
                old_boost = keyboard_rate_scaling_offset(orig_krs[op_i], anchor_midi)
                new_boost = keyboard_rate_scaling_offset(krs_cand, anchor_midi)
                delta_b = new_boost - old_boost
                r1, r2, r3, r4 = orig_rates[op_i]
                op.kbd_rate_scaling = krs_cand
                op.eg_rates = (
                    r1 if r1 >= 95 else max(0, min(99, r1 - delta_b)),
                    max(0, min(99, r2 - delta_b)),
                    max(0, min(99, r3 - delta_b)),
                    max(0, min(99, r4 - delta_b)),
                )
            l_val = _eval_layers_fast(cand_p, eval_set, None)
            if l_val < best_p_loss - 1e-4:
                best_p_loss = l_val
                best_krs_state = ([op.eg_rates for op in cand_p.operators], [op.kbd_rate_scaling for op in cand_p.operators])
        for op_i in range(6):
            patch.operators[op_i].eg_rates = best_krs_state[0][op_i]
            patch.operators[op_i].kbd_rate_scaling = best_krs_state[1][op_i]

    patch.name = patch_name
    patch = patch.clamped()

    # Final honest 16 kHz metrics across all layers
    f0_a = midi_to_hz(anchor_midi) if anchor_lay.midi_note is not None else anchor_ana.f0_hz
    ya_full = render_patch(
        patch,
        f0_hz=f0_a,
        duration_s=anchor_ana.duration_s,
        note_off_s=anchor_ana.note_off_s,
        sample_rate=anchor_ana.sample_rate,
        velocity=anchor_lay.velocity,
        normalize_peak=False,
    )
    ref_rms_full = float(np.sqrt(np.mean(ya_full * ya_full) + 1e-12))
    all_rows: list[dict[str, float]] = []
    for idx, (lay, ana, midi_v, raw_rms) in enumerate(analyzed):
        n_evals += 1
        f0 = midi_to_hz(midi_v) if lay.midi_note is not None else ana.f0_hz
        y = (
            ya_full
            if idx == anchor_idx
            else render_patch(
                patch,
                f0_hz=f0,
                duration_s=ana.duration_s,
                note_off_s=ana.note_off_s,
                sample_rate=ana.sample_rate,
                velocity=lay.velocity,
                normalize_peak=False,
            )
        )
        syn_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
        target_db = 20.0 * math.log10((raw_rms + 1e-8) / (anchor_raw_rms + 1e-8))
        syn_db = 20.0 * math.log10((syn_rms + 1e-8) / (ref_rms_full + 1e-8))
        m = compute_audio_metrics(ana, y)
        m["level_err_db"] = abs(syn_db - target_db)
        m["velocity"] = float(lay.velocity)
        m["midi_note"] = float(midi_v)
        all_rows.append(m)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ExpressiveFitResult(
        patch=patch,
        anchor_result=anchor_res,
        layer_metrics=all_rows,
        mean_mr_stft=float(np.mean([r["mr_stft"] for r in all_rows])),
        mean_perceptual_mel_l1=float(np.mean([r["perceptual_mel_l1"] for r in all_rows])),
        mean_level_err_db=float(np.mean([r["level_err_db"] for r in all_rows])),
        solve_time_ms=elapsed_ms,
        n_evals=n_evals,
    )
