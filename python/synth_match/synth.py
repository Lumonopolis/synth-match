from __future__ import annotations

import math
import numpy as np

from .algorithms import get_algorithm, modulators_for_operator
from .patch import DX7Operator, DX7Patch

TWO_PI = 2.0 * math.pi
MAX_MOD_INDEX = 4.0 * math.pi  # Yamaha DX7 ±4π max phase modulation at OL=99


def midi_to_hz(midi_note: float) -> float:
    return float(440.0 * (2.0 ** ((midi_note - 69.0) / 12.0)))


def hz_to_midi(hz: float) -> float:
    return float(69.0 + 12.0 * math.log2(max(hz, 1e-6) / 440.0))


def output_level_to_gain(ol: float) -> float:
    """Yamaha DX7 logarithmic output level curve (0..99 -> 0.0..1.0, -6 dB per 8 steps)."""
    if ol <= 0.0:
        return 0.0
    if ol >= 99.0:
        return 1.0
    if ol >= 20.0:
        return float(2.0 ** ((ol - 99.0) / 8.0))
    base20 = 2.0 ** ((20.0 - 99.0) / 8.0)
    return float(base20 * ((ol / 20.0) ** 2))


def level_array_to_gain(levels: np.ndarray) -> np.ndarray:
    """Vectorized Yamaha DX7 log-level (0..99) to linear amplitude (0..1)."""
    out = np.zeros_like(levels, dtype=np.float64)
    high = levels >= 20.0
    low = (levels > 0.0) & (~high)
    if np.any(high):
        out[high] = np.power(2.0, (np.minimum(levels[high], 99.0) - 99.0) / 8.0)
    if np.any(low):
        base20 = 2.0 ** ((20.0 - 99.0) / 8.0)
        out[low] = base20 * np.square(levels[low] / 20.0)
    return out


def eg_rate_to_slope(rate: int, rising: bool) -> float:
    """DX7 EG slope in log-level units per second."""
    r = max(0, min(99, int(rate)))
    slope = 0.8 * (2.0 ** (r / 6.8))
    return slope * 3.0 if rising else slope


def render_dx7_envelope(
    rates: tuple[int, int, int, int],
    levels: tuple[int, int, int, int],
    n_samples: int,
    note_off_sample: int,
    sample_rate: int,
    control_step: int = 64,
    as_gain: bool = False,
) -> np.ndarray:
    """Render DX7 4-stage Rate/Level envelope in log-level space (0..99), or linear gain if as_gain=True."""
    r1, r2, r3, r4 = rates
    l1, l2, l3, l4 = (float(levels[0]), float(levels[1]), float(levels[2]), float(levels[3]))
    n_ctrl = (n_samples + control_step - 1) // control_step + 1
    dt = control_step / float(sample_rate)
    ctrl_off = max(1, note_off_sample // control_step)

    env_ctrl = np.empty(n_ctrl, dtype=np.float64)
    cur = l4
    stage = 0  # 0: ->l1, 1: ->l2, 2: ->l3, 3: sustain l3, 4: release ->l4

    for idx in range(n_ctrl):
        if idx >= ctrl_off and stage < 4:
            stage = 4
        env_ctrl[idx] = cur
        if stage == 0:
            target, rate = l1, r1
        elif stage == 1:
            target, rate = l2, r2
        elif stage == 2:
            target, rate = l3, r3
        elif stage == 3:
            continue
        else:
            target, rate = l4, r4

        diff = target - cur
        if abs(diff) <= 1e-6:
            cur = target
            if stage < 3:
                stage += 1
        else:
            step = eg_rate_to_slope(rate, rising=(diff > 0.0)) * dt
            if abs(diff) <= step:
                cur = target
                if stage < 3:
                    stage += 1
            else:
                cur += step if diff > 0.0 else -step

    if as_gain:
        env_ctrl = level_array_to_gain(env_ctrl)

    sample_pos = np.arange(n_samples, dtype=np.float64) / float(control_step)
    lo = np.floor(sample_pos).astype(np.int64)
    frac = sample_pos - lo
    return env_ctrl[lo] * (1.0 - frac) + env_ctrl[lo + 1] * frac


def feedback_to_radians(feedback: int) -> float:
    fb = max(0, min(7, int(feedback)))
    if fb == 0:
        return 0.0
    return float(1.85 * (2.0 ** ((fb - 7) * 0.78)))


def operator_frequency(op: DX7Operator, f0_hz: float) -> float:
    if op.osc_mode == 1:
        return op.fixed_hz
    detune_hz = (op.detune - 7) * 0.08 * (1.0 + f0_hz / 440.0)
    return max(0.5, f0_hz * op.freq_ratio + detune_hz)


def _render_self_feedback_op(
    phase: np.ndarray,
    amp: np.ndarray,
    fb_env: np.ndarray,
    fb_rad: float,
    ext_mod: np.ndarray | None,
) -> np.ndarray:
    """Authentic DX7 2-sample-averaged envelope-scaled self-feedback (identical in Python & TS)."""
    base = phase if ext_mod is None else (phase + ext_mod)
    s = np.sin(base)
    if fb_rad <= 0.0:
        return amp * s
    n_iter = 6 if fb_rad < 0.85 else 10
    alpha = 0.65 if fb_rad < 0.85 else 0.45
    prev1 = np.empty_like(s)
    prev2 = np.empty_like(s)
    for _ in range(n_iter):
        prev1[0] = 0.0
        prev1[1:] = s[:-1]
        prev2[0] = 0.0
        prev2[1] = 0.0
        prev2[2:] = s[:-2]
        fb_phase = fb_env * (0.5 * (prev1 + prev2))
        s = (1.0 - alpha) * s + alpha * np.sin(base + fb_phase)
    return amp * s


def keyboard_level_scaling_delta(op: DX7Operator, midi_note: float) -> float:
    """Authentic Yamaha DX7 Keyboard Level Scaling (KLS) offset in log-level units."""
    bp_midi = float(op.kbd_break_point) + 21.0  # 0=A-1 (MIDI 21), 39=C3 (MIDI 60)
    diff = float(midi_note) - bp_midi
    if diff < 0.0:
        depth = op.kbd_left_depth
        curve = op.kbd_left_curve
        dist = -diff
    elif diff > 0.0:
        depth = op.kbd_right_depth
        curve = op.kbd_right_curve
        dist = diff
    else:
        return 0.0
    if depth <= 0:
        return 0.0
    x = min(dist / 36.0, 1.5)
    if curve in (0, 3):
        mag = (depth / 99.0) * 32.0 * x
    else:
        exp_base = 2.0 ** (-2.5)
        mag = (depth / 99.0) * 32.0 * ((2.0 ** (2.5 * (x - 1.0))) - exp_base) / (1.0 - exp_base)
    return -mag if curve in (0, 1) else mag


def keyboard_rate_scaling_offset(kbd_rate_scaling: int, midi_note: float) -> int:
    """Yamaha DX7 Keyboard Rate Scaling (KRS 0..7): speeds up EG decay on higher notes."""
    krs = max(0, min(7, int(kbd_rate_scaling)))
    if krs == 0:
        return 0
    norm_key = max(0.0, min(1.0, (float(midi_note) - 21.0) / 84.0))
    return int(round(krs * 2.2 * norm_key))


def velocity_level_delta(key_vel_sens: int, velocity: float) -> float:
    """Yamaha DX7 logarithmic velocity attenuation in log-level units (0 at vel=1.0)."""
    kvs = max(0, min(7, int(key_vel_sens)))
    vel = max(0.05, min(1.0, float(velocity)))
    if kvs == 0 or vel >= 1.0 - 1e-9:
        return 0.0
    return -(kvs / 7.0) * 34.0 * (1.0 - vel)


def render_patch(
    patch: DX7Patch,
    f0_hz: float = 261.625565,
    duration_s: float = 1.0,
    note_off_s: float | None = None,
    sample_rate: int = 16000,
    velocity: float = 1.0,
    normalize_peak: bool = False,
) -> np.ndarray:
    """Render a 6-operator Yamaha DX7 patch to mono float64 waveform."""
    p = patch.clamped()
    alg = get_algorithm(p.algorithm)
    incoming = modulators_for_operator(alg)
    n_samples = max(64, int(round(duration_s * sample_rate)))
    if note_off_s is None:
        note_off_s = duration_s * 0.78
    note_off_sample = max(1, min(n_samples, int(round(note_off_s * sample_rate))))

    # Apply DX7 global transpose (24 = C3 = 0 semitones)
    transpose_semis = p.transpose - 24
    eff_f0 = f0_hz * (2.0 ** (transpose_semis / 12.0))
    midi_note = hz_to_midi(eff_f0)

    # Pitch EG multiplier
    if p.pitch_eg_levels != (50, 50, 50, 50):
        peg_lv = render_dx7_envelope(
            p.pitch_eg_rates, p.pitch_eg_levels, n_samples, note_off_sample, sample_rate
        )
        pitch_semis = (peg_lv - 50.0) * 0.48
        pitch_mult = np.power(2.0, pitch_semis / 12.0)
        cum_pitch = np.cumsum(pitch_mult) / float(sample_rate)
    else:
        cum_pitch = None
    t_lin = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    # Precompute operator phases and envelopes (1-indexed ops 1..6)
    carriers_set = set(alg.carriers)
    op_phase: dict[int, np.ndarray] = {}
    op_amp: dict[int, np.ndarray] = {}
    op_env_gain: dict[int, np.ndarray] = {}
    vel = max(0.05, min(1.0, float(velocity)))

    for op_idx in range(1, 7):
        op = p.operators[op_idx - 1]
        if op.output_level <= 0:
            op_amp[op_idx] = np.zeros(n_samples, dtype=np.float64)
            op_phase[op_idx] = np.zeros(n_samples, dtype=np.float64)
            op_env_gain[op_idx] = np.zeros(n_samples, dtype=np.float64)
            continue
        kls_delta = keyboard_level_scaling_delta(op, midi_note)
        vel_delta = velocity_level_delta(op.key_vel_sens, vel)
        eff_ol = max(0.0, min(99.0, float(op.output_level) + kls_delta + vel_delta))
        base_gain = output_level_to_gain(eff_ol)
        if base_gain <= 0.0:
            op_amp[op_idx] = np.zeros(n_samples, dtype=np.float64)
            op_phase[op_idx] = np.zeros(n_samples, dtype=np.float64)
            op_env_gain[op_idx] = np.zeros(n_samples, dtype=np.float64)
            continue
        freq = operator_frequency(op, eff_f0)
        if op.osc_mode == 0 and cum_pitch is not None:
            op_phase[op_idx] = TWO_PI * freq * cum_pitch
        else:
            op_phase[op_idx] = TWO_PI * freq * t_lin

        krs_boost = keyboard_rate_scaling_offset(op.kbd_rate_scaling, midi_note)
        eff_rates = (
            op.eg_rates
            if krs_boost == 0
            else (
                min(99, op.eg_rates[0] + krs_boost),
                min(99, op.eg_rates[1] + krs_boost),
                min(99, op.eg_rates[2] + krs_boost),
                min(99, op.eg_rates[3] + krs_boost),
            )
        )
        env_gain = render_dx7_envelope(
            eff_rates, op.eg_levels, n_samples, note_off_sample, sample_rate, as_gain=True
        )
        scale = base_gain
        op_env_gain[op_idx] = env_gain
        if op_idx not in carriers_set:
            scale *= MAX_MOD_INDEX
        op_amp[op_idx] = scale * env_gain

    fb_rad = feedback_to_radians(p.feedback)
    multi_op_fb = fb_rad > 0.0 and (alg.feedback_src != alg.feedback_dst)
    op_out: dict[int, np.ndarray] = {}

    if not multi_op_fb:
        # Standard topological evaluation OP6 -> OP1 (strictly src > dst)
        for op_idx in range(6, 0, -1):
            amp = op_amp[op_idx]
            if not np.any(amp):
                op_out[op_idx] = np.zeros(n_samples, dtype=np.float64)
                continue
            mod_in = None
            for src in incoming[op_idx]:
                src_sig = op_out[src]
                if np.any(src_sig):
                    mod_in = src_sig.copy() if mod_in is None else (mod_in + src_sig)
            if fb_rad > 0.0 and op_idx == alg.feedback_src:
                fb_env = fb_rad * op_env_gain[op_idx]
                op_out[op_idx] = _render_self_feedback_op(op_phase[op_idx], amp, fb_env, fb_rad, mod_in)
            else:
                ph = op_phase[op_idx] if mod_in is None else (op_phase[op_idx] + mod_in)
                op_out[op_idx] = amp * np.sin(ph)
    else:
        # Multi-operator feedback loop (Alg 4: 4->6->5->4, Alg 6: 5->6->5)
        # Solve with damped Picard iteration over the feedback chain (identical in TS).
        fb_buf = np.zeros(n_samples, dtype=np.float64)
        fb_scale = fb_rad / max(1e-6, float(np.max(np.abs(op_amp[alg.feedback_src]))) or 1.0)
        n_passes = 8
        for _ in range(n_passes):
            for op_idx in range(6, 0, -1):
                amp = op_amp[op_idx]
                if not np.any(amp):
                    op_out[op_idx] = np.zeros(n_samples, dtype=np.float64)
                    continue
                mod_in = None
                for src in incoming[op_idx]:
                    src_sig = op_out[src]
                    if np.any(src_sig):
                        mod_in = src_sig.copy() if mod_in is None else (mod_in + src_sig)
                if op_idx == alg.feedback_dst:
                    fb_term = fb_buf * fb_scale
                    mod_in = fb_term if mod_in is None else (mod_in + fb_term)
                ph = op_phase[op_idx] if mod_in is None else (op_phase[op_idx] + mod_in)
                op_out[op_idx] = amp * np.sin(ph)
            new_fb = np.zeros_like(fb_buf)
            new_fb[1:] = op_out[alg.feedback_src][:-1]
            fb_buf = 0.5 * fb_buf + 0.5 * new_fb

    mix = np.zeros(n_samples, dtype=np.float64)
    for c_idx in alg.carriers:
        mix += op_out[c_idx]
    mix /= math.sqrt(float(len(alg.carriers)))

    if normalize_peak:
        peak = float(np.max(np.abs(mix)))
        if peak > 1e-8:
            mix = mix * (0.92 / peak)
    return mix


def render_sequence(
    patch: DX7Patch,
    notes: list[tuple[float, float, float, float]],
    sample_rate: int = 44100,
    tail_s: float = 0.35,
    normalize_peak: bool = True,
) -> np.ndarray:
    """Render a polyphonic sequence of (start_s, midi_note, gate_s, velocity) notes."""
    if not notes:
        return np.zeros(max(64, int(0.1 * sample_rate)), dtype=np.float64)
    total_s = max(st + dur + tail_s for st, _, dur, _ in notes)
    total_n = max(64, int(round(total_s * sample_rate)))
    out = np.zeros(total_n, dtype=np.float64)
    fade_n = max(8, int(round(0.004 * sample_rate)))
    for start_s, midi_note, gate_s, vel in notes:
        note_dur = gate_s + tail_s
        y = render_patch(
            patch,
            f0_hz=midi_to_hz(midi_note),
            duration_s=note_dur,
            note_off_s=gate_s,
            sample_rate=sample_rate,
            velocity=vel,
            normalize_peak=False,
        )
        fn = min(fade_n, y.size // 4)
        if fn > 1:
            y[-fn:] *= np.linspace(1.0, 0.0, fn)
        idx0 = max(0, int(round(start_s * sample_rate)))
        idx1 = min(total_n, idx0 + y.size)
        if idx1 > idx0:
            out[idx0:idx1] += y[: idx1 - idx0]
    if normalize_peak:
        peak = float(np.max(np.abs(out)))
        if peak > 1e-8:
            out *= 0.90 / peak
    return out
