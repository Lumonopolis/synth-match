from __future__ import annotations

import math
import numpy as np

from .algorithms import get_algorithm, modulators_for_operator
from ._native import dptr, load_native_lib
from .patch import DX7Operator, DX7Patch

TWO_PI = 2.0 * math.pi
MAX_MOD_INDEX = 4.0 * math.pi  # Yamaha DX7 ±4π max phase modulation at OL=99
_BASE20 = 2.0 ** ((20.0 - 99.0) / 8.0)
_SLOPE_FALL = tuple(0.8 * (2.0 ** (r / 6.8)) for r in range(100))
_SLOPE_RISE = tuple(2.4 * (2.0 ** (r / 6.8)) for r in range(100))
_FB_RAD_LUT = tuple(0.0 if fb == 0 else float(1.85 * (2.0 ** ((fb - 7) * 0.78))) for fb in range(8))
_RAMP1_64 = np.arange(64, dtype=np.float64) / 64.0
_RAMP0_64 = 1.0 - _RAMP1_64
_ARANGE_1024 = np.arange(1024, dtype=np.float64)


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
        return float(2.0 ** ((ol - 99.0) * 0.125))
    r = ol * 0.05
    return float(_BASE20 * (r * r))


_OL_GAIN_INT = tuple(output_level_to_gain(float(i)) for i in range(100))


def level_array_to_gain(levels: np.ndarray) -> np.ndarray:
    """Vectorized Yamaha DX7 log-level (0..99) to linear amplitude (0..1)."""
    out = np.zeros_like(levels, dtype=np.float64)
    high = levels >= 20.0
    if np.any(high):
        out[high] = np.exp2((np.minimum(levels[high], 99.0) - 99.0) * 0.125)
    low = (levels > 0.0) & (~high)
    if np.any(low):
        r = levels[low] * 0.05
        out[low] = _BASE20 * (r * r)
    return out


def eg_rate_to_slope(rate: int, rising: bool) -> float:
    """DX7 EG slope in log-level units per second."""
    r = 0 if rate < 0 else (99 if rate > 99 else int(rate))
    return _SLOPE_RISE[r] if rising else _SLOPE_FALL[r]


def _fill_env_ctrl(
    rates: tuple[int, int, int, int],
    levels: tuple[int, int, int, int],
    n_ctrl: int,
    ctrl_off: int,
    dt: float,
    env_ctrl: np.ndarray,
) -> None:
    """Exact closed-form 4-stage DX7 envelope control-rate generator (<1e-12 parity with tick loop)."""
    r1, r2, r3, r4 = rates
    l1, l2, l3, l4 = float(levels[0]), float(levels[1]), float(levels[2]), float(levels[3])
    cur = l4
    idx = 0
    limit_on = ctrl_off if ctrl_off < n_ctrl else n_ctrl
    ar = _ARANGE_1024

    for target, rate in ((l1, r1), (l2, r2), (l3, r3)):
        if idx >= limit_on:
            break
        diff = target - cur
        adiff = abs(diff)
        if adiff <= 1e-6:
            env_ctrl[idx] = cur
            cur = target
            idx += 1
            continue
        rc = 0 if rate < 0 else (99 if rate > 99 else rate)
        step = (_SLOPE_RISE[rc] if diff > 0.0 else _SLOPE_FALL[rc]) * dt
        if adiff <= step:
            env_ctrl[idx] = cur
            cur = target
            idx += 1
            continue
        signed_step = step if diff > 0.0 else -step
        k_full = int((adiff - 1e-12) // step)
        avail = limit_on - idx
        n_write = k_full + 1
        if n_write <= avail:
            if n_write == 1:
                env_ctrl[idx] = cur
            else:
                ramp = ar[:n_write] if n_write <= 1024 else np.arange(n_write, dtype=np.float64)
                env_ctrl[idx : idx + n_write] = cur + ramp * signed_step
            cur_after = cur + k_full * signed_step
            if abs(target - cur_after) > step:
                if idx + n_write < limit_on:
                    env_ctrl[idx + n_write] = cur_after + signed_step
                    cur = target
                    idx += n_write + 1
                else:
                    cur = cur_after + signed_step
                    idx = limit_on
            else:
                cur = target
                idx += n_write
        else:
            ramp = ar[:avail] if avail <= 1024 else np.arange(avail, dtype=np.float64)
            env_ctrl[idx:limit_on] = cur + ramp * signed_step
            cur = cur + avail * signed_step
            idx = limit_on

    if idx < limit_on:
        env_ctrl[idx:limit_on] = cur
        idx = limit_on

    if idx < n_ctrl:
        diff = l4 - cur
        adiff = abs(diff)
        if adiff <= 1e-6:
            env_ctrl[idx] = cur
            if idx + 1 < n_ctrl:
                env_ctrl[idx + 1 : n_ctrl] = l4
        else:
            rc = 0 if r4 < 0 else (99 if r4 > 99 else r4)
            step = (_SLOPE_RISE[rc] if diff > 0.0 else _SLOPE_FALL[rc]) * dt
            signed_step = step if diff > 0.0 else -step
            k_full = int((adiff - 1e-12) // step)
            avail = n_ctrl - idx
            n_write = k_full + 1
            if n_write <= avail:
                if n_write == 1:
                    env_ctrl[idx] = cur
                else:
                    ramp = ar[:n_write] if n_write <= 1024 else np.arange(n_write, dtype=np.float64)
                    env_ctrl[idx : idx + n_write] = cur + ramp * signed_step
                cur_after = cur + k_full * signed_step
                if abs(l4 - cur_after) > step:
                    if idx + n_write < n_ctrl:
                        env_ctrl[idx + n_write] = cur_after + signed_step
                        idx += n_write + 1
                    else:
                        idx = n_ctrl
                else:
                    idx += n_write
                if idx < n_ctrl:
                    env_ctrl[idx:n_ctrl] = l4
            else:
                ramp = ar[:avail] if avail <= 1024 else np.arange(avail, dtype=np.float64)
                env_ctrl[idx:n_ctrl] = cur + ramp * signed_step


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
    n_ctrl = (n_samples + control_step - 1) // control_step + 1
    dt = control_step / float(sample_rate)
    ctrl_off = max(1, note_off_sample // control_step)
    env_ctrl = np.empty(n_ctrl, dtype=np.float64)
    _fill_env_ctrl(rates, levels, n_ctrl, ctrl_off, dt, env_ctrl)

    if as_gain:
        env_ctrl = level_array_to_gain(env_ctrl)

    if control_step == 64:
        return (env_ctrl[:-1, None] * _RAMP0_64 + env_ctrl[1:, None] * _RAMP1_64).ravel()[:n_samples]
    sample_pos = np.arange(n_samples, dtype=np.float64) / float(control_step)
    lo = np.floor(sample_pos).astype(np.int64)
    frac = sample_pos - lo
    return env_ctrl[lo] * (1.0 - frac) + env_ctrl[lo + 1] * frac


def feedback_to_radians(feedback: int) -> float:
    fb = 0 if feedback < 0 else (7 if feedback > 7 else int(feedback))
    return _FB_RAD_LUT[fb]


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
    s = _render_self_feedback_unit(phase, fb_env, fb_rad, ext_mod)
    return amp * s


def _render_self_feedback_unit(
    phase: np.ndarray,
    fb_env: np.ndarray,
    fb_rad: float,
    ext_mod: np.ndarray | None,
    scratch: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Unit-amplitude self-feedback oscillator (independent of operator OL scaling)."""
    base = phase if ext_mod is None else (phase + ext_mod)
    s = np.sin(base)
    if fb_rad <= 0.0:
        return s
    n_iter = 6 if fb_rad < 0.85 else 10
    alpha = 0.65 if fb_rad < 0.85 else 0.45
    one_minus_a = 1.0 - alpha
    if scratch is not None:
        half_fb, tmp, _ = scratch
    else:
        half_fb = np.empty_like(s)
        tmp = np.empty_like(s)
    np.multiply(fb_env, 0.5, out=half_fb)
    n = s.size
    for _ in range(n_iter):
        tmp[0] = 0.0
        if n > 1:
            tmp[1] = s[0]
        if n > 2:
            np.add(s[1:-1], s[:-2], out=tmp[2:])
        tmp *= half_fb
        tmp += base
        np.sin(tmp, out=tmp)
        tmp *= alpha
        s *= one_minus_a
        s += tmp
    return s


_ALG_CARRIERS_SET: dict[int, frozenset[int]] = {}
_ALG_INCOMING: dict[int, dict[int, list[int]]] = {}


def _get_alg_meta(alg_id: int):
    cset = _ALG_CARRIERS_SET.get(alg_id)
    if cset is None:
        alg = get_algorithm(alg_id)
        cset = frozenset(alg.carriers)
        _ALG_CARRIERS_SET[alg_id] = cset
        _ALG_INCOMING[alg_id] = modulators_for_operator(alg)
    return get_algorithm(alg_id), cset, _ALG_INCOMING[alg_id]


class FastDX7Engine:
    """Incremental branch-cached float64 DX7 synth engine (<1e-12 parity with render_patch).

    Caches operator envelopes, phases, unmodulated sines, and per-operator raw_sin / unit_out
    branches so coordinate-search perturbations recompute only modified operators and downstream paths.
    """

    def __init__(
        self,
        f0_hz: float,
        duration_s: float,
        note_off_s: float,
        sample_rate: int,
        velocity: float = 1.0,
        max_branch_cache: int = 64,
    ) -> None:
        self.f0_hz = float(f0_hz)
        self._midi_base = hz_to_midi(self.f0_hz)
        self.sample_rate = int(sample_rate)
        self.n_samples = max(64, int(round(duration_s * sample_rate)))
        self.note_off_sample = max(1, min(self.n_samples, int(round(note_off_s * sample_rate))))
        self.velocity = max(0.05, min(1.0, float(velocity)))
        self._vel_is_one = self.velocity >= 1.0 - 1e-9
        self.max_branch_cache = max_branch_cache

        self.n_ctrl = (self.n_samples + 63) // 64 + 1
        self.dt = 64.0 / float(self.sample_rate)
        self.ctrl_off = max(1, self.note_off_sample // 64)
        self._env_ctrl_buf = np.empty(self.n_ctrl, dtype=np.float64)
        self._t_lin = np.arange(self.n_samples, dtype=np.float64) / float(self.sample_rate)
        self._zeros = np.zeros(self.n_samples, dtype=np.float64)
        self._mix_buf = np.empty(self.n_samples, dtype=np.float64)
        self._mod_buf = np.empty(self.n_samples, dtype=np.float64)
        self._fb_env_buf = np.empty(self.n_samples, dtype=np.float64)
        self._fb_scratch = (
            np.empty(self.n_samples, dtype=np.float64),
            np.empty(self.n_samples, dtype=np.float64),
            np.empty(self.n_samples, dtype=np.float64),
        )
        self._fb_env_ptr = int(self._fb_env_buf.ctypes.data)
        self._fb_sc0_ptr = int(self._fb_scratch[0].ctypes.data)
        self._fb_sc1_ptr = int(self._fb_scratch[1].ctypes.data)
        self._mix_ptr = int(self._mix_buf.ctypes.data)
        self._c_ptrs = np.empty(6, dtype=np.uint64)
        self._c_weights = np.empty(6, dtype=np.float64)
        self._c_ptrs_addr = int(self._c_ptrs.ctypes.data)
        self._c_weights_addr = int(self._c_weights.ctypes.data)
        self._lib = load_native_lib()
        self._c_eng: int | None = None
        self._patch_buf = np.empty(131, dtype=np.int32)
        self._patch_buf_addr = int(self._patch_buf.ctypes.data)
        if self._lib is not None:
            self._c_eng = self._lib.dx7_engine_create(
                self.f0_hz, self.n_samples, self.note_off_sample, self.sample_rate, self.velocity
            )
        self._env_cache: dict[tuple, np.ndarray] = {}
        self._peg_cache: dict[tuple, np.ndarray] = {}
        self._phase_cache: dict[tuple, np.ndarray] = {}
        self._unmod_sin_cache: dict[tuple, np.ndarray] = {}
        # Bounded per-operator caches for modulated/feedback raw_sin & unit_out (survives HJ base restore)
        self._raw_sin_cache: list[dict[tuple, np.ndarray]] = [{} for _ in range(6)]
        self._unit_out_cache: list[dict[tuple, np.ndarray]] = [{} for _ in range(6)]
        self._op_out_cache: list[dict[tuple, np.ndarray]] = [{} for _ in range(6)]

    def __del__(self) -> None:
        if getattr(self, "_c_eng", None) and getattr(self, "_lib", None) is not None:
            self._lib.dx7_engine_destroy(self._c_eng)
            self._c_eng = None

    def _pack_patch(self, patch: DX7Patch) -> int:
        buf = self._patch_buf
        buf[0] = patch.algorithm
        buf[1] = patch.feedback
        buf[2] = patch.transpose
        pr = patch.pitch_eg_rates
        pl = patch.pitch_eg_levels
        buf[3], buf[4], buf[5], buf[6] = pr
        buf[7], buf[8], buf[9], buf[10] = pl
        off = 11
        for op in patch.operators:
            er = op.eg_rates
            el = op.eg_levels
            buf[off], buf[off + 1], buf[off + 2], buf[off + 3] = er
            buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7] = el
            buf[off + 8] = op.output_level
            buf[off + 9] = op.osc_mode
            buf[off + 10] = op.freq_coarse
            buf[off + 11] = op.freq_fine
            buf[off + 12] = op.detune
            buf[off + 13] = op.key_vel_sens
            buf[off + 14] = op.kbd_rate_scaling
            buf[off + 15] = op.kbd_break_point
            buf[off + 16] = op.kbd_left_depth
            buf[off + 17] = op.kbd_right_depth
            buf[off + 18] = op.kbd_left_curve
            buf[off + 19] = op.kbd_right_curve
            off += 20
        return self._patch_buf_addr

    def eval_fast_loss_fused(self, patch: DX7Patch, fast_c_args: tuple) -> float | None:
        if self._c_eng is None or self._lib is None:
            return None
        p_addr = self._pack_patch(patch)
        return float(self._lib.dx7_engine_eval_fast_c(self._c_eng, p_addr, *fast_c_args))

    def eval_full_loss_fused(self, patch: DX7Patch, full_c_args: tuple) -> float | None:
        if self._c_eng is None or self._lib is None:
            return None
        p_addr = self._pack_patch(patch)
        return float(self._lib.dx7_engine_eval_full_c(self._c_eng, p_addr, *full_c_args))

    def _get_env_gain(self, rates: tuple[int, int, int, int], levels: tuple[int, int, int, int]) -> np.ndarray:
        key = (rates, levels)
        cached = self._env_cache.get(key)
        if cached is not None:
            return cached
        if len(self._env_cache) >= 512:
            self._env_cache.clear()
        ec = self._env_ctrl_buf
        _fill_env_ctrl(rates, levels, self.n_ctrl, self.ctrl_off, self.dt, ec)
        eg = level_array_to_gain(ec)
        out = (eg[:-1, None] * _RAMP0_64 + eg[1:, None] * _RAMP1_64).ravel()[: self.n_samples].copy()
        self._env_cache[key] = out
        return out

    def _get_cum_pitch(self, rates: tuple[int, int, int, int], levels: tuple[int, int, int, int]) -> np.ndarray:
        key = (rates, levels)
        cached = self._peg_cache.get(key)
        if cached is not None:
            return cached
        if len(self._peg_cache) >= 64:
            self._peg_cache.clear()
        ec = self._env_ctrl_buf
        _fill_env_ctrl(rates, levels, self.n_ctrl, self.ctrl_off, self.dt, ec)
        peg_lv = (ec[:-1, None] * _RAMP0_64 + ec[1:, None] * _RAMP1_64).ravel()[: self.n_samples]
        pitch_mult = np.exp2((peg_lv - 50.0) * (0.48 / 12.0))
        out = np.cumsum(pitch_mult) * (1.0 / float(self.sample_rate))
        self._peg_cache[key] = out
        return out

    def _get_phase(
        self,
        op: DX7Operator,
        eff_f0: float,
        transpose: int,
        peg_key: tuple | None,
        cum_pitch: np.ndarray | None,
    ) -> tuple[tuple, np.ndarray]:
        if op.osc_mode == 1:
            pkey = (1, op.freq_coarse, op.freq_fine)
        else:
            pkey = (0, op.freq_coarse, op.freq_fine, op.detune, transpose, peg_key)
        cached = self._phase_cache.get(pkey)
        if cached is not None:
            return pkey, cached
        if len(self._phase_cache) >= 256:
            self._phase_cache.clear()
            self._unmod_sin_cache.clear()
        freq = operator_frequency(op, eff_f0)
        if op.osc_mode == 0 and cum_pitch is not None:
            ph = (TWO_PI * freq) * cum_pitch
        else:
            ph = (TWO_PI * freq) * self._t_lin
        self._phase_cache[pkey] = ph
        return pkey, ph

    def _get_unmod_sin(self, pkey: tuple, ph: np.ndarray) -> np.ndarray:
        cached = self._unmod_sin_cache.get(pkey)
        if cached is not None:
            return cached
        lib = self._lib
        if lib is not None:
            s = np.empty_like(ph)
            lib.dx7_fast_sin_arr(int(ph.ctypes.data), 0, ph.size, int(s.ctypes.data))
        else:
            s = np.sin(ph)
        self._unmod_sin_cache[pkey] = s
        return s

    def render(self, patch: DX7Patch, normalize_peak: bool = False, copy_out: bool = False) -> np.ndarray:
        if self._c_eng is not None and self._lib is not None:
            p_addr = self._pack_patch(patch)
            self._lib.dx7_engine_render_into(self._c_eng, p_addr, 1 if normalize_peak else 0, self._mix_ptr)
            return self._mix_buf.copy() if copy_out else self._mix_buf
        alg, carriers_set, incoming = _get_alg_meta(patch.algorithm)
        transpose = patch.transpose
        if transpose == 24:
            eff_f0 = self.f0_hz
            midi_note = self._midi_base
        else:
            eff_f0 = self.f0_hz * (2.0 ** ((transpose - 24) / 12.0))
            midi_note = hz_to_midi(eff_f0)

        if patch.pitch_eg_levels != (50, 50, 50, 50):
            peg_key: tuple | None = (patch.pitch_eg_rates, patch.pitch_eg_levels)
            cum_pitch: np.ndarray | None = self._get_cum_pitch(patch.pitch_eg_rates, patch.pitch_eg_levels)
        else:
            peg_key = None
            cum_pitch = None

        carriers = alg.carriers
        fb = 0 if patch.feedback < 0 else (7 if patch.feedback > 7 else patch.feedback)
        fb_rad = _FB_RAD_LUT[fb]
        multi_op_fb = fb_rad > 0.0 and (alg.feedback_src != alg.feedback_dst)
        vel = self.velocity
        vel_is_one = self._vel_is_one

        if multi_op_fb:
            return self._render_multi_fb(patch, alg, incoming, carriers_set, eff_f0, midi_note, transpose, peg_key, cum_pitch, fb_rad, normalize_peak, copy_out)

        op_out_arr: list[np.ndarray | None] = [None] * 6
        op_out_key: list[tuple | None] = [None] * 6
        unit_out_arr: list[np.ndarray | None] = [None] * 6
        scales = [0.0] * 6

        for op_idx in range(6, 0, -1):
            i = op_idx - 1
            op = patch.operators[i]
            ol = op.output_level
            if ol <= 0:
                continue
            kls_delta = (
                0.0
                if (op.kbd_left_depth == 0 and op.kbd_right_depth == 0)
                else keyboard_level_scaling_delta(op, midi_note)
            )
            vel_delta = 0.0 if vel_is_one else velocity_level_delta(op.key_vel_sens, vel)
            if kls_delta == 0.0 and vel_delta == 0.0:
                base_gain = _OL_GAIN_INT[99 if ol > 99 else ol]
            else:
                eff_ol = max(0.0, min(99.0, float(ol) + kls_delta + vel_delta))
                base_gain = output_level_to_gain(eff_ol)
            if base_gain <= 0.0:
                continue

            is_carrier = op_idx in carriers_set
            scale = base_gain if is_carrier else base_gain * MAX_MOD_INDEX
            scales[i] = scale

            krs_boost = 0 if op.kbd_rate_scaling == 0 else keyboard_rate_scaling_offset(op.kbd_rate_scaling, midi_note)
            if krs_boost == 0:
                eff_rates = op.eg_rates
            else:
                r1, r2, r3, r4 = op.eg_rates
                eff_rates = (
                    99 if r1 + krs_boost > 99 else r1 + krs_boost,
                    99 if r2 + krs_boost > 99 else r2 + krs_boost,
                    99 if r3 + krs_boost > 99 else r3 + krs_boost,
                    99 if r4 + krs_boost > 99 else r4 + krs_boost,
                )
            env_key = (eff_rates, op.eg_levels)
            env_gain = self._get_env_gain(eff_rates, op.eg_levels)
            pkey, ph = self._get_phase(op, eff_f0, transpose, peg_key, cum_pitch)

            # Gather active incoming modulators
            inc = incoming[op_idx]
            active_mods: list[tuple[int, np.ndarray, tuple]] = []
            for src in inc:
                si = src - 1
                s_arr = op_out_arr[si]
                if s_arr is not None:
                    active_mods.append((src, s_arr, op_out_key[si]))  # type: ignore[arg-type]

            is_self_fb = fb_rad > 0.0 and op_idx == alg.feedback_src
            mod_sig = tuple((src, skey) for src, _, skey in active_mods)

            if not is_self_fb and not active_mods:
                raw_sin = self._get_unmod_sin(pkey, ph)
                raw_key: tuple = (0, pkey)
            else:
                if is_self_fb:
                    raw_key = (2, pkey, env_key, fb, mod_sig)
                else:
                    raw_key = (1, pkey, mod_sig)
                rcache = self._raw_sin_cache[i]
                raw_sin = rcache.get(raw_key)
                if raw_sin is None:
                    if not active_mods:
                        mod_in: np.ndarray | None = None
                    elif len(active_mods) == 1:
                        mod_in = active_mods[0][1]
                    else:
                        mod_in = self._mod_buf
                        np.add(active_mods[0][1], active_mods[1][1], out=mod_in)
                        for k in range(2, len(active_mods)):
                            mod_in += active_mods[k][1]
                    if is_self_fb:
                        np.multiply(env_gain, fb_rad, out=self._fb_env_buf)
                        lib = self._lib
                        if lib is not None:
                            raw_sin = np.empty(self.n_samples, dtype=np.float64)
                            lib.dx7_self_fb_unit(
                                int(ph.ctypes.data),
                                self._fb_env_ptr,
                                0 if mod_in is None else int(mod_in.ctypes.data),
                                self.n_samples,
                                fb_rad,
                                int(raw_sin.ctypes.data),
                                self._fb_sc0_ptr,
                                self._fb_sc1_ptr,
                            )
                        else:
                            raw_sin = _render_self_feedback_unit(ph, self._fb_env_buf, fb_rad, mod_in, self._fb_scratch)
                    else:
                        lib = self._lib
                        if lib is not None:
                            raw_sin = np.empty(self.n_samples, dtype=np.float64)
                            lib.dx7_fast_sin_arr(int(ph.ctypes.data), int(mod_in.ctypes.data), self.n_samples, int(raw_sin.ctypes.data))  # type: ignore[union-attr]
                        else:
                            np.add(ph, mod_in, out=self._fb_env_buf)
                            raw_sin = np.sin(self._fb_env_buf)
                    if len(rcache) >= self.max_branch_cache:
                        rcache.clear()
                    rcache[raw_key] = raw_sin

            ukey = (raw_key, env_key)
            ucache = self._unit_out_cache[i]
            uout = ucache.get(ukey)
            if not is_carrier:
                okey = (ukey, scale)
                ocache = self._op_out_cache[i]
                oout = ocache.get(okey)
                if uout is None:
                    uout = np.empty(self.n_samples, dtype=np.float64)
                    oout = np.empty(self.n_samples, dtype=np.float64)
                    if self._lib is not None:
                        self._lib.dx7_mul_env_scale(int(env_gain.ctypes.data), int(raw_sin.ctypes.data), scale, self.n_samples, int(uout.ctypes.data), int(oout.ctypes.data))
                    else:
                        np.multiply(env_gain, raw_sin, out=uout)
                        np.multiply(uout, scale, out=oout)
                    if len(ucache) >= self.max_branch_cache:
                        ucache.clear()
                    ucache[ukey] = uout
                    if len(ocache) >= self.max_branch_cache:
                        ocache.clear()
                    ocache[okey] = oout
                elif oout is None:
                    oout = np.empty(self.n_samples, dtype=np.float64)
                    if self._lib is not None:
                        self._lib.dx7_scale_arr(int(uout.ctypes.data), scale, self.n_samples, int(oout.ctypes.data))
                    else:
                        np.multiply(uout, scale, out=oout)
                    if len(ocache) >= self.max_branch_cache:
                        ocache.clear()
                    ocache[okey] = oout
                unit_out_arr[i] = uout
                op_out_arr[i] = oout
                op_out_key[i] = okey
            else:
                if uout is None:
                    uout = np.empty(self.n_samples, dtype=np.float64)
                    if self._lib is not None:
                        self._lib.dx7_mul_env_scale(int(env_gain.ctypes.data), int(raw_sin.ctypes.data), 1.0, self.n_samples, int(uout.ctypes.data), 0)
                    else:
                        np.multiply(env_gain, raw_sin, out=uout)
                    if len(ucache) >= self.max_branch_cache:
                        ucache.clear()
                    ucache[ukey] = uout
                unit_out_arr[i] = uout

        # Mix carriers directly into _mix_buf in a single pass
        inv_c = 1.0 / math.sqrt(float(len(carriers)))
        mix = self._mix_buf
        lib = self._lib
        if lib is not None:
            nc = 0
            c_ptrs = self._c_ptrs
            c_weights = self._c_weights
            for c_idx in carriers:
                ci = c_idx - 1
                u = unit_out_arr[ci]
                if u is None:
                    continue
                c_ptrs[nc] = u.ctypes.data
                c_weights[nc] = scales[ci] * inv_c
                nc += 1
            lib.dx7_mix_carriers(nc, self._c_ptrs_addr, self._c_weights_addr, self.n_samples, self._mix_ptr)
        else:
            first = True
            for c_idx in carriers:
                ci = c_idx - 1
                u = unit_out_arr[ci]
                if u is None:
                    continue
                w = scales[ci] * inv_c
                if first:
                    np.multiply(u, w, out=mix)
                    first = False
                else:
                    np.multiply(u, w, out=self._mod_buf)
                    mix += self._mod_buf
            if first:
                mix.fill(0.0)

        if normalize_peak:
            peak = float(np.max(np.abs(mix)))
            if peak > 1e-8:
                mix *= 0.92 / peak
        return mix.copy() if copy_out else mix

    def _render_multi_fb(
        self,
        patch: DX7Patch,
        alg,
        incoming,
        carriers_set: set[int],
        eff_f0: float,
        midi_note: float,
        transpose: int,
        peg_key: tuple | None,
        cum_pitch: np.ndarray | None,
        fb_rad: float,
        normalize_peak: bool,
        copy_out: bool,
    ) -> np.ndarray:
        n = self.n_samples
        vel = self.velocity
        vel_is_one = vel >= 1.0 - 1e-9
        op_phase: list[np.ndarray | None] = [None] * 6
        op_amp: list[np.ndarray | None] = [None] * 6
        for op_idx in range(1, 7):
            i = op_idx - 1
            op = patch.operators[i]
            ol = op.output_level
            if ol <= 0:
                continue
            kls_delta = keyboard_level_scaling_delta(op, midi_note)
            vel_delta = 0.0 if vel_is_one else velocity_level_delta(op.key_vel_sens, vel)
            eff_ol = max(0.0, min(99.0, float(ol) + kls_delta + vel_delta))
            base_gain = output_level_to_gain(eff_ol)
            if base_gain <= 0.0:
                continue
            _, ph = self._get_phase(op, eff_f0, transpose, peg_key, cum_pitch)
            krs_boost = 0 if op.kbd_rate_scaling == 0 else keyboard_rate_scaling_offset(op.kbd_rate_scaling, midi_note)
            eff_rates = op.eg_rates if krs_boost == 0 else tuple(min(99, r + krs_boost) for r in op.eg_rates)
            eg = self._get_env_gain(eff_rates, op.eg_levels)  # type: ignore[arg-type]
            scale = base_gain if (op_idx in carriers_set) else base_gain * MAX_MOD_INDEX
            op_phase[i] = ph
            op_amp[i] = scale * eg

        fb_buf = np.zeros(n, dtype=np.float64)
        src_amp = op_amp[alg.feedback_src - 1]
        max_src = float(np.max(np.abs(src_amp))) if src_amp is not None else 0.0
        fb_scale = fb_rad / max(1e-6, max_src or 1.0)
        op_out: list[np.ndarray] = [self._zeros] * 6
        tmp = self._fb_env_buf
        for _ in range(8):
            for op_idx in range(6, 0, -1):
                i = op_idx - 1
                amp = op_amp[i]
                if amp is None:
                    op_out[i] = self._zeros
                    continue
                mod_in = None
                for src in incoming[op_idx]:
                    if op_amp[src - 1] is not None:
                        s_arr = op_out[src - 1]
                        if mod_in is None:
                            np.copyto(self._mod_buf, s_arr)
                            mod_in = self._mod_buf
                        else:
                            mod_in += s_arr
                if op_idx == alg.feedback_dst:
                    if mod_in is None:
                        np.multiply(fb_buf, fb_scale, out=self._mod_buf)
                        mod_in = self._mod_buf
                    else:
                        np.multiply(fb_buf, fb_scale, out=tmp)
                        mod_in += tmp
                ph = op_phase[i]
                if mod_in is not None:
                    np.add(ph, mod_in, out=tmp)
                    op_out[i] = amp * np.sin(tmp)
                else:
                    op_out[i] = amp * np.sin(ph)
            src_o = op_out[alg.feedback_src - 1]
            fb_buf[0] *= 0.5
            fb_buf[1:] = 0.5 * fb_buf[1:] + 0.5 * src_o[:-1]

        mix = self._mix_buf
        mix.fill(0.0)
        for c_idx in alg.carriers:
            mix += op_out[c_idx - 1]
        mix *= 1.0 / math.sqrt(float(len(alg.carriers)))
        if normalize_peak:
            peak = float(np.max(np.abs(mix)))
            if peak > 1e-8:
                mix *= 0.92 / peak
        return mix.copy() if copy_out else mix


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
