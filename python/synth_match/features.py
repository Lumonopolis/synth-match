from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.fft import dct, rfft
from scipy.signal import resample_poly


def load_wav(path: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load mono/stereo PCM WAV (8/16/24/32-bit int) to float64 in [-1, 1] at target_sr."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)

    if sr != target_sr and len(arr) > 0:
        g = math.gcd(sr, target_sr)
        arr = resample_poly(arr, target_sr // g, sr // g).astype(np.float64)
        sr = target_sr
    return arr, sr


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = 16000) -> Path:
    """Save mono float array to 16-bit PCM WAV."""
    out = Path(path)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out


def _trim_and_normalize_with_rms(
    audio: np.ndarray, sample_rate: int, max_duration_s: float = 1.25
) -> tuple[np.ndarray, float, float]:
    """Trim leading/trailing silence, cap duration, and return (normalized_audio, dur_s, raw_trimmed_rms)."""
    x = np.asarray(audio, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("Input audio is empty")
    peak = float(np.max(np.abs(x)))
    if peak < 1e-6:
        raise ValueError("Input audio is silent")

    # Onset detection: first sample exceeding 1.5% of peak, back up 2 ms for crisp attack
    thresh = peak * 0.015
    above = np.flatnonzero(np.abs(x) >= thresh)
    start = max(0, int(above[0]) - int(0.002 * sample_rate)) if above.size else 0
    x = x[start:]

    # Trim trailing dead silence (>100 ms below -55 dB)
    tail_thresh = peak * 0.0018
    above_tail = np.flatnonzero(np.abs(x) >= tail_thresh)
    if above_tail.size:
        end = min(x.size, int(above_tail[-1]) + int(0.04 * sample_rate))
        x = x[: max(end, min(x.size, int(0.25 * sample_rate)))]

    max_samples = int(round(max_duration_s * sample_rate))
    if x.size > max_samples:
        x = x[:max_samples]
    min_samples = int(round(0.25 * sample_rate))
    if x.size < min_samples:
        x = np.pad(x, (0, min_samples - x.size))

    raw_trimmed_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    peak2 = float(np.max(np.abs(x)))
    x = x * (0.92 / max(peak2, 1e-8))
    return x, float(x.size) / float(sample_rate), raw_trimmed_rms


def trim_and_normalize(
    audio: np.ndarray, sample_rate: int, max_duration_s: float = 1.25
) -> tuple[np.ndarray, float]:
    """Trim leading silence before onset, cap duration, and peak-normalize to 0.92."""
    x, dur, _ = _trim_and_normalize_with_rms(audio, sample_rate, max_duration_s=max_duration_s)
    return x, dur


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int = 1024,
    n_mels: int = 40,
    fmin: float = 40.0,
    fmax: float | None = None,
) -> np.ndarray:
    if fmax is None:
        fmax = sample_rate * 0.48
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    mel_pts = np.linspace(_hz_to_mel(np.array([fmin]))[0], _hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        lo, mid, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - lo) / max(mid - lo, 1e-8)
        down = (hi - freqs) / max(hi - mid, 1e-8)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
        s = fb[m].sum()
        if s > 1e-8:
            fb[m] /= s
    return fb


_HANN_CACHE: dict[int, np.ndarray] = {}


def _get_hann(n_fft: int) -> np.ndarray:
    w = _HANN_CACHE.get(n_fft)
    if w is None:
        w = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(n_fft) / float(n_fft))
        _HANN_CACHE[n_fft] = w
    return w


def stft_mag(audio: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Compute magnitude STFT with cached Hann window (shape: [n_frames, n_fft//2+1])."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    n_frames = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    win = _get_hann(n_fft)
    frames = x[idx] * win[None, :]
    return np.abs(rfft(frames, axis=1))


def rms_envelope(audio: np.ndarray, frame_len: int = 256, hop: int = 128) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if x.size < frame_len:
        x = np.pad(x, (0, frame_len - x.size))
    n_frames = 1 + (x.size - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = x[idx]
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)


def _yin_f0_frame(frame: np.ndarray, sample_rate: int, fmin: float = 55.0, fmax: float = 1800.0) -> tuple[float, float]:
    """YIN fundamental frequency estimator returning (f0_hz, confidence in [0, 1])."""
    n = frame.size
    tau_min = max(2, int(sample_rate / fmax))
    tau_max = min(n // 2, int(sample_rate / fmin))
    if tau_max <= tau_min + 2:
        return 261.63, 0.0

    # Fast autocorrelation via FFT for difference function d(tau)
    w = frame[: n // 2]
    m = w.size
    fft_len = 1 << int(math.ceil(math.log2(n + m)))
    f_x = np.fft.rfft(frame, n=fft_len)
    f_w = np.fft.rfft(w, n=fft_len)
    ac = np.fft.irfft(f_x * np.conj(f_w), n=fft_len)[: tau_max + 1]

    sq_cum = np.concatenate(([0.0], np.cumsum(frame * frame)))
    energy_w = sq_cum[m]
    energy_shift = sq_cum[m : m + tau_max + 1] - sq_cum[: tau_max + 1]
    d = np.maximum(0.0, energy_w + energy_shift - 2.0 * ac)

    cmnd = np.ones(tau_max + 1, dtype=np.float64)
    running = np.cumsum(d[1:])
    taus = np.arange(1, tau_max + 1, dtype=np.float64)
    valid = running > 1e-12
    cmnd[1:][valid] = d[1:][valid] * taus[valid] / running[valid]

    sub = cmnd[tau_min : tau_max + 1]
    # First local minimum below threshold (0.18), else global minimum
    tau = None
    for idx in range(1, len(sub) - 1):
        if sub[idx] < 0.18 and sub[idx] <= sub[idx - 1] and sub[idx] <= sub[idx + 1]:
            tau = tau_min + idx
            break
    if tau is None:
        tau = tau_min + int(np.argmin(sub))

    # Parabolic interpolation around tau
    if 1 <= tau < tau_max:
        s0, s1, s2 = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = 2.0 * (s0 - 2.0 * s1 + s2)
        if abs(denom) > 1e-12:
            shift = np.clip((s0 - s2) / denom, -0.5, 0.5)
            tau_refined = tau + float(shift)
        else:
            tau_refined = float(tau)
    else:
        tau_refined = float(tau)

    f0 = float(sample_rate) / max(tau_refined, 1.0)
    conf = float(np.clip(1.0 - cmnd[tau], 0.0, 1.0))
    return f0, conf


def estimate_pitch(audio: np.ndarray, sample_rate: int = 16000) -> tuple[float, float, np.ndarray]:
    """Hybrid YIN + spectral harmonic validation pitch detector.

    Returns (f0_hz, confidence, f0_contour_hz).
    """
    x = np.asarray(audio, dtype=np.float64)
    win_len = 2048 if sample_rate >= 16000 else 1024
    hop = 512
    if x.size < win_len:
        x = np.pad(x, (0, win_len - x.size))

    rms = rms_envelope(x, frame_len=win_len, hop=hop)
    max_rms = float(np.max(rms)) if rms.size else 1.0

    f0s: list[float] = []
    confs: list[float] = []
    weights: list[float] = []
    contour: list[float] = []

    n_frames = 1 + (x.size - win_len) // hop
    for i in range(n_frames):
        seg = x[i * hop : i * hop + win_len]
        r = float(rms[min(i, rms.size - 1)])
        f0, conf = _yin_f0_frame(seg, sample_rate)
        contour.append(f0)
        if r > max_rms * 0.12:
            f0s.append(f0)
            confs.append(conf)
            pos_w = 0.6 if i == 0 else 1.0
            weights.append(r * (0.2 + conf) * pos_w)

    if not f0s:
        return 261.625565, 0.0, np.array(contour, dtype=np.float64)

    # Weighted median in log-frequency space
    f0_arr = np.array(f0s, dtype=np.float64)
    w_arr = np.array(weights, dtype=np.float64)
    order = np.argsort(f0_arr)
    cdf = np.cumsum(w_arr[order]) / np.sum(w_arr)
    med_idx = int(np.searchsorted(cdf, 0.5))
    f0_est = float(f0_arr[order[min(med_idx, len(order) - 1)]])
    conf_est = float(np.average(confs, weights=w_arr))

    # Spectral harmonic disambiguation against octave/half-octave slips
    n_fft = 4096
    seg_mid = x[: min(x.size, n_fft)]
    if seg_mid.size < n_fft:
        seg_mid = np.pad(seg_mid, (0, n_fft - seg_mid.size))
    win = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(n_fft) / float(n_fft))
    spec = np.abs(rfft(seg_mid * win))
    freqs = np.linspace(0.0, sample_rate / 2.0, spec.size)

    def _harmonic_score(cand_f0: float) -> float:
        if cand_f0 < 50.0 or cand_f0 > 1800.0:
            return -1.0
        score = 0.0
        for k in range(1, 9):
            fk = cand_f0 * k
            if fk >= sample_rate * 0.48:
                break
            b = int(round(fk * n_fft / sample_rate))
            lo = max(1, b - 2)
            hi = min(spec.size, b + 3)
            score += float(np.max(spec[lo:hi])) / (k ** 0.45)
        # Penalize sub-harmonics that have no energy at fundamental or odd partials
        b1 = int(round(cand_f0 * n_fft / sample_rate))
        e1 = float(np.max(spec[max(1, b1 - 2) : min(spec.size, b1 + 3)]))
        b2 = int(round(2.0 * cand_f0 * n_fft / sample_rate))
        e2 = float(np.max(spec[max(1, b2 - 2) : min(spec.size, b2 + 3)])) if b2 < spec.size else 0.0
        if e1 < 0.06 * e2:
            score *= 0.6
        return score

    # Check for classic 2nd-harmonic lock (e.g. saxophone/brass where 2*f0 > f0):
    # if BOTH 0.5*f0 and 1.5*f0 (the 3rd harmonic of half-f0) carry clear energy, true fundamental is 0.5*f0.
    half_f0 = f0_est * 0.5
    if half_f0 >= 55.0:
        b_h1 = int(round(half_f0 * n_fft / sample_rate))
        b_h3 = int(round(3.0 * half_f0 * n_fft / sample_rate))
        b_h2 = int(round(f0_est * n_fft / sample_rate))
        e_h2 = float(np.max(spec[max(1, b_h2 - 2) : min(spec.size, b_h2 + 3)])) + 1e-8
        e_h1 = float(np.max(spec[max(1, b_h1 - 2) : min(spec.size, b_h1 + 3)]))
        e_h3 = float(np.max(spec[max(1, b_h3 - 2) : min(spec.size, b_h3 + 3)])) if b_h3 < spec.size else 0.0
        if e_h1 >= 0.12 * e_h2 and e_h3 >= 0.06 * e_h2:
            f0_est = half_f0

    # Only override YIN if octave candidate is clearly stronger AND YIN wasn't ultra-confident
    s_base = _harmonic_score(f0_est)
    s_half = _harmonic_score(f0_est * 0.5)
    s_dbl = _harmonic_score(f0_est * 2.0)
    if s_dbl > s_base * 1.18 and conf_est < 0.92:
        f0_est *= 2.0
    elif s_half > s_base * 1.32 and conf_est < 0.85:
        f0_est *= 0.5

    # Fine parabolic refinement around top fundamental/harmonic peak
    best_fine = f0_est
    b1 = int(round(f0_est * n_fft / sample_rate))
    if 2 <= b1 < spec.size - 2:
        window_slice = spec[b1 - 2 : b1 + 3]
        pk = b1 - 2 + int(np.argmax(window_slice))
        if 1 <= pk < spec.size - 1 and spec[pk] > 0.1 * float(np.max(spec)):
            a, b, c = spec[pk - 1], spec[pk], spec[pk + 1]
            denom = a - 2.0 * b + c
            delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
            cand = (pk + float(np.clip(delta, -0.5, 0.5))) * sample_rate / n_fft
            if abs(cand - f0_est) / f0_est < 0.04:
                best_fine = cand

    return best_fine, conf_est, np.array(contour, dtype=np.float64)


@dataclass
class TargetAnalysis:
    """Complete acoustic & spectral analysis of a target audio clip."""

    audio: np.ndarray
    sample_rate: int
    duration_s: float
    note_off_s: float
    f0_hz: float
    pitch_confidence: float
    pitch_contour_hz: np.ndarray
    target_rms: float
    raw_trimmed_rms: float
    stft_short: np.ndarray  # log(1 + mag), n_fft=256
    stft_long: np.ndarray  # log(1 + mag), n_fft=1024
    stft_fast: np.ndarray  # log(1 + 10*mag), n_fft=512 (fast search)
    mel_fast_fb: np.ndarray  # [32, 257]
    mel_fast_lin: np.ndarray  # log1p(mel * 12.0), [n_frames, 32]
    mel_fast_log: np.ndarray  # log(mel + floor), [n_frames, 32]
    mel_fast_floor: float
    log_mel: np.ndarray  # [n_frames, 40]
    mfcc_mean: np.ndarray  # [13]
    rms_env: np.ndarray  # normalized [0..1]
    centroid_env: np.ndarray  # normalized spectral centroid trajectory
    centroid_fast_env: np.ndarray  # 512-pt spectral centroid trajectory
    harmonic_amps: np.ndarray  # [16] relative amplitudes at k*f0
    harmonic_attack_amps: np.ndarray  # [16] in first 120 ms
    harmonic_sustain_amps: np.ndarray  # [16] in steady region
    sub_octave_amp: float  # relative amplitude at 0.5*f0
    inharmonic_ratios: list[tuple[float, float]]  # [(ratio_to_f0, rel_amp), ...]
    odd_even_ratio: float
    attack_time_s: float
    decay_ratio: float  # sustain / peak RMS
    brightness_decay: float  # sustain centroid / attack centroid
    mel_fb: np.ndarray


def analyze_target(audio: np.ndarray, sample_rate: int = 16000) -> TargetAnalysis:
    x, dur, raw_trimmed_rms = _trim_and_normalize_with_rms(audio, sample_rate)
    f0_hz, conf, contour = estimate_pitch(x, sample_rate)
    target_rms = float(np.sqrt(np.mean(x * x))) + 1e-8

    mel_fb = build_mel_filterbank(sample_rate, n_fft=1024, n_mels=40)
    mel_fast_fb = build_mel_filterbank(sample_rate, n_fft=512, n_mels=32)
    mag_short = stft_mag(x, n_fft=256, hop=128)
    mag_long = stft_mag(x, n_fft=1024, hop=256)
    mag_fast = stft_mag(x, n_fft=512, hop=256)
    stft_short = np.log1p(mag_short * 10.0)
    stft_long = np.log1p(mag_long * 10.0)
    stft_fast = np.log1p(mag_fast * 10.0)

    mel_power = np.maximum(mag_long @ mel_fb.T, 1e-8)
    log_mel = np.log(mel_power + 1e-5)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :13]
    mfcc_mean = np.mean(mfcc, axis=0)

    mel_fast_raw = np.maximum(mag_fast @ mel_fast_fb.T, 0.0)
    mel_fast_floor = (float(np.max(mel_fast_raw)) + 1e-8) * 0.003  # -50 dB perceptual floor
    mel_fast_lin = np.log1p(mel_fast_raw * 12.0)
    mel_fast_log = np.log(mel_fast_raw + mel_fast_floor)

    env = rms_envelope(x, frame_len=256, hop=128)
    env_peak = float(np.max(env)) + 1e-8
    env_norm = env / env_peak

    # Spectral centroid over long-STFT and fast-STFT frames
    freqs_long = np.linspace(0.0, sample_rate / 2.0, mag_long.shape[1])
    mag_sum = np.sum(mag_long, axis=1) + 1e-8
    centroid_hz = (mag_long @ freqs_long) / mag_sum
    cent_scale = max(f0_hz * 12.0, 2000.0)
    centroid_env = np.clip(centroid_hz / cent_scale, 0.0, 1.0)

    freqs_fast = np.linspace(0.0, sample_rate / 2.0, mag_fast.shape[1])
    cent_fast_hz = (mag_fast @ freqs_fast) / (np.sum(mag_fast, axis=1) + 1e-8)
    centroid_fast_env = np.clip(cent_fast_hz / cent_scale, 0.0, 1.0)

    # Estimate attack time & note-off time from RMS envelope
    peak_idx = int(np.argmax(env_norm))
    attack_time_s = float(peak_idx * 128) / float(sample_rate)
    n_env = env_norm.size
    mid_lo = min(n_env - 1, max(peak_idx + 1, int(n_env * 0.35)))
    mid_hi = min(n_env, max(mid_lo + 1, int(n_env * 0.72)))
    sustain_rms = float(np.mean(env_norm[mid_lo:mid_hi]))
    decay_ratio = float(np.clip(sustain_rms, 0.0, 1.0))

    # Estimate note-off point: if the tail is still sustaining strongly, keep note held to the end
    tail_lo = max(mid_hi, int(n_env * 0.88))
    tail_rms = float(np.mean(env_norm[tail_lo:]))
    if tail_rms >= 0.35 or (sustain_rms > 0.25 and tail_rms >= sustain_rms * 0.70):
        note_off_s = dur
    else:
        note_off_s = dur * 0.80
        if sustain_rms > 0.12 and n_env > 12:
            drop = np.flatnonzero(env_norm[mid_lo:] < sustain_rms * 0.55)
            if drop.size > 0:
                off_frame = mid_lo + int(drop[0])
                note_off_s = float(np.clip(off_frame * 128 / sample_rate, dur * 0.35, dur * 0.94))

    # Brightness decay (sustain vs attack centroid)
    atk_frames = max(1, min(mag_long.shape[0], int(0.12 * sample_rate / 256)))
    atk_cent = float(np.mean(centroid_hz[:atk_frames])) + 1e-6
    sus_start = min(mag_long.shape[0] - 1, atk_frames)
    sus_end = max(sus_start + 1, int(mag_long.shape[0] * 0.75))
    sus_cent = float(np.mean(centroid_hz[sus_start:sus_end]))
    brightness_decay = float(np.clip(sus_cent / atk_cent, 0.05, 2.0))

    # High-resolution harmonic & inharmonic partial analysis
    def _extract_partials(seg: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
        n_fft_p = 4096
        if seg.size < n_fft_p:
            seg_p = np.pad(seg, (0, n_fft_p - seg.size))
        else:
            seg_p = seg[:n_fft_p]
        w = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(n_fft_p) / float(n_fft_p))
        sp = np.abs(rfft(seg_p * w))
        sp_max = float(np.max(sp)) + 1e-8
        sp_norm = sp / sp_max
        harms = np.zeros(16, dtype=np.float64)
        for k in range(1, 17):
            fk = f0_hz * k
            if fk >= sample_rate * 0.48:
                break
            b = int(round(fk * n_fft_p / sample_rate))
            harms[k - 1] = float(np.max(sp_norm[max(1, b - 2) : min(sp.size, b + 3)]))

        # Find strongest inharmonic spectral peaks (ratio to f0 not close to integer)
        inharm: list[tuple[float, float]] = []
        for b in range(3, sp.size - 3):
            if sp_norm[b] < 0.08:
                continue
            if sp_norm[b] >= sp_norm[b - 1] and sp_norm[b] >= sp_norm[b + 1]:
                freq = b * sample_rate / float(n_fft_p)
                ratio = freq / max(f0_hz, 20.0)
                if 0.45 <= ratio <= 16.0:
                    nearest_int = round(ratio)
                    if abs(ratio - nearest_int) > 0.09:
                        inharm.append((float(ratio), float(sp_norm[b])))
        inharm.sort(key=lambda pair: pair[1], reverse=True)
        # Deduplicate close ratios
        dedup: list[tuple[float, float]] = []
        for r_val, amp_val in inharm:
            if all(abs(r_val - prev_r) > 0.14 for prev_r, _ in dedup):
                dedup.append((r_val, amp_val))
            if len(dedup) >= 6:
                break
        return harms, dedup

    harm_all, inharm_all = _extract_partials(x)
    atk_n = min(x.size, int(0.14 * sample_rate))
    harm_atk, inharm_atk = _extract_partials(x[:atk_n])
    sus_lo = min(x.size - 1, int(0.18 * sample_rate))
    sus_hi = min(x.size, max(sus_lo + 1024, int(0.75 * sample_rate)))
    harm_sus, _ = _extract_partials(x[sus_lo:sus_hi])

    odd_e = float(np.sum(harm_all[0::2])) + 1e-6
    even_e = float(np.sum(harm_all[1::2])) + 1e-6
    odd_even_ratio = odd_e / even_e

    # Merge attack & overall inharmonic peaks
    inharm_merged = list(inharm_all)
    for r_val, amp_val in inharm_atk:
        if all(abs(r_val - pr) > 0.14 for pr, _ in inharm_merged):
            inharm_merged.append((r_val, amp_val * 0.9))
    inharm_merged.sort(key=lambda pair: pair[1], reverse=True)

    # Explicit 0.5x sub-octave detector (Moog sub-oscillator / organ 16' drawbar)
    n_fft_sub = 4096
    seg_sub = x[: min(x.size, n_fft_sub)]
    if seg_sub.size < n_fft_sub:
        seg_sub = np.pad(seg_sub, (0, n_fft_sub - seg_sub.size))
    w_sub = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(n_fft_sub) / float(n_fft_sub))
    sp_sub = np.abs(rfft(seg_sub * w_sub))
    b_sub = int(round(0.5 * f0_hz * n_fft_sub / sample_rate))
    b_f0 = int(round(f0_hz * n_fft_sub / sample_rate))
    e_f0 = float(np.max(sp_sub[max(1, b_f0 - 2) : min(sp_sub.size, b_f0 + 3)])) + 1e-8
    sub_octave_amp = (
        float(np.max(sp_sub[max(1, b_sub - 2) : min(sp_sub.size, b_sub + 3)])) / e_f0
        if b_sub >= 2
        else 0.0
    )

    return TargetAnalysis(
        audio=x,
        sample_rate=sample_rate,
        duration_s=dur,
        note_off_s=note_off_s,
        f0_hz=f0_hz,
        pitch_confidence=conf,
        pitch_contour_hz=contour,
        target_rms=target_rms,
        raw_trimmed_rms=raw_trimmed_rms,
        stft_short=stft_short,
        stft_long=stft_long,
        stft_fast=stft_fast,
        mel_fast_fb=mel_fast_fb,
        mel_fast_lin=mel_fast_lin,
        mel_fast_log=mel_fast_log,
        mel_fast_floor=mel_fast_floor,
        log_mel=log_mel,
        mfcc_mean=mfcc_mean,
        rms_env=env_norm,
        centroid_env=centroid_env,
        centroid_fast_env=centroid_fast_env,
        harmonic_amps=harm_all,
        harmonic_attack_amps=harm_atk,
        harmonic_sustain_amps=harm_sus,
        sub_octave_amp=sub_octave_amp,
        inharmonic_ratios=inharm_merged[:6],
        odd_even_ratio=odd_even_ratio,
        attack_time_s=attack_time_s,
        decay_ratio=decay_ratio,
        brightness_decay=brightness_decay,
        mel_fb=mel_fb,
    )


@dataclass
class FastEvalTarget:
    """Compact downsampled (8 kHz, 512-pt STFT -> 15.6 Hz bass bins) target for fast inner-loop evaluations."""

    sample_rate: int
    n_samples: int
    duration_s: float
    note_off_s: float
    f0_hz: float
    target_rms: float
    stft_mag_log: np.ndarray  # [n_frames, 257] log1p(10*mag), n_fft=512, hop=192
    mel_fb: np.ndarray  # [32, 257]
    mel_lin: np.ndarray  # [n_frames, 32] log1p(12*mel)
    mel_log: np.ndarray  # [n_frames, 32] log(mel + floor)
    mel_floor: float
    rms_env: np.ndarray  # [n_frames_env]
    rms_env_centered: np.ndarray
    rms_env_norm: float
    centroid_env: np.ndarray  # [n_frames]
    freqs: np.ndarray  # [257]


def build_fast_eval_target(target: TargetAnalysis) -> FastEvalTarget:
    """Build 2x-decimated (8 kHz) search target preserving 15.6 Hz bass resolution and exact note_off_s."""
    x_full = target.audio
    n2 = x_full.size // 2
    x_ds = 0.5 * (x_full[0 : 2 * n2 : 2] + x_full[1 : 2 * n2 : 2])
    sr_ds = target.sample_rate // 2
    dur_ds = float(n2) / float(sr_ds)
    t_rms = float(np.sqrt(np.mean(x_ds * x_ds))) + 1e-8

    mel_fb = build_mel_filterbank(sr_ds, n_fft=512, n_mels=32, fmin=40.0, fmax=sr_ds * 0.48)
    mag = stft_mag(x_ds, n_fft=512, hop=192)
    stft_log = np.log1p(mag * 10.0)
    mel_raw = np.maximum(mag @ mel_fb.T, 0.0)
    mel_floor = (float(np.max(mel_raw)) + 1e-8) * 0.003
    mel_lin = np.log1p(mel_raw * 12.0)
    mel_log = np.log(mel_raw + mel_floor)

    env = rms_envelope(x_ds, frame_len=128, hop=64)
    env_norm = env / (float(np.max(env)) + 1e-8)
    env_c = env_norm - float(np.mean(env_norm))
    env_n = float(np.linalg.norm(env_c)) + 1e-8

    freqs = np.linspace(0.0, sr_ds / 2.0, mag.shape[1])
    cent_hz = (mag @ freqs) / (np.sum(mag, axis=1) + 1e-8)
    cent_env = np.clip(cent_hz / max(target.f0_hz * 10.0, 1600.0), 0.0, 1.0)

    return FastEvalTarget(
        sample_rate=sr_ds,
        n_samples=n2,
        duration_s=dur_ds,
        note_off_s=min(target.note_off_s, dur_ds),
        f0_hz=target.f0_hz,
        target_rms=t_rms,
        stft_mag_log=stft_log,
        mel_fb=mel_fb,
        mel_lin=mel_lin,
        mel_log=mel_log,
        mel_floor=mel_floor,
        rms_env=env_norm,
        rms_env_centered=env_c,
        rms_env_norm=env_n,
        centroid_env=cent_env,
        freqs=freqs,
    )


def compute_fast_loss_ds(fast: FastEvalTarget, cand_audio: np.ndarray) -> float:
    """Ultra-fast RMS-aligned perceptual loss at 8 kHz (512-pt STFT + 32-band -50 dB Mel + EnvCorr)."""
    y = np.asarray(cand_audio, dtype=np.float64)
    n = fast.n_samples
    if y.size < n:
        y = np.pad(y, (0, n - y.size))
    elif y.size > n:
        y = y[:n]
    c_rms = float(np.sqrt(np.mean(y * y)))
    if c_rms < 1e-7:
        return 20.0
    y = y * (fast.target_rms / c_rms)

    mag = stft_mag(y, n_fft=512, hop=192)
    stft_l1 = float(np.mean(np.abs(np.log1p(mag * 10.0) - fast.stft_mag_log)))
    mel_raw = np.maximum(mag @ fast.mel_fb.T, 0.0)
    mel_lin_l1 = float(np.mean(np.abs(np.log1p(mel_raw * 12.0) - fast.mel_lin)))
    mel_log_l1 = float(np.mean(np.abs(np.log(mel_raw + fast.mel_floor) - fast.mel_log)))

    env = rms_envelope(y, frame_len=128, hop=64)
    env_norm = env / (float(np.max(env)) + 1e-8)
    env_l1 = float(np.mean(np.abs(env_norm - fast.rms_env)))
    ec = env_norm - float(np.mean(env_norm))
    en = float(np.linalg.norm(ec)) + 1e-8
    env_corr = float(np.dot(ec, fast.rms_env_centered) / (en * fast.rms_env_norm))

    cent_hz = (mag @ fast.freqs) / (np.sum(mag, axis=1) + 1e-8)
    cent_env = np.clip(cent_hz / max(fast.f0_hz * 10.0, 1600.0), 0.0, 1.0)
    cent_l1 = float(np.mean(np.abs(cent_env - fast.centroid_env)))

    return 1.15 * mel_lin_l1 + 0.45 * mel_log_l1 + 2.80 * stft_l1 + 2.00 * env_l1 + 0.35 * (1.0 - env_corr) + 0.85 * cent_l1


def compute_fast_loss(target: TargetAnalysis, cand_audio: np.ndarray) -> float:
    """Fast RMS-aligned perceptual search objective (single 512-pt STFT + 32-band -50 dB Mel)."""
    y = np.asarray(cand_audio, dtype=np.float64)
    n = target.audio.size
    if y.size < n:
        y = np.pad(y, (0, n - y.size))
    elif y.size > n:
        y = y[:n]
    c_rms = float(np.sqrt(np.mean(y * y)))
    if c_rms < 1e-7:
        return 20.0
    y = y * (target.target_rms / c_rms)

    mag_fast = stft_mag(y, n_fft=512, hop=256)
    stft_l1 = float(np.mean(np.abs(np.log1p(mag_fast * 10.0) - target.stft_fast)))
    mel_raw = np.maximum(mag_fast @ target.mel_fast_fb.T, 0.0)
    mel_lin_l1 = float(np.mean(np.abs(np.log1p(mel_raw * 12.0) - target.mel_fast_lin)))
    mel_log_l1 = float(np.mean(np.abs(np.log(mel_raw + target.mel_fast_floor) - target.mel_fast_log)))

    env = rms_envelope(y, frame_len=256, hop=128)
    env_norm = env / (float(np.max(env)) + 1e-8)
    env_l1 = float(np.mean(np.abs(env_norm - target.rms_env)))

    freqs_fast = np.linspace(0.0, target.sample_rate / 2.0, mag_fast.shape[1])
    cent_hz = (mag_fast @ freqs_fast) / (np.sum(mag_fast, axis=1) + 1e-8)
    cent_env = np.clip(cent_hz / max(target.f0_hz * 12.0, 2000.0), 0.0, 1.0)
    cent_l1 = float(np.mean(np.abs(cent_env - target.centroid_fast_env)))

    return 1.15 * mel_lin_l1 + 0.45 * mel_log_l1 + 2.60 * stft_l1 + 2.20 * env_l1 + 0.90 * cent_l1


def compute_audio_metrics(target: TargetAnalysis, cand_audio: np.ndarray) -> dict[str, float]:
    """Compute objective RMS-aligned spectral, perceptual, and temporal similarity metrics."""
    y = np.asarray(cand_audio, dtype=np.float64)
    n = target.audio.size
    if y.size < n:
        y = np.pad(y, (0, n - y.size))
    elif y.size > n:
        y = y[:n]

    c_rms = float(np.sqrt(np.mean(y * y)))
    if c_rms < 1e-7:
        return {
            "loss": 20.0,
            "mr_stft": 5.0,
            "log_mel_l1": 10.0,
            "perceptual_mel_l1": 10.0,
            "mfcc_cosine": 0.0,
            "env_corr": 0.0,
            "env_l1": 1.0,
            "centroid_l1": 1.0,
            "match_score": 0.0,
        }
    y = y * (target.target_rms / c_rms)

    mag_short = stft_mag(y, n_fft=256, hop=128)
    mag_long = stft_mag(y, n_fft=1024, hop=256)
    stft_short = np.log1p(mag_short * 10.0)
    stft_long = np.log1p(mag_long * 10.0)

    mr_short = float(np.mean(np.abs(stft_short - target.stft_short)))
    mr_long = float(np.mean(np.abs(stft_long - target.stft_long)))
    mr_stft = 0.5 * (mr_short + mr_long)

    mel_power = np.maximum(mag_long @ target.mel_fb.T, 1e-8)
    log_mel = np.log(mel_power + 1e-5)
    log_mel_l1 = float(np.mean(np.abs(log_mel - target.log_mel)))

    # Perceptual -50 dB floored Log-Mel L1 (immune to inaudible -90 dB noise floor)
    t_mel_lin = np.maximum(np.exp(target.log_mel) - 1e-5, 0.0)
    p_floor = (float(np.max(t_mel_lin)) + 1e-8) * 0.003
    perceptual_mel_l1 = float(np.mean(np.abs(np.log(mel_power + p_floor) - np.log(t_mel_lin + p_floor))))

    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :13]
    mfcc_mean = np.mean(mfcc, axis=0)
    denom = float(np.linalg.norm(mfcc_mean) * np.linalg.norm(target.mfcc_mean)) + 1e-8
    mfcc_cos = float(np.dot(mfcc_mean, target.mfcc_mean) / denom)

    env = rms_envelope(y, frame_len=256, hop=128)
    env_norm = env / (float(np.max(env)) + 1e-8)
    env_l1 = float(np.mean(np.abs(env_norm - target.rms_env)))
    t_c = target.rms_env - float(np.mean(target.rms_env))
    y_c = env_norm - float(np.mean(env_norm))
    corr_denom = float(np.linalg.norm(t_c) * np.linalg.norm(y_c))
    env_corr = float(np.dot(t_c, y_c) / corr_denom) if corr_denom > 1e-8 else 1.0

    freqs_long = np.linspace(0.0, target.sample_rate / 2.0, mag_long.shape[1])
    cent_hz = (mag_long @ freqs_long) / (np.sum(mag_long, axis=1) + 1e-8)
    cent_env = np.clip(cent_hz / max(target.f0_hz * 12.0, 2000.0), 0.0, 1.0)
    cent_l1 = float(np.mean(np.abs(cent_env - target.centroid_env)))

    # Unified perceptual objective (tracks audible harmonic accuracy & envelope without -90 dB bias)
    mel_lin_l1 = float(np.mean(np.abs(np.log1p(mel_power * 12.0) - np.log1p(t_mel_lin * 12.0))))
    loss = 1.15 * mel_lin_l1 + 0.45 * perceptual_mel_l1 + 2.60 * mr_stft + 2.20 * env_l1 + 0.90 * cent_l1
    match_score = float(100.0 * math.exp(-0.55 * loss))

    return {
        "loss": loss,
        "mr_stft": mr_stft,
        "log_mel_l1": log_mel_l1,
        "perceptual_mel_l1": perceptual_mel_l1,
        "mfcc_cosine": mfcc_cos,
        "env_corr": env_corr,
        "env_l1": env_l1,
        "centroid_l1": cent_l1,
        "match_score": match_score,
    }
