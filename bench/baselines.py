from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np

from synth_match.algorithms import get_algorithm
from synth_match.bank import canonical_archetype_bank
from synth_match.features import TargetAnalysis, analyze_target, compute_audio_metrics
from synth_match.patch import DX7Operator, DX7Patch
from synth_match.solver import fit_carrier_eg
from synth_match.synth import render_patch


@dataclass
class BaselineResult:
    patch: DX7Patch
    metrics: dict[str, float]
    solve_time_ms: float
    n_evals: int


def baseline_sine_env(audio: np.ndarray, sample_rate: int = 16000) -> BaselineResult:
    """Trivial floor: pitch-matched pure sine with analytically fitted amplitude envelope."""
    t0 = time.perf_counter()
    target = analyze_target(audio, sample_rate=sample_rate)
    c_rates, c_levels = fit_carrier_eg(target)
    ops = [DX7Operator(output_level=0) for _ in range(6)]
    ops[0] = DX7Operator(eg_rates=c_rates, eg_levels=c_levels, output_level=99, freq_coarse=1)
    patch = DX7Patch(name="SINE ENV  ", algorithm=32, feedback=0, operators=ops)
    y = render_patch(
        patch, f0_hz=target.f0_hz, duration_s=target.duration_s, note_off_s=target.note_off_s, sample_rate=sample_rate, normalize_peak=True
    )
    metrics = compute_audio_metrics(target, y)
    return BaselineResult(patch=patch, metrics=metrics, solve_time_ms=(time.perf_counter() - t0) * 1000.0, n_evals=1)


_BANK_CACHE: list[tuple[DX7Patch, np.ndarray, np.ndarray]] | None = None


def _get_bank_features(sample_rate: int = 16000) -> list[tuple[DX7Patch, np.ndarray, np.ndarray]]:
    global _BANK_CACHE
    if _BANK_CACHE is not None:
        return _BANK_CACHE
    feats: list[tuple[DX7Patch, np.ndarray, np.ndarray]] = []
    for p in canonical_archetype_bank():
        y = render_patch(p, f0_hz=261.625565, duration_s=1.0, note_off_s=0.78, sample_rate=sample_rate, normalize_peak=True)
        ana = analyze_target(y, sample_rate=sample_rate)
        feats.append((p, ana.mfcc_mean, ana.rms_env))
    _BANK_CACHE = feats
    return feats


def baseline_nearest_bank(audio: np.ndarray, sample_rate: int = 16000) -> BaselineResult:
    """Retrieval-only baseline (mirrors preset-embedding lookup like DBraun/SynAPSE)."""
    t0 = time.perf_counter()
    target = analyze_target(audio, sample_rate=sample_rate)
    bank_feats = _get_bank_features(sample_rate)
    best_patch = bank_feats[0][0]
    best_dist = float("inf")
    for p, mfcc_m, rms_m in bank_feats:
        cos_d = 1.0 - float(
            np.dot(mfcc_m, target.mfcc_mean)
            / (np.linalg.norm(mfcc_m) * np.linalg.norm(target.mfcc_mean) + 1e-8)
        )
        # Resample envelope to common length 32
        e1 = np.interp(np.linspace(0, 1, 32), np.linspace(0, 1, rms_m.size), rms_m)
        e2 = np.interp(np.linspace(0, 1, 32), np.linspace(0, 1, target.rms_env.size), target.rms_env)
        env_d = float(np.mean(np.abs(e1 - e2)))
        dist = cos_d + 0.6 * env_d
        if dist < best_dist:
            best_dist = dist
            best_patch = p
    y = render_patch(
        best_patch,
        f0_hz=target.f0_hz,
        duration_s=target.duration_s,
        note_off_s=target.note_off_s,
        sample_rate=sample_rate,
        normalize_peak=True,
    )
    metrics = compute_audio_metrics(target, y)
    return BaselineResult(
        patch=copy.deepcopy(best_patch),
        metrics=metrics,
        solve_time_ms=(time.perf_counter() - t0) * 1000.0,
        n_evals=1,
    )


def baseline_blackbox_de(
    audio: np.ndarray,
    sample_rate: int = 16000,
    budget: int = 240,
    seed: int = 42,
) -> BaselineResult:
    """Unguided black-box evolutionary / random-mutation hill climber (mirrors fmprog/GA)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    target = analyze_target(audio, sample_rate=sample_rate)
    algs = (1, 5, 16, 19, 32)
    ratios = (0, 1, 2, 3, 4, 5, 7, 11, 14)

    def _rand_patch() -> DX7Patch:
        alg = int(rng.choice(algs))
        carriers = set(get_algorithm(alg).carriers)
        ops = []
        for i in range(6):
            is_c = (i + 1) in carriers
            ol = int(rng.integers(72, 100)) if is_c else int(rng.integers(35, 86))
            coarse = 1 if (is_c and i == 0) else int(rng.choice(ratios))
            rates = (
                int(rng.integers(45, 100)),
                int(rng.integers(40, 88)),
                int(rng.integers(30, 78)),
                int(rng.integers(45, 84)),
            )
            levels = (99, int(rng.integers(50, 96)), int(rng.integers(0, 88)), 0)
            ops.append(DX7Operator(eg_rates=rates, eg_levels=levels, output_level=ol, freq_coarse=coarse))
        return DX7Patch(name="BB GA     ", algorithm=alg, feedback=int(rng.integers(0, 8)), operators=ops)

    def _mutate(p: DX7Patch, scale: int) -> DX7Patch:
        q = copy.deepcopy(p)
        for _ in range(int(rng.integers(1, 4))):
            op_i = int(rng.integers(0, 6))
            field_k = int(rng.integers(0, 4))
            op = q.operators[op_i]
            if field_k == 0:
                op.output_level = int(np.clip(op.output_level + rng.integers(-scale, scale + 1), 0, 99))
            elif field_k == 1:
                r = list(op.eg_rates)
                j = int(rng.integers(0, 4))
                r[j] = int(np.clip(r[j] + rng.integers(-scale, scale + 1), 0, 99))
                op.eg_rates = tuple(r)  # type: ignore[assignment]
            elif field_k == 2:
                lv = list(op.eg_levels)
                j = int(rng.integers(1, 3))
                lv[j] = int(np.clip(lv[j] + rng.integers(-scale, scale + 1), 0, 99))
                op.eg_levels = tuple(lv)  # type: ignore[assignment]
            else:
                if rng.random() < 0.35:
                    op.freq_coarse = int(rng.choice(ratios))
                else:
                    q.feedback = int(rng.integers(0, 8))
        return q

    def _eval(p: DX7Patch) -> float:
        y = render_patch(
            p, f0_hz=target.f0_hz, duration_s=target.duration_s, note_off_s=target.note_off_s, sample_rate=sample_rate
        )
        return compute_audio_metrics(target, y)["loss"]

    # Initial random population of 40, then (1+1)-ES with shrinking mutation scale
    best_p = _rand_patch()
    best_l = _eval(best_p)
    n_evals = 1
    for _ in range(39):
        cand = _rand_patch()
        l = _eval(cand)
        n_evals += 1
        if l < best_l:
            best_l = l
            best_p = cand

    while n_evals < budget:
        frac = (n_evals - 40) / max(1, budget - 40)
        scale = int(round(18 * (1.0 - 0.75 * frac)))
        cand = _mutate(best_p, max(3, scale))
        l = _eval(cand)
        n_evals += 1
        if l < best_l:
            best_l = l
            best_p = cand

    y = render_patch(
        best_p,
        f0_hz=target.f0_hz,
        duration_s=target.duration_s,
        note_off_s=target.note_off_s,
        sample_rate=sample_rate,
        normalize_peak=True,
    )
    metrics = compute_audio_metrics(target, y)
    return BaselineResult(patch=best_p, metrics=metrics, solve_time_ms=(time.perf_counter() - t0) * 1000.0, n_evals=n_evals)
