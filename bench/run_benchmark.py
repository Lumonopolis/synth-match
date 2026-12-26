from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.baselines import baseline_blackbox_de, baseline_nearest_bank, baseline_sine_env
from bench.corpus import (
    BenchmarkTarget,
    build_in_domain_corpus,
    build_out_of_model_corpus,
    build_real_cc0_corpus,
)
from synth_match.features import analyze_target, compute_audio_metrics
from synth_match.patch import DX7Operator, DX7Patch
from synth_match.solver import ExpressiveLayer, _get_bank_index, fit_expressive_patch, fit_patch
from synth_match.synth import midi_to_hz, render_patch


def _cents_error(est_hz: float, true_hz: float) -> float:
    return abs(1200.0 * math.log2(max(est_hz, 1e-6) / max(true_hz, 1e-6)))


def run_suite(targets: list[BenchmarkTarget], label: str) -> dict:
    methods = [
        "sine_env",
        "nearest_bank",
        "blackbox_de",
        "synth_match_no_bank",
        "synth_match",
        "synth_match_master",
    ]
    per_method: dict[str, list[dict]] = {m: [] for m in methods}
    pitch_errors: list[float] = []
    octave_slips = 0

    for idx, t in enumerate(targets, 1):
        ana = analyze_target(t.audio, t.sample_rate)
        c_err = _cents_error(ana.f0_hz, t.true_f0_hz)
        pitch_errors.append(c_err)
        if c_err > 100.0:
            octave_slips += 1

        r_sine = baseline_sine_env(t.audio, t.sample_rate)
        r_bank = baseline_nearest_bank(t.audio, t.sample_rate)
        r_bb = baseline_blackbox_de(t.audio, t.sample_rate, budget=240, seed=100 + idx)
        r_nobank = fit_patch(t.audio, t.sample_rate, use_bank=False, mode="standard")
        r_ours = fit_patch(t.audio, t.sample_rate, use_bank=True, mode="standard")
        r_master = fit_patch(t.audio, t.sample_rate, use_bank=True, mode="master")

        for name, res in [
            ("sine_env", r_sine),
            ("nearest_bank", r_bank),
            ("blackbox_de", r_bb),
            ("synth_match_no_bank", r_nobank),
            ("synth_match", r_ours),
            ("synth_match_master", r_master),
        ]:
            per_method[name].append(
                {
                    "id": t.id,
                    "family": t.family,
                    "algorithm": res.patch.algorithm,
                    "feedback": res.patch.feedback,
                    "mr_stft": res.metrics["mr_stft"],
                    "log_mel_l1": res.metrics["log_mel_l1"],
                    "perceptual_mel_l1": res.metrics["perceptual_mel_l1"],
                    "mfcc_cosine": res.metrics["mfcc_cosine"],
                    "env_corr": res.metrics["env_corr"],
                    "match_score": res.metrics["match_score"],
                    "loss": res.metrics["loss"],
                    "solve_time_ms": res.solve_time_ms,
                    "n_evals": res.n_evals,
                }
            )

    summary: dict[str, dict] = {}
    for m in methods:
        rows = per_method[m]
        summary[m] = {
            "mr_stft": float(np.mean([r["mr_stft"] for r in rows])),
            "log_mel_l1": float(np.mean([r["log_mel_l1"] for r in rows])),
            "perceptual_mel_l1": float(np.mean([r["perceptual_mel_l1"] for r in rows])),
            "mfcc_cosine": float(np.mean([r["mfcc_cosine"] for r in rows])),
            "env_corr": float(np.mean([r["env_corr"] for r in rows])),
            "match_score": float(np.mean([r["match_score"] for r in rows])),
            "loss": float(np.mean([r["loss"] for r in rows])),
            "median_ms": float(statistics.median([r["solve_time_ms"] for r in rows])),
            "mean_evals": float(np.mean([r["n_evals"] for r in rows])),
        }

    families = sorted({t.family for t in targets})
    by_family: dict[str, dict] = {}
    for fam in families:
        by_family[fam] = {}
        for m in ("nearest_bank", "blackbox_de", "synth_match_no_bank", "synth_match", "synth_match_master"):
            f_rows = [r for r in per_method[m] if r["family"] == fam]
            by_family[fam][m] = {
                "mr_stft": float(np.mean([r["mr_stft"] for r in f_rows])),
                "perceptual_mel_l1": float(np.mean([r["perceptual_mel_l1"] for r in f_rows])),
                "log_mel_l1": float(np.mean([r["log_mel_l1"] for r in f_rows])),
                "mfcc_cosine": float(np.mean([r["mfcc_cosine"] for r in f_rows])),
                "env_corr": float(np.mean([r["env_corr"] for r in f_rows])),
            }

    return {
        "label": label,
        "n_targets": len(targets),
        "pitch_median_cents": float(statistics.median(pitch_errors)),
        "pitch_p90_cents": float(np.percentile(pitch_errors, 90)),
        "octave_slips": octave_slips,
        "octave_slip_rate": octave_slips / max(1, len(targets)),
        "summary": summary,
        "by_family": by_family,
        "per_target": per_method,
    }


def _make_expr_op(
    ol: int,
    coarse: int = 1,
    fine: int = 0,
    detune: int = 7,
    rates: tuple[int, int, int, int] = (96, 62, 44, 64),
    levels: tuple[int, int, int, int] = (99, 86, 65, 0),
    kvs: int = 0,
    bp: int = 39,
    ld: int = 0,
    rd: int = 0,
    lc: int = 0,
    rc: int = 1,
    krs: int = 0,
) -> DX7Operator:
    return DX7Operator(
        output_level=ol,
        freq_coarse=coarse,
        freq_fine=fine,
        detune=detune,
        eg_rates=rates,
        eg_levels=levels,
        key_vel_sens=kvs,
        kbd_break_point=bp,
        kbd_left_depth=ld,
        kbd_right_depth=rd,
        kbd_left_curve=lc,
        kbd_right_curve=rc,
        kbd_rate_scaling=krs,
    )


def _rms_db(x: np.ndarray) -> float:
    return 20.0 * math.log10(float(np.sqrt(np.mean(x * x))) + 1e-9)


def run_expressive_suite(sample_rate: int = 16000) -> dict:
    """Regime 4: Expressive Multi-Velocity & Multi-Octave Cloning (8 ground-truth DX7 instruments).

    Train layers: 5 recordings = (base, 1.0), (base, 0.65), (base, 0.30), (base-12, 1.0), (base+12, 1.0).
    Held-out evaluation grid: 4 unseen (midi, velocity) pairs = (base-12, 0.30), (base-12, 0.65),
    (base+12, 0.30), (base+12, 0.65) plus full 3x3 grid diagnostics.
    """
    specs: list[tuple[str, str, int, DX7Patch]] = [
        ("expr_epiano", "epiano", 60, DX7Patch(
            name="EXP EP    ", algorithm=5, feedback=3, operators=[
                _make_expr_op(99, 1, 0, 7, (97, 56, 36, 62), (99, 86, 52, 0), kvs=2, bp=39, ld=0, rd=18, krs=2),
                _make_expr_op(74, 1, 0, 7, (96, 68, 48, 66), (99, 76, 22, 0), kvs=5, bp=39, ld=0, rd=36, krs=3),
                _make_expr_op(86, 1, 0, 10, (97, 58, 38, 62), (99, 84, 48, 0), kvs=2, bp=39, ld=0, rd=20, krs=2),
                _make_expr_op(68, 14, 0, 7, (99, 84, 68, 76), (99, 46, 0, 0), kvs=6, bp=39, ld=0, rd=45, krs=3),
                _make_expr_op(80, 1, 0, 4, (97, 56, 36, 62), (99, 82, 46, 0), kvs=1, bp=39, ld=0, rd=14, krs=2),
                _make_expr_op(62, 1, 0, 7, (96, 70, 52, 68), (99, 70, 18, 0), kvs=4, bp=39, ld=0, rd=30, krs=2),
            ],
        )),
        ("expr_brass", "brass", 60, DX7Patch(
            name="EXP BRASS ", algorithm=22, feedback=6, operators=[
                _make_expr_op(96, 1, 0, 7, (76, 56, 42, 64), (99, 92, 82, 0), kvs=2, bp=39, ld=0, rd=12, krs=1),
                _make_expr_op(82, 1, 0, 7, (70, 58, 44, 64), (99, 88, 74, 0), kvs=5, bp=39, ld=0, rd=34, krs=1),
                _make_expr_op(92, 1, 0, 10, (74, 56, 42, 64), (99, 90, 80, 0), kvs=2, bp=39, ld=0, rd=14, krs=1),
                _make_expr_op(84, 1, 0, 4, (74, 56, 42, 64), (99, 90, 78, 0), kvs=2, bp=39, ld=0, rd=16, krs=1),
                _make_expr_op(78, 2, 0, 7, (72, 60, 46, 64), (99, 86, 70, 0), kvs=4, bp=39, ld=0, rd=28, krs=1),
                _make_expr_op(84, 1, 0, 7, (68, 58, 44, 64), (99, 90, 78, 0), kvs=6, bp=39, ld=0, rd=40, krs=2),
            ],
        )),
        ("expr_bass", "bass", 48, DX7Patch(
            name="EXP BASS  ", algorithm=16, feedback=6, operators=[
                _make_expr_op(99, 1, 0, 7, (99, 64, 46, 74), (99, 86, 56, 0), kvs=2, bp=27, ld=0, rd=10, krs=2),
                _make_expr_op(80, 1, 0, 7, (99, 76, 58, 76), (99, 74, 24, 0), kvs=5, bp=27, ld=0, rd=32, krs=3),
                _make_expr_op(74, 2, 0, 7, (99, 80, 62, 78), (99, 68, 16, 0), kvs=5, bp=27, ld=0, rd=38, krs=3),
                _make_expr_op(66, 1, 0, 7, (99, 82, 66, 80), (99, 58, 10, 0), kvs=4, bp=27, ld=0, rd=28, krs=2),
                _make_expr_op(76, 3, 0, 7, (99, 80, 64, 78), (99, 66, 14, 0), kvs=6, bp=27, ld=0, rd=42, krs=3),
                _make_expr_op(70, 1, 0, 7, (99, 84, 68, 80), (99, 56, 8, 0), kvs=5, bp=27, ld=0, rd=35, krs=2),
            ],
        )),
        ("expr_bell", "bell", 67, DX7Patch(
            name="EXP BELL  ", algorithm=7, feedback=4, operators=[
                _make_expr_op(98, 1, 0, 7, (99, 50, 36, 48), (99, 84, 32, 0), kvs=2, bp=46, ld=0, rd=16, krs=3),
                _make_expr_op(80, 3, 50, 7, (99, 58, 44, 54), (99, 74, 18, 0), kvs=5, bp=46, ld=0, rd=40, krs=4),
                _make_expr_op(88, 1, 0, 10, (99, 52, 38, 50), (99, 80, 26, 0), kvs=2, bp=46, ld=0, rd=18, krs=3),
                _make_expr_op(76, 2, 76, 7, (99, 60, 46, 56), (99, 70, 14, 0), kvs=5, bp=46, ld=0, rd=44, krs=4),
                _make_expr_op(72, 5, 0, 7, (99, 66, 52, 60), (99, 62, 8, 0), kvs=6, bp=46, ld=0, rd=50, krs=4),
                _make_expr_op(70, 1, 0, 7, (99, 68, 54, 62), (99, 58, 0, 0), kvs=4, bp=46, ld=0, rd=36, krs=3),
            ],
        )),
        ("expr_pluck", "pluck", 60, DX7Patch(
            name="EXP PLUCK ", algorithm=1, feedback=5, operators=[
                _make_expr_op(99, 1, 0, 7, (99, 66, 50, 68), (99, 78, 16, 0), kvs=2, bp=39, ld=0, rd=14, krs=3),
                _make_expr_op(78, 1, 0, 7, (99, 78, 64, 76), (99, 66, 6, 0), kvs=6, bp=39, ld=0, rd=42, krs=4),
                _make_expr_op(88, 1, 0, 10, (99, 68, 52, 68), (99, 74, 12, 0), kvs=2, bp=39, ld=0, rd=18, krs=3),
                _make_expr_op(74, 2, 0, 7, (99, 80, 66, 78), (99, 60, 0, 0), kvs=5, bp=39, ld=0, rd=38, krs=4),
                _make_expr_op(66, 3, 0, 7, (99, 84, 70, 80), (99, 52, 0, 0), kvs=5, bp=39, ld=0, rd=44, krs=3),
                _make_expr_op(64, 1, 0, 7, (99, 86, 72, 82), (99, 46, 0, 0), kvs=4, bp=39, ld=0, rd=32, krs=3),
            ],
        )),
        ("expr_clav", "clav", 57, DX7Patch(
            name="EXP CLAV  ", algorithm=19, feedback=6, operators=[
                _make_expr_op(98, 1, 0, 7, (99, 68, 52, 72), (99, 78, 22, 0), kvs=3, bp=36, ld=0, rd=16, krs=3),
                _make_expr_op(80, 2, 0, 7, (99, 76, 60, 76), (99, 70, 12, 0), kvs=6, bp=36, ld=0, rd=36, krs=3),
                _make_expr_op(72, 3, 0, 7, (99, 82, 66, 80), (99, 60, 4, 0), kvs=5, bp=36, ld=0, rd=40, krs=3),
                _make_expr_op(88, 1, 0, 9, (99, 68, 52, 72), (99, 76, 18, 0), kvs=3, bp=36, ld=0, rd=18, krs=3),
                _make_expr_op(84, 2, 0, 5, (99, 72, 56, 74), (99, 72, 14, 0), kvs=3, bp=36, ld=0, rd=22, krs=3),
                _make_expr_op(78, 1, 0, 7, (99, 78, 62, 78), (99, 66, 8, 0), kvs=6, bp=36, ld=0, rd=42, krs=3),
            ],
        )),
        ("expr_pad", "pad", 60, DX7Patch(
            name="EXP PAD   ", algorithm=21, feedback=4, operators=[
                _make_expr_op(94, 1, 0, 7, (54, 46, 38, 50), (99, 94, 88, 0), kvs=2, bp=39, ld=0, rd=10, krs=0),
                _make_expr_op(88, 1, 0, 11, (52, 46, 38, 50), (99, 92, 86, 0), kvs=2, bp=39, ld=0, rd=14, krs=0),
                _make_expr_op(74, 1, 0, 7, (50, 48, 40, 50), (99, 90, 82, 0), kvs=5, bp=39, ld=0, rd=32, krs=1),
                _make_expr_op(86, 2, 0, 4, (52, 46, 38, 50), (99, 90, 82, 0), kvs=2, bp=39, ld=0, rd=16, krs=0),
                _make_expr_op(78, 3, 0, 9, (50, 48, 40, 50), (99, 86, 76, 0), kvs=3, bp=39, ld=0, rd=26, krs=1),
                _make_expr_op(72, 1, 0, 7, (48, 48, 40, 50), (99, 86, 74, 0), kvs=5, bp=39, ld=0, rd=36, krs=1),
            ],
        )),
        ("expr_reed", "organ_wind", 62, DX7Patch(
            name="EXP REED  ", algorithm=20, feedback=5, operators=[
                _make_expr_op(96, 1, 0, 7, (82, 58, 44, 66), (99, 92, 84, 0), kvs=2, bp=41, ld=0, rd=12, krs=1),
                _make_expr_op(90, 1, 0, 10, (80, 58, 44, 66), (99, 90, 82, 0), kvs=2, bp=41, ld=0, rd=14, krs=1),
                _make_expr_op(80, 2, 0, 7, (76, 62, 46, 66), (99, 88, 76, 0), kvs=5, bp=41, ld=0, rd=34, krs=2),
                _make_expr_op(82, 2, 0, 5, (78, 60, 46, 66), (99, 86, 74, 0), kvs=3, bp=41, ld=0, rd=20, krs=1),
                _make_expr_op(74, 1, 0, 7, (76, 62, 48, 68), (99, 82, 66, 0), kvs=4, bp=41, ld=0, rd=28, krs=2),
                _make_expr_op(72, 3, 0, 7, (76, 64, 50, 68), (99, 78, 60, 0), kvs=5, bp=41, ld=0, rd=38, krs=2),
            ],
        )),
    ]

    methods = ["static_single", "calibrated_single", "expressive_multilayer"]
    per_method: dict[str, list[dict]] = {m: [] for m in methods}
    dur = 0.85
    note_off = 0.66

    for tid, fam, base_midi, gt_patch in specs:
        train_specs = [
            (base_midi, 1.00),
            (base_midi, 0.65),
            (base_midi, 0.30),
            (base_midi - 12, 1.00),
            (base_midi + 12, 1.00),
        ]
        held_out_specs = [
            (base_midi - 12, 0.30),
            (base_midi - 12, 0.65),
            (base_midi + 12, 0.30),
            (base_midi + 12, 0.65),
        ]
        # Render raw (unnormalized) audio so carrier velocity/KLS loudness dynamics are preserved
        ref_raw = render_patch(
            gt_patch,
            f0_hz=midi_to_hz(base_midi),
            duration_s=dur,
            note_off_s=note_off,
            sample_rate=sample_rate,
            velocity=1.0,
            normalize_peak=False,
        )
        ref_peak = float(np.max(np.abs(ref_raw))) + 1e-8
        ref_audio = ref_raw * (0.92 / ref_peak)

        train_layers: list[ExpressiveLayer] = []
        for midi, vel in train_specs:
            raw = render_patch(
                gt_patch,
                f0_hz=midi_to_hz(midi),
                duration_s=dur,
                note_off_s=note_off,
                sample_rate=sample_rate,
                velocity=vel,
                normalize_peak=False,
            )
            train_layers.append(
                ExpressiveLayer(
                    audio=raw * (0.92 / ref_peak),
                    sample_rate=sample_rate,
                    velocity=vel,
                    midi_note=float(midi),
                )
            )

        held_out_refs: list[tuple[int, float, np.ndarray, float]] = []
        for midi, vel in held_out_specs:
            raw = render_patch(
                gt_patch,
                f0_hz=midi_to_hz(midi),
                duration_s=dur,
                note_off_s=note_off,
                sample_rate=sample_rate,
                velocity=vel,
                normalize_peak=False,
            )
            scaled = raw * (0.92 / ref_peak)
            rel_db = _rms_db(scaled) - _rms_db(ref_audio)
            held_out_refs.append((midi, vel, scaled, rel_db))

        r_static = fit_patch(
            ref_audio, sample_rate, use_bank=True, mode="standard", expressive=False
        )
        r_calib = fit_patch(
            ref_audio, sample_rate, use_bank=True, mode="standard", expressive=True
        )
        r_expr = fit_expressive_patch(train_layers, use_bank=True, mode="standard")

        for mname, patch, ms in [
            ("static_single", r_static.patch, r_static.solve_time_ms),
            ("calibrated_single", r_calib.patch, r_calib.solve_time_ms),
            ("expressive_multilayer", r_expr.patch, r_expr.solve_time_ms),
        ]:
            # Reference loudness of candidate patch at (base_midi, 1.0)
            cand_ref_raw = render_patch(
                patch,
                f0_hz=midi_to_hz(base_midi),
                duration_s=dur,
                note_off_s=note_off,
                sample_rate=sample_rate,
                velocity=1.0,
                normalize_peak=False,
            )
            cand_ref_db = _rms_db(cand_ref_raw)

            stfts: list[float] = []
            pmels: list[float] = []
            db_errs: list[float] = []
            for midi, vel, tgt_y, tgt_rel_db in held_out_refs:
                ana = analyze_target(tgt_y, sample_rate)
                cand_raw = render_patch(
                    patch,
                    f0_hz=midi_to_hz(midi),
                    duration_s=dur,
                    note_off_s=note_off,
                    sample_rate=sample_rate,
                    velocity=vel,
                    normalize_peak=False,
                )
                met = compute_audio_metrics(ana, cand_raw)
                stfts.append(met["mr_stft"])
                pmels.append(met["perceptual_mel_l1"])
                cand_rel_db = _rms_db(cand_raw) - cand_ref_db
                db_errs.append(abs(cand_rel_db - tgt_rel_db))

            per_method[mname].append(
                {
                    "id": tid,
                    "family": fam,
                    "heldout_mr_stft": float(np.mean(stfts)),
                    "heldout_pmel_l1": float(np.mean(pmels)),
                    "dyn_range_db_mae": float(np.mean(db_errs)),
                    "solve_time_ms": float(ms),
                }
            )

    summary = {}
    for m in methods:
        rows = per_method[m]
        summary[m] = {
            "heldout_mr_stft": float(np.mean([r["heldout_mr_stft"] for r in rows])),
            "heldout_pmel_l1": float(np.mean([r["heldout_pmel_l1"] for r in rows])),
            "dyn_range_db_mae": float(np.mean([r["dyn_range_db_mae"] for r in rows])),
            "median_ms": float(statistics.median([r["solve_time_ms"] for r in rows])),
        }

    return {
        "label": "Regime 4: Expressive Multi-Velocity & Multi-Octave Cloning (8 instruments, 32 held-out notes)",
        "n_instruments": len(specs),
        "n_heldout_notes": len(specs) * 4,
        "summary": summary,
        "per_instrument": per_method,
    }


def _print_report(res: dict) -> None:
    print(f"\n=== {res['label']} (n={res['n_targets']}) ===")
    print(
        f"Pitch median error: {res['pitch_median_cents']:.2f} cents | "
        f"p90: {res['pitch_p90_cents']:.2f} cents | "
        f"octave slips: {res['octave_slips']}/{res['n_targets']} ({res['octave_slip_rate']*100:.1f}%)"
    )
    print(f"{'Method':<22} {'MR-STFT':>8} {'pMelL1':>8} {'LogMel':>8} {'MFCCcos':>8} {'EnvCorr':>8} {'Score':>7} {'MedMs':>7} {'Evals':>6}")
    print("-" * 92)
    for m, s in res["summary"].items():
        print(
            f"{m:<22} {s['mr_stft']:>8.4f} {s['perceptual_mel_l1']:>8.4f} {s['log_mel_l1']:>8.4f} "
            f"{s['mfcc_cosine']:>8.4f} {s['env_corr']:>8.4f} "
            f"{s['match_score']:>6.1f}% {s['median_ms']:>7.0f} {s['mean_evals']:>6.0f}"
        )

    ours = res["summary"]["synth_match"]
    master = res["summary"]["synth_match_master"]
    best_base_stft = min(res["summary"][b]["mr_stft"] for b in ("sine_env", "nearest_bank", "blackbox_de"))
    best_base_pmel = min(res["summary"][b]["perceptual_mel_l1"] for b in ("sine_env", "nearest_bank", "blackbox_de"))
    gain_stft = (best_base_stft - ours["mr_stft"]) / best_base_stft * 100.0
    gain_pmel = (best_base_pmel - ours["perceptual_mel_l1"]) / best_base_pmel * 100.0
    mgain_stft = (best_base_stft - master["mr_stft"]) / best_base_stft * 100.0
    mgain_pmel = (best_base_pmel - master["perceptual_mel_l1"]) / best_base_pmel * 100.0
    print(f"Standard vs strongest baseline: MR-STFT -{gain_stft:.1f}% | pMel -{gain_pmel:.1f}%")
    print(f"Master   vs strongest baseline: MR-STFT -{mgain_stft:.1f}% | pMel -{mgain_pmel:.1f}%")


def _print_expressive_report(res: dict) -> None:
    print(f"\n=== {res['label']} ===")
    print(f"{'Method':<24} {'HeldOut STFT':>13} {'HeldOut pMel':>13} {'Dyn dB MAE':>11} {'MedMs':>7}")
    print("-" * 74)
    for m, s in res["summary"].items():
        print(
            f"{m:<24} {s['heldout_mr_stft']:>13.4f} {s['heldout_pmel_l1']:>13.4f} "
            f"{s['dyn_range_db_mae']:>10.2f}dB {s['median_ms']:>7.0f}"
        )


def main() -> None:
    # Pre-warm bank descriptor cache once so target #1 isn't charged startup cost
    _get_bank_index()

    in_dom = build_in_domain_corpus()
    oom = build_out_of_model_corpus()
    real_cc0 = build_real_cc0_corpus()

    res_in = run_suite(in_dom, "Regime 1: Held-Out In-Domain DX7 (48 patches, 8 families)")
    res_oom = run_suite(oom, "Regime 2: Out-of-Model Acoustic & Analog (24 targets)")
    res_real = run_suite(real_cc0, "Regime 3: Real Recorded CC0 Studio Audio (12 WAVs, 44.1/48 kHz)")
    res_expr = run_expressive_suite()

    _print_report(res_in)
    _print_report(res_oom)
    _print_report(res_real)
    _print_expressive_report(res_expr)

    out_dir = ROOT / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "benchmark_v2.json"
    out_path.write_text(
        json.dumps(
            {
                "in_domain": res_in,
                "out_of_model": res_oom,
                "real_cc0": res_real,
                "expressive_multilayer": res_expr,
            },
            indent=2,
        )
    )
    print(f"\nSaved full 4-regime benchmark results to {out_path}")


if __name__ == "__main__":
    main()
