from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .algorithms import get_algorithm
from .features import load_wav, save_wav
from .solver import ExpressiveLayer, fit_expressive_patch, fit_patch
from .synth import midi_to_hz, render_patch
from .sysex import load_syx, save_vced, save_vmem


def _parse_layer_spec(spec: str) -> tuple[str, float, float | None]:
    parts = spec.split(":")
    nums: list[float] = []
    while len(parts) > 1 and len(nums) < 2:
        tail = parts[-1].strip()
        if not tail:
            parts.pop()
            nums.append(float("nan"))
            continue
        try:
            nums.append(float(tail))
            parts.pop()
        except ValueError:
            break
    wav_path = ":".join(parts)
    if not wav_path:
        raise ValueError(f"Invalid --layer specification '{spec}': missing WAV path")
    nums.reverse()
    vel = nums[0] if len(nums) >= 1 and nums[0] == nums[0] else 1.0
    midi_v = nums[1] if len(nums) >= 2 and nums[1] == nums[1] else None
    if not (0.05 <= vel <= 1.0):
        raise ValueError(
            f"Invalid --layer velocity {vel:g} in '{spec}': expected [0.05, 1.0] (syntax: path[:velocity[:midi]])"
        )
    if midi_v is not None and not (0.0 <= midi_v <= 127.0):
        raise ValueError(f"Invalid --layer MIDI note {midi_v:g} in '{spec}': expected [0, 127]")
    return wav_path, vel, midi_v


def _cmd_fit(args: argparse.Namespace) -> int:
    mode = "master" if args.master else ("fast" if args.fast else "standard")
    exp_res = None
    exp_extra: dict | None = None
    if args.layers:
        if args.no_expressive:
            raise ValueError("--no-expressive cannot be combined with --layer")
        layers: list[ExpressiveLayer] = []
        seen_paths: set[Path] = set()
        for spec in args.layers:
            wav_p, vel, midi_v = _parse_layer_spec(spec)
            seen_paths.add(Path(wav_p).resolve())
            a, s = load_wav(wav_p, target_sr=16000)
            layers.append(ExpressiveLayer(audio=a, sample_rate=s, velocity=vel, midi_note=midi_v))
        in_resolved = Path(args.input).resolve()
        if in_resolved not in seen_paths:
            a0, s0 = load_wav(args.input, target_sr=16000)
            layers.insert(0, ExpressiveLayer(audio=a0, sample_rate=s0, velocity=1.0, midi_note=None))
        exp_res = fit_expressive_patch(layers, mode=mode, patch_name=args.name, use_bank=not args.no_bank)
        res = exp_res.anchor_result
        patch = exp_res.patch
        exp_extra = {
            "n_layers": len(layers),
            "mean_mr_stft": round(exp_res.mean_mr_stft, 5),
            "mean_perceptual_mel_l1": round(exp_res.mean_perceptual_mel_l1, 5),
            "mean_level_err_db": round(exp_res.mean_level_err_db, 4),
            "layer_metrics": exp_res.layer_metrics,
        }
    else:
        audio, sr = load_wav(args.input, target_sr=16000)
        res = fit_patch(
            audio,
            sample_rate=sr,
            use_bank=not args.no_bank,
            patch_name=args.name,
            mode=mode,
            expressive=not args.no_expressive,
        )
        patch = res.patch
    out_path = Path(args.output)
    if args.bank:
        save_vmem([patch], out_path)
    else:
        save_vced(patch, out_path)

    if args.render:
        save_wav(args.render, res.rendered_audio, sample_rate=res.sample_rate)
    if args.json:
        total_ms = exp_res.solve_time_ms if exp_res is not None else res.solve_time_ms
        total_evals = exp_res.n_evals if exp_res is not None else res.n_evals
        payload: dict = {
            "patch": patch.to_dict(),
            "mode": mode,
            "f0_hz": round(res.f0_hz, 3),
            "midi_note": res.midi_note,
            "cents_offset": round(res.cents_offset, 2),
            "metrics": {k: round(v, 5) for k, v in res.metrics.items()},
            "solve_time_ms": round(total_ms, 1),
            "n_evals": total_evals,
        }
        if exp_extra is not None:
            payload["expressive"] = exp_extra
        Path(args.json).write_text(json.dumps(payload, indent=2))

    if exp_res is not None:
        print(
            f"Matched {exp_extra['n_layers']} layers -> {out_path} [{mode}] | Alg {patch.algorithm} FB {patch.feedback} "
            f"| Mean MR-STFT {exp_res.mean_mr_stft:.3f} | Mean pMel {exp_res.mean_perceptual_mel_l1:.3f} "
            f"| Dyn MAE {exp_res.mean_level_err_db:.2f} dB | {exp_res.solve_time_ms:.0f} ms ({exp_res.n_evals} evals)"
        )
    else:
        print(
            f"Matched {args.input} -> {out_path} [{mode}] | Alg {patch.algorithm} FB {patch.feedback} "
            f"| F0 {res.f0_hz:.2f} Hz (MIDI {res.midi_note}) "
            f"| Score {res.metrics['match_score']:.1f}% | MR-STFT {res.metrics['mr_stft']:.3f} "
            f"| Log-Mel {res.metrics['log_mel_l1']:.3f} | MFCC cos {res.metrics['mfcc_cosine']:.3f} "
            f"| {res.solve_time_ms:.0f} ms ({res.n_evals} evals)"
        )
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    patches = load_syx(args.input)
    if args.voice < 0 or args.voice >= len(patches):
        raise ValueError(f"Voice index {args.voice} out of range (file has {len(patches)} voices)")
    patch = patches[args.voice]
    f0 = args.f0 if args.f0 is not None else midi_to_hz(args.midi)
    audio = render_patch(
        patch,
        f0_hz=f0,
        duration_s=args.duration,
        note_off_s=args.duration * 0.78,
        sample_rate=args.sr,
        velocity=args.velocity,
        normalize_peak=True,
    )
    save_wav(args.output, audio, sample_rate=args.sr)
    print(f"Rendered '{patch.name.strip()}' (Alg {patch.algorithm}) at {f0:.2f} Hz -> {args.output}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    patches = load_syx(args.input)
    if args.voice < 0 or args.voice >= len(patches):
        raise ValueError(f"Voice index {args.voice} out of range (file has {len(patches)} voices)")
    patch = patches[args.voice]
    alg = get_algorithm(patch.algorithm)
    info = {
        "voices_in_file": len(patches),
        "voice_index": args.voice,
        "name": patch.name.strip(),
        "algorithm": patch.algorithm,
        "carriers": list(alg.carriers),
        "modulators": [list(edge) for edge in alg.modulators],
        "feedback": patch.feedback,
        "pitch_eg_rates": list(patch.pitch_eg_rates),
        "pitch_eg_levels": list(patch.pitch_eg_levels),
        "operators": [
            {
                "op": i + 1,
                "role": "carrier" if (i + 1) in alg.carriers else "modulator",
                "output_level": op.output_level,
                "ratio": round(op.freq_ratio, 3) if op.osc_mode == 0 else None,
                "fixed_hz": round(op.fixed_hz, 2) if op.osc_mode == 1 else None,
                "detune": op.detune - 7,
                "eg_rates": list(op.eg_rates),
                "eg_levels": list(op.eg_levels),
                "key_vel_sens": op.key_vel_sens,
                "kbd_break_point": op.kbd_break_point,
                "kbd_left_depth": op.kbd_left_depth,
                "kbd_right_depth": op.kbd_right_depth,
                "kbd_rate_scaling": op.kbd_rate_scaling,
            }
            for i, op in enumerate(patch.operators)
        ],
    }
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="synth-match", description="Audio-to-DX7 FM inverse synthesizer")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="Fit an editable DX7 .syx patch from an audio WAV file")
    p_fit.add_argument("input", help="Input WAV audio file")
    p_fit.add_argument("-o", "--output", required=True, help="Output .syx file path")
    p_fit.add_argument("--bank", action="store_true", help="Write 4,104-byte 32-voice Dexed VMEM bank")
    p_fit.add_argument("--name", default="SYNTHMATCH", help="10-char ASCII DX7 patch name")
    p_fit.add_argument("--render", help="Optional output WAV path for matched audio preview")
    p_fit.add_argument("--json", help="Optional JSON diagnostics output path")
    p_fit.add_argument("--no-bank", action="store_true", help="Disable canonical archetype warm-start bank")
    p_fit.add_argument("--fast", action="store_true", help="Fast live preview budget (~200 ms)")
    p_fit.add_argument("--master", action="store_true", help="Deep Studio Master solve (~2-3 s)")
    p_fit.add_argument("--no-expressive", action="store_true", help="Disable velocity/KLS/KRS playability calibration")
    p_fit.add_argument(
        "--layer",
        dest="layers",
        action="append",
        help="Multi-velocity/pitch layer as path[:velocity[:midi]] (repeatable for expressive multi-layer fitting)",
    )
    p_fit.set_defaults(func=_cmd_fit)

    p_ren = sub.add_parser("render", help="Render a DX7 .syx voice to WAV")
    p_ren.add_argument("input", help="Input .syx file (VCED or VMEM)")
    p_ren.add_argument("-o", "--output", required=True, help="Output WAV path")
    p_ren.add_argument("--voice", type=int, default=0, help="Voice index in bank (default 0)")
    p_ren.add_argument("--midi", type=float, default=60.0, help="MIDI note number (default 60 = C4)")
    p_ren.add_argument("--f0", type=float, default=None, help="Explicit frequency in Hz (overrides --midi)")
    p_ren.add_argument("--velocity", type=float, default=1.0, help="MIDI velocity in [0.05, 1.0] (default 1.0)")
    p_ren.add_argument("--duration", type=float, default=1.2, help="Duration in seconds")
    p_ren.add_argument("--sr", type=int, default=44100, help="Sample rate in Hz")
    p_ren.set_defaults(func=_cmd_render)

    p_ins = sub.add_parser("inspect", help="Inspect a DX7 .syx file as JSON")
    p_ins.add_argument("input", help="Input .syx file")
    p_ins.add_argument("--voice", type=int, default=0, help="Voice index (default 0)")
    p_ins.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"synth-match error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
