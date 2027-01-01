from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from synth_match import (
    DX7Operator,
    DX7Patch,
    canonical_archetype_bank,
    dump_vced,
    dump_vmem,
    get_algorithm,
    render_patch,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TS_DIST = PROJECT_ROOT / "packages" / "synth-match-core" / "dist" / "index.js"


def test_python_typescript_sysex_and_32_algorithm_waveform_parity() -> None:
    """Verify bit-exact VCED/VMEM SysEx bytes and <1e-5 waveform parity across ALL 32 DX7 algorithms."""
    assert TS_DIST.exists(), f"Build TS core first: {TS_DIST}"

    # Build 32 test patches covering all 32 DX7 algorithms (including Alg 4 & 6 multi-op feedback loops + Pitch EG)
    test_patches: list[DX7Patch] = []
    for alg_id in range(1, 33):
        alg = get_algorithm(alg_id)
        carriers = set(alg.carriers)
        ops = [
            DX7Operator(
                eg_rates=(96, 62, 44, 66),
                eg_levels=(99, 86, 60, 0),
                output_level=94 if (i + 1) in carriers else 72,
                freq_coarse=1 + (i % 4),
                freq_fine=(i * 17) % 100,
                detune=5 + (i % 5),
                key_vel_sens=i % 4,
            )
            for i in range(6)
        ]
        peg_lv = (62, 50, 50, 50) if alg_id % 7 == 0 else (50, 50, 50, 50)
        test_patches.append(
            DX7Patch(
                name=f"PARITY {alg_id:02d} ",
                algorithm=alg_id,
                feedback=(alg_id % 8),
                pitch_eg_rates=(99, 84, 70, 80),
                pitch_eg_levels=peg_lv,
                operators=ops,
            )
        )

    vmem_py = dump_vmem(test_patches)
    vced_py = dump_vced(test_patches[18])

    node_script = f"""
import * as core from {json.dumps(str(TS_DIST))};
const vmemIn = new Uint8Array({json.dumps(list(vmem_py))});
const patches = core.parseSyx(vmemIn, true);
const vmemOut = Array.from(core.dumpVmem(patches));
const vcedOut = Array.from(core.dumpVced(patches[18]));
const renders = patches.map((p) =>
  Array.from(core.renderPatch(p, {{ f0Hz: 261.625565, durationS: 0.25, noteOffS: 0.19, sampleRate: 16000, normalizePeak: false }}))
);
process.stdout.write(JSON.stringify({{ vmemOut, vcedOut, renders }}));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)

    assert bytes(data["vmemOut"]) == vmem_py, "VMEM 4104-byte SysEx mismatch between Python and TypeScript"
    assert bytes(data["vcedOut"]) == vced_py, "VCED 163-byte SysEx mismatch between Python and TypeScript"

    max_diff = 0.0
    for alg_id, (patch, ts_wave) in enumerate(zip(test_patches, data["renders"]), 1):
        py_wave = render_patch(
            patch, f0_hz=261.625565, duration_s=0.25, note_off_s=0.19, sample_rate=16000, normalize_peak=False
        )
        ts_arr = np.asarray(ts_wave, dtype=np.float64)
        diff = float(np.max(np.abs(py_wave - ts_arr)))
        max_diff = max(max_diff, diff)
        assert diff < 1e-6, f"Alg {alg_id} Python/TS waveform parity diff {diff:.3e} >= 1e-6"

    assert max_diff < 1e-6


def test_python_typescript_canonical_bank_exact_bytes() -> None:
    py_bank = dump_vmem(canonical_archetype_bank())
    node_script = f"""
import * as core from {json.dumps(str(TS_DIST))};
process.stdout.write(JSON.stringify(Array.from(core.dumpVmem(core.canonicalArchetypeBank()))));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True, check=True)
    ts_bank = bytes(json.loads(proc.stdout))
    assert ts_bank == py_bank


def test_python_typescript_expressive_kls_krs_velocity_parity() -> None:
    """Verify <1e-6 waveform parity with KLS (all 4 curves), KRS (0..7), soft/hard velocity, & Pitch EG."""
    assert TS_DIST.exists(), f"Build TS core first: {TS_DIST}"
    patch = DX7Patch(
        name="EXPR PARIT",
        algorithm=5,
        feedback=6,
        pitch_eg_rates=(99, 86, 72, 80),
        pitch_eg_levels=(58, 50, 50, 50),
        operators=[
            DX7Operator(
                eg_rates=(97, 60, 42, 62), eg_levels=(99, 86, 52, 0), output_level=99,
                freq_coarse=1, kbd_break_point=39, kbd_left_depth=18, kbd_right_depth=24,
                kbd_left_curve=0, kbd_right_curve=1, kbd_rate_scaling=3, key_vel_sens=2,
            ),
            DX7Operator(
                eg_rates=(98, 72, 54, 68), eg_levels=(99, 76, 18, 0), output_level=80,
                freq_coarse=2, kbd_break_point=39, kbd_left_depth=26, kbd_right_depth=46,
                kbd_left_curve=2, kbd_right_curve=1, kbd_rate_scaling=4, key_vel_sens=6,
            ),
            DX7Operator(
                eg_rates=(96, 58, 40, 60), eg_levels=(99, 82, 48, 0), output_level=88,
                freq_coarse=1, detune=10, kbd_break_point=45, kbd_left_depth=12, kbd_right_depth=30,
                kbd_left_curve=3, kbd_right_curve=0, kbd_rate_scaling=2, key_vel_sens=3,
            ),
            DX7Operator(
                eg_rates=(99, 82, 66, 74), eg_levels=(99, 54, 0, 0), output_level=72,
                freq_coarse=7, kbd_break_point=39, kbd_left_depth=20, kbd_right_depth=55,
                kbd_left_curve=1, kbd_right_curve=1, kbd_rate_scaling=5, key_vel_sens=7,
            ),
            DX7Operator(eg_rates=(98, 66, 48, 66), eg_levels=(99, 78, 30, 0), output_level=0, freq_coarse=1),
            DX7Operator(eg_rates=(98, 76, 60, 72), eg_levels=(99, 64, 0, 0), output_level=0, freq_coarse=1),
        ],
    )
    vced = dump_vced(patch)
    cases = [
        (130.81278, 0.30),  # C3 pp
        (261.625565, 0.65), # C4 mf
        (523.25113, 1.00),  # C5 ff
        (1046.50226, 0.45), # C6 mp
    ]
    node_script = f"""
import * as core from {json.dumps(str(TS_DIST))};
const p = core.parseSyx(new Uint8Array({json.dumps(list(vced))}), true)[0];
const cases = {json.dumps(cases)};
const out = cases.map(([f0, vel]) =>
  Array.from(core.renderPatch(p, {{ f0Hz: f0, durationS: 0.35, noteOffS: 0.26, sampleRate: 16000, velocity: vel, normalizePeak: false }}))
);
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True, check=True)
    ts_waves = json.loads(proc.stdout)
    for (f0, vel), ts_w in zip(cases, ts_waves):
        py_w = render_patch(
            patch, f0_hz=f0, duration_s=0.35, note_off_s=0.26, sample_rate=16000, velocity=vel, normalize_peak=False
        )
        diff = float(np.max(np.abs(py_w - np.asarray(ts_w, dtype=np.float64))))
        assert diff < 1e-6, f"Expressive parity diff {diff:.3e} at f0={f0}, vel={vel}"

    # Verify audible velocity timbre bloom (ff brighter & louder than pp)
    w_pp = render_patch(patch, f0_hz=261.625565, duration_s=0.35, sample_rate=16000, velocity=0.25, normalize_peak=False)
    w_ff = render_patch(patch, f0_hz=261.625565, duration_s=0.35, sample_rate=16000, velocity=1.0, normalize_peak=False)
    rms_pp = float(np.sqrt(np.mean(w_pp * w_pp)))
    rms_ff = float(np.sqrt(np.mean(w_ff * w_ff)))
    assert rms_ff > rms_pp * 1.5, f"Expected strong velocity dynamics, got ff={rms_ff:.4f} vs pp={rms_pp:.4f}"


def test_python_typescript_end_to_end_fit_patch_parity() -> None:
    """Verify bit-exact .syx and <1e-6 waveform parity across standard and master modes."""
    from synth_match import fit_patch

    assert TS_DIST.exists(), f"Build TS core first: {TS_DIST}"
    src_patch = canonical_archetype_bank()[0]
    audio = render_patch(src_patch, f0_hz=261.625565, duration_s=0.65, note_off_s=0.50, sample_rate=16000, normalize_peak=True)

    for mode in ("standard", "master"):
        py_res = fit_patch(audio, sample_rate=16000, mode=mode, patch_name="PARITY")
        py_syx = dump_vced(py_res.patch)
        node_script = f"""
import * as core from {json.dumps(str(TS_DIST))};
const src = core.canonicalArchetypeBank()[0];
const audio = core.renderPatch(src, {{ f0Hz: 261.625565, durationS: 0.65, noteOffS: 0.50, sampleRate: 16000, normalizePeak: true }});
const res = core.fitPatch(audio, 16000, {{ mode: {json.dumps(mode)}, patchName: "PARITY" }});
process.stdout.write(JSON.stringify({{ syx: Array.from(core.dumpVced(res.patch)), wave: Array.from(res.renderedAudio) }}));
"""
        proc = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True, check=True)
        ts = json.loads(proc.stdout)
        assert bytes(ts["syx"]) == py_syx, f"Py↔TS {mode} fit_patch .syx mismatch"
        diff = float(np.max(np.abs(py_res.rendered_audio - np.asarray(ts["wave"], dtype=np.float64))))
        assert diff < 1e-6, f"Py↔TS {mode} fit_patch waveform diff {diff:.3e} >= 1e-6"
