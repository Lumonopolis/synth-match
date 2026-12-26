from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from synth_match.features import load_wav
from synth_match.patch import DX7Operator, DX7Patch
from synth_match.synth import midi_to_hz, render_patch


@dataclass
class BenchmarkTarget:
    id: str
    regime: str  # "in_domain_dx7" | "out_of_model" | "real_cc0"
    family: str
    audio: np.ndarray
    sample_rate: int
    true_f0_hz: float
    duration_s: float
    note_off_s: float
    source_patch: DX7Patch | None = None


def _make_op(
    ol: int,
    coarse: int = 1,
    fine: int = 0,
    detune: int = 7,
    rates: tuple[int, int, int, int] = (96, 62, 44, 64),
    levels: tuple[int, int, int, int] = (99, 86, 65, 0),
) -> DX7Operator:
    return DX7Operator(
        output_level=ol,
        freq_coarse=coarse,
        freq_fine=fine,
        detune=detune,
        eg_rates=rates,
        eg_levels=levels,
    )


def build_in_domain_corpus(sample_rate: int = 16000) -> list[BenchmarkTarget]:
    """48 held-out DX7 patches across 8 musical families and 29 distinct DX7 algorithms.

    Strictly patch-disjoint from canonical_archetype_bank() (0 shared names/patches;
    44/48 use 25 algorithms absent from the bank, 4 share an algorithm with distinct parameters).
    """
    specs: list[tuple[str, str, int, float, float, DX7Patch]] = [
        # --- Family 1: Electric Piano (6) ---
        ("dx7_ep_01", "epiano", 60, 1.0, 0.78, DX7Patch(
            name="EP HELD 1 ", algorithm=3, feedback=2, operators=[
                _make_op(99, 1, 0, 7, (97, 58, 38, 60), (99, 86, 54, 0)),
                _make_op(62, 2, 0, 7, (96, 68, 48, 66), (99, 76, 22, 0)),
                _make_op(54, 13, 0, 7, (99, 84, 68, 76), (99, 48, 0, 0)),
                _make_op(84, 1, 0, 10, (97, 56, 36, 60), (99, 84, 48, 0)),
                _make_op(58, 1, 0, 5, (96, 66, 46, 66), (99, 70, 20, 0)),
                _make_op(64, 9, 0, 7, (99, 82, 66, 74), (99, 42, 0, 0)),
            ],
        )),
        ("dx7_ep_02", "epiano", 64, 1.0, 0.78, DX7Patch(
            name="EP HELD 2 ", algorithm=6, feedback=3, operators=[
                _make_op(99, 1, 0, 7, (95, 54, 34, 58), (99, 88, 60, 0)),
                _make_op(58, 1, 0, 7, (95, 64, 44, 62), (99, 74, 24, 0)),
                _make_op(82, 1, 0, 11, (95, 52, 34, 58), (99, 85, 56, 0)),
                _make_op(66, 3, 0, 4, (96, 72, 54, 68), (99, 68, 15, 0)),
                _make_op(74, 1, 0, 7, (98, 76, 58, 70), (99, 62, 10, 0)),
                _make_op(70, 12, 0, 7, (98, 84, 68, 76), (99, 46, 0, 0)),
            ],
        )),
        ("dx7_ep_03", "epiano", 57, 1.0, 0.78, DX7Patch(
            name="EP HELD 3 ", algorithm=21, feedback=2, operators=[
                _make_op(96, 1, 0, 7, (96, 56, 36, 62), (99, 86, 52, 0)),
                _make_op(82, 2, 0, 9, (96, 62, 42, 64), (99, 78, 32, 0)),
                _make_op(62, 1, 0, 7, (96, 68, 48, 66), (99, 74, 20, 0)),
                _make_op(84, 1, 0, 5, (96, 58, 38, 62), (99, 82, 46, 0)),
                _make_op(72, 4, 0, 7, (98, 78, 62, 72), (99, 58, 8, 0)),
                _make_op(66, 8, 0, 7, (98, 82, 66, 74), (99, 48, 0, 0)),
            ],
        )),
        ("dx7_ep_04", "epiano", 67, 1.0, 0.76, DX7Patch(
            name="EP HELD 4 ", algorithm=29, feedback=3, operators=[
                _make_op(98, 1, 0, 7, (97, 58, 38, 62), (99, 86, 58, 0)),
                _make_op(76, 2, 0, 10, (97, 64, 44, 64), (99, 78, 34, 0)),
                _make_op(84, 1, 0, 5, (97, 56, 36, 62), (99, 84, 52, 0)),
                _make_op(64, 3, 0, 7, (97, 70, 52, 68), (99, 70, 18, 0)),
                _make_op(72, 1, 0, 7, (98, 76, 58, 72), (99, 64, 12, 0)),
                _make_op(72, 11, 0, 7, (99, 84, 68, 76), (99, 46, 0, 0)),
            ],
        )),
        ("dx7_ep_05", "epiano", 62, 1.0, 0.78, DX7Patch(
            name="EP HELD 5 ", algorithm=14, feedback=4, operators=[
                _make_op(99, 1, 0, 7, (97, 60, 40, 64), (99, 84, 46, 0)),
                _make_op(68, 2, 0, 7, (97, 68, 50, 68), (99, 74, 24, 0)),
                _make_op(84, 1, 0, 9, (97, 62, 42, 64), (99, 80, 40, 0)),
                _make_op(64, 1, 0, 7, (97, 72, 54, 70), (99, 68, 16, 0)),
                _make_op(58, 5, 0, 7, (98, 80, 64, 74), (99, 52, 0, 0)),
                _make_op(66, 10, 0, 7, (98, 82, 66, 76), (99, 46, 0, 0)),
            ],
        )),
        ("dx7_ep_06", "epiano", 69, 1.0, 0.76, DX7Patch(
            name="EP HELD 6 ", algorithm=23, feedback=2, operators=[
                _make_op(96, 1, 0, 7, (96, 54, 34, 60), (99, 88, 62, 0)),
                _make_op(84, 1, 0, 10, (96, 58, 38, 62), (99, 84, 52, 0)),
                _make_op(60, 2, 0, 7, (96, 68, 48, 66), (99, 72, 20, 0)),
                _make_op(78, 2, 0, 5, (97, 68, 48, 66), (99, 72, 22, 0)),
                _make_op(70, 5, 0, 7, (98, 78, 62, 72), (99, 54, 6, 0)),
                _make_op(68, 7, 0, 7, (98, 82, 66, 76), (99, 46, 0, 0)),
            ],
        )),
        # --- Family 2: FM Bass (6) ---
        ("dx7_bass_01", "bass", 45, 0.9, 0.72, DX7Patch(
            name="BS HELD 1 ", algorithm=17, feedback=5, operators=[
                _make_op(99, 1, 0, 7, (99, 66, 48, 74), (99, 86, 56, 0)),
                _make_op(78, 1, 0, 7, (99, 74, 56, 76), (99, 74, 24, 0)),
                _make_op(70, 2, 0, 7, (99, 78, 62, 78), (99, 64, 14, 0)),
                _make_op(60, 1, 0, 7, (99, 82, 66, 80), (99, 52, 0, 0)),
                _make_op(66, 3, 0, 7, (99, 80, 64, 78), (99, 56, 8, 0)),
                _make_op(58, 2, 0, 7, (99, 84, 68, 80), (99, 44, 0, 0)),
            ],
        )),
        ("dx7_bass_02", "bass", 48, 0.9, 0.72, DX7Patch(
            name="BS HELD 2 ", algorithm=2, feedback=6, operators=[
                _make_op(98, 1, 0, 7, (99, 64, 46, 74), (99, 88, 62, 0)),
                _make_op(76, 1, 0, 7, (99, 74, 58, 76), (99, 74, 28, 0)),
                _make_op(88, 0, 0, 7, (99, 62, 44, 72), (99, 86, 60, 0)),
                _make_op(68, 2, 0, 7, (99, 76, 60, 78), (99, 68, 18, 0)),
                _make_op(60, 1, 0, 7, (99, 80, 64, 78), (99, 54, 0, 0)),
                _make_op(62, 3, 0, 7, (99, 84, 68, 80), (99, 48, 0, 0)),
            ],
        )),
        ("dx7_bass_03", "bass", 43, 0.9, 0.72, DX7Patch(
            name="BS HELD 3 ", algorithm=10, feedback=5, operators=[
                _make_op(99, 1, 0, 7, (99, 68, 50, 74), (99, 84, 48, 0)),
                _make_op(76, 2, 0, 7, (99, 78, 62, 78), (99, 68, 16, 0)),
                _make_op(66, 1, 0, 7, (99, 82, 66, 80), (99, 54, 0, 0)),
                _make_op(86, 1, 0, 9, (99, 66, 48, 74), (99, 82, 46, 0)),
                _make_op(70, 3, 0, 7, (99, 78, 62, 78), (99, 62, 12, 0)),
                _make_op(68, 1, 0, 7, (99, 80, 64, 78), (99, 58, 10, 0)),
            ],
        )),
        ("dx7_bass_04", "bass", 50, 0.9, 0.72, DX7Patch(
            name="BS HELD 4 ", algorithm=18, feedback=6, operators=[
                _make_op(99, 1, 0, 7, (99, 62, 44, 72), (99, 88, 66, 0)),
                _make_op(74, 1, 0, 7, (99, 72, 54, 74), (99, 78, 34, 0)),
                _make_op(72, 2, 0, 7, (99, 74, 58, 76), (99, 72, 24, 0)),
                _make_op(64, 1, 0, 7, (99, 78, 62, 78), (99, 62, 12, 0)),
                _make_op(58, 3, 0, 7, (99, 82, 66, 80), (99, 50, 0, 0)),
                _make_op(54, 4, 0, 7, (99, 84, 68, 80), (99, 44, 0, 0)),
            ],
        )),
        ("dx7_bass_05", "bass", 47, 0.85, 0.70, DX7Patch(
            name="BS HELD 5 ", algorithm=28, feedback=5, operators=[
                _make_op(99, 1, 0, 7, (99, 70, 52, 74), (99, 82, 42, 0)),
                _make_op(80, 2, 0, 7, (99, 80, 64, 78), (99, 66, 12, 0)),
                _make_op(86, 1, 0, 10, (99, 68, 50, 74), (99, 80, 38, 0)),
                _make_op(72, 1, 0, 7, (99, 78, 62, 78), (99, 64, 14, 0)),
                _make_op(68, 3, 0, 7, (99, 82, 66, 80), (99, 54, 0, 0)),
                _make_op(76, 0, 0, 7, (99, 64, 46, 72), (99, 88, 68, 0)),
            ],
        )),
        ("dx7_bass_06", "bass", 52, 0.85, 0.70, DX7Patch(
            name="BS HELD 6 ", algorithm=12, feedback=7, operators=[
                _make_op(98, 1, 0, 7, (99, 66, 48, 74), (99, 86, 56, 0)),
                _make_op(78, 1, 0, 7, (99, 74, 58, 76), (99, 76, 30, 0)),
                _make_op(90, 1, 0, 9, (99, 68, 50, 74), (99, 84, 50, 0)),
                _make_op(70, 2, 0, 7, (99, 78, 62, 78), (99, 66, 16, 0)),
                _make_op(64, 3, 0, 7, (99, 80, 64, 78), (99, 60, 10, 0)),
                _make_op(60, 5, 0, 7, (99, 84, 68, 80), (99, 48, 0, 0)),
            ],
        )),
        # --- Family 3: Brass & Horns (6) ---
        ("dx7_brass_01", "brass", 58, 1.0, 0.80, DX7Patch(
            name="BR HELD 1 ", algorithm=8, feedback=6, operators=[
                _make_op(96, 1, 0, 7, (74, 54, 40, 62), (99, 92, 84, 0)),
                _make_op(74, 1, 0, 7, (68, 56, 42, 62), (99, 88, 76, 0)),
                _make_op(92, 1, 0, 10, (72, 54, 40, 62), (99, 92, 82, 0)),
                _make_op(76, 1, 0, 7, (66, 56, 42, 62), (99, 88, 74, 0)),
                _make_op(66, 2, 0, 7, (68, 58, 44, 64), (99, 82, 64, 0)),
                _make_op(58, 1, 0, 7, (64, 58, 44, 64), (99, 76, 56, 0)),
            ],
        )),
        ("dx7_brass_02", "brass", 62, 1.0, 0.80, DX7Patch(
            name="BR HELD 2 ", algorithm=4, feedback=5, operators=[
                _make_op(96, 1, 0, 7, (78, 58, 42, 64), (99, 92, 82, 0)),
                _make_op(74, 1, 0, 7, (72, 58, 44, 64), (99, 88, 74, 0)),
                _make_op(60, 2, 0, 7, (70, 60, 46, 64), (99, 80, 62, 0)),
                _make_op(92, 1, 0, 9, (76, 56, 42, 64), (99, 92, 82, 0)),
                _make_op(72, 1, 0, 7, (70, 58, 44, 64), (99, 86, 72, 0)),
                _make_op(68, 1, 0, 7, (68, 58, 44, 64), (99, 84, 68, 0)),
            ],
        )),
        ("dx7_brass_03", "brass", 55, 1.0, 0.80, DX7Patch(
            name="BR HELD 3 ", algorithm=15, feedback=6, operators=[
                _make_op(96, 1, 0, 7, (70, 52, 38, 60), (99, 94, 86, 0)),
                _make_op(76, 1, 0, 7, (64, 54, 40, 60), (99, 90, 78, 0)),
                _make_op(90, 1, 0, 11, (70, 52, 38, 60), (99, 92, 84, 0)),
                _make_op(74, 1, 0, 7, (64, 56, 42, 62), (99, 86, 74, 0)),
                _make_op(60, 2, 0, 7, (66, 58, 44, 62), (99, 78, 60, 0)),
                _make_op(58, 3, 0, 7, (66, 60, 46, 64), (99, 74, 54, 0)),
            ],
        )),
        ("dx7_brass_04", "brass", 65, 1.0, 0.78, DX7Patch(
            name="BR HELD 4 ", algorithm=20, feedback=6, operators=[
                _make_op(96, 1, 0, 7, (84, 60, 44, 66), (99, 90, 78, 0)),
                _make_op(90, 1, 0, 10, (84, 60, 44, 66), (99, 90, 76, 0)),
                _make_op(78, 1, 0, 7, (78, 62, 46, 66), (99, 88, 70, 0)),
                _make_op(84, 2, 0, 5, (82, 62, 46, 66), (99, 84, 66, 0)),
                _make_op(68, 1, 0, 7, (78, 64, 48, 68), (99, 80, 60, 0)),
                _make_op(64, 2, 0, 7, (78, 66, 50, 68), (99, 76, 52, 0)),
            ],
        )),
        ("dx7_brass_05", "brass", 60, 1.0, 0.80, DX7Patch(
            name="BR HELD 5 ", algorithm=26, feedback=5, operators=[
                _make_op(92, 1, 0, 7, (76, 56, 42, 64), (99, 92, 84, 0)),
                _make_op(94, 1, 0, 10, (76, 56, 42, 64), (99, 92, 82, 0)),
                _make_op(76, 1, 0, 7, (70, 58, 44, 64), (99, 88, 76, 0)),
                _make_op(88, 1, 0, 4, (74, 56, 42, 64), (99, 90, 80, 0)),
                _make_op(70, 1, 0, 7, (68, 58, 44, 64), (99, 86, 72, 0)),
                _make_op(72, 2, 0, 7, (68, 60, 46, 66), (99, 82, 66, 0)),
            ],
        )),
        ("dx7_brass_06", "brass", 53, 1.0, 0.80, DX7Patch(
            name="BR HELD 6 ", algorithm=13, feedback=7, operators=[
                _make_op(94, 1, 0, 7, (80, 58, 42, 64), (99, 92, 82, 0)),
                _make_op(76, 1, 0, 7, (74, 60, 44, 64), (99, 88, 74, 0)),
                _make_op(94, 1, 0, 10, (78, 58, 42, 64), (99, 92, 82, 0)),
                _make_op(72, 1, 0, 7, (72, 60, 44, 64), (99, 86, 72, 0)),
                _make_op(64, 2, 0, 7, (72, 62, 46, 66), (99, 80, 62, 0)),
                _make_op(74, 1, 0, 7, (70, 60, 46, 66), (99, 84, 68, 0)),
            ],
        )),
        # --- Family 4: Bells & Metallic (6) ---
        ("dx7_bell_01", "bell", 67, 1.1, 0.82, DX7Patch(
            name="BL HELD 1 ", algorithm=24, feedback=3, operators=[
                _make_op(96, 1, 0, 7, (99, 50, 36, 48), (99, 82, 32, 0)),
                _make_op(80, 2, 0, 9, (99, 54, 40, 50), (99, 76, 22, 0)),
                _make_op(84, 1, 0, 5, (99, 52, 38, 50), (99, 78, 26, 0)),
                _make_op(78, 3, 0, 7, (99, 58, 44, 54), (99, 70, 16, 0)),
                _make_op(74, 4, 0, 7, (99, 62, 48, 56), (99, 64, 10, 0)),
                _make_op(80, 3, 50, 7, (99, 60, 46, 54), (99, 72, 18, 0)),
            ],
        )),
        ("dx7_bell_02", "bell", 72, 1.0, 0.80, DX7Patch(
            name="BL HELD 2 ", algorithm=11, feedback=4, operators=[
                _make_op(96, 1, 0, 7, (99, 52, 38, 50), (99, 84, 34, 0)),
                _make_op(76, 1, 41, 7, (99, 60, 46, 54), (99, 74, 18, 0)),
                _make_op(62, 4, 24, 7, (99, 68, 54, 60), (99, 60, 0, 0)),
                _make_op(84, 2, 0, 10, (99, 56, 42, 52), (99, 76, 22, 0)),
                _make_op(74, 2, 76, 7, (99, 64, 50, 58), (99, 66, 12, 0)),
                _make_op(78, 5, 40, 7, (99, 66, 52, 58), (99, 62, 8, 0)),
            ],
        )),
        ("dx7_bell_03", "bell", 64, 1.0, 0.78, DX7Patch(
            name="BL HELD 3 ", algorithm=25, feedback=2, operators=[
                _make_op(98, 1, 0, 7, (99, 54, 40, 52), (99, 82, 28, 0)),
                _make_op(82, 2, 76, 7, (99, 60, 46, 56), (99, 74, 16, 0)),
                _make_op(74, 5, 40, 7, (99, 66, 52, 60), (99, 62, 8, 0)),
                _make_op(80, 1, 0, 10, (99, 56, 42, 54), (99, 78, 22, 0)),
                _make_op(74, 3, 50, 7, (99, 62, 48, 58), (99, 68, 12, 0)),
                _make_op(72, 2, 0, 7, (99, 68, 54, 62), (99, 64, 10, 0)),
            ],
        )),
        ("dx7_bell_04", "bell", 69, 1.0, 0.78, DX7Patch(
            name="BL HELD 4 ", algorithm=30, feedback=4, operators=[
                _make_op(96, 1, 0, 7, (99, 64, 48, 60), (99, 76, 14, 0)),
                _make_op(80, 3, 0, 7, (99, 74, 58, 68), (99, 62, 0, 0)),
                _make_op(88, 1, 0, 9, (99, 66, 50, 62), (99, 74, 12, 0)),
                _make_op(72, 4, 0, 7, (99, 78, 62, 72), (99, 58, 0, 0)),
                _make_op(68, 7, 0, 7, (99, 84, 68, 76), (99, 46, 0, 0)),
                _make_op(70, 6, 0, 7, (99, 82, 66, 74), (99, 48, 0, 0)),
            ],
        )),
        ("dx7_bell_05", "bell", 60, 1.1, 0.80, DX7Patch(
            name="BL HELD 5 ", algorithm=7, feedback=5, operators=[
                _make_op(98, 1, 0, 7, (99, 48, 34, 46), (99, 84, 36, 0)),
                _make_op(82, 1, 41, 7, (99, 54, 40, 50), (99, 78, 22, 0)),
                _make_op(88, 2, 0, 9, (99, 52, 38, 48), (99, 78, 24, 0)),
                _make_op(76, 3, 50, 7, (99, 58, 44, 54), (99, 70, 14, 0)),
                _make_op(72, 2, 76, 7, (99, 62, 48, 56), (99, 64, 10, 0)),
                _make_op(74, 7, 0, 7, (99, 68, 54, 60), (99, 58, 0, 0)),
            ],
        )),
        ("dx7_bell_06", "bell", 76, 0.95, 0.78, DX7Patch(
            name="BL HELD 6 ", algorithm=31, feedback=3, operators=[
                _make_op(96, 1, 0, 7, (99, 56, 42, 54), (99, 80, 26, 0)),
                _make_op(82, 2, 0, 9, (99, 60, 46, 56), (99, 74, 18, 0)),
                _make_op(78, 3, 50, 7, (99, 64, 50, 58), (99, 68, 12, 0)),
                _make_op(72, 5, 0, 7, (99, 70, 56, 64), (99, 58, 4, 0)),
                _make_op(82, 1, 0, 5, (99, 58, 44, 56), (99, 78, 20, 0)),
                _make_op(74, 2, 76, 7, (99, 66, 52, 60), (99, 64, 8, 0)),
            ],
        )),
        # --- Family 5: Pads & Strings (6) ---
        ("dx7_pad_01", "pad", 57, 1.15, 0.84, DX7Patch(
            name="PD HELD 1 ", algorithm=3, feedback=4, operators=[
                _make_op(94, 1, 0, 7, (46, 44, 38, 48), (99, 94, 88, 0)),
                _make_op(68, 1, 0, 7, (42, 44, 38, 48), (99, 90, 82, 0)),
                _make_op(54, 2, 0, 7, (40, 46, 40, 50), (99, 84, 72, 0)),
                _make_op(92, 1, 0, 11, (44, 44, 38, 48), (99, 94, 86, 0)),
                _make_op(66, 2, 0, 4, (42, 44, 38, 48), (99, 88, 78, 0)),
                _make_op(60, 1, 0, 7, (40, 46, 40, 50), (99, 84, 74, 0)),
            ],
        )),
        ("dx7_pad_02", "pad", 60, 1.15, 0.84, DX7Patch(
            name="PD HELD 2 ", algorithm=21, feedback=5, operators=[
                _make_op(94, 1, 0, 7, (50, 46, 38, 50), (99, 94, 88, 0)),
                _make_op(88, 1, 0, 11, (48, 46, 38, 50), (99, 92, 86, 0)),
                _make_op(70, 1, 0, 7, (46, 48, 40, 50), (99, 90, 82, 0)),
                _make_op(86, 2, 0, 3, (48, 46, 38, 50), (99, 90, 82, 0)),
                _make_op(80, 3, 0, 9, (46, 48, 40, 50), (99, 86, 76, 0)),
                _make_op(64, 1, 0, 7, (44, 48, 40, 50), (99, 86, 74, 0)),
            ],
        )),
        ("dx7_pad_03", "pad", 64, 1.1, 0.82, DX7Patch(
            name="PD HELD 3 ", algorithm=23, feedback=3, operators=[
                _make_op(92, 1, 0, 7, (48, 44, 38, 50), (99, 94, 88, 0)),
                _make_op(90, 1, 0, 11, (46, 44, 38, 50), (99, 92, 86, 0)),
                _make_op(66, 2, 0, 7, (44, 46, 40, 50), (99, 86, 76, 0)),
                _make_op(82, 2, 0, 4, (46, 44, 38, 50), (99, 90, 80, 0)),
                _make_op(76, 4, 0, 9, (44, 46, 40, 50), (99, 86, 74, 0)),
                _make_op(62, 1, 0, 7, (42, 46, 40, 50), (99, 84, 72, 0)),
            ],
        )),
        ("dx7_pad_04", "pad", 53, 1.15, 0.84, DX7Patch(
            name="PD HELD 4 ", algorithm=27, feedback=5, operators=[
                _make_op(94, 1, 0, 7, (54, 46, 38, 52), (99, 94, 88, 0)),
                _make_op(92, 1, 0, 10, (52, 46, 38, 52), (99, 92, 86, 0)),
                _make_op(74, 1, 0, 7, (50, 48, 40, 52), (99, 90, 82, 0)),
                _make_op(88, 2, 0, 4, (52, 46, 38, 52), (99, 90, 82, 0)),
                _make_op(64, 1, 0, 7, (48, 48, 40, 52), (99, 86, 76, 0)),
                _make_op(60, 3, 0, 7, (48, 50, 42, 54), (99, 80, 68, 0)),
            ],
        )),
        ("dx7_pad_05", "pad", 62, 1.1, 0.82, DX7Patch(
            name="PD HELD 5 ", algorithm=29, feedback=4, operators=[
                _make_op(94, 1, 0, 7, (44, 44, 38, 48), (99, 94, 88, 0)),
                _make_op(82, 2, 0, 10, (44, 44, 38, 48), (99, 90, 82, 0)),
                _make_op(90, 1, 0, 4, (42, 44, 38, 48), (99, 92, 86, 0)),
                _make_op(64, 1, 0, 7, (42, 46, 40, 50), (99, 86, 76, 0)),
                _make_op(84, 3, 0, 9, (42, 44, 38, 48), (99, 88, 78, 0)),
                _make_op(62, 2, 0, 7, (40, 46, 40, 50), (99, 84, 72, 0)),
            ],
        )),
        ("dx7_pad_06", "pad", 67, 1.1, 0.82, DX7Patch(
            name="PD HELD 6 ", algorithm=9, feedback=5, operators=[
                _make_op(96, 1, 0, 7, (56, 48, 40, 52), (99, 94, 88, 0)),
                _make_op(70, 1, 0, 7, (52, 48, 40, 52), (99, 90, 82, 0)),
                _make_op(90, 1, 0, 11, (54, 48, 40, 52), (99, 92, 86, 0)),
                _make_op(66, 2, 0, 7, (50, 50, 42, 54), (99, 86, 76, 0)),
                _make_op(62, 1, 0, 7, (50, 50, 42, 54), (99, 84, 74, 0)),
                _make_op(58, 3, 0, 7, (48, 52, 44, 54), (99, 78, 66, 0)),
            ],
        )),
        # --- Family 6: Organs & Flutes (6) ---
        ("dx7_org_01", "organ", 60, 0.95, 0.80, DX7Patch(
            name="OR HELD 1 ", algorithm=31, feedback=2, operators=[
                _make_op(96, 1, 0, 7, (98, 90, 80, 82), (99, 99, 96, 0)),
                _make_op(86, 2, 0, 7, (98, 90, 80, 82), (99, 99, 96, 0)),
                _make_op(84, 4, 0, 7, (98, 90, 80, 82), (99, 99, 96, 0)),
                _make_op(76, 6, 0, 7, (98, 90, 80, 82), (99, 98, 94, 0)),
                _make_op(88, 3, 0, 7, (98, 90, 80, 82), (99, 98, 94, 0)),
                _make_op(62, 1, 0, 7, (99, 82, 68, 80), (99, 64, 12, 0)),
            ],
        )),
        ("dx7_org_02", "organ", 64, 0.95, 0.80, DX7Patch(
            name="OR HELD 2 ", algorithm=32, feedback=0, operators=[
                _make_op(98, 1, 0, 7, (98, 90, 80, 82), (99, 98, 96, 0)),
                _make_op(90, 3, 0, 7, (98, 90, 80, 82), (99, 98, 96, 0)),
                _make_op(82, 5, 0, 7, (98, 90, 80, 82), (99, 98, 96, 0)),
                _make_op(76, 7, 0, 7, (98, 90, 80, 82), (99, 96, 92, 0)),
                _make_op(70, 9, 0, 7, (98, 90, 80, 82), (99, 94, 88, 0)),
                _make_op(84, 0, 0, 7, (98, 90, 80, 82), (99, 98, 96, 0)),
            ],
        )),
        ("dx7_org_03", "organ", 67, 1.0, 0.80, DX7Patch(
            name="OR HELD 3 ", algorithm=25, feedback=3, operators=[
                _make_op(98, 1, 0, 7, (72, 56, 44, 62), (99, 94, 88, 0)),
                _make_op(78, 2, 0, 7, (70, 56, 44, 62), (99, 90, 82, 0)),
                _make_op(64, 3, 0, 7, (68, 58, 46, 64), (99, 86, 76, 0)),
                _make_op(76, 1, 0, 9, (74, 58, 46, 64), (99, 88, 78, 0)),
                _make_op(68, 2, 0, 5, (76, 62, 48, 66), (99, 82, 70, 0)),
                _make_op(58, 1, 0, 7, (72, 60, 48, 64), (99, 82, 70, 0)),
            ],
        )),
        ("dx7_org_04", "organ", 62, 1.0, 0.80, DX7Patch(
            name="OR HELD 4 ", algorithm=29, feedback=2, operators=[
                _make_op(98, 1, 0, 7, (80, 58, 44, 66), (99, 94, 88, 0)),
                _make_op(80, 3, 0, 7, (78, 60, 46, 66), (99, 90, 84, 0)),
                _make_op(88, 1, 0, 9, (80, 58, 44, 66), (99, 92, 86, 0)),
                _make_op(70, 2, 0, 7, (76, 60, 46, 66), (99, 88, 80, 0)),
                _make_op(74, 2, 0, 5, (78, 60, 46, 66), (99, 88, 78, 0)),
                _make_op(56, 2, 0, 7, (76, 62, 48, 66), (99, 82, 72, 0)),
            ],
        )),
        ("dx7_org_05", "organ", 57, 0.95, 0.80, DX7Patch(
            name="OR HELD 5 ", algorithm=30, feedback=3, operators=[
                _make_op(96, 1, 0, 7, (96, 88, 78, 80), (99, 98, 94, 0)),
                _make_op(86, 2, 0, 7, (96, 88, 78, 80), (99, 96, 92, 0)),
                _make_op(88, 1, 0, 10, (96, 88, 78, 80), (99, 96, 92, 0)),
                _make_op(64, 2, 0, 7, (96, 86, 76, 80), (99, 90, 82, 0)),
                _make_op(58, 4, 0, 7, (98, 84, 72, 80), (99, 76, 40, 0)),
                _make_op(80, 4, 0, 7, (96, 88, 78, 80), (99, 94, 88, 0)),
            ],
        )),
        ("dx7_org_06", "organ", 71, 1.0, 0.80, DX7Patch(
            name="OR HELD 6 ", algorithm=24, feedback=2, operators=[
                _make_op(98, 1, 0, 7, (68, 56, 44, 62), (99, 94, 88, 0)),
                _make_op(74, 2, 0, 7, (66, 56, 44, 62), (99, 88, 80, 0)),
                _make_op(72, 1, 0, 9, (68, 58, 46, 64), (99, 86, 76, 0)),
                _make_op(64, 3, 0, 5, (66, 58, 46, 64), (99, 80, 68, 0)),
                _make_op(58, 4, 0, 7, (66, 60, 48, 64), (99, 74, 58, 0)),
                _make_op(52, 1, 0, 7, (66, 60, 48, 64), (99, 78, 64, 0)),
            ],
        )),
        # --- Family 7: Synth Leads (6) ---
        ("dx7_lead_01", "lead", 64, 0.95, 0.78, DX7Patch(
            name="LD HELD 1 ", algorithm=2, feedback=7, operators=[
                _make_op(96, 1, 0, 7, (96, 68, 50, 72), (99, 94, 86, 0)),
                _make_op(82, 1, 0, 7, (94, 70, 52, 72), (99, 92, 84, 0)),
                _make_op(92, 1, 0, 11, (96, 68, 50, 72), (99, 94, 86, 0)),
                _make_op(78, 1, 0, 7, (94, 70, 52, 72), (99, 90, 80, 0)),
                _make_op(66, 2, 0, 7, (94, 72, 54, 74), (99, 84, 70, 0)),
                _make_op(60, 1, 0, 7, (94, 72, 54, 74), (99, 80, 64, 0)),
            ],
        )),
        ("dx7_lead_02", "lead", 69, 0.95, 0.78, DX7Patch(
            name="LD HELD 2 ", algorithm=17, feedback=6, operators=[
                _make_op(99, 1, 0, 7, (96, 66, 48, 70), (99, 94, 86, 0)),
                _make_op(80, 2, 0, 7, (96, 68, 50, 70), (99, 92, 82, 0)),
                _make_op(74, 3, 0, 7, (96, 70, 52, 72), (99, 88, 76, 0)),
                _make_op(60, 1, 0, 7, (96, 72, 54, 72), (99, 80, 62, 0)),
                _make_op(70, 4, 0, 7, (96, 70, 52, 72), (99, 84, 70, 0)),
                _make_op(62, 2, 0, 7, (96, 72, 54, 72), (99, 78, 60, 0)),
            ],
        )),
        ("dx7_lead_03", "lead", 60, 0.95, 0.78, DX7Patch(
            name="LD HELD 3 ", algorithm=14, feedback=6, operators=[
                _make_op(98, 1, 0, 7, (94, 64, 46, 70), (99, 94, 84, 0)),
                _make_op(78, 1, 0, 7, (92, 66, 48, 70), (99, 90, 80, 0)),
                _make_op(92, 2, 0, 10, (94, 64, 46, 70), (99, 90, 80, 0)),
                _make_op(76, 1, 0, 7, (92, 68, 50, 70), (99, 88, 76, 0)),
                _make_op(64, 2, 0, 7, (92, 70, 52, 72), (99, 80, 64, 0)),
                _make_op(72, 1, 0, 7, (92, 68, 50, 72), (99, 86, 74, 0)),
            ],
        )),
        ("dx7_lead_04", "lead", 72, 0.95, 0.78, DX7Patch(
            name="LD HELD 4 ", algorithm=20, feedback=5, operators=[
                _make_op(96, 1, 0, 7, (96, 66, 48, 72), (99, 94, 86, 0)),
                _make_op(90, 1, 0, 11, (96, 66, 48, 72), (99, 92, 84, 0)),
                _make_op(78, 2, 0, 7, (96, 68, 50, 72), (99, 90, 80, 0)),
                _make_op(84, 2, 0, 4, (96, 68, 50, 72), (99, 88, 76, 0)),
                _make_op(70, 3, 0, 7, (96, 70, 52, 72), (99, 84, 70, 0)),
                _make_op(66, 1, 0, 7, (96, 70, 52, 72), (99, 82, 68, 0)),
            ],
        )),
        ("dx7_lead_05", "lead", 62, 0.95, 0.78, DX7Patch(
            name="LD HELD 5 ", algorithm=8, feedback=7, operators=[
                _make_op(96, 1, 0, 7, (96, 68, 50, 72), (99, 94, 86, 0)),
                _make_op(76, 3, 0, 7, (94, 70, 52, 72), (99, 88, 76, 0)),
                _make_op(92, 1, 0, 9, (96, 68, 50, 72), (99, 92, 84, 0)),
                _make_op(80, 1, 0, 7, (94, 70, 52, 72), (99, 92, 84, 0)),
                _make_op(72, 2, 0, 7, (94, 72, 54, 74), (99, 86, 72, 0)),
                _make_op(64, 5, 0, 7, (94, 74, 56, 74), (99, 80, 64, 0)),
            ],
        )),
        ("dx7_lead_06", "lead", 67, 0.95, 0.78, DX7Patch(
            name="LD HELD 6 ", algorithm=18, feedback=5, operators=[
                _make_op(99, 1, 0, 7, (96, 66, 48, 70), (99, 94, 86, 0)),
                _make_op(74, 1, 0, 7, (94, 68, 50, 70), (99, 90, 80, 0)),
                _make_op(76, 2, 0, 7, (94, 68, 50, 70), (99, 90, 80, 0)),
                _make_op(72, 3, 0, 7, (94, 70, 52, 72), (99, 86, 74, 0)),
                _make_op(62, 1, 0, 7, (94, 72, 54, 72), (99, 78, 62, 0)),
                _make_op(56, 2, 0, 7, (94, 74, 56, 74), (99, 74, 56, 0)),
            ],
        )),
        # --- Family 8: Plucks & Percussion (6) ---
        ("dx7_plk_01", "pluck", 60, 0.85, 0.68, DX7Patch(
            name="PL HELD 1 ", algorithm=3, feedback=4, operators=[
                _make_op(99, 1, 0, 7, (99, 68, 52, 68), (99, 76, 14, 0)),
                _make_op(76, 1, 0, 7, (99, 78, 64, 76), (99, 64, 0, 0)),
                _make_op(64, 3, 0, 7, (99, 84, 70, 80), (99, 50, 0, 0)),
                _make_op(86, 2, 0, 10, (99, 70, 54, 70), (99, 72, 10, 0)),
                _make_op(72, 1, 0, 7, (99, 80, 66, 78), (99, 58, 0, 0)),
                _make_op(68, 4, 0, 7, (99, 86, 72, 82), (99, 46, 0, 0)),
            ],
        )),
        ("dx7_plk_02", "pluck", 64, 0.85, 0.68, DX7Patch(
            name="PL HELD 2 ", algorithm=10, feedback=5, operators=[
                _make_op(99, 1, 0, 7, (99, 66, 50, 66), (99, 78, 18, 0)),
                _make_op(76, 2, 0, 7, (99, 76, 62, 74), (99, 66, 6, 0)),
                _make_op(68, 1, 0, 7, (99, 82, 68, 78), (99, 56, 0, 0)),
                _make_op(84, 1, 0, 9, (99, 68, 52, 68), (99, 74, 12, 0)),
                _make_op(72, 3, 0, 7, (99, 80, 66, 78), (99, 58, 0, 0)),
                _make_op(68, 5, 0, 7, (99, 84, 70, 80), (99, 48, 0, 0)),
            ],
        )),
        ("dx7_plk_03", "pluck", 55, 0.80, 0.65, DX7Patch(
            name="PL HELD 3 ", algorithm=28, feedback=5, operators=[
                _make_op(99, 1, 0, 7, (99, 72, 56, 72), (99, 70, 8, 0)),
                _make_op(78, 1, 0, 7, (99, 82, 68, 80), (99, 56, 0, 0)),
                _make_op(84, 1, 0, 10, (99, 74, 58, 74), (99, 66, 6, 0)),
                _make_op(70, 2, 0, 7, (99, 82, 68, 80), (99, 52, 0, 0)),
                _make_op(72, 3, 0, 7, (99, 86, 72, 82), (99, 44, 0, 0)),
                _make_op(72, 3, 0, 7, (99, 82, 68, 80), (99, 52, 0, 0)),
            ],
        )),
        ("dx7_plk_04", "pluck", 69, 0.85, 0.68, DX7Patch(
            name="PL HELD 4 ", algorithm=22, feedback=3, operators=[
                _make_op(98, 1, 0, 7, (99, 64, 48, 64), (99, 78, 16, 0)),
                _make_op(72, 2, 0, 7, (99, 76, 62, 74), (99, 62, 0, 0)),
                _make_op(84, 2, 0, 9, (99, 68, 52, 68), (99, 72, 10, 0)),
                _make_op(76, 3, 0, 5, (99, 72, 56, 72), (99, 66, 6, 0)),
                _make_op(68, 4, 0, 7, (99, 78, 64, 76), (99, 56, 0, 0)),
                _make_op(72, 1, 0, 7, (99, 78, 64, 76), (99, 60, 0, 0)),
            ],
        )),
        ("dx7_plk_05", "pluck", 48, 0.70, 0.56, DX7Patch(
            name="PL HELD 5 ", algorithm=1, feedback=4,
            pitch_eg_rates=(99, 84, 72, 80), pitch_eg_levels=(74, 50, 50, 50),
            operators=[
                _make_op(99, 1, 0, 7, (99, 74, 58, 74), (99, 72, 0, 0)),
                _make_op(72, 1, 0, 7, (99, 84, 70, 82), (99, 48, 0, 0)),
                _make_op(80, 1, 0, 7, (99, 78, 64, 78), (99, 60, 0, 0)),
                _make_op(70, 2, 0, 7, (99, 86, 74, 84), (99, 42, 0, 0)),
                _make_op(62, 3, 0, 7, (99, 88, 76, 86), (99, 36, 0, 0)),
                _make_op(64, 1, 0, 7, (99, 90, 78, 86), (99, 32, 0, 0)),
            ],
        )),
        ("dx7_plk_06", "pluck", 62, 0.75, 0.60, DX7Patch(
            name="PL HELD 6 ", algorithm=17, feedback=5,
            pitch_eg_rates=(99, 88, 74, 82), pitch_eg_levels=(60, 50, 50, 50),
            operators=[
                _make_op(99, 1, 0, 7, (99, 76, 60, 76), (99, 66, 0, 0)),
                _make_op(76, 2, 76, 7, (99, 84, 72, 82), (99, 48, 0, 0)),
                _make_op(72, 3, 50, 7, (99, 86, 74, 84), (99, 42, 0, 0)),
                _make_op(58, 1, 0, 7, (99, 88, 76, 84), (99, 32, 0, 0)),
                _make_op(66, 5, 0, 7, (99, 88, 76, 84), (99, 36, 0, 0)),
                _make_op(64, 2, 0, 7, (99, 90, 78, 86), (99, 30, 0, 0)),
            ],
        )),
    ]

    targets: list[BenchmarkTarget] = []
    for tid, fam, midi, dur, off_frac, patch in specs:
        f0 = midi_to_hz(midi)
        audio = render_patch(
            patch, f0_hz=f0, duration_s=dur, note_off_s=dur * off_frac, sample_rate=sample_rate, normalize_peak=True
        )
        targets.append(
            BenchmarkTarget(
                id=tid,
                regime="in_domain_dx7",
                family=fam,
                audio=audio,
                sample_rate=sample_rate,
                true_f0_hz=f0,
                duration_s=dur,
                note_off_s=dur * off_frac,
                source_patch=patch,
            )
        )
    return targets


# ---- Out-of-Model Non-DX7 Synthesizers (Analog Subtractive, Karplus-Strong, Modal, Formant) ----


def _adsr(n: int, sr: int, a: float, d: float, s: float, r: float, note_off_frac: float = 0.78) -> np.ndarray:
    off = int(round(n * note_off_frac))
    env = np.zeros(n, dtype=np.float64)
    na = max(1, int(round(a * sr)))
    nd = max(1, int(round(d * sr)))
    nr = max(1, int(round(r * sr)))
    i = 0
    end_a = min(off, na)
    env[i:end_a] = np.linspace(0.0, 1.0, end_a - i, endpoint=False)
    i = end_a
    end_d = min(off, i + nd)
    if end_d > i:
        env[i:end_d] = 1.0 - (1.0 - s) * (1.0 - np.exp(-3.5 * np.linspace(0.0, 1.0, end_d - i)))
        i = end_d
    if off > i:
        env[i:off] = s
    if n > off:
        start_r = env[off - 1] if off > 0 else s
        rel_n = n - off
        t_rel = np.arange(rel_n, dtype=np.float64) / float(nr)
        env[off:] = start_r * np.exp(-3.5 * t_rel)
    return env


def _svf_lowpass(x: np.ndarray, cutoff_hz: np.ndarray, q: float, sr: int) -> np.ndarray:
    """Time-varying state-variable lowpass filter (Moog/Juno-style filter sweeps)."""
    y = np.zeros_like(x)
    low = 0.0
    band = 0.0
    damp = 1.0 / max(0.55, q)
    for i in range(x.size):
        f = 2.0 * math.sin(math.pi * min(sr * 0.42, max(40.0, float(cutoff_hz[i]))) / sr)
        low += f * band
        high = float(x[i]) - low - damp * band
        band += f * high
        y[i] = low
    return y


def _subtractive_voice(
    f0: float,
    dur: float,
    sr: int,
    wave: str,
    cutoff_start: float,
    cutoff_end: float,
    q: float,
    adsr: tuple[float, float, float, float],
    detune_cents: float = 0.0,
    sub_level: float = 0.0,
) -> np.ndarray:
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    def _osc(freq: float) -> np.ndarray:
        # Band-limited additive saw/square/pulse (zero aliasing)
        out = np.zeros(n, dtype=np.float64)
        max_k = min(36, int((sr * 0.44) / max(freq, 20.0)))
        for k in range(1, max_k + 1):
            if wave == "saw":
                out += ((-1.0) ** (k + 1)) * np.sin(2.0 * math.pi * k * freq * t) / k
            elif wave == "square":
                if k % 2 == 1:
                    out += np.sin(2.0 * math.pi * k * freq * t) / k
            elif wave == "pulse25":
                out += (math.sin(math.pi * k * 0.25) / (math.pi * k)) * np.cos(2.0 * math.pi * k * freq * t)
            elif wave == "triangle":
                if k % 2 == 1:
                    sign = 1.0 if ((k - 1) // 2) % 2 == 0 else -1.0
                    out += sign * np.sin(2.0 * math.pi * k * freq * t) / (k * k)
        return out

    sig = _osc(f0)
    if detune_cents > 0.0:
        sig = 0.55 * sig + 0.45 * _osc(f0 * (2.0 ** (detune_cents / 1200.0)))
    if sub_level > 0.0:
        sig += sub_level * np.sin(2.0 * math.pi * (0.5 * f0) * t)

    a, d, s, r = adsr
    amp_env = _adsr(n, sr, a, d, s, r)
    filt_env = _adsr(n, sr, a * 0.8 + 0.003, d * 0.85, s * 0.35, r)
    cut = cutoff_end + (cutoff_start - cutoff_end) * filt_env
    y = _svf_lowpass(sig, cut, q=q, sr=sr) * amp_env
    peak = float(np.max(np.abs(y))) + 1e-8
    return y * (0.92 / peak)


def _karplus_strong(f0: float, dur: float, sr: int, brightness: float = 0.5, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(dur * sr))
    period = max(4, int(round(sr / f0)))
    buf = rng.uniform(-1.0, 1.0, size=period).astype(np.float64)
    buf -= np.mean(buf)
    # Optional lowpass shaping of initial pluck excitation
    if brightness < 0.8:
        b = [1.0 - brightness * 0.6, brightness * 0.6]
        buf = lfilter(b, [1.0], buf)
    out = np.zeros(n, dtype=np.float64)
    decay = 0.992 + 0.006 * brightness
    for i in range(n):
        idx = i % period
        nxt = (idx + 1) % period
        val = buf[idx]
        out[i] = val
        buf[idx] = decay * (brightness * val + (1.0 - brightness) * buf[nxt])
    # Gentle tail fade
    fade = int(0.05 * sr)
    out[-fade:] *= np.linspace(1.0, 0.0, fade)
    peak = float(np.max(np.abs(out))) + 1e-8
    return out * (0.92 / peak)


def _modal_percussion(
    f0: float, dur: float, sr: int, ratios: list[float], amps: list[float], decays: list[float]
) -> np.ndarray:
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    atk = np.minimum(1.0, t / 0.003)
    y = np.zeros(n, dtype=np.float64)
    for r, a, dec in zip(ratios, amps, decays):
        if f0 * r < sr * 0.46:
            y += a * np.exp(-t / dec) * np.sin(2.0 * math.pi * f0 * r * t)
    y *= atk
    peak = float(np.max(np.abs(y))) + 1e-8
    return y * (0.92 / peak)


def _formant_voice(
    f0: float, dur: float, sr: int, formants: list[tuple[float, float]], adsr: tuple[float, float, float, float]
) -> np.ndarray:
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    y = np.zeros(n, dtype=np.float64)
    max_k = min(32, int((sr * 0.44) / max(f0, 20.0)))
    for k in range(1, max_k + 1):
        fk = f0 * k
        # Sum of Gaussian formant resonances in Hz
        gain = 0.08 / (k ** 0.7)
        for fc, bw in formants:
            gain += math.exp(-0.5 * ((fk - fc) / bw) ** 2)
        y += gain * np.sin(2.0 * math.pi * fk * t)
    y *= _adsr(n, sr, *adsr)
    peak = float(np.max(np.abs(y))) + 1e-8
    return y * (0.92 / peak)


def build_out_of_model_corpus(sample_rate: int = 16000) -> list[BenchmarkTarget]:
    """24 non-DX7 acoustic & analog targets (subtractive, Karplus-Strong, modal, formant/organ)."""
    targets: list[BenchmarkTarget] = []

    def _add(tid: str, fam: str, midi: float, dur: float, audio: np.ndarray, off_frac: float = 0.78) -> None:
        targets.append(
            BenchmarkTarget(
                id=tid,
                regime="out_of_model",
                family=fam,
                audio=audio,
                sample_rate=sample_rate,
                true_f0_hz=midi_to_hz(midi),
                duration_s=dur,
                note_off_s=dur * off_frac,
                source_patch=None,
            )
        )

    # --- Analog Subtractive (8) ---
    _add("oom_sub_moog_bass", "analog_bass", 45, 0.9, _subtractive_voice(midi_to_hz(45), 0.9, sample_rate, "saw", 1800, 220, 2.2, (0.006, 0.22, 0.55, 0.14), sub_level=0.4))
    _add("oom_sub_acid_sq", "analog_bass", 48, 0.85, _subtractive_voice(midi_to_hz(48), 0.85, sample_rate, "square", 2400, 280, 3.2, (0.005, 0.18, 0.42, 0.12)))
    _add("oom_sub_juno_brass", "analog_brass", 60, 1.0, _subtractive_voice(midi_to_hz(60), 1.0, sample_rate, "saw", 2600, 750, 1.4, (0.075, 0.28, 0.78, 0.18), detune_cents=9.0))
    _add("oom_sub_poly_pad", "analog_pad", 57, 1.1, _subtractive_voice(midi_to_hz(57), 1.1, sample_rate, "saw", 1400, 520, 1.1, (0.24, 0.30, 0.82, 0.25), detune_cents=12.0))
    _add("oom_sub_pwm_lead", "analog_lead", 64, 0.95, _subtractive_voice(midi_to_hz(64), 0.95, sample_rate, "pulse25", 3200, 1400, 1.6, (0.010, 0.22, 0.76, 0.16), detune_cents=7.0))
    _add("oom_sub_saw_pluck", "analog_pluck", 62, 0.85, _subtractive_voice(midi_to_hz(62), 0.85, sample_rate, "saw", 3400, 320, 1.8, (0.004, 0.24, 0.12, 0.16)))
    _add("oom_sub_tri_flute", "analog_flute", 69, 1.0, _subtractive_voice(midi_to_hz(69), 1.0, sample_rate, "triangle", 1600, 900, 0.9, (0.06, 0.18, 0.84, 0.18)))
    _add("oom_sub_hollow_sq", "analog_lead", 58, 0.95, _subtractive_voice(midi_to_hz(58), 0.95, sample_rate, "square", 1500, 620, 1.2, (0.015, 0.24, 0.72, 0.16)))

    # --- Karplus-Strong Plucked Strings (5) ---
    _add("oom_ks_nylon", "plucked_string", 55, 0.95, _karplus_strong(midi_to_hz(55), 0.95, sample_rate, brightness=0.35, seed=11))
    _add("oom_ks_steel", "plucked_string", 60, 0.95, _karplus_strong(midi_to_hz(60), 0.95, sample_rate, brightness=0.68, seed=22))
    _add("oom_ks_harp", "plucked_string", 67, 1.0, _karplus_strong(midi_to_hz(67), 1.0, sample_rate, brightness=0.52, seed=33))
    _add("oom_ks_bass", "plucked_string", 45, 0.90, _karplus_strong(midi_to_hz(45), 0.90, sample_rate, brightness=0.28, seed=44))
    _add("oom_ks_bright", "plucked_string", 64, 0.90, _karplus_strong(midi_to_hz(64), 0.90, sample_rate, brightness=0.82, seed=55))

    # --- Modal Percussion & Bells (6) ---
    _add("oom_mod_vibe", "modal_perc", 65, 1.0, _modal_percussion(midi_to_hz(65), 1.0, sample_rate, [1.0, 3.98, 9.95], [1.0, 0.34, 0.08], [0.55, 0.20, 0.08]))
    _add("oom_mod_marimba", "modal_perc", 60, 0.75, _modal_percussion(midi_to_hz(60), 0.75, sample_rate, [1.0, 3.99, 9.2], [1.0, 0.42, 0.14], [0.18, 0.07, 0.03]))
    _add("oom_mod_bell", "modal_perc", 69, 1.1, _modal_percussion(midi_to_hz(69), 1.1, sample_rate, [1.0, 2.0, 2.76, 4.07, 5.43], [1.0, 0.55, 0.62, 0.30, 0.22], [0.68, 0.45, 0.36, 0.22, 0.14]))
    _add("oom_mod_glock", "modal_perc", 74, 0.95, _modal_percussion(midi_to_hz(74), 0.95, sample_rate, [1.0, 2.756, 5.404], [1.0, 0.46, 0.24], [0.48, 0.22, 0.10]))
    _add("oom_mod_steeldrum", "modal_perc", 62, 0.85, _modal_percussion(midi_to_hz(62), 0.85, sample_rate, [1.0, 2.0, 2.98, 4.05], [1.0, 0.64, 0.32, 0.16], [0.34, 0.22, 0.12, 0.07]))
    _add("oom_mod_kalimba", "modal_perc", 67, 0.80, _modal_percussion(midi_to_hz(67), 0.80, sample_rate, [1.0, 2.92, 6.24], [1.0, 0.38, 0.20], [0.28, 0.08, 0.03]))

    # --- Additive / Formant / Wind (5) ---
    _add("oom_add_hammond", "organ_wind", 60, 0.95, _formant_voice(midi_to_hz(60), 0.95, sample_rate, [(261.6, 55), (523.2, 65), (784.8, 80), (1569.6, 120)], (0.008, 0.06, 0.94, 0.08)))
    _add("oom_add_vowel_ah", "organ_wind", 57, 1.05, _formant_voice(midi_to_hz(57), 1.05, sample_rate, [(730.0, 90.0), (1090.0, 110.0), (2440.0, 180.0)], (0.14, 0.22, 0.86, 0.20)))
    _add("oom_add_vowel_oo", "organ_wind", 55, 1.05, _formant_voice(midi_to_hz(55), 1.05, sample_rate, [(300.0, 70.0), (870.0, 95.0), (2240.0, 160.0)], (0.16, 0.22, 0.86, 0.20)))
    _add("oom_add_clarinet", "organ_wind", 62, 1.0, _subtractive_voice(midi_to_hz(62), 1.0, sample_rate, "square", 1450, 1150, 1.1, (0.055, 0.16, 0.86, 0.14)))
    _add("oom_add_oboe", "organ_wind", 65, 1.0, _formant_voice(midi_to_hz(65), 1.0, sample_rate, [(1100.0, 180.0), (2600.0, 260.0)], (0.05, 0.16, 0.84, 0.14)))

    return targets


def build_real_cc0_corpus(sample_rate: int = 16000) -> list[BenchmarkTarget]:
    """12 real recorded CC0-1.0 studio instrument one-shots (native 44.1/48 kHz from VCSL)."""
    real_dir = Path(__file__).resolve().parent / "real_cc0"
    manifest = json.loads((real_dir / "MANIFEST.json").read_text())
    targets: list[BenchmarkTarget] = []
    for item in manifest:
        audio, sr = load_wav(real_dir / item["file"], target_sr=sample_rate)
        dur = float(audio.size) / float(sr)
        targets.append(
            BenchmarkTarget(
                id=item["id"],
                regime="real_cc0",
                family=item["family"],
                audio=audio,
                sample_rate=sr,
                true_f0_hz=float(item["true_f0_hz"]),
                duration_s=dur,
                note_off_s=dur * 0.85,
                source_patch=None,
            )
        )
    return targets
