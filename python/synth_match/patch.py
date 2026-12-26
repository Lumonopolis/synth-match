from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


def _clamp_int(value: float | int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(value))))


@dataclass
class DX7Operator:
    """Single Yamaha DX7 operator (spec-valid integer parameter ranges)."""

    eg_rates: tuple[int, int, int, int] = (99, 70, 50, 65)
    eg_levels: tuple[int, int, int, int] = (99, 85, 70, 0)
    kbd_break_point: int = 39  # C3
    kbd_left_depth: int = 0
    kbd_right_depth: int = 0
    kbd_left_curve: int = 0
    kbd_right_curve: int = 0
    kbd_rate_scaling: int = 0
    amp_mod_sens: int = 0
    key_vel_sens: int = 0
    output_level: int = 0
    osc_mode: int = 0  # 0 = ratio, 1 = fixed Hz
    freq_coarse: int = 1  # 0 => 0.5, 1..31 => integer
    freq_fine: int = 0  # 0..99 => *(1 + fine/100)
    detune: int = 7  # 0..14 (7 = 0 detune)

    def clamped(self) -> DX7Operator:
        return DX7Operator(
            eg_rates=tuple(_clamp_int(v, 0, 99) for v in self.eg_rates),  # type: ignore[arg-type]
            eg_levels=tuple(_clamp_int(v, 0, 99) for v in self.eg_levels),  # type: ignore[arg-type]
            kbd_break_point=_clamp_int(self.kbd_break_point, 0, 99),
            kbd_left_depth=_clamp_int(self.kbd_left_depth, 0, 99),
            kbd_right_depth=_clamp_int(self.kbd_right_depth, 0, 99),
            kbd_left_curve=_clamp_int(self.kbd_left_curve, 0, 3),
            kbd_right_curve=_clamp_int(self.kbd_right_curve, 0, 3),
            kbd_rate_scaling=_clamp_int(self.kbd_rate_scaling, 0, 7),
            amp_mod_sens=_clamp_int(self.amp_mod_sens, 0, 3),
            key_vel_sens=_clamp_int(self.key_vel_sens, 0, 7),
            output_level=_clamp_int(self.output_level, 0, 99),
            osc_mode=_clamp_int(self.osc_mode, 0, 1),
            freq_coarse=_clamp_int(self.freq_coarse, 0, 31),
            freq_fine=_clamp_int(self.freq_fine, 0, 99),
            detune=_clamp_int(self.detune, 0, 14),
        )

    @property
    def freq_ratio(self) -> float:
        base = 0.5 if self.freq_coarse == 0 else float(self.freq_coarse)
        return base * (1.0 + 0.01 * self.freq_fine)

    @property
    def fixed_hz(self) -> float:
        decade = self.freq_coarse % 4
        return float(10.0 ** (decade + self.freq_fine / 100.0))

    @staticmethod
    def coarse_fine_from_ratio(ratio: float) -> tuple[int, int]:
        ratio = max(0.5, min(31.99, float(ratio)))
        if ratio < 1.0:
            fine = _clamp_int((ratio / 0.5 - 1.0) * 100.0, 0, 99)
            return 0, fine
        coarse = _clamp_int(int(ratio), 1, 31)
        fine = _clamp_int((ratio / coarse - 1.0) * 100.0, 0, 99)
        return coarse, fine


def _default_operators() -> list[DX7Operator]:
    ops = [DX7Operator(output_level=0) for _ in range(6)]
    ops[0].output_level = 99
    return ops


@dataclass
class DX7Patch:
    """Full 6-operator Yamaha DX7 voice (operators ordered OP1..OP6)."""

    name: str = "INIT VOICE"
    algorithm: int = 1  # 1..32
    feedback: int = 0  # 0..7
    osc_sync: int = 1  # 0..1
    pitch_eg_rates: tuple[int, int, int, int] = (99, 99, 99, 99)
    pitch_eg_levels: tuple[int, int, int, int] = (50, 50, 50, 50)
    lfo_speed: int = 35
    lfo_delay: int = 0
    lfo_pmd: int = 0
    lfo_amd: int = 0
    lfo_sync: int = 1
    lfo_wave: int = 0
    pitch_mod_sens: int = 3
    transpose: int = 24  # 0..48 (24 = C3)
    operators: list[DX7Operator] = field(default_factory=_default_operators)

    def clamped(self) -> DX7Patch:
        if len(self.operators) != 6:
            raise ValueError(f"DX7Patch requires 6 operators, got {len(self.operators)}")
        clean_name = "".join(
            ch if 32 <= ord(ch) <= 126 else " " for ch in (self.name or "PATCH")
        )[:10].ljust(10)
        return DX7Patch(
            name=clean_name,
            algorithm=_clamp_int(self.algorithm, 1, 32),
            feedback=_clamp_int(self.feedback, 0, 7),
            osc_sync=_clamp_int(self.osc_sync, 0, 1),
            pitch_eg_rates=tuple(_clamp_int(v, 0, 99) for v in self.pitch_eg_rates),  # type: ignore[arg-type]
            pitch_eg_levels=tuple(_clamp_int(v, 0, 99) for v in self.pitch_eg_levels),  # type: ignore[arg-type]
            lfo_speed=_clamp_int(self.lfo_speed, 0, 99),
            lfo_delay=_clamp_int(self.lfo_delay, 0, 99),
            lfo_pmd=_clamp_int(self.lfo_pmd, 0, 99),
            lfo_amd=_clamp_int(self.lfo_amd, 0, 99),
            lfo_sync=_clamp_int(self.lfo_sync, 0, 1),
            lfo_wave=_clamp_int(self.lfo_wave, 0, 5),
            pitch_mod_sens=_clamp_int(self.pitch_mod_sens, 0, 7),
            transpose=_clamp_int(self.transpose, 0, 48),
            operators=[op.clamped() for op in self.operators],
        )

    def to_dict(self) -> dict[str, Any]:
        p = self.clamped()
        d = asdict(p)
        d["name"] = p.name.rstrip()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DX7Patch:
        ops = [
            DX7Operator(
                eg_rates=tuple(op["eg_rates"]),  # type: ignore[arg-type]
                eg_levels=tuple(op["eg_levels"]),  # type: ignore[arg-type]
                kbd_break_point=op.get("kbd_break_point", 39),
                kbd_left_depth=op.get("kbd_left_depth", 0),
                kbd_right_depth=op.get("kbd_right_depth", 0),
                kbd_left_curve=op.get("kbd_left_curve", 0),
                kbd_right_curve=op.get("kbd_right_curve", 0),
                kbd_rate_scaling=op.get("kbd_rate_scaling", 0),
                amp_mod_sens=op.get("amp_mod_sens", 0),
                key_vel_sens=op.get("key_vel_sens", 0),
                output_level=op.get("output_level", 0),
                osc_mode=op.get("osc_mode", 0),
                freq_coarse=op.get("freq_coarse", 1),
                freq_fine=op.get("freq_fine", 0),
                detune=op.get("detune", 7),
            )
            for op in data["operators"]
        ]
        return cls(
            name=data.get("name", "PATCH"),
            algorithm=data.get("algorithm", 1),
            feedback=data.get("feedback", 0),
            osc_sync=data.get("osc_sync", 1),
            pitch_eg_rates=tuple(data.get("pitch_eg_rates", (99, 99, 99, 99))),  # type: ignore[arg-type]
            pitch_eg_levels=tuple(data.get("pitch_eg_levels", (50, 50, 50, 50))),  # type: ignore[arg-type]
            lfo_speed=data.get("lfo_speed", 35),
            lfo_delay=data.get("lfo_delay", 0),
            lfo_pmd=data.get("lfo_pmd", 0),
            lfo_amd=data.get("lfo_amd", 0),
            lfo_sync=data.get("lfo_sync", 1),
            lfo_wave=data.get("lfo_wave", 0),
            pitch_mod_sens=data.get("pitch_mod_sens", 3),
            transpose=data.get("transpose", 24),
            operators=ops,
        ).clamped()
