from __future__ import annotations

import pytest

from synth_match import (
    DX7Operator,
    DX7Patch,
    canonical_archetype_bank,
    dump_vced,
    dump_vmem,
    parse_syx,
    yamaha_checksum,
)


def test_vced_163_byte_roundtrip_and_checksum() -> None:
    patch = DX7Patch(
        name="TEST VOICE",
        algorithm=19,
        feedback=6,
        osc_sync=1,
        pitch_eg_rates=(95, 82, 68, 75),
        pitch_eg_levels=(64, 50, 50, 50),
        lfo_speed=42,
        lfo_delay=12,
        lfo_pmd=5,
        lfo_amd=3,
        lfo_sync=1,
        lfo_wave=4,
        pitch_mod_sens=4,
        transpose=24,
        operators=[
            DX7Operator(
                eg_rates=(98, 60, 42, 65),
                eg_levels=(99, 86, 54, 0),
                kbd_break_point=39,
                kbd_left_depth=10,
                kbd_right_depth=12,
                kbd_left_curve=1,
                kbd_right_curve=2,
                kbd_rate_scaling=3,
                amp_mod_sens=2,
                key_vel_sens=5,
                output_level=99 - i * 8,
                osc_mode=0 if i < 5 else 1,
                freq_coarse=i + 1,
                freq_fine=i * 11,
                detune=4 + i,
            )
            for i in range(6)
        ],
    )
    raw = dump_vced(patch)
    assert len(raw) == 163
    assert raw[:6] == bytes([0xF0, 0x43, 0x00, 0x00, 0x01, 0x1B])
    assert raw[-1] == 0xF7
    assert all(b < 0x80 for b in raw[1:-1])
    assert raw[161] == yamaha_checksum(raw[6:161])

    parsed = parse_syx(raw)
    assert len(parsed) == 1
    assert parsed[0] == patch.clamped()


def test_vmem_4104_byte_cartridge_roundtrip() -> None:
    bank = canonical_archetype_bank()
    assert len(bank) == 32
    raw = dump_vmem(bank)
    assert len(raw) == 4104
    assert raw[:6] == bytes([0xF0, 0x43, 0x00, 0x09, 0x20, 0x00])
    assert raw[-1] == 0xF7
    assert all(b < 0x80 for b in raw[1:-1])
    assert raw[4102] == yamaha_checksum(raw[6:4102])

    parsed = parse_syx(raw)
    assert len(parsed) == 32
    for orig, rec in zip(bank, parsed):
        assert rec == orig.clamped()


def test_corrupted_checksum_rejected() -> None:
    raw = bytearray(dump_vced(DX7Patch(name="CHECKSUM  ")))
    raw[161] = (raw[161] + 1) & 0x7F
    with pytest.raises(ValueError, match="checksum"):
        parse_syx(raw, verify_checksum=True)
    # Allowing verify_checksum=False still parses
    assert len(parse_syx(raw, verify_checksum=False)) == 1


def test_invalid_sysex_length_rejected() -> None:
    with pytest.raises(ValueError, match="Unrecognized"):
        parse_syx(b"\xF0\x43\x00\x00\xF7")
