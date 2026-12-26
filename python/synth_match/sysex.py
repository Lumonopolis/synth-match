from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .patch import DX7Operator, DX7Patch

VCED_HEADER = bytes([0xF0, 0x43, 0x00, 0x00, 0x01, 0x1B])
VMEM_HEADER = bytes([0xF0, 0x43, 0x00, 0x09, 0x20, 0x00])
VCED_PAYLOAD_LEN = 155
VMEM_VOICE_LEN = 128
VMEM_PAYLOAD_LEN = 32 * VMEM_VOICE_LEN  # 4096


def yamaha_checksum(payload: bytes | bytearray) -> int:
    return (-sum(payload)) & 0x7F


def pack_vced_payload(patch: DX7Patch) -> bytes:
    p = patch.clamped()
    buf = bytearray()
    # Yamaha DX7 stores operators in reverse order: OP6 down to OP1.
    for op in reversed(p.operators):
        buf.extend(op.eg_rates)
        buf.extend(op.eg_levels)
        buf.append(op.kbd_break_point)
        buf.append(op.kbd_left_depth)
        buf.append(op.kbd_right_depth)
        buf.append(op.kbd_left_curve)
        buf.append(op.kbd_right_curve)
        buf.append(op.kbd_rate_scaling)
        buf.append(op.amp_mod_sens)
        buf.append(op.key_vel_sens)
        buf.append(op.output_level)
        buf.append(op.osc_mode)
        buf.append(op.freq_coarse)
        buf.append(op.freq_fine)
        buf.append(op.detune)
    buf.extend(p.pitch_eg_rates)
    buf.extend(p.pitch_eg_levels)
    buf.append(p.algorithm - 1)
    buf.append(p.feedback)
    buf.append(p.osc_sync)
    buf.append(p.lfo_speed)
    buf.append(p.lfo_delay)
    buf.append(p.lfo_pmd)
    buf.append(p.lfo_amd)
    buf.append(p.lfo_sync)
    buf.append(p.lfo_wave)
    buf.append(p.pitch_mod_sens)
    buf.append(p.transpose)
    buf.extend(p.name.encode("ascii"))
    assert len(buf) == VCED_PAYLOAD_LEN
    return bytes(buf)


def unpack_vced_payload(payload: bytes | bytearray) -> DX7Patch:
    if len(payload) != VCED_PAYLOAD_LEN:
        raise ValueError(f"VCED payload must be {VCED_PAYLOAD_LEN} bytes, got {len(payload)}")
    ops_rev: list[DX7Operator] = []
    for i in range(6):
        o = i * 21
        ops_rev.append(
            DX7Operator(
                eg_rates=(payload[o], payload[o + 1], payload[o + 2], payload[o + 3]),
                eg_levels=(payload[o + 4], payload[o + 5], payload[o + 6], payload[o + 7]),
                kbd_break_point=payload[o + 8],
                kbd_left_depth=payload[o + 9],
                kbd_right_depth=payload[o + 10],
                kbd_left_curve=payload[o + 11],
                kbd_right_curve=payload[o + 12],
                kbd_rate_scaling=payload[o + 13],
                amp_mod_sens=payload[o + 14],
                key_vel_sens=payload[o + 15],
                output_level=payload[o + 16],
                osc_mode=payload[o + 17],
                freq_coarse=payload[o + 18],
                freq_fine=payload[o + 19],
                detune=payload[o + 20],
            )
        )
    g = 126
    name = bytes(payload[g + 19 : g + 29]).decode("ascii", errors="replace")
    return DX7Patch(
        name=name,
        algorithm=(payload[g + 8] & 0x1F) + 1,
        feedback=payload[g + 9] & 0x07,
        osc_sync=payload[g + 10] & 0x01,
        pitch_eg_rates=(payload[g], payload[g + 1], payload[g + 2], payload[g + 3]),
        pitch_eg_levels=(payload[g + 4], payload[g + 5], payload[g + 6], payload[g + 7]),
        lfo_speed=payload[g + 11],
        lfo_delay=payload[g + 12],
        lfo_pmd=payload[g + 13],
        lfo_amd=payload[g + 14],
        lfo_sync=payload[g + 15] & 0x01,
        lfo_wave=payload[g + 16] & 0x07,
        pitch_mod_sens=payload[g + 17] & 0x07,
        transpose=payload[g + 18],
        operators=list(reversed(ops_rev)),
    ).clamped()


def pack_vmem_voice(patch: DX7Patch) -> bytes:
    p = patch.clamped()
    buf = bytearray()
    for op in reversed(p.operators):
        buf.extend(op.eg_rates)
        buf.extend(op.eg_levels)
        buf.append(op.kbd_break_point)
        buf.append(op.kbd_left_depth)
        buf.append(op.kbd_right_depth)
        buf.append(((op.kbd_right_curve & 0x03) << 2) | (op.kbd_left_curve & 0x03))
        buf.append(((op.detune & 0x0F) << 3) | (op.kbd_rate_scaling & 0x07))
        buf.append(((op.key_vel_sens & 0x07) << 2) | (op.amp_mod_sens & 0x03))
        buf.append(op.output_level)
        buf.append(((op.freq_coarse & 0x1F) << 1) | (op.osc_mode & 0x01))
        buf.append(op.freq_fine)
    buf.extend(p.pitch_eg_rates)
    buf.extend(p.pitch_eg_levels)
    buf.append((p.algorithm - 1) & 0x1F)
    buf.append(((p.osc_sync & 0x01) << 3) | (p.feedback & 0x07))
    buf.append(p.lfo_speed)
    buf.append(p.lfo_delay)
    buf.append(p.lfo_pmd)
    buf.append(p.lfo_amd)
    buf.append(
        ((p.pitch_mod_sens & 0x07) << 4)
        | ((p.lfo_wave & 0x07) << 1)
        | (p.lfo_sync & 0x01)
    )
    buf.append(p.transpose)
    buf.extend(p.name.encode("ascii"))
    assert len(buf) == VMEM_VOICE_LEN
    return bytes(buf)


def unpack_vmem_voice(voice: bytes | bytearray) -> DX7Patch:
    if len(voice) != VMEM_VOICE_LEN:
        raise ValueError(f"VMEM voice must be {VMEM_VOICE_LEN} bytes, got {len(voice)}")
    ops_rev: list[DX7Operator] = []
    for i in range(6):
        o = i * 17
        b11, b12, b13, b15 = voice[o + 11], voice[o + 12], voice[o + 13], voice[o + 15]
        ops_rev.append(
            DX7Operator(
                eg_rates=(voice[o], voice[o + 1], voice[o + 2], voice[o + 3]),
                eg_levels=(voice[o + 4], voice[o + 5], voice[o + 6], voice[o + 7]),
                kbd_break_point=voice[o + 8],
                kbd_left_depth=voice[o + 9],
                kbd_right_depth=voice[o + 10],
                kbd_left_curve=b11 & 0x03,
                kbd_right_curve=(b11 >> 2) & 0x03,
                kbd_rate_scaling=b12 & 0x07,
                detune=(b12 >> 3) & 0x0F,
                amp_mod_sens=b13 & 0x03,
                key_vel_sens=(b13 >> 2) & 0x07,
                output_level=voice[o + 14],
                osc_mode=b15 & 0x01,
                freq_coarse=(b15 >> 1) & 0x1F,
                freq_fine=voice[o + 16],
            )
        )
    g = 102
    g9 = voice[g + 9]
    g14 = voice[g + 14]
    name = bytes(voice[g + 16 : g + 26]).decode("ascii", errors="replace")
    return DX7Patch(
        name=name,
        algorithm=(voice[g + 8] & 0x1F) + 1,
        feedback=g9 & 0x07,
        osc_sync=(g9 >> 3) & 0x01,
        pitch_eg_rates=(voice[g], voice[g + 1], voice[g + 2], voice[g + 3]),
        pitch_eg_levels=(voice[g + 4], voice[g + 5], voice[g + 6], voice[g + 7]),
        lfo_speed=voice[g + 10],
        lfo_delay=voice[g + 11],
        lfo_pmd=voice[g + 12],
        lfo_amd=voice[g + 13],
        lfo_sync=g14 & 0x01,
        lfo_wave=(g14 >> 1) & 0x07,
        pitch_mod_sens=(g14 >> 4) & 0x07,
        transpose=voice[g + 15],
        operators=list(reversed(ops_rev)),
    ).clamped()


def dump_vced(patch: DX7Patch) -> bytes:
    """Serialize a single DX7 voice to a standard 163-byte Yamaha VCED .syx message."""
    payload = pack_vced_payload(patch)
    return VCED_HEADER + payload + bytes([yamaha_checksum(payload), 0xF7])


def dump_vmem(patches: Sequence[DX7Patch]) -> bytes:
    """Serialize 1..32 voices to a standard 4,104-byte Yamaha VMEM cartridge .syx bank (Dexed compatible)."""
    if not patches:
        raise ValueError("dump_vmem requires at least 1 patch")
    if len(patches) > 32:
        raise ValueError(f"DX7 VMEM cartridge holds at most 32 patches, got {len(patches)}")
    padded = list(patches)
    while len(padded) < 32:
        padded.append(DX7Patch(name=f"INIT {len(padded) + 1:02d}"))
    payload = b"".join(pack_vmem_voice(p) for p in padded)
    assert len(payload) == VMEM_PAYLOAD_LEN
    return VMEM_HEADER + payload + bytes([yamaha_checksum(payload), 0xF7])


def parse_syx(data: bytes | bytearray, verify_checksum: bool = True) -> list[DX7Patch]:
    """Parse Yamaha DX7 VCED (163 B) or VMEM (4,104 B) SysEx bytes into DX7Patch list."""
    raw = bytes(data)
    if len(raw) == 163 and raw[0] == 0xF0 and raw[1] == 0x43 and raw[3] == 0x00 and raw[-1] == 0xF7:
        payload = raw[6:161]
        if verify_checksum and raw[161] != yamaha_checksum(payload):
            raise ValueError(
                f"Invalid VCED checksum: expected 0x{yamaha_checksum(payload):02X}, got 0x{raw[161]:02X}"
            )
        return [unpack_vced_payload(payload)]
    if len(raw) == 4104 and raw[0] == 0xF0 and raw[1] == 0x43 and raw[3] == 0x09 and raw[-1] == 0xF7:
        payload = raw[6:4102]
        if verify_checksum and raw[4102] != yamaha_checksum(payload):
            raise ValueError(
                f"Invalid VMEM checksum: expected 0x{yamaha_checksum(payload):02X}, got 0x{raw[4102]:02X}"
            )
        return [
            unpack_vmem_voice(payload[i * VMEM_VOICE_LEN : (i + 1) * VMEM_VOICE_LEN])
            for i in range(32)
        ]
    # Raw 4096-byte headerless cartridge dump (common in vintage archives)
    if len(raw) == VMEM_PAYLOAD_LEN:
        return [
            unpack_vmem_voice(raw[i * VMEM_VOICE_LEN : (i + 1) * VMEM_VOICE_LEN])
            for i in range(32)
        ]
    raise ValueError(f"Unrecognized DX7 SysEx format (length={len(raw)} bytes)")


def load_syx(path: str | Path, verify_checksum: bool = True) -> list[DX7Patch]:
    return parse_syx(Path(path).read_bytes(), verify_checksum=verify_checksum)


def save_vced(patch: DX7Patch, path: str | Path) -> Path:
    out = Path(path)
    out.write_bytes(dump_vced(patch))
    return out


def save_vmem(patches: Sequence[DX7Patch], path: str | Path) -> Path:
    out = Path(path)
    out.write_bytes(dump_vmem(patches))
    return out
