import { clampPatch, createPatch, DX7Operator, DX7Patch } from "./patch.js";

const VCED_HEADER = new Uint8Array([0xf0, 0x43, 0x00, 0x00, 0x01, 0x1b]);
const VMEM_HEADER = new Uint8Array([0xf0, 0x43, 0x00, 0x09, 0x20, 0x00]);
const VCED_PAYLOAD_LEN = 155;
const VMEM_VOICE_LEN = 128;
const VMEM_PAYLOAD_LEN = 32 * VMEM_VOICE_LEN;

export function yamahaChecksum(payload: Uint8Array): number {
  let sum = 0;
  for (let i = 0; i < payload.length; i++) sum += payload[i];
  return (-sum) & 0x7f;
}

export function packVcedPayload(patch: DX7Patch): Uint8Array {
  const p = clampPatch(patch);
  const buf = new Uint8Array(VCED_PAYLOAD_LEN);
  let pos = 0;
  for (let i = 5; i >= 0; i--) {
    const op = p.operators[i];
    buf[pos++] = op.egRates[0];
    buf[pos++] = op.egRates[1];
    buf[pos++] = op.egRates[2];
    buf[pos++] = op.egRates[3];
    buf[pos++] = op.egLevels[0];
    buf[pos++] = op.egLevels[1];
    buf[pos++] = op.egLevels[2];
    buf[pos++] = op.egLevels[3];
    buf[pos++] = op.kbdBreakPoint;
    buf[pos++] = op.kbdLeftDepth;
    buf[pos++] = op.kbdRightDepth;
    buf[pos++] = op.kbdLeftCurve;
    buf[pos++] = op.kbdRightCurve;
    buf[pos++] = op.kbdRateScaling;
    buf[pos++] = op.ampModSens;
    buf[pos++] = op.keyVelSens;
    buf[pos++] = op.outputLevel;
    buf[pos++] = op.oscMode;
    buf[pos++] = op.freqCoarse;
    buf[pos++] = op.freqFine;
    buf[pos++] = op.detune;
  }
  buf[pos++] = p.pitchEgRates[0];
  buf[pos++] = p.pitchEgRates[1];
  buf[pos++] = p.pitchEgRates[2];
  buf[pos++] = p.pitchEgRates[3];
  buf[pos++] = p.pitchEgLevels[0];
  buf[pos++] = p.pitchEgLevels[1];
  buf[pos++] = p.pitchEgLevels[2];
  buf[pos++] = p.pitchEgLevels[3];
  buf[pos++] = p.algorithm - 1;
  buf[pos++] = p.feedback;
  buf[pos++] = p.oscSync;
  buf[pos++] = p.lfoSpeed;
  buf[pos++] = p.lfoDelay;
  buf[pos++] = p.lfoPmd;
  buf[pos++] = p.lfoAmd;
  buf[pos++] = p.lfoSync;
  buf[pos++] = p.lfoWave;
  buf[pos++] = p.pitchModSens;
  buf[pos++] = p.transpose;
  for (let i = 0; i < 10; i++) buf[pos++] = p.name.charCodeAt(i) & 0x7f;
  return buf;
}

export function unpackVcedPayload(payload: Uint8Array): DX7Patch {
  if (payload.length !== VCED_PAYLOAD_LEN) {
    throw new Error(`VCED payload must be ${VCED_PAYLOAD_LEN} bytes, got ${payload.length}`);
  }
  const opsRev: DX7Operator[] = [];
  for (let i = 0; i < 6; i++) {
    const o = i * 21;
    opsRev.push({
      egRates: [payload[o], payload[o + 1], payload[o + 2], payload[o + 3]],
      egLevels: [payload[o + 4], payload[o + 5], payload[o + 6], payload[o + 7]],
      kbdBreakPoint: payload[o + 8],
      kbdLeftDepth: payload[o + 9],
      kbdRightDepth: payload[o + 10],
      kbdLeftCurve: payload[o + 11],
      kbdRightCurve: payload[o + 12],
      kbdRateScaling: payload[o + 13],
      ampModSens: payload[o + 14],
      keyVelSens: payload[o + 15],
      outputLevel: payload[o + 16],
      oscMode: payload[o + 17],
      freqCoarse: payload[o + 18],
      freqFine: payload[o + 19],
      detune: payload[o + 20],
    });
  }
  const g = 126;
  let name = "";
  for (let i = 0; i < 10; i++) name += String.fromCharCode(payload[g + 19 + i]);
  return clampPatch({
    name,
    algorithm: (payload[g + 8] & 0x1f) + 1,
    feedback: payload[g + 9] & 0x07,
    oscSync: payload[g + 10] & 0x01,
    pitchEgRates: [payload[g], payload[g + 1], payload[g + 2], payload[g + 3]],
    pitchEgLevels: [payload[g + 4], payload[g + 5], payload[g + 6], payload[g + 7]],
    lfoSpeed: payload[g + 11],
    lfoDelay: payload[g + 12],
    lfoPmd: payload[g + 13],
    lfoAmd: payload[g + 14],
    lfoSync: payload[g + 15] & 0x01,
    lfoWave: payload[g + 16] & 0x07,
    pitchModSens: payload[g + 17] & 0x07,
    transpose: payload[g + 18],
    operators: opsRev.reverse(),
  });
}

export function packVmemVoice(patch: DX7Patch): Uint8Array {
  const p = clampPatch(patch);
  const buf = new Uint8Array(VMEM_VOICE_LEN);
  let pos = 0;
  for (let i = 5; i >= 0; i--) {
    const op = p.operators[i];
    buf[pos++] = op.egRates[0];
    buf[pos++] = op.egRates[1];
    buf[pos++] = op.egRates[2];
    buf[pos++] = op.egRates[3];
    buf[pos++] = op.egLevels[0];
    buf[pos++] = op.egLevels[1];
    buf[pos++] = op.egLevels[2];
    buf[pos++] = op.egLevels[3];
    buf[pos++] = op.kbdBreakPoint;
    buf[pos++] = op.kbdLeftDepth;
    buf[pos++] = op.kbdRightDepth;
    buf[pos++] = ((op.kbdRightCurve & 0x03) << 2) | (op.kbdLeftCurve & 0x03);
    buf[pos++] = ((op.detune & 0x0f) << 3) | (op.kbdRateScaling & 0x07);
    buf[pos++] = ((op.keyVelSens & 0x07) << 2) | (op.ampModSens & 0x03);
    buf[pos++] = op.outputLevel;
    buf[pos++] = ((op.freqCoarse & 0x1f) << 1) | (op.oscMode & 0x01);
    buf[pos++] = op.freqFine;
  }
  buf[pos++] = p.pitchEgRates[0];
  buf[pos++] = p.pitchEgRates[1];
  buf[pos++] = p.pitchEgRates[2];
  buf[pos++] = p.pitchEgRates[3];
  buf[pos++] = p.pitchEgLevels[0];
  buf[pos++] = p.pitchEgLevels[1];
  buf[pos++] = p.pitchEgLevels[2];
  buf[pos++] = p.pitchEgLevels[3];
  buf[pos++] = (p.algorithm - 1) & 0x1f;
  buf[pos++] = ((p.oscSync & 0x01) << 3) | (p.feedback & 0x07);
  buf[pos++] = p.lfoSpeed;
  buf[pos++] = p.lfoDelay;
  buf[pos++] = p.lfoPmd;
  buf[pos++] = p.lfoAmd;
  buf[pos++] = ((p.pitchModSens & 0x07) << 4) | ((p.lfoWave & 0x07) << 1) | (p.lfoSync & 0x01);
  buf[pos++] = p.transpose;
  for (let i = 0; i < 10; i++) buf[pos++] = p.name.charCodeAt(i) & 0x7f;
  return buf;
}

export function unpackVmemVoice(voice: Uint8Array): DX7Patch {
  if (voice.length !== VMEM_VOICE_LEN) {
    throw new Error(`VMEM voice must be ${VMEM_VOICE_LEN} bytes, got ${voice.length}`);
  }
  const opsRev: DX7Operator[] = [];
  for (let i = 0; i < 6; i++) {
    const o = i * 17;
    const b11 = voice[o + 11];
    const b12 = voice[o + 12];
    const b13 = voice[o + 13];
    const b15 = voice[o + 15];
    opsRev.push({
      egRates: [voice[o], voice[o + 1], voice[o + 2], voice[o + 3]],
      egLevels: [voice[o + 4], voice[o + 5], voice[o + 6], voice[o + 7]],
      kbdBreakPoint: voice[o + 8],
      kbdLeftDepth: voice[o + 9],
      kbdRightDepth: voice[o + 10],
      kbdLeftCurve: b11 & 0x03,
      kbdRightCurve: (b11 >> 2) & 0x03,
      kbdRateScaling: b12 & 0x07,
      detune: (b12 >> 3) & 0x0f,
      ampModSens: b13 & 0x03,
      keyVelSens: (b13 >> 2) & 0x07,
      outputLevel: voice[o + 14],
      oscMode: b15 & 0x01,
      freqCoarse: (b15 >> 1) & 0x1f,
      freqFine: voice[o + 16],
    });
  }
  const g = 102;
  const g9 = voice[g + 9];
  const g14 = voice[g + 14];
  let name = "";
  for (let i = 0; i < 10; i++) name += String.fromCharCode(voice[g + 16 + i]);
  return clampPatch({
    name,
    algorithm: (voice[g + 8] & 0x1f) + 1,
    feedback: g9 & 0x07,
    oscSync: (g9 >> 3) & 0x01,
    pitchEgRates: [voice[g], voice[g + 1], voice[g + 2], voice[g + 3]],
    pitchEgLevels: [voice[g + 4], voice[g + 5], voice[g + 6], voice[g + 7]],
    lfoSpeed: voice[g + 10],
    lfoDelay: voice[g + 11],
    lfoPmd: voice[g + 12],
    lfoAmd: voice[g + 13],
    lfoSync: g14 & 0x01,
    lfoWave: (g14 >> 1) & 0x07,
    pitchModSens: (g14 >> 4) & 0x07,
    transpose: voice[g + 15],
    operators: opsRev.reverse(),
  });
}

export function dumpVced(patch: DX7Patch): Uint8Array {
  const payload = packVcedPayload(patch);
  const out = new Uint8Array(163);
  out.set(VCED_HEADER, 0);
  out.set(payload, 6);
  out[161] = yamahaChecksum(payload);
  out[162] = 0xf7;
  return out;
}

export function dumpVmem(patches: readonly DX7Patch[]): Uint8Array {
  if (patches.length === 0) throw new Error("dumpVmem requires at least 1 patch");
  if (patches.length > 32) throw new Error(`DX7 VMEM cartridge holds at most 32 patches, got ${patches.length}`);
  const payload = new Uint8Array(VMEM_PAYLOAD_LEN);
  for (let i = 0; i < 32; i++) {
    const p = i < patches.length ? patches[i] : createPatch({ name: `INIT ${String(i + 1).padStart(2, "0")}` });
    payload.set(packVmemVoice(p), i * VMEM_VOICE_LEN);
  }
  const out = new Uint8Array(4104);
  out.set(VMEM_HEADER, 0);
  out.set(payload, 6);
  out[4102] = yamahaChecksum(payload);
  out[4103] = 0xf7;
  return out;
}

export function parseSyx(data: Uint8Array, verifyChecksum = true): DX7Patch[] {
  if (data.length === 163 && data[0] === 0xf0 && data[1] === 0x43 && data[3] === 0x00 && data[162] === 0xf7) {
    const payload = data.subarray(6, 161);
    const expected = yamahaChecksum(payload);
    if (verifyChecksum && data[161] !== expected) {
      throw new Error(`Invalid VCED checksum: expected 0x${expected.toString(16)}, got 0x${data[161].toString(16)}`);
    }
    return [unpackVcedPayload(payload)];
  }
  if (data.length === 4104 && data[0] === 0xf0 && data[1] === 0x43 && data[3] === 0x09 && data[4103] === 0xf7) {
    const payload = data.subarray(6, 4102);
    const expected = yamahaChecksum(payload);
    if (verifyChecksum && data[4102] !== expected) {
      throw new Error(`Invalid VMEM checksum: expected 0x${expected.toString(16)}, got 0x${data[4102].toString(16)}`);
    }
    const out: DX7Patch[] = [];
    for (let i = 0; i < 32; i++) {
      out.push(unpackVmemVoice(payload.subarray(i * VMEM_VOICE_LEN, (i + 1) * VMEM_VOICE_LEN)));
    }
    return out;
  }
  if (data.length === VMEM_PAYLOAD_LEN) {
    const out: DX7Patch[] = [];
    for (let i = 0; i < 32; i++) {
      out.push(unpackVmemVoice(data.subarray(i * VMEM_VOICE_LEN, (i + 1) * VMEM_VOICE_LEN)));
    }
    return out;
  }
  throw new Error(`Unrecognized DX7 SysEx format (length=${data.length} bytes)`);
}
