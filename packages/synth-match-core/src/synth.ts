import { getAlgorithm, modulatorsForOperator } from "./algorithms.js";
import { clampPatch, DX7Operator, DX7Patch, operatorFixedHz, operatorFreqRatio, Tuple4 } from "./patch.js";

const TWO_PI = 2.0 * Math.PI;
const INV_TWO_PI = 1.0 / TWO_PI;
const PI_VAL = Math.PI;
const HALF_PI = 0.5 * Math.PI;
const MAX_MOD_INDEX = 4.0 * Math.PI;
const BASE20 = Math.pow(2.0, (20.0 - 99.0) / 8.0);

const SLOPE_FALL = new Float64Array(100);
const SLOPE_RISE = new Float64Array(100);
const OL_GAIN_INT = new Float64Array(100);
const FB_RAD_LUT = new Float64Array(8);

for (let r = 0; r < 100; r++) {
  SLOPE_FALL[r] = 0.8 * Math.pow(2.0, r / 6.8);
  SLOPE_RISE[r] = 3.0 * SLOPE_FALL[r];
  if (r <= 0) OL_GAIN_INT[r] = 0.0;
  else if (r >= 99) OL_GAIN_INT[r] = 1.0;
  else if (r >= 20) OL_GAIN_INT[r] = Math.pow(2.0, (r - 99.0) * 0.125);
  else {
    const ratio = r * 0.05;
    OL_GAIN_INT[r] = BASE20 * ratio * ratio;
  }
}
FB_RAD_LUT[0] = 0.0;
for (let fb = 1; fb < 8; fb++) {
  FB_RAD_LUT[fb] = 1.85 * Math.pow(2.0, (fb - 7) * 0.78);
}

/* Branchless degree-11 polynomial sin(x): <6e-8 err, identical to C99 fast_sin */
function fastSin(x: number): number {
  const k = Math.round(x * INV_TWO_PI);
  const r = x - k * TWO_PI;
  const ar = r < 0 ? -r : r;
  const fold = ar > HALF_PI ? (r >= 0 ? PI_VAL - r : -PI_VAL - r) : r;
  const x2 = fold * fold;
  return (
    fold *
    (1.0 +
      x2 *
        (-1.666666666640169e-1 +
          x2 *
            (8.333333316490113e-3 +
              x2 * (-1.984126600659171e-4 + x2 * (2.755690114917375e-6 - 2.502845227292692e-8 * x2)))))
  );
}

export function midiToHz(midiNote: number): number {
  return 440.0 * Math.pow(2.0, (midiNote - 69.0) / 12.0);
}

export function hzToMidi(hz: number): number {
  return 69.0 + 12.0 * Math.log2(Math.max(hz, 1e-6) / 440.0);
}

export function outputLevelToGain(ol: number): number {
  if (ol <= 0) return 0;
  if (ol >= 99) return 1;
  if (ol >= 20) return Math.pow(2.0, (ol - 99.0) * 0.125);
  const ratio = ol * 0.05;
  return BASE20 * ratio * ratio;
}

export function egRateToSlope(rate: number, rising: boolean): number {
  const r = rate < 0 ? 0 : rate > 99 ? 99 : Math.trunc(rate);
  return rising ? SLOPE_RISE[r] : SLOPE_FALL[r];
}

function renderEnvInto(
  r1: number,
  r2: number,
  r3: number,
  r4: number,
  l1: number,
  l2: number,
  l3: number,
  l4: number,
  nSamples: number,
  nCtrl: number,
  ctrlOff: number,
  dt: number,
  asGain: boolean,
  ec: Float64Array,
  out: Float64Array
): void {
  let cur = l4;
  let stage = 0;
  for (let idx = 0; idx < nCtrl; idx++) {
    if (idx >= ctrlOff && stage < 4) stage = 4;
    ec[idx] = cur;
    let target: number;
    let rate: number;
    if (stage === 0) {
      target = l1;
      rate = r1;
    } else if (stage === 1) {
      target = l2;
      rate = r2;
    } else if (stage === 2) {
      target = l3;
      rate = r3;
    } else if (stage === 3) {
      continue;
    } else {
      target = l4;
      rate = r4;
    }
    const diff = target - cur;
    const adiff = diff < 0 ? -diff : diff;
    if (adiff <= 1e-6) {
      cur = target;
      if (stage < 3) stage++;
    } else {
      const rc = rate < 0 ? 0 : rate > 99 ? 99 : rate;
      const step = (diff > 0 ? SLOPE_RISE[rc] : SLOPE_FALL[rc]) * dt;
      if (adiff <= step) {
        cur = target;
        if (stage < 3) stage++;
      } else {
        cur += diff > 0 ? step : -step;
      }
    }
  }
  if (asGain) {
    for (let i = 0; i < nCtrl; i++) ec[i] = outputLevelToGain(ec[i]);
  }
  const nBlk = nSamples >> 6;
  const inv64 = 1.0 / 64.0;
  let pos = 0;
  for (let b = 0; b < nBlk; b++) {
    const v0 = ec[b];
    const dv = (ec[b + 1] - v0) * inv64;
    for (let j = 0; j < 64; j++) out[pos++] = v0 + j * dv;
  }
  if (pos < nSamples) {
    const v0 = ec[nBlk];
    const dv = (ec[nBlk + 1] - v0) * inv64;
    for (let j = 0; pos < nSamples; j++) out[pos++] = v0 + j * dv;
  }
}

export function renderDx7Envelope(
  rates: Tuple4,
  levels: Tuple4,
  nSamples: number,
  noteOffSample: number,
  sampleRate: number,
  controlStep = 64,
  asGain = false
): Float64Array {
  const nCtrl = Math.floor((nSamples + controlStep - 1) / controlStep) + 1;
  const dt = controlStep / sampleRate;
  const ctrlOff = Math.max(1, Math.floor(noteOffSample / controlStep));
  const envCtrl = new Float64Array(nCtrl);
  const out = new Float64Array(nSamples);
  if (controlStep === 64) {
    renderEnvInto(
      rates[0], rates[1], rates[2], rates[3],
      levels[0], levels[1], levels[2], levels[3],
      nSamples, nCtrl, ctrlOff, dt, asGain, envCtrl, out
    );
    return out;
  }
  const [r1, r2, r3, r4] = rates;
  const [l1, l2, l3, l4] = levels;
  let cur = l4;
  let stage = 0;
  for (let idx = 0; idx < nCtrl; idx++) {
    if (idx >= ctrlOff && stage < 4) stage = 4;
    envCtrl[idx] = cur;
    let target = l4;
    let rate = r4;
    if (stage === 0) { target = l1; rate = r1; }
    else if (stage === 1) { target = l2; rate = r2; }
    else if (stage === 2) { target = l3; rate = r3; }
    else if (stage === 3) continue;
    const diff = target - cur;
    if (Math.abs(diff) <= 1e-6) {
      cur = target;
      if (stage < 3) stage++;
    } else {
      const step = egRateToSlope(rate, diff > 0) * dt;
      if (Math.abs(diff) <= step) {
        cur = target;
        if (stage < 3) stage++;
      } else {
        cur += diff > 0 ? step : -step;
      }
    }
  }
  if (asGain) {
    for (let i = 0; i < nCtrl; i++) envCtrl[i] = outputLevelToGain(envCtrl[i]);
  }
  const invStep = 1.0 / controlStep;
  for (let i = 0; i < nSamples; i++) {
    const pos = i * invStep;
    const lo = Math.floor(pos);
    const frac = pos - lo;
    out[i] = envCtrl[lo] * (1.0 - frac) + envCtrl[lo + 1] * frac;
  }
  return out;
}

export function feedbackToRadians(feedback: number): number {
  const fb = feedback < 0 ? 0 : feedback > 7 ? 7 : Math.trunc(feedback);
  return FB_RAD_LUT[fb];
}

export function operatorFrequency(op: DX7Operator, f0Hz: number): number {
  if (op.oscMode === 1) return operatorFixedHz(op);
  const detuneHz = (op.detune - 7) * 0.08 * (1.0 + f0Hz / 440.0);
  return Math.max(0.5, f0Hz * operatorFreqRatio(op) + detuneHz);
}

function selfFbUnitInto(
  phase: Float64Array,
  fbEnv: Float64Array,
  extMod: Float64Array | null,
  n: number,
  fbRad: number,
  outS: Float64Array,
  tmpBase: Float64Array,
  tmpNext: Float64Array
): void {
  if (extMod) {
    for (let i = 0; i < n; i++) {
      const b = phase[i] + extMod[i];
      tmpBase[i] = b;
      outS[i] = fastSin(b);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const b = phase[i];
      tmpBase[i] = b;
      outS[i] = fastSin(b);
    }
  }
  if (fbRad <= 0) return;
  const nIter = fbRad < 0.85 ? 6 : 10;
  const alpha = fbRad < 0.85 ? 0.65 : 0.45;
  const oma = 1.0 - alpha;
  let cur = outS;
  let nxt = tmpNext;
  for (let it = 0; it < nIter; it++) {
    nxt[0] = oma * cur[0] + alpha * fastSin(tmpBase[0]);
    if (n > 1) nxt[1] = oma * cur[1] + alpha * fastSin(tmpBase[1] + 0.5 * fbEnv[1] * cur[0]);
    for (let i = 2; i < n; i++) {
      const fp = 0.5 * fbEnv[i] * (cur[i - 1] + cur[i - 2]);
      nxt[i] = oma * cur[i] + alpha * fastSin(tmpBase[i] + fp);
    }
    const sw = cur;
    cur = nxt;
    nxt = sw;
  }
  if (cur !== outS) outS.set(cur);
}

export interface RenderOptions {
  f0Hz?: number;
  durationS?: number;
  noteOffS?: number;
  sampleRate?: number;
  velocity?: number;
  normalizePeak?: boolean;
}

export function keyboardLevelScalingDelta(op: DX7Operator, midiNote: number): number {
  if (op.kbdLeftDepth <= 0 && op.kbdRightDepth <= 0) return 0;
  const bpMidi = op.kbdBreakPoint + 21.0;
  const diff = midiNote - bpMidi;
  let depth = 0;
  let curve = 0;
  let dist = 0;
  if (diff < 0) {
    depth = op.kbdLeftDepth;
    curve = op.kbdLeftCurve;
    dist = -diff;
  } else if (diff > 0) {
    depth = op.kbdRightDepth;
    curve = op.kbdRightCurve;
    dist = diff;
  } else {
    return 0;
  }
  if (depth <= 0) return 0;
  const x = Math.min(dist / 36.0, 1.5);
  let mag: number;
  if (curve === 0 || curve === 3) {
    mag = (depth / 99.0) * 32.0 * x;
  } else {
    const expBase = Math.pow(2.0, -2.5);
    mag = ((depth / 99.0) * 32.0 * (Math.pow(2.0, 2.5 * (x - 1.0)) - expBase)) / (1.0 - expBase);
  }
  return curve === 0 || curve === 1 ? -mag : mag;
}

export function keyboardRateScalingOffset(kbdRateScaling: number, midiNote: number): number {
  const krs = kbdRateScaling < 0 ? 0 : kbdRateScaling > 7 ? 7 : Math.trunc(kbdRateScaling);
  if (krs === 0) return 0;
  const normKey = Math.max(0.0, Math.min(1.0, (midiNote - 21.0) / 84.0));
  const raw = krs * 2.2 * normKey;
  const fl = Math.floor(raw);
  const frac = raw - fl;
  if (Math.abs(frac - 0.5) < 1e-12) return fl % 2 === 0 ? fl : fl + 1;
  return Math.round(raw);
}

export function velocityLevelDelta(keyVelSens: number, velocity: number): number {
  const kvs = keyVelSens < 0 ? 0 : keyVelSens > 7 ? 7 : Math.trunc(keyVelSens);
  const vel = velocity < 0.05 ? 0.05 : velocity > 1.0 ? 1.0 : velocity;
  if (kvs === 0 || vel >= 1.0 - 1e-9) return 0;
  return -(kvs / 7.0) * 34.0 * (1.0 - vel);
}

/* Pre-cached algorithm metadata (carriers array, isCarrier flags, incoming modulator arrays) */
interface AlgMeta {
  carriers: readonly number[];
  isCarrier: Uint8Array;
  inc: number[][];
  fbSrc: number;
  fbDst: number;
  invSqrtC: number;
}
const ALG_META: AlgMeta[] = new Array(33);
function getAlgMeta(id: number): AlgMeta {
  const cid = id < 1 ? 1 : id > 32 ? 32 : id;
  let meta = ALG_META[cid];
  if (!meta) {
    const alg = getAlgorithm(cid);
    const incMap = modulatorsForOperator(alg);
    const isCarrier = new Uint8Array(7);
    for (const c of alg.carriers) isCarrier[c] = 1;
    const inc: number[][] = [[], incMap[1], incMap[2], incMap[3], incMap[4], incMap[5], incMap[6]];
    meta = {
      carriers: alg.carriers,
      isCarrier,
      inc,
      fbSrc: alg.feedbackSrc,
      fbDst: alg.feedbackDst,
      invSqrtC: 1.0 / Math.sqrt(alg.carriers.length),
    };
    ALG_META[cid] = meta;
  }
  return meta;
}

/* Zero-allocation 2-way set-associative Float64Array cache keyed by 64-bit split int32 pair (h1, h2) */
const F64_VIEW = new Float64Array(1);
const I32_VIEW = new Int32Array(F64_VIEW.buffer);

function hmix(h: number, v: number): number {
  let x = (h ^ (v + 0x9e3779b9)) | 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) | 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) | 0;
  return (x ^ (x >>> 16)) | 0;
}

class VecCache2Way {
  readonly mask: number;
  readonly k1: Int32Array;
  readonly k2: Int32Array;
  readonly valid: Uint8Array;
  readonly repl: Uint8Array;
  readonly vals: (Float64Array | null)[];

  constructor(buckets: number) {
    this.mask = buckets - 1;
    const slots = buckets * 2;
    this.k1 = new Int32Array(slots);
    this.k2 = new Int32Array(slots);
    this.valid = new Uint8Array(slots);
    this.repl = new Uint8Array(buckets);
    this.vals = new Array<Float64Array | null>(slots).fill(null);
  }

  lookup(h1: number, h2: number): number {
    const bkt = (h1 ^ h2) & this.mask;
    const s0 = bkt << 1;
    const s1 = s0 + 1;
    if (this.valid[s0] && this.k1[s0] === h1 && this.k2[s0] === h2) {
      this.repl[bkt] = 1;
      return s0;
    }
    if (this.valid[s1] && this.k1[s1] === h1 && this.k2[s1] === h2) {
      this.repl[bkt] = 0;
      return s1;
    }
    return -1;
  }

  allocSlot(h1: number, h2: number, n: number): { slot: number; buf: Float64Array } {
    const bkt = (h1 ^ h2) & this.mask;
    const s0 = bkt << 1;
    const s1 = s0 + 1;
    const slot = !this.valid[s0] ? s0 : !this.valid[s1] ? s1 : s0 + this.repl[bkt];
    this.repl[bkt] = slot === s0 ? 1 : 0;
    let buf = this.vals[slot];
    if (!buf) {
      buf = new Float64Array(n);
      this.vals[slot] = buf;
    }
    this.valid[slot] = 1;
    this.k1[slot] = h1;
    this.k2[slot] = h2;
    return { slot, buf };
  }
}

/**
 * Persistent zero-allocation incremental branch-cached float64 DX7 synthesis engine.
 * Caches operator envelopes, phases, unmodulated sines, and per-op branches so
 * coordinate-search perturbations recompute only changed operators and downstream paths.
 */
export class FastDX7Engine {
  readonly f0Hz: number;
  readonly midiBase: number;
  readonly sampleRate: number;
  readonly nSamples: number;
  readonly noteOffSample: number;
  readonly velocity: number;
  readonly velIsOne: boolean;

  private readonly nCtrl: number;
  private readonly ctrlOff: number;
  private readonly dtCtrl: number;
  private readonly tLin: Float64Array;
  private readonly envCtrlBuf: Float64Array;
  readonly mixBuf: Float64Array;
  private readonly modBuf: Float64Array;
  private readonly fbEnvBuf: Float64Array;
  private readonly fbBaseBuf: Float64Array;
  private readonly fbNextBuf: Float64Array;
  private readonly zerosBuf: Float64Array;

  private readonly envCache: VecCache2Way;
  private readonly phaseCache: VecCache2Way;
  private readonly unmodSin: (Float64Array | null)[];
  private readonly unmodValid: Uint8Array;
  private readonly pegCache: VecCache2Way;
  private readonly rawCaches: VecCache2Way[];
  private readonly unitCaches: VecCache2Way[];
  private readonly outCaches: VecCache2Way[];

  private readonly opOutArr: (Float64Array | null)[] = new Array(6).fill(null);
  private readonly opOutK1 = new Int32Array(6);
  private readonly opOutK2 = new Int32Array(6);
  private readonly unitOutArr: (Float64Array | null)[] = new Array(6).fill(null);
  private readonly scales = new Float64Array(6);
  private readonly modPtrs: (Float64Array | null)[] = new Array(6).fill(null);
  private readonly cPtrs: (Float64Array | null)[] = new Array(6).fill(null);
  private readonly cWeights = new Float64Array(6);

  constructor(
    f0Hz: number,
    durationS: number,
    noteOffS: number,
    sampleRate: number,
    velocity = 1.0,
    opBuckets = 16
  ) {
    this.f0Hz = f0Hz;
    this.midiBase = hzToMidi(f0Hz);
    this.sampleRate = sampleRate;
    this.nSamples = Math.max(64, Math.round(durationS * sampleRate));
    this.noteOffSample = Math.max(1, Math.min(this.nSamples, Math.round(noteOffS * sampleRate)));
    this.velocity = Math.max(0.05, Math.min(1.0, velocity));
    this.velIsOne = this.velocity >= 1.0 - 1e-9;

    this.nCtrl = Math.floor((this.nSamples + 63) / 64) + 1;
    this.ctrlOff = Math.max(1, Math.floor(this.noteOffSample / 64));
    this.dtCtrl = 64.0 / sampleRate;

    const n = this.nSamples;
    this.tLin = new Float64Array(n);
    const invSr = 1.0 / sampleRate;
    for (let i = 0; i < n; i++) this.tLin[i] = i * invSr;
    this.envCtrlBuf = new Float64Array(this.nCtrl);
    this.mixBuf = new Float64Array(n);
    this.modBuf = new Float64Array(n);
    this.fbEnvBuf = new Float64Array(n);
    this.fbBaseBuf = new Float64Array(n);
    this.fbNextBuf = new Float64Array(n);
    this.zerosBuf = new Float64Array(n);

    this.envCache = new VecCache2Way(64);
    this.phaseCache = new VecCache2Way(32);
    this.unmodSin = new Array<Float64Array | null>(64).fill(null);
    this.unmodValid = new Uint8Array(64);
    this.pegCache = new VecCache2Way(8);
    this.rawCaches = [];
    this.unitCaches = [];
    this.outCaches = [];
    for (let i = 0; i < 6; i++) {
      this.rawCaches.push(new VecCache2Way(opBuckets));
      this.unitCaches.push(new VecCache2Way(opBuckets));
      this.outCaches.push(new VecCache2Way(opBuckets));
    }
  }

  private getEnvGain(
    r1: number, r2: number, r3: number, r4: number,
    l1: number, l2: number, l3: number, l4: number
  ): { buf: Float64Array; k1: number; k2: number } {
    const k1 = (r1 & 127) | ((r2 & 127) << 7) | ((r3 & 127) << 14) | ((r4 & 127) << 21);
    const k2 = (l1 & 127) | ((l2 & 127) << 7) | ((l3 & 127) << 14) | ((l4 & 127) << 21);
    const hit = this.envCache.lookup(k1, k2);
    if (hit >= 0) return { buf: this.envCache.vals[hit]!, k1, k2 };
    const { buf } = this.envCache.allocSlot(k1, k2, this.nSamples);
    renderEnvInto(
      r1, r2, r3, r4, l1, l2, l3, l4,
      this.nSamples, this.nCtrl, this.ctrlOff, this.dtCtrl, true, this.envCtrlBuf, buf
    );
    return { buf, k1, k2 };
  }

  private getCumPitch(pr: Tuple4, pl: Tuple4): { buf: Float64Array; k1: number; k2: number } {
    const k1 = (pr[0] & 127) | ((pr[1] & 127) << 7) | ((pr[2] & 127) << 14) | ((pr[3] & 127) << 21);
    const k2 = (pl[0] & 127) | ((pl[1] & 127) << 7) | ((pl[2] & 127) << 14) | ((pl[3] & 127) << 21);
    const hit = this.pegCache.lookup(k1, k2);
    if (hit >= 0) return { buf: this.pegCache.vals[hit]!, k1, k2 };
    const { buf } = this.pegCache.allocSlot(k1, k2, this.nSamples);
    renderEnvInto(
      pr[0], pr[1], pr[2], pr[3], pl[0], pl[1], pl[2], pl[3],
      this.nSamples, this.nCtrl, this.ctrlOff, this.dtCtrl, false, this.envCtrlBuf, buf
    );
    let acc = 0.0;
    const invSr = 1.0 / this.sampleRate;
    const scale = 0.48 / 12.0;
    const n = this.nSamples;
    for (let i = 0; i < n; i++) {
      acc += Math.pow(2.0, (buf[i] - 50.0) * scale) * invSr;
      buf[i] = acc;
    }
    return { buf, k1, k2 };
  }

  private getPhaseSlot(
    op: DX7Operator,
    transpose: number,
    effF0: number,
    pegK1: number,
    pegK2: number,
    cumPitch: Float64Array | null
  ): { slot: number; buf: Float64Array; k1: number; k2: number } {
    let k1: number;
    let k2: number;
    if (op.oscMode === 1) {
      k1 = 0x1000000 | ((op.freqCoarse & 31) << 8) | (op.freqFine & 127);
      k2 = 0x55aa55;
    } else {
      k1 = hmix(((op.freqCoarse & 31) << 16) | ((op.freqFine & 127) << 8) | (op.detune & 31), (transpose << 8) ^ pegK1);
      k2 = hmix(pegK2, ((op.freqCoarse & 31) << 7) | (op.freqFine & 127) | ((op.detune & 31) << 14));
    }
    const hit = this.phaseCache.lookup(k1, k2);
    if (hit >= 0) return { slot: hit, buf: this.phaseCache.vals[hit]!, k1, k2 };
    const { slot, buf } = this.phaseCache.allocSlot(k1, k2, this.nSamples);
    this.unmodValid[slot] = 0;
    const freq = operatorFrequency(op, effF0);
    const w = TWO_PI * freq;
    const n = this.nSamples;
    if (op.oscMode === 0 && cumPitch) {
      for (let i = 0; i < n; i++) buf[i] = w * cumPitch[i];
    } else {
      const tl = this.tLin;
      for (let i = 0; i < n; i++) buf[i] = w * tl[i];
    }
    return { slot, buf, k1, k2 };
  }

  render(patch: DX7Patch, normalizePeak = false, copyOut = false): Float64Array {
    const n = this.nSamples;
    const alg = getAlgMeta(patch.algorithm);
    const fb = patch.feedback < 0 ? 0 : patch.feedback > 7 ? 7 : patch.feedback;
    const transpose = patch.transpose;
    const effF0 = transpose === 24 ? this.f0Hz : this.f0Hz * Math.pow(2.0, (transpose - 24) / 12.0);
    const midiNote = transpose === 24 ? this.midiBase : hzToMidi(effF0);

    const pl = patch.pitchEgLevels;
    const hasPeg = pl[0] !== 50 || pl[1] !== 50 || pl[2] !== 50 || pl[3] !== 50;
    let pegK1 = 0;
    let pegK2 = 0;
    let cumPitch: Float64Array | null = null;
    if (hasPeg) {
      const peg = this.getCumPitch(patch.pitchEgRates, pl);
      cumPitch = peg.buf;
      pegK1 = peg.k1;
      pegK2 = peg.k2;
    }

    const fbRad = FB_RAD_LUT[fb];
    const multiOpFb = fbRad > 0 && alg.fbSrc !== alg.fbDst;
    if (multiOpFb) {
      return this.renderMultiFb(patch, alg, effF0, midiNote, transpose, pegK1, pegK2, cumPitch, fbRad, normalizePeak, copyOut);
    }

    const opOutArr = this.opOutArr;
    const opOutK1 = this.opOutK1;
    const opOutK2 = this.opOutK2;
    const unitOutArr = this.unitOutArr;
    const scales = this.scales;
    for (let i = 0; i < 6; i++) {
      opOutArr[i] = null;
      unitOutArr[i] = null;
      scales[i] = 0;
    }

    for (let opIdx = 6; opIdx >= 1; opIdx--) {
      const i = opIdx - 1;
      const op = patch.operators[i];
      const ol = op.outputLevel;
      if (ol <= 0) continue;
      const kd = op.kbdLeftDepth === 0 && op.kbdRightDepth === 0 ? 0.0 : keyboardLevelScalingDelta(op, midiNote);
      const vd = this.velIsOne || op.keyVelSens <= 0 ? 0.0 : velocityLevelDelta(op.keyVelSens, this.velocity);
      const bg = kd === 0.0 && vd === 0.0 ? OL_GAIN_INT[ol > 99 ? 99 : ol] : outputLevelToGain(ol + kd + vd);
      if (bg <= 0) continue;

      const isC = alg.isCarrier[opIdx] === 1;
      const scale = isC ? bg : bg * MAX_MOD_INDEX;
      scales[i] = scale;

      const kb = op.kbdRateScaling === 0 ? 0 : keyboardRateScalingOffset(op.kbdRateScaling, midiNote);
      const er = op.egRates;
      const el = op.egLevels;
      const r1 = er[0] + kb > 99 ? 99 : er[0] + kb;
      const r2 = er[1] + kb > 99 ? 99 : er[1] + kb;
      const r3 = er[2] + kb > 99 ? 99 : er[2] + kb;
      const r4 = er[3] + kb > 99 ? 99 : er[3] + kb;
      const envObj = this.getEnvGain(r1, r2, r3, r4, el[0], el[1], el[2], el[3]);
      const envGain = envObj.buf;
      const phObj = this.getPhaseSlot(op, transpose, effF0, pegK1, pegK2, cumPitch);
      const ph = phObj.buf;

      const inc = alg.inc[opIdx];
      let nMods = 0;
      let modH1 = 0x517cc1b7 | 0;
      let modH2 = 0x27220a95 | 0;
      for (let j = 0; j < inc.length; j++) {
        const sIdx = inc[j];
        const si = sIdx - 1;
        const sArr = opOutArr[si];
        if (sArr !== null) {
          this.modPtrs[nMods++] = sArr;
          modH1 = hmix(modH1, opOutK1[si] ^ (sIdx << 24));
          modH2 = hmix(modH2, opOutK2[si] ^ (sIdx * 0x10101));
        }
      }

      const isSfb = fbRad > 0 && opIdx === alg.fbSrc;
      let rawSin: Float64Array;
      let rk1: number;
      let rk2: number;

      if (!isSfb && nMods === 0) {
        rk1 = hmix(0x101, phObj.k1);
        rk2 = hmix(0x102, phObj.k2);
        const pslot = phObj.slot;
        if (!this.unmodValid[pslot]) {
          let us = this.unmodSin[pslot];
          if (!us) {
            us = new Float64Array(n);
            this.unmodSin[pslot] = us;
          }
          for (let k = 0; k < n; k++) us[k] = fastSin(ph[k]);
          this.unmodValid[pslot] = 1;
        }
        rawSin = this.unmodSin[pslot]!;
      } else {
        if (isSfb) {
          rk1 = hmix(hmix(hmix(0x202, phObj.k1), envObj.k1), modH1 ^ (fb << 20));
          rk2 = hmix(hmix(hmix(0x203, phObj.k2), envObj.k2), modH2 ^ (fb * 131));
        } else {
          rk1 = hmix(hmix(0x303, phObj.k1), modH1);
          rk2 = hmix(hmix(0x304, phObj.k2), modH2);
        }
        const rcache = this.rawCaches[i];
        const rhit = rcache.lookup(rk1, rk2);
        if (rhit >= 0) {
          rawSin = rcache.vals[rhit]!;
        } else {
          rawSin = rcache.allocSlot(rk1, rk2, n).buf;
          let modIn: Float64Array | null = null;
          if (nMods === 1) {
            modIn = this.modPtrs[0]!;
          } else if (nMods > 1) {
            const mb = this.modBuf;
            const m0 = this.modPtrs[0]!;
            const m1 = this.modPtrs[1]!;
            for (let k = 0; k < n; k++) mb[k] = m0[k] + m1[k];
            for (let m = 2; m < nMods; m++) {
              const mm = this.modPtrs[m]!;
              for (let k = 0; k < n; k++) mb[k] += mm[k];
            }
            modIn = mb;
          }
          if (isSfb) {
            const fbe = this.fbEnvBuf;
            for (let k = 0; k < n; k++) fbe[k] = fbRad * envGain[k];
            selfFbUnitInto(ph, fbe, modIn, n, fbRad, rawSin, this.fbBaseBuf, this.fbNextBuf);
          } else {
            const mi = modIn!;
            for (let k = 0; k < n; k++) rawSin[k] = fastSin(ph[k] + mi[k]);
          }
        }
      }

      const uk1 = hmix(rk1, envObj.k1);
      const uk2 = hmix(rk2, envObj.k2);
      const ucache = this.unitCaches[i];
      const uhit = ucache.lookup(uk1, uk2);
      let uout: Float64Array | null = uhit >= 0 ? ucache.vals[uhit]! : null;

      if (!isC) {
        F64_VIEW[0] = scale;
        const ok1 = hmix(uk1, I32_VIEW[0]);
        const ok2 = hmix(uk2, I32_VIEW[1]);
        const ocache = this.outCaches[i];
        let oout: Float64Array | null = null;
        if (uout !== null) {
          const ohit = ocache.lookup(ok1, ok2);
          if (ohit >= 0) oout = ocache.vals[ohit]!;
        }
        if (uout === null) {
          uout = ucache.allocSlot(uk1, uk2, n).buf;
          oout = ocache.allocSlot(ok1, ok2, n).buf;
          for (let k = 0; k < n; k++) {
            const u = envGain[k] * rawSin[k];
            uout[k] = u;
            oout[k] = scale * u;
          }
        } else if (oout === null) {
          oout = ocache.allocSlot(ok1, ok2, n).buf;
          for (let k = 0; k < n; k++) oout[k] = scale * uout[k];
        }
        unitOutArr[i] = uout;
        opOutArr[i] = oout;
        opOutK1[i] = ok1;
        opOutK2[i] = ok2;
      } else {
        if (uout === null) {
          uout = ucache.allocSlot(uk1, uk2, n).buf;
          for (let k = 0; k < n; k++) uout[k] = envGain[k] * rawSin[k];
        }
        unitOutArr[i] = uout;
      }
    }

    let nc = 0;
    const invC = alg.invSqrtC;
    for (let c = 0; c < alg.carriers.length; c++) {
      const ci = alg.carriers[c] - 1;
      const u = unitOutArr[ci];
      if (u !== null) {
        this.cPtrs[nc] = u;
        this.cWeights[nc] = scales[ci] * invC;
        nc++;
      }
    }
    const mix = this.mixBuf;
    if (nc === 0) {
      mix.fill(0);
    } else if (nc === 1) {
      const p0 = this.cPtrs[0]!;
      const w0 = this.cWeights[0];
      for (let i = 0; i < n; i++) mix[i] = w0 * p0[i];
    } else if (nc === 2) {
      const p0 = this.cPtrs[0]!, p1 = this.cPtrs[1]!;
      const w0 = this.cWeights[0], w1 = this.cWeights[1];
      for (let i = 0; i < n; i++) mix[i] = w0 * p0[i] + w1 * p1[i];
    } else if (nc === 3) {
      const p0 = this.cPtrs[0]!, p1 = this.cPtrs[1]!, p2 = this.cPtrs[2]!;
      const w0 = this.cWeights[0], w1 = this.cWeights[1], w2 = this.cWeights[2];
      for (let i = 0; i < n; i++) mix[i] = w0 * p0[i] + w1 * p1[i] + w2 * p2[i];
    } else if (nc === 4) {
      const p0 = this.cPtrs[0]!, p1 = this.cPtrs[1]!, p2 = this.cPtrs[2]!, p3 = this.cPtrs[3]!;
      const w0 = this.cWeights[0], w1 = this.cWeights[1], w2 = this.cWeights[2], w3 = this.cWeights[3];
      for (let i = 0; i < n; i++) mix[i] = w0 * p0[i] + w1 * p1[i] + w2 * p2[i] + w3 * p3[i];
    } else {
      const p0 = this.cPtrs[0]!;
      const w0 = this.cWeights[0];
      for (let i = 0; i < n; i++) mix[i] = w0 * p0[i];
      for (let c = 1; c < nc; c++) {
        const pc = this.cPtrs[c]!;
        const wc = this.cWeights[c];
        for (let i = 0; i < n; i++) mix[i] += wc * pc[i];
      }
    }

    if (normalizePeak) {
      let peak = 0;
      for (let i = 0; i < n; i++) {
        const a = mix[i] < 0 ? -mix[i] : mix[i];
        if (a > peak) peak = a;
      }
      if (peak > 1e-8) {
        const gain = 0.92 / peak;
        for (let i = 0; i < n; i++) mix[i] *= gain;
      }
    }
    return copyOut ? new Float64Array(mix) : mix;
  }

  private renderMultiFb(
    patch: DX7Patch,
    alg: AlgMeta,
    effF0: number,
    midiNote: number,
    transpose: number,
    pegK1: number,
    pegK2: number,
    cumPitch: Float64Array | null,
    fbRad: number,
    normalizePeak: boolean,
    copyOut: boolean
  ): Float64Array {
    const n = this.nSamples;
    const opPh: (Float64Array | null)[] = new Array(6).fill(null);
    const opAmp: (Float64Array | null)[] = new Array(6).fill(null);
    const opOut: Float64Array[] = new Array(6).fill(this.zerosBuf);

    for (let i = 0; i < 6; i++) {
      const op = patch.operators[i];
      if (op.outputLevel <= 0) continue;
      const kd = keyboardLevelScalingDelta(op, midiNote);
      const vd = this.velIsOne || op.keyVelSens <= 0 ? 0.0 : velocityLevelDelta(op.keyVelSens, this.velocity);
      const bg = outputLevelToGain(op.outputLevel + kd + vd);
      if (bg <= 0) continue;
      opPh[i] = this.getPhaseSlot(op, transpose, effF0, pegK1, pegK2, cumPitch).buf;
      const kb = op.kbdRateScaling === 0 ? 0 : keyboardRateScalingOffset(op.kbdRateScaling, midiNote);
      const er = op.egRates;
      const el = op.egLevels;
      const eg = this.getEnvGain(
        Math.min(99, er[0] + kb), Math.min(99, er[1] + kb), Math.min(99, er[2] + kb), Math.min(99, er[3] + kb),
        el[0], el[1], el[2], el[3]
      ).buf;
      const scale = alg.isCarrier[i + 1] ? bg : bg * MAX_MOD_INDEX;
      const amp = new Float64Array(n);
      for (let k = 0; k < n; k++) amp[k] = scale * eg[k];
      opAmp[i] = amp;
      opOut[i] = new Float64Array(n);
    }

    const fbBuf = new Float64Array(n);
    let maxSrc = 0;
    const sa = opAmp[alg.fbSrc - 1];
    if (sa) {
      for (let k = 0; k < n; k++) {
        const a = Math.abs(sa[k]);
        if (a > maxSrc) maxSrc = a;
      }
    }
    const fbScale = fbRad / Math.max(1e-6, maxSrc || 1.0);
    for (let pass = 0; pass < 8; pass++) {
      for (let opIdx = 6; opIdx >= 1; opIdx--) {
        const i = opIdx - 1;
        const amp = opAmp[i];
        if (!amp) continue;
        const ph = opPh[i]!;
        const out = opOut[i];
        const inc = alg.inc[opIdx];
        let hasMod = false;
        for (let j = 0; j < inc.length; j++) {
          const s = inc[j] - 1;
          if (!opAmp[s]) continue;
          const ss = opOut[s];
          if (!hasMod) {
            this.modBuf.set(ss);
            hasMod = true;
          } else {
            for (let k = 0; k < n; k++) this.modBuf[k] += ss[k];
          }
        }
        if (opIdx === alg.fbDst) {
          if (!hasMod) {
            for (let k = 0; k < n; k++) this.modBuf[k] = fbBuf[k] * fbScale;
            hasMod = true;
          } else {
            for (let k = 0; k < n; k++) this.modBuf[k] += fbBuf[k] * fbScale;
          }
        }
        if (hasMod) {
          const mb = this.modBuf;
          for (let k = 0; k < n; k++) out[k] = amp[k] * fastSin(ph[k] + mb[k]);
        } else {
          for (let k = 0; k < n; k++) out[k] = amp[k] * fastSin(ph[k]);
        }
      }
      const fsrc = opOut[alg.fbSrc - 1];
      fbBuf[0] *= 0.5;
      for (let k = 1; k < n; k++) fbBuf[k] = 0.5 * fbBuf[k] + 0.5 * fsrc[k - 1];
    }

    const mix = this.mixBuf;
    mix.fill(0);
    for (const cIdx of alg.carriers) {
      const co = opOut[cIdx - 1];
      for (let k = 0; k < n; k++) mix[k] += co[k];
    }
    const invC = alg.invSqrtC;
    for (let k = 0; k < n; k++) mix[k] *= invC;

    if (normalizePeak) {
      let peak = 0;
      for (let k = 0; k < n; k++) {
        const a = Math.abs(mix[k]);
        if (a > peak) peak = a;
      }
      if (peak > 1e-8) {
        const g = 0.92 / peak;
        for (let k = 0; k < n; k++) mix[k] *= g;
      }
    }
    return copyOut ? new Float64Array(mix) : mix;
  }
}

export function renderPatch(patch: DX7Patch, opts: RenderOptions = {}): Float64Array {
  const p = clampPatch(patch);
  const f0Hz = opts.f0Hz ?? 261.625565;
  const durationS = opts.durationS ?? 1.0;
  const sampleRate = opts.sampleRate ?? 16000;
  const noteOffS = opts.noteOffS ?? durationS * 0.78;
  const vel = Math.max(0.05, Math.min(1.0, opts.velocity ?? 1.0));
  const normalizePeak = opts.normalizePeak ?? false;
  const eng = new FastDX7Engine(f0Hz, durationS, noteOffS, sampleRate, vel, 4);
  return eng.render(p, normalizePeak, true);
}
