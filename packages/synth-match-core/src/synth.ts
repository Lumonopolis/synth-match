import { getAlgorithm, modulatorsForOperator } from "./algorithms.js";
import { clampPatch, DX7Operator, DX7Patch, operatorFixedHz, operatorFreqRatio, Tuple4 } from "./patch.js";

const TWO_PI = 2.0 * Math.PI;
const MAX_MOD_INDEX = 4.0 * Math.PI;
const BASE20 = Math.pow(2.0, (20.0 - 99.0) / 8.0);

export function midiToHz(midiNote: number): number {
  return 440.0 * Math.pow(2.0, (midiNote - 69.0) / 12.0);
}

export function hzToMidi(hz: number): number {
  return 69.0 + 12.0 * Math.log2(Math.max(hz, 1e-6) / 440.0);
}

export function outputLevelToGain(ol: number): number {
  if (ol <= 0) return 0;
  if (ol >= 99) return 1;
  if (ol >= 20) return Math.pow(2.0, (ol - 99.0) / 8.0);
  const ratio = ol / 20.0;
  return BASE20 * ratio * ratio;
}

export function egRateToSlope(rate: number, rising: boolean): number {
  const r = Math.max(0, Math.min(99, Math.trunc(rate)));
  const slope = 0.8 * Math.pow(2.0, r / 6.8);
  return rising ? slope * 3.0 : slope;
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
  const [r1, r2, r3, r4] = rates;
  const [l1, l2, l3, l4] = levels;
  const nCtrl = Math.floor((nSamples + controlStep - 1) / controlStep) + 1;
  const dt = controlStep / sampleRate;
  const ctrlOff = Math.max(1, Math.floor(noteOffSample / controlStep));

  const envCtrl = new Float64Array(nCtrl);
  let cur = l4;
  let stage = 0;

  for (let idx = 0; idx < nCtrl; idx++) {
    if (idx >= ctrlOff && stage < 4) stage = 4;
    envCtrl[idx] = cur;
    let target = l4;
    let rate = r4;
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
    }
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

  const out = new Float64Array(nSamples);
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
  const fb = Math.max(0, Math.min(7, Math.trunc(feedback)));
  if (fb === 0) return 0;
  return 1.85 * Math.pow(2.0, (fb - 7) * 0.78);
}

export function operatorFrequency(op: DX7Operator, f0Hz: number): number {
  if (op.oscMode === 1) return operatorFixedHz(op);
  const detuneHz = (op.detune - 7) * 0.08 * (1.0 + f0Hz / 440.0);
  return Math.max(0.5, f0Hz * operatorFreqRatio(op) + detuneHz);
}

function renderSelfFeedbackOp(
  phase: Float64Array,
  amp: Float64Array,
  fbEnv: Float64Array,
  fbRad: number,
  extMod: Float64Array | null
): Float64Array {
  const n = phase.length;
  const base = new Float64Array(n);
  if (extMod) {
    for (let i = 0; i < n; i++) base[i] = phase[i] + extMod[i];
  } else {
    base.set(phase);
  }
  const s = new Float64Array(n);
  for (let i = 0; i < n; i++) s[i] = Math.sin(base[i]);
  if (fbRad <= 0) {
    for (let i = 0; i < n; i++) s[i] *= amp[i];
    return s;
  }
  const nIter = fbRad < 0.85 ? 6 : 10;
  const alpha = fbRad < 0.85 ? 0.65 : 0.45;
  const oneMinusA = 1.0 - alpha;
  const next = new Float64Array(n);
  for (let it = 0; it < nIter; it++) {
    next[0] = oneMinusA * s[0] + alpha * Math.sin(base[0]);
    if (n > 1) {
      next[1] = oneMinusA * s[1] + alpha * Math.sin(base[1] + fbEnv[1] * 0.5 * s[0]);
    }
    for (let i = 2; i < n; i++) {
      const fbPhase = fbEnv[i] * (0.5 * (s[i - 1] + s[i - 2]));
      next[i] = oneMinusA * s[i] + alpha * Math.sin(base[i] + fbPhase);
    }
    s.set(next);
  }
  for (let i = 0; i < n; i++) s[i] *= amp[i];
  return s;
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
    mag = (depth / 99.0) * 32.0 * (Math.pow(2.0, 2.5 * (x - 1.0)) - expBase) / (1.0 - expBase);
  }
  return curve === 0 || curve === 1 ? -mag : mag;
}

export function keyboardRateScalingOffset(kbdRateScaling: number, midiNote: number): number {
  const krs = Math.max(0, Math.min(7, Math.trunc(kbdRateScaling)));
  if (krs === 0) return 0;
  const normKey = Math.max(0.0, Math.min(1.0, (midiNote - 21.0) / 84.0));
  const raw = krs * 2.2 * normKey;
  // Match Python banker's round cleanly for exact parity
  const fl = Math.floor(raw);
  const frac = raw - fl;
  if (Math.abs(frac - 0.5) < 1e-12) return fl % 2 === 0 ? fl : fl + 1;
  return Math.round(raw);
}

export function velocityLevelDelta(keyVelSens: number, velocity: number): number {
  const kvs = Math.max(0, Math.min(7, Math.trunc(keyVelSens)));
  const vel = Math.max(0.05, Math.min(1.0, velocity));
  if (kvs === 0 || vel >= 1.0 - 1e-9) return 0;
  return -(kvs / 7.0) * 34.0 * (1.0 - vel);
}

export function renderPatch(patch: DX7Patch, opts: RenderOptions = {}): Float64Array {
  const p = clampPatch(patch);
  const f0Hz = opts.f0Hz ?? 261.625565;
  const durationS = opts.durationS ?? 1.0;
  const sampleRate = opts.sampleRate ?? 16000;
  const noteOffS = opts.noteOffS ?? durationS * 0.78;
  const vel = Math.max(0.05, Math.min(1.0, opts.velocity ?? 1.0));
  const normalizePeak = opts.normalizePeak ?? false;

  const alg = getAlgorithm(p.algorithm);
  const incoming = modulatorsForOperator(alg);
  const nSamples = Math.max(64, Math.round(durationS * sampleRate));
  const noteOffSample = Math.max(1, Math.min(nSamples, Math.round(noteOffS * sampleRate)));

  const effF0 = f0Hz * Math.pow(2.0, (p.transpose - 24) / 12.0);
  const midiNote = hzToMidi(effF0);

  let cumPitch: Float64Array | null = null;
  if (
    p.pitchEgLevels[0] !== 50 ||
    p.pitchEgLevels[1] !== 50 ||
    p.pitchEgLevels[2] !== 50 ||
    p.pitchEgLevels[3] !== 50
  ) {
    const pegLv = renderDx7Envelope(p.pitchEgRates, p.pitchEgLevels, nSamples, noteOffSample, sampleRate);
    cumPitch = new Float64Array(nSamples);
    let acc = 0;
    const invSr = 1.0 / sampleRate;
    for (let i = 0; i < nSamples; i++) {
      const semis = (pegLv[i] - 50.0) * 0.48;
      acc += Math.pow(2.0, semis / 12.0) * invSr;
      cumPitch[i] = acc;
    }
  }

  const invSr = 1.0 / sampleRate;
  const carriersSet = new Set(alg.carriers);
  const opPhase: Record<number, Float64Array> = {};
  const opAmp: Record<number, Float64Array> = {};
  const opEnvGain: Record<number, Float64Array> = {};
  const opActive: Record<number, boolean> = {};

  for (let opIdx = 1; opIdx <= 6; opIdx++) {
    const op = p.operators[opIdx - 1];
    if (op.outputLevel <= 0) {
      opActive[opIdx] = false;
      opAmp[opIdx] = new Float64Array(nSamples);
      opPhase[opIdx] = new Float64Array(nSamples);
      opEnvGain[opIdx] = new Float64Array(nSamples);
      continue;
    }
    const klsDelta = keyboardLevelScalingDelta(op, midiNote);
    const velDelta = velocityLevelDelta(op.keyVelSens, vel);
    const effOl = Math.max(0.0, Math.min(99.0, op.outputLevel + klsDelta + velDelta));
    const baseGain = outputLevelToGain(effOl);
    if (baseGain <= 0) {
      opActive[opIdx] = false;
      opAmp[opIdx] = new Float64Array(nSamples);
      opPhase[opIdx] = new Float64Array(nSamples);
      opEnvGain[opIdx] = new Float64Array(nSamples);
      continue;
    }
    opActive[opIdx] = true;
    const freq = operatorFrequency(op, effF0);
    const phase = new Float64Array(nSamples);
    const w = TWO_PI * freq;
    if (op.oscMode === 0 && cumPitch) {
      for (let i = 0; i < nSamples; i++) phase[i] = w * cumPitch[i];
    } else {
      const wdt = w * invSr;
      for (let i = 0; i < nSamples; i++) phase[i] = wdt * i;
    }
    opPhase[opIdx] = phase;

    const krsBoost = keyboardRateScalingOffset(op.kbdRateScaling, midiNote);
    const effRates: Tuple4 =
      krsBoost === 0
        ? op.egRates
        : [
            Math.min(99, op.egRates[0] + krsBoost),
            Math.min(99, op.egRates[1] + krsBoost),
            Math.min(99, op.egRates[2] + krsBoost),
            Math.min(99, op.egRates[3] + krsBoost),
          ];
    const envGain = renderDx7Envelope(effRates, op.egLevels, nSamples, noteOffSample, sampleRate, 64, true);
    opEnvGain[opIdx] = envGain;
    const scale = baseGain * (carriersSet.has(opIdx) ? 1.0 : MAX_MOD_INDEX);
    const amp = new Float64Array(nSamples);
    for (let i = 0; i < nSamples; i++) {
      amp[i] = scale * envGain[i];
    }
    opAmp[opIdx] = amp;
  }

  const fbRad = feedbackToRadians(p.feedback);
  const multiOpFb = fbRad > 0 && alg.feedbackSrc !== alg.feedbackDst;
  const opOut: Record<number, Float64Array> = {};

  if (!multiOpFb) {
    for (let opIdx = 6; opIdx >= 1; opIdx--) {
      if (!opActive[opIdx]) {
        opOut[opIdx] = new Float64Array(nSamples);
        continue;
      }
      let modIn: Float64Array | null = null;
      for (const src of incoming[opIdx]) {
        if (!opActive[src]) continue;
        const srcSig = opOut[src];
        if (!modIn) {
          modIn = new Float64Array(srcSig);
        } else {
          for (let i = 0; i < nSamples; i++) modIn[i] += srcSig[i];
        }
      }
      if (fbRad > 0 && opIdx === alg.feedbackSrc) {
        const eg = opEnvGain[opIdx];
        const fbEnv = new Float64Array(nSamples);
        for (let i = 0; i < nSamples; i++) fbEnv[i] = fbRad * eg[i];
        opOut[opIdx] = renderSelfFeedbackOp(opPhase[opIdx], opAmp[opIdx], fbEnv, fbRad, modIn);
      } else {
        const out = new Float64Array(nSamples);
        const ph = opPhase[opIdx];
        const amp = opAmp[opIdx];
        if (modIn) {
          for (let i = 0; i < nSamples; i++) out[i] = amp[i] * Math.sin(ph[i] + modIn[i]);
        } else {
          for (let i = 0; i < nSamples; i++) out[i] = amp[i] * Math.sin(ph[i]);
        }
        opOut[opIdx] = out;
      }
    }
  } else {
    const fbBuf = new Float64Array(nSamples);
    let maxSrcAmp = 0;
    const srcAmpArr = opAmp[alg.feedbackSrc];
    for (let i = 0; i < nSamples; i++) {
      const v = Math.abs(srcAmpArr[i]);
      if (v > maxSrcAmp) maxSrcAmp = v;
    }
    const fbScale = fbRad / Math.max(1e-6, maxSrcAmp || 1.0);
    for (let pass = 0; pass < 8; pass++) {
      for (let opIdx = 6; opIdx >= 1; opIdx--) {
        if (!opActive[opIdx]) {
          opOut[opIdx] = new Float64Array(nSamples);
          continue;
        }
        let modIn: Float64Array | null = null;
        for (const src of incoming[opIdx]) {
          if (!opActive[src]) continue;
          const srcSig = opOut[src];
          if (!modIn) {
            modIn = new Float64Array(srcSig);
          } else {
            for (let i = 0; i < nSamples; i++) modIn[i] += srcSig[i];
          }
        }
        if (opIdx === alg.feedbackDst) {
          if (!modIn) {
            modIn = new Float64Array(nSamples);
            for (let i = 0; i < nSamples; i++) modIn[i] = fbBuf[i] * fbScale;
          } else {
            for (let i = 0; i < nSamples; i++) modIn[i] += fbBuf[i] * fbScale;
          }
        }
        const out = new Float64Array(nSamples);
        const ph = opPhase[opIdx];
        const amp = opAmp[opIdx];
        if (modIn) {
          for (let i = 0; i < nSamples; i++) out[i] = amp[i] * Math.sin(ph[i] + modIn[i]);
        } else {
          for (let i = 0; i < nSamples; i++) out[i] = amp[i] * Math.sin(ph[i]);
        }
        opOut[opIdx] = out;
      }
      const fbSrc = opOut[alg.feedbackSrc];
      fbBuf[0] *= 0.5;
      for (let i = 1; i < nSamples; i++) {
        fbBuf[i] = 0.5 * fbBuf[i] + 0.5 * fbSrc[i - 1];
      }
    }
  }

  const mix = new Float64Array(nSamples);
  const invScale = 1.0 / Math.sqrt(alg.carriers.length);
  for (const cIdx of alg.carriers) {
    const sig = opOut[cIdx];
    for (let i = 0; i < nSamples; i++) mix[i] += sig[i];
  }
  for (let i = 0; i < nSamples; i++) mix[i] *= invScale;

  if (normalizePeak) {
    let peak = 0;
    for (let i = 0; i < nSamples; i++) {
      const v = Math.abs(mix[i]);
      if (v > peak) peak = v;
    }
    if (peak > 1e-8) {
      const gain = 0.92 / peak;
      for (let i = 0; i < nSamples; i++) mix[i] *= gain;
    }
  }
  return mix;
}
