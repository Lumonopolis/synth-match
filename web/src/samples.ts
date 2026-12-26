import { createOperator, createPatch, DX7Patch, midiToHz, renderPatch } from "synth-match-core";

export interface BuiltinSample {
  id: string;
  label: string;
  audio?: Float64Array;
  sampleRate: number;
  url?: string;
}

function adsr(n: number, sr: number, a: number, d: number, s: number, r: number, offFrac = 0.78): Float64Array {
  const off = Math.round(n * offFrac);
  const env = new Float64Array(n);
  const na = Math.max(1, Math.round(a * sr));
  const nd = Math.max(1, Math.round(d * sr));
  const nr = Math.max(1, Math.round(r * sr));
  let i = 0;
  const endA = Math.min(off, na);
  for (; i < endA; i++) env[i] = i / Math.max(1, endA);
  const endD = Math.min(off, i + nd);
  for (; i < endD; i++) {
    const frac = (i - endA) / Math.max(1, endD - endA);
    env[i] = 1.0 - (1.0 - s) * (1.0 - Math.exp(-3.5 * frac));
  }
  for (; i < off; i++) env[i] = s;
  const startR = off > 0 ? env[off - 1] : s;
  for (; i < n; i++) env[i] = startR * Math.exp(-3.5 * ((i - off) / nr));
  return env;
}

function svfLowpass(x: Float64Array, cutStart: number, cutEnd: number, fEnv: Float64Array, q: number, sr: number): Float64Array {
  const y = new Float64Array(x.length);
  let low = 0, band = 0;
  const damp = 1.0 / Math.max(0.55, q);
  for (let i = 0; i < x.length; i++) {
    const cut = Math.min(sr * 0.42, Math.max(40, cutEnd + (cutStart - cutEnd) * fEnv[i]));
    const f = 2.0 * Math.sin((Math.PI * cut) / sr);
    low += f * band;
    const high = x[i] - low - damp * band;
    band += f * high;
    y[i] = low;
  }
  return y;
}

function normalize(x: Float64Array): Float64Array {
  let pk = 1e-8;
  for (let i = 0; i < x.length; i++) if (Math.abs(x[i]) > pk) pk = Math.abs(x[i]);
  const out = new Float64Array(x.length);
  const g = 0.92 / pk;
  for (let i = 0; i < x.length; i++) out[i] = x[i] * g;
  return out;
}

function makeAnalogBass(sr: number): Float64Array {
  const dur = 0.9;
  const n = Math.round(dur * sr);
  const f0 = midiToHz(45); // A2
  const sig = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    let s = 0.35 * Math.sin(2 * Math.PI * 0.5 * f0 * t);
    for (let k = 1; k <= 28; k++) {
      s += (k % 2 === 1 ? 1 : -1) * Math.sin(2 * Math.PI * k * f0 * t) / k;
    }
    sig[i] = s;
  }
  const aEnv = adsr(n, sr, 0.006, 0.22, 0.55, 0.14);
  const fEnv = adsr(n, sr, 0.008, 0.20, 0.22, 0.14);
  const filt = svfLowpass(sig, 1850, 220, fEnv, 2.2, sr);
  for (let i = 0; i < n; i++) filt[i] *= aEnv[i];
  return normalize(filt);
}

function makeModalBell(sr: number): Float64Array {
  const dur = 1.05;
  const n = Math.round(dur * sr);
  const f0 = midiToHz(69); // A4
  const ratios = [1.0, 2.0, 2.76, 4.07, 5.43];
  const amps = [1.0, 0.55, 0.62, 0.30, 0.22];
  const decs = [0.68, 0.45, 0.36, 0.22, 0.14];
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const atk = Math.min(1, t / 0.003);
    let s = 0;
    for (let m = 0; m < ratios.length; m++) {
      s += amps[m] * Math.exp(-t / decs[m]) * Math.sin(2 * Math.PI * f0 * ratios[m] * t);
    }
    y[i] = s * atk;
  }
  return normalize(y);
}

function makePluck(sr: number): Float64Array {
  const dur = 0.9;
  const n = Math.round(dur * sr);
  const f0 = midiToHz(60); // C4
  const period = Math.max(4, Math.round(sr / f0));
  const buf = new Float64Array(period);
  let state = 1337;
  let mean = 0;
  for (let i = 0; i < period; i++) {
    state = (state * 1664525 + 1013904223) >>> 0;
    buf[i] = (state / 0xffffffff) * 2 - 1;
    mean += buf[i];
  }
  mean /= period;
  for (let i = 0; i < period; i++) buf[i] -= mean;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const idx = i % period;
    const nxt = (idx + 1) % period;
    out[i] = buf[idx];
    buf[idx] = 0.996 * (0.58 * buf[idx] + 0.42 * buf[nxt]);
  }
  const fade = Math.round(0.05 * sr);
  for (let i = 0; i < fade; i++) out[n - fade + i] *= 1 - i / fade;
  return normalize(out);
}

function makeJunoBrass(sr: number): Float64Array {
  const dur = 0.95;
  const n = Math.round(dur * sr);
  const f0 = midiToHz(60);
  const f1 = f0 * Math.pow(2, 9 / 1200);
  const sig = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    let s = 0;
    for (let k = 1; k <= 24; k++) {
      const sign = k % 2 === 1 ? 1 : -1;
      s += (sign * (0.55 * Math.sin(2 * Math.PI * k * f0 * t) + 0.45 * Math.sin(2 * Math.PI * k * f1 * t))) / k;
    }
    sig[i] = s;
  }
  const aEnv = adsr(n, sr, 0.075, 0.28, 0.78, 0.18);
  const fEnv = adsr(n, sr, 0.065, 0.24, 0.30, 0.18);
  const filt = svfLowpass(sig, 2600, 720, fEnv, 1.4, sr);
  for (let i = 0; i < n; i++) filt[i] *= aEnv[i];
  return normalize(filt);
}

function makeHeldOutEpiano(sr: number): Float64Array {
  const patch: DX7Patch = createPatch({
    name: "RHODES TGT",
    algorithm: 3,
    feedback: 2,
    operators: [
      createOperator({ outputLevel: 99, freqCoarse: 1, egRates: [97, 58, 38, 60], egLevels: [99, 86, 54, 0] }),
      createOperator({ outputLevel: 62, freqCoarse: 2, egRates: [96, 68, 48, 66], egLevels: [99, 76, 22, 0] }),
      createOperator({ outputLevel: 54, freqCoarse: 13, egRates: [99, 84, 68, 76], egLevels: [99, 48, 0, 0] }),
      createOperator({ outputLevel: 84, freqCoarse: 1, detune: 10, egRates: [97, 56, 36, 60], egLevels: [99, 84, 48, 0] }),
      createOperator({ outputLevel: 58, freqCoarse: 1, detune: 5, egRates: [96, 66, 46, 66], egLevels: [99, 70, 20, 0] }),
      createOperator({ outputLevel: 64, freqCoarse: 9, egRates: [99, 82, 66, 74], egLevels: [99, 42, 0, 0] }),
    ],
  });
  return renderPatch(patch, { f0Hz: midiToHz(60), durationS: 0.95, noteOffS: 0.74, sampleRate: sr, normalizePeak: true });
}

export function buildBuiltinSamples(sr = 16000): BuiltinSample[] {
  return [
    { id: "epiano", label: "E.Piano", audio: makeHeldOutEpiano(sr), sampleRate: sr },
    { id: "bass", label: "Moog Bass", audio: makeAnalogBass(sr), sampleRate: sr },
    { id: "harp", label: "Harp", url: "./presets/concert-harp.wav", sampleRate: sr },
    { id: "bell", label: "Bell", audio: makeModalBell(sr), sampleRate: sr },
    { id: "pluck", label: "Pluck", audio: makePluck(sr), sampleRate: sr },
    { id: "brass", label: "Brass", audio: makeJunoBrass(sr), sampleRate: sr },
  ];
}
