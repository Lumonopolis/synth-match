export interface AudioMetrics {
  loss: number;
  mrStft: number;
  logMelL1: number;
  perceptualMelL1: number;
  mfccCosine: number;
  envCorr: number;
  envL1: number;
  centroidL1: number;
  matchScore: number;
}

export interface TargetAnalysis {
  audio: Float64Array;
  sampleRate: number;
  durationS: number;
  noteOffS: number;
  f0Hz: number;
  pitchConfidence: number;
  pitchContourHz: Float64Array;
  targetRms: number;
  rawTrimmedRms: number;
  stftShort: Float64Array;
  stftShortFrames: number;
  stftShortBins: number;
  stftLong: Float64Array;
  stftLongFrames: number;
  stftLongBins: number;
  logMel: Float64Array;
  nMels: number;
  mfccMean: Float64Array;
  rmsEnv: Float64Array;
  centroidEnv: Float64Array;
  harmonicAmps: Float64Array;
  harmonicAttackAmps: Float64Array;
  harmonicSustainAmps: Float64Array;
  subOctaveAmp: number;
  inharmonicRatios: [number, number][];
  oddEvenRatio: number;
  attackTimeS: number;
  decayRatio: number;
  brightnessDecay: number;
  melFb: Float64Array;
}

interface SparseMelBand {
  start: number;
  end: number;
  weights: Float64Array;
}

export interface FastEvalTarget {
  sampleRate: number;
  nSamples: number;
  durationS: number;
  noteOffS: number;
  f0Hz: number;
  targetRms: number;
  nFrames: number;
  nBins: number;
  nMels: number;
  stftMagLog: Float64Array;
  melBands: SparseMelBand[];
  melLin: Float64Array;
  melLog: Float64Array;
  melFloor: number;
  rmsEnv: Float64Array;
  rmsEnvCentered: Float64Array;
  rmsEnvNorm: number;
  centroidEnv: Float64Array;
  binHz: number;
  centScale: number;
  scratchY: Float64Array;
  scratchEnv: Float64Array;
}

// Precomputed radix-2 FFT tables (bit-reversal + twiddle cos/sin) for zero-trig inner loops
interface FftPlan {
  n: number;
  bitRev: Uint32Array;
  cosFwd: Float64Array;
  sinFwd: Float64Array;
  cosInv: Float64Array;
  sinInv: Float64Array;
  re: Float64Array;
  im: Float64Array;
}

const fftPlanCache = new Map<number, FftPlan>();

function getFftPlan(n: number): FftPlan {
  let plan = fftPlanCache.get(n);
  if (plan) return plan;
  const bitRev = new Uint32Array(n);
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    bitRev[i] = j;
  }
  const half = n >> 1;
  const cosFwd = new Float64Array(half);
  const sinFwd = new Float64Array(half);
  const cosInv = new Float64Array(half);
  const sinInv = new Float64Array(half);
  for (let k = 0; k < half; k++) {
    const ang = (-2.0 * Math.PI * k) / n;
    cosFwd[k] = Math.cos(ang);
    sinFwd[k] = Math.sin(ang);
    cosInv[k] = cosFwd[k];
    sinInv[k] = -sinFwd[k];
  }
  plan = {
    n,
    bitRev,
    cosFwd,
    sinFwd,
    cosInv,
    sinInv,
    re: new Float64Array(n),
    im: new Float64Array(n),
  };
  fftPlanCache.set(n, plan);
  return plan;
}

function fftInPlace(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length;
  const plan = getFftPlan(n);
  const bitRev = plan.bitRev;
  for (let i = 1; i < n; i++) {
    const j = bitRev[i];
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  const cosT = inverse ? plan.cosInv : plan.cosFwd;
  const sinT = inverse ? plan.sinInv : plan.sinFwd;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const stride = n / len;
    for (let i = 0; i < n; i += len) {
      for (let j = 0, tw = 0; j < half; j++, tw += stride) {
        const wRe = cosT[tw];
        const wIm = sinT[tw];
        const idx1 = i + j;
        const idx2 = idx1 + half;
        const uRe = re[idx1];
        const uIm = im[idx1];
        const vRe = re[idx2] * wRe - im[idx2] * wIm;
        const vIm = re[idx2] * wIm + im[idx2] * wRe;
        re[idx1] = uRe + vRe;
        im[idx1] = uIm + vIm;
        re[idx2] = uRe - vRe;
        im[idx2] = uIm - vIm;
      }
    }
  }
  if (inverse) {
    const invN = 1.0 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

const hannCache = new Map<number, Float64Array>();
function getHann(n: number): Float64Array {
  let w = hannCache.get(n);
  if (!w) {
    w = new Float64Array(n);
    const k = (2.0 * Math.PI) / n;
    for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(k * i);
    hannCache.set(n, w);
  }
  return w;
}

export function rfftMag(frame: Float64Array, nFft: number): Float64Array {
  const plan = getFftPlan(nFft);
  const re = plan.re;
  const im = plan.im;
  re.fill(0);
  im.fill(0);
  const copyLen = Math.min(frame.length, nFft);
  for (let i = 0; i < copyLen; i++) re[i] = frame[i];
  fftInPlace(re, im, false);
  const nBins = (nFft >> 1) + 1;
  const mag = new Float64Array(nBins);
  for (let b = 0; b < nBins; b++) mag[b] = Math.hypot(re[b], im[b]);
  return mag;
}

export function stftMag(
  audio: Float64Array,
  nFft: number,
  hop: number
): { data: Float64Array; nFrames: number; nBins: number } {
  const nBins = (nFft >> 1) + 1;
  const src = audio.length >= nFft ? audio : (() => { const p = new Float64Array(nFft); p.set(audio); return p; })();
  const nFrames = 1 + Math.floor((src.length - nFft) / hop);
  const win = getHann(nFft);
  const data = new Float64Array(nFrames * nBins);
  const plan = getFftPlan(nFft);
  const re = plan.re;
  const im = plan.im;
  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    for (let i = 0; i < nFft; i++) {
      re[i] = src[start + i] * win[i];
      im[i] = 0;
    }
    fftInPlace(re, im, false);
    const rowOff = f * nBins;
    for (let b = 0; b < nBins; b++) {
      const r = re[b], m = im[b];
      data[rowOff + b] = Math.sqrt(r * r + m * m);
    }
  }
  return { data, nFrames, nBins };
}

export function rmsEnvelope(audio: Float64Array, frameLen = 256, hop = 128, outBuf?: Float64Array): Float64Array {
  const src = audio.length >= frameLen ? audio : (() => { const p = new Float64Array(frameLen); p.set(audio); return p; })();
  const nFrames = 1 + Math.floor((src.length - frameLen) / hop);
  const out = outBuf && outBuf.length === nFrames ? outBuf : new Float64Array(nFrames);
  const invLen = 1.0 / frameLen;
  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    let acc = 0;
    for (let i = 0; i < frameLen; i++) {
      const v = src[start + i];
      acc += v * v;
    }
    out[f] = Math.sqrt(acc * invLen + 1e-12);
  }
  return out;
}

function hzToMel(hz: number): number {
  return 2595.0 * Math.log10(1.0 + hz / 700.0);
}
function melToHz(mel: number): number {
  return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
}

export function buildMelFilterbank(
  sampleRate: number,
  nFft = 1024,
  nMels = 40,
  fmin = 40.0,
  fmax?: number
): Float64Array {
  const hiFreq = fmax ?? sampleRate * 0.48;
  const nBins = (nFft >> 1) + 1;
  const melLo = hzToMel(fmin);
  const melHi = hzToMel(hiFreq);
  const hzPts = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    hzPts[i] = melToHz(melLo + ((melHi - melLo) * i) / (nMels + 1));
  }
  const fb = new Float64Array(nMels * nBins);
  const binHz = (sampleRate * 0.5) / (nBins - 1);
  for (let m = 0; m < nMels; m++) {
    const lo = hzPts[m];
    const mid = hzPts[m + 1];
    const hi = hzPts[m + 2];
    let sum = 0;
    const rowOff = m * nBins;
    for (let b = 0; b < nBins; b++) {
      const freq = b * binHz;
      const up = (freq - lo) / Math.max(mid - lo, 1e-8);
      const down = (hi - freq) / Math.max(hi - mid, 1e-8);
      const w = Math.max(0, Math.min(up, down));
      fb[rowOff + b] = w;
      sum += w;
    }
    if (sum > 1e-8) {
      const inv = 1.0 / sum;
      for (let b = 0; b < nBins; b++) fb[rowOff + b] *= inv;
    }
  }
  return fb;
}

function buildSparseMelBands(fb: Float64Array, nMels: number, nBins: number): SparseMelBand[] {
  const bands: SparseMelBand[] = [];
  for (let m = 0; m < nMels; m++) {
    const off = m * nBins;
    let start = nBins;
    let end = 0;
    for (let b = 0; b < nBins; b++) {
      if (fb[off + b] > 0) {
        if (b < start) start = b;
        if (b + 1 > end) end = b + 1;
      }
    }
    if (start >= end) {
      bands.push({ start: 0, end: 0, weights: new Float64Array(0) });
    } else {
      const w = new Float64Array(end - start);
      for (let b = start; b < end; b++) w[b - start] = fb[off + b];
      bands.push({ start, end, weights: w });
    }
  }
  return bands;
}

function dctOrthoMean(logMel: Float64Array, nFrames: number, nMels: number, nCoeffs = 13): Float64Array {
  const mean = new Float64Array(nCoeffs);
  const s0 = Math.sqrt(1.0 / nMels);
  const sk = Math.sqrt(2.0 / nMels);
  const invFrames = 1.0 / Math.max(1, nFrames);
  for (let k = 0; k < nCoeffs; k++) {
    const scale = k === 0 ? s0 : sk;
    let total = 0;
    for (let m = 0; m < nMels; m++) {
      const cosVal = Math.cos((Math.PI * k * (m + 0.5)) / nMels);
      let melSum = 0;
      for (let f = 0; f < nFrames; f++) melSum += logMel[f * nMels + m];
      total += melSum * cosVal;
    }
    mean[k] = total * scale * invFrames;
  }
  return mean;
}

export function trimAndNormalize(
  audio: Float64Array | Float32Array,
  sampleRate: number,
  maxDurationS = 1.25
): { audio: Float64Array; durationS: number; rawTrimmedRms: number } {
  if (audio.length === 0) throw new Error("Input audio is empty");
  let peak = 0;
  for (let i = 0; i < audio.length; i++) {
    const a = Math.abs(audio[i]);
    if (a > peak) peak = a;
  }
  if (peak < 1e-6) throw new Error("Input audio is silent");

  const thresh = peak * 0.015;
  let start = 0;
  for (let i = 0; i < audio.length; i++) {
    if (Math.abs(audio[i]) >= thresh) {
      start = Math.max(0, i - Math.floor(0.002 * sampleRate));
      break;
    }
  }
  const tailThresh = peak * 0.0018;
  let end = audio.length;
  for (let i = audio.length - 1; i >= start; i--) {
    if (Math.abs(audio[i]) >= tailThresh) {
      end = Math.min(audio.length, i + Math.floor(0.04 * sampleRate));
      break;
    }
  }
  const minSamples = Math.round(0.25 * sampleRate);
  const maxSamples = Math.round(maxDurationS * sampleRate);
  end = Math.max(end, Math.min(audio.length, start + minSamples));
  const len = Math.min(maxSamples, Math.max(minSamples, end - start));

  const out = new Float64Array(len);
  const copyLen = Math.min(len, audio.length - start);
  let peak2 = 0;
  let rawSq = 0;
  for (let i = 0; i < copyLen; i++) {
    const v = audio[start + i];
    out[i] = v;
    rawSq += v * v;
    const a = Math.abs(v);
    if (a > peak2) peak2 = a;
  }
  const rawTrimmedRms = Math.sqrt(rawSq / Math.max(1, len) + 1e-12);
  const gain = 0.92 / Math.max(peak2, 1e-8);
  for (let i = 0; i < len; i++) out[i] *= gain;
  return { audio: out, durationS: len / sampleRate, rawTrimmedRms };
}

export function yinF0Frame(frame: Float64Array, sampleRate: number, fmin = 55.0, fmax = 1800.0): [number, number] {
  const n = frame.length;
  const tauMin = Math.max(2, Math.floor(sampleRate / fmax));
  const tauMax = Math.min(n >> 1, Math.floor(sampleRate / fmin));
  if (tauMax <= tauMin + 2) return [261.63, 0.0];

  const m = n >> 1;
  let fftLen = 1;
  while (fftLen < n + m) fftLen <<= 1;
  const fxRe = new Float64Array(fftLen);
  const fxIm = new Float64Array(fftLen);
  const fwRe = new Float64Array(fftLen);
  const fwIm = new Float64Array(fftLen);
  for (let i = 0; i < n; i++) fxRe[i] = frame[i];
  for (let i = 0; i < m; i++) fwRe[i] = frame[i];
  fftInPlace(fxRe, fxIm, false);
  fftInPlace(fwRe, fwIm, false);
  for (let i = 0; i < fftLen; i++) {
    const ar = fxRe[i], ai = fxIm[i], br = fwRe[i], bi = -fwIm[i];
    fxRe[i] = ar * br - ai * bi;
    fxIm[i] = ar * bi + ai * br;
  }
  fftInPlace(fxRe, fxIm, true);

  const sqCum = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) sqCum[i + 1] = sqCum[i] + frame[i] * frame[i];
  const energyW = sqCum[m];

  const cmnd = new Float64Array(tauMax + 1);
  cmnd[0] = 1.0;
  let running = 0;
  for (let tau = 1; tau <= tauMax; tau++) {
    const energyShift = sqCum[m + tau] - sqCum[tau];
    const d = Math.max(0, energyW + energyShift - 2.0 * fxRe[tau]);
    running += d;
    cmnd[tau] = running > 1e-12 ? (d * tau) / running : 1.0;
  }

  let tau = -1;
  for (let t = tauMin + 1; t < tauMax; t++) {
    if (cmnd[t] < 0.18 && cmnd[t] <= cmnd[t - 1] && cmnd[t] <= cmnd[t + 1]) {
      tau = t;
      break;
    }
  }
  if (tau < 0) {
    let minVal = Infinity;
    tau = tauMin;
    for (let t = tauMin; t <= tauMax; t++) {
      if (cmnd[t] < minVal) {
        minVal = cmnd[t];
        tau = t;
      }
    }
  }

  let tauRef = tau;
  if (tau >= 1 && tau < tauMax) {
    const s0 = cmnd[tau - 1], s1 = cmnd[tau], s2 = cmnd[tau + 1];
    const denom = 2.0 * (s0 - 2.0 * s1 + s2);
    if (Math.abs(denom) > 1e-12) {
      tauRef = tau + Math.max(-0.5, Math.min(0.5, (s0 - s2) / denom));
    }
  }
  return [sampleRate / Math.max(tauRef, 1.0), Math.max(0, Math.min(1, 1.0 - cmnd[tau]))];
}

export function estimatePitch(audio: Float64Array, sampleRate = 16000): {
  f0Hz: number;
  confidence: number;
  contourHz: Float64Array;
} {
  const winLen = sampleRate >= 16000 ? 2048 : 1024;
  const hop = 512;
  const src = audio.length >= winLen ? audio : (() => { const p = new Float64Array(winLen); p.set(audio); return p; })();
  const rms = rmsEnvelope(src, winLen, hop);
  let maxRms = 1e-8;
  for (let i = 0; i < rms.length; i++) if (rms[i] > maxRms) maxRms = rms[i];

  const nFrames = 1 + Math.floor((src.length - winLen) / hop);
  const f0s: number[] = [];
  const confs: number[] = [];
  const weights: number[] = [];
  const contour = new Float64Array(nFrames);

  for (let i = 0; i < nFrames; i++) {
    const seg = src.subarray(i * hop, i * hop + winLen);
    const [f0, conf] = yinF0Frame(seg, sampleRate);
    contour[i] = f0;
    const r = rms[Math.min(i, rms.length - 1)];
    if (r > maxRms * 0.12) {
      f0s.push(f0);
      confs.push(conf);
      weights.push(r * (0.2 + conf) * (i === 0 ? 0.6 : 1.0));
    }
  }
  if (f0s.length === 0) return { f0Hz: 261.625565, confidence: 0, contourHz: contour };

  const order = f0s.map((_, i) => i).sort((a, b) => f0s[a] - f0s[b]);
  const wSum = weights.reduce((a, b) => a + b, 0);
  let acc = 0;
  let f0Est = f0s[order[0]];
  for (const idx of order) {
    acc += weights[idx];
    if (acc >= 0.5 * wSum) {
      f0Est = f0s[idx];
      break;
    }
  }
  let confEst = 0;
  for (let i = 0; i < confs.length; i++) confEst += confs[i] * weights[i];
  confEst /= Math.max(wSum, 1e-8);

  const nFft = 4096;
  const segMid = new Float64Array(nFft);
  const win = getHann(nFft);
  const cpy = Math.min(src.length, nFft);
  for (let i = 0; i < cpy; i++) segMid[i] = src[i] * win[i];
  const spec = rfftMag(segMid, nFft);
  let specMax = 1e-8;
  for (let i = 0; i < spec.length; i++) if (spec[i] > specMax) specMax = spec[i];

  const binPeak = (freqHz: number): number => {
    const b = Math.round((freqHz * nFft) / sampleRate);
    if (b < 1 || b >= spec.length) return 0;
    let mx = 0;
    for (let j = Math.max(1, b - 2); j < Math.min(spec.length, b + 3); j++) if (spec[j] > mx) mx = spec[j];
    return mx;
  };

  const harmonicScore = (cand: number): number => {
    if (cand < 50 || cand > 1800) return -1;
    let score = 0;
    for (let k = 1; k <= 8; k++) {
      const fk = cand * k;
      if (fk >= sampleRate * 0.48) break;
      score += binPeak(fk) / Math.pow(k, 0.45);
    }
    const e1 = binPeak(cand);
    const e2 = binPeak(2.0 * cand);
    if (e1 < 0.06 * e2) score *= 0.6;
    return score;
  };

  // Disambiguate 2nd-harmonic lock on sax/brass recordings
  const halfF0 = f0Est * 0.5;
  if (halfF0 >= 55.0) {
    const eH2 = binPeak(f0Est) + 1e-8;
    const eH1 = binPeak(halfF0);
    const eH3 = binPeak(3.0 * halfF0);
    if (eH1 >= 0.12 * eH2 && eH3 >= 0.06 * eH2) {
      f0Est = halfF0;
    }
  }

  const sBase = harmonicScore(f0Est);
  const sHalf = harmonicScore(f0Est * 0.5);
  const sDbl = harmonicScore(f0Est * 2.0);
  if (sDbl > sBase * 1.18 && confEst < 0.92) f0Est *= 2.0;
  else if (sHalf > sBase * 1.32 && confEst < 0.85) f0Est *= 0.5;

  let bestFine = f0Est;
  const b1 = Math.round((f0Est * nFft) / sampleRate);
  if (b1 >= 2 && b1 < spec.length - 2) {
    let pk = b1;
    for (let j = b1 - 2; j <= b1 + 2; j++) if (spec[j] > spec[pk]) pk = j;
    if (pk >= 1 && pk < spec.length - 1 && spec[pk] > 0.1 * specMax) {
      const a = spec[pk - 1], b = spec[pk], c = spec[pk + 1];
      const denom = a - 2.0 * b + c;
      const delta = Math.abs(denom) > 1e-12 ? Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / denom)) : 0;
      const cand = ((pk + delta) * sampleRate) / nFft;
      if (Math.abs(cand - f0Est) / f0Est < 0.04) bestFine = cand;
    }
  }
  return { f0Hz: bestFine, confidence: confEst, contourHz: contour };
}

export function analyzeTarget(audio: Float64Array | Float32Array, sampleRate = 16000): TargetAnalysis {
  const { audio: x, durationS, rawTrimmedRms } = trimAndNormalize(audio, sampleRate);
  const { f0Hz, confidence, contourHz } = estimatePitch(x, sampleRate);
  let rmsSq = 0;
  for (let i = 0; i < x.length; i++) rmsSq += x[i] * x[i];
  const targetRms = Math.sqrt(rmsSq / x.length) + 1e-8;

  const nMels = 40;
  const melFb = buildMelFilterbank(sampleRate, 1024, nMels);
  const ms = stftMag(x, 256, 128);
  const ml = stftMag(x, 1024, 256);

  const stftShort = new Float64Array(ms.data.length);
  for (let i = 0; i < ms.data.length; i++) stftShort[i] = Math.log1p(ms.data[i] * 10.0);
  const stftLong = new Float64Array(ml.data.length);
  for (let i = 0; i < ml.data.length; i++) stftLong[i] = Math.log1p(ml.data[i] * 10.0);

  const logMel = new Float64Array(ml.nFrames * nMels);
  const sparse40 = buildSparseMelBands(melFb, nMels, ml.nBins);
  for (let f = 0; f < ml.nFrames; f++) {
    const fOff = f * ml.nBins;
    const mOutOff = f * nMels;
    for (let m = 0; m < nMels; m++) {
      const band = sparse40[m];
      let acc = 0;
      const w = band.weights;
      for (let b = band.start; b < band.end; b++) acc += ml.data[fOff + b] * w[b - band.start];
      logMel[mOutOff + m] = Math.log(Math.max(acc, 1e-8) + 1e-5);
    }
  }
  const mfccMean = dctOrthoMean(logMel, ml.nFrames, nMels, 13);

  const env = rmsEnvelope(x, 256, 128);
  let envPeak = 1e-8;
  let peakIdx = 0;
  for (let i = 0; i < env.length; i++) {
    if (env[i] > envPeak) {
      envPeak = env[i];
      peakIdx = i;
    }
  }
  const envNorm = new Float64Array(env.length);
  for (let i = 0; i < env.length; i++) envNorm[i] = env[i] / envPeak;

  const binHz = (sampleRate * 0.5) / (ml.nBins - 1);
  const centroidHz = new Float64Array(ml.nFrames);
  const centroidEnv = new Float64Array(ml.nFrames);
  const centNormScale = Math.max(f0Hz * 12.0, 2000.0);
  for (let f = 0; f < ml.nFrames; f++) {
    const fOff = f * ml.nBins;
    let num = 0;
    let den = 1e-8;
    for (let b = 0; b < ml.nBins; b++) {
      const v = ml.data[fOff + b];
      num += v * b * binHz;
      den += v;
    }
    centroidHz[f] = num / den;
    centroidEnv[f] = Math.max(0, Math.min(1, centroidHz[f] / centNormScale));
  }

  const attackTimeS = (peakIdx * 128) / sampleRate;
  const nEnv = envNorm.length;
  const midLo = Math.min(nEnv - 1, Math.max(peakIdx + 1, Math.floor(nEnv * 0.35)));
  const midHi = Math.min(nEnv, Math.max(midLo + 1, Math.floor(nEnv * 0.72)));
  let susSum = 0;
  for (let i = midLo; i < midHi; i++) susSum += envNorm[i];
  const sustainRms = susSum / Math.max(1, midHi - midLo);

  const tailLo = Math.max(midHi, Math.floor(nEnv * 0.88));
  let tailSum = 0;
  for (let i = tailLo; i < nEnv; i++) tailSum += envNorm[i];
  const tailRms = tailSum / Math.max(1, nEnv - tailLo);

  let noteOffS: number;
  if (tailRms >= 0.35 || (sustainRms > 0.25 && tailRms >= sustainRms * 0.7)) {
    noteOffS = durationS;
  } else {
    noteOffS = durationS * 0.8;
    if (sustainRms > 0.12 && nEnv > 12) {
      for (let i = midLo; i < nEnv; i++) {
        if (envNorm[i] < sustainRms * 0.55) {
          noteOffS = Math.max(durationS * 0.35, Math.min(durationS * 0.94, (i * 128) / sampleRate));
          break;
        }
      }
    }
  }

  const atkFrames = Math.max(1, Math.min(ml.nFrames, Math.floor((0.12 * sampleRate) / 256)));
  let atkCent = 1e-6;
  for (let i = 0; i < atkFrames; i++) atkCent += centroidHz[i];
  atkCent /= atkFrames;
  const susStart = Math.min(ml.nFrames - 1, atkFrames);
  const susEnd = Math.max(susStart + 1, Math.floor(ml.nFrames * 0.75));
  let susCent = 0;
  for (let i = susStart; i < susEnd; i++) susCent += centroidHz[i];
  susCent /= Math.max(1, susEnd - susStart);
  const brightnessDecay = Math.max(0.05, Math.min(2.0, susCent / atkCent));

  const extractPartials = (seg: Float64Array): { harms: Float64Array; inharm: [number, number][]; sp: Float64Array } => {
    const nFftP = 4096;
    const buf = new Float64Array(nFftP);
    const win = getHann(nFftP);
    const cpy = Math.min(seg.length, nFftP);
    for (let i = 0; i < cpy; i++) buf[i] = seg[i] * win[i];
    const sp = rfftMag(buf, nFftP);
    let spMax = 1e-8;
    for (let i = 0; i < sp.length; i++) if (sp[i] > spMax) spMax = sp[i];
    const harms = new Float64Array(16);
    for (let k = 1; k <= 16; k++) {
      const fk = f0Hz * k;
      if (fk >= sampleRate * 0.48) break;
      const b = Math.round((fk * nFftP) / sampleRate);
      let mx = 0;
      for (let j = Math.max(1, b - 2); j < Math.min(sp.length, b + 3); j++) if (sp[j] > mx) mx = sp[j];
      harms[k - 1] = mx / spMax;
    }
    const rawInharm: [number, number][] = [];
    for (let b = 3; b < sp.length - 3; b++) {
      const v = sp[b] / spMax;
      if (v < 0.08) continue;
      if (sp[b] >= sp[b - 1] && sp[b] >= sp[b + 1]) {
        const ratio = ((b * sampleRate) / nFftP) / Math.max(f0Hz, 20.0);
        if (ratio >= 0.45 && ratio <= 16.0 && Math.abs(ratio - Math.round(ratio)) > 0.09) {
          rawInharm.push([ratio, v]);
        }
      }
    }
    rawInharm.sort((a, b) => b[1] - a[1]);
    const dedup: [number, number][] = [];
    for (const item of rawInharm) {
      if (dedup.every(([pr]) => Math.abs(item[0] - pr) > 0.14)) dedup.push(item);
      if (dedup.length >= 6) break;
    }
    return { harms, inharm: dedup, sp };
  };

  const pAll = extractPartials(x);
  const pAtk = extractPartials(x.subarray(0, Math.min(x.length, Math.floor(0.14 * sampleRate))));
  const susLoS = Math.min(x.length - 1, Math.floor(0.18 * sampleRate));
  const susHiS = Math.min(x.length, Math.max(susLoS + 1024, Math.floor(0.75 * sampleRate)));
  const pSus = extractPartials(x.subarray(susLoS, susHiS));

  // Sub-octave (0.5 * f0) relative amplitude
  const spSub = pAll.sp;
  const bSub = Math.round((0.5 * f0Hz * 4096) / sampleRate);
  const bF0 = Math.round((f0Hz * 4096) / sampleRate);
  let eF0 = 1e-8;
  for (let j = Math.max(1, bF0 - 2); j < Math.min(spSub.length, bF0 + 3); j++) if (spSub[j] > eF0) eF0 = spSub[j];
  let subOctaveAmp = 0;
  if (bSub >= 2) {
    let eSub = 0;
    for (let j = Math.max(1, bSub - 2); j < Math.min(spSub.length, bSub + 3); j++) if (spSub[j] > eSub) eSub = spSub[j];
    subOctaveAmp = eSub / eF0;
  }

  let oddE = 1e-6;
  let evenE = 1e-6;
  for (let k = 0; k < 16; k++) {
    if (k % 2 === 0) oddE += pAll.harms[k];
    else evenE += pAll.harms[k];
  }
  const inharmMerged: [number, number][] = [...pAll.inharm];
  for (const [r, a] of pAtk.inharm) {
    if (inharmMerged.every(([pr]) => Math.abs(r - pr) > 0.14)) inharmMerged.push([r, a * 0.9]);
  }
  inharmMerged.sort((a, b) => b[1] - a[1]);

  return {
    audio: x,
    sampleRate,
    durationS,
    noteOffS,
    f0Hz,
    pitchConfidence: confidence,
    pitchContourHz: contourHz,
    targetRms,
    rawTrimmedRms,
    stftShort,
    stftShortFrames: ms.nFrames,
    stftShortBins: ms.nBins,
    stftLong,
    stftLongFrames: ml.nFrames,
    stftLongBins: ml.nBins,
    logMel,
    nMels,
    mfccMean,
    rmsEnv: envNorm,
    centroidEnv,
    harmonicAmps: pAll.harms,
    harmonicAttackAmps: pAtk.harms,
    harmonicSustainAmps: pSus.harms,
    subOctaveAmp,
    inharmonicRatios: inharmMerged.slice(0, 6),
    oddEvenRatio: oddE / evenE,
    attackTimeS,
    decayRatio: Math.max(0, Math.min(1, sustainRms)),
    brightnessDecay,
    melFb,
  };
}

export function buildFastEvalTarget(target: TargetAnalysis): FastEvalTarget {
  const xFull = target.audio;
  const n2 = xFull.length >> 1;
  const xDs = new Float64Array(n2);
  let rmsSq = 0;
  for (let i = 0; i < n2; i++) {
    const v = 0.5 * (xFull[2 * i] + xFull[2 * i + 1]);
    xDs[i] = v;
    rmsSq += v * v;
  }
  const srDs = target.sampleRate >> 1;
  const durDs = n2 / srDs;
  const targetRms = Math.sqrt(rmsSq / n2) + 1e-8;

  const nMels = 32;
  const melFb = buildMelFilterbank(srDs, 512, nMels, 40.0, srDs * 0.48);
  const mag = stftMag(xDs, 512, 192);
  const melBands = buildSparseMelBands(melFb, nMels, mag.nBins);

  const stftMagLog = new Float64Array(mag.data.length);
  for (let i = 0; i < mag.data.length; i++) stftMagLog[i] = Math.log1p(mag.data[i] * 10.0);

  const melRaw = new Float64Array(mag.nFrames * nMels);
  let maxMel = 0;
  for (let f = 0; f < mag.nFrames; f++) {
    const fOff = f * mag.nBins;
    const mOff = f * nMels;
    for (let m = 0; m < nMels; m++) {
      const band = melBands[m];
      let acc = 0;
      const w = band.weights;
      for (let b = band.start; b < band.end; b++) acc += mag.data[fOff + b] * w[b - band.start];
      const v = acc > 0 ? acc : 0;
      melRaw[mOff + m] = v;
      if (v > maxMel) maxMel = v;
    }
  }
  const melFloor = (maxMel + 1e-8) * 0.003;
  const melLin = new Float64Array(melRaw.length);
  const melLog = new Float64Array(melRaw.length);
  for (let i = 0; i < melRaw.length; i++) {
    melLin[i] = Math.log1p(melRaw[i] * 12.0);
    melLog[i] = Math.log(melRaw[i] + melFloor);
  }

  const env = rmsEnvelope(xDs, 128, 64);
  let ePeak = 1e-8;
  for (let i = 0; i < env.length; i++) if (env[i] > ePeak) ePeak = env[i];
  const rmsEnv = new Float64Array(env.length);
  let eMean = 0;
  for (let i = 0; i < env.length; i++) {
    const v = env[i] / ePeak;
    rmsEnv[i] = v;
    eMean += v;
  }
  eMean /= env.length;
  const rmsEnvCentered = new Float64Array(env.length);
  let eNormSq = 0;
  for (let i = 0; i < env.length; i++) {
    const d = rmsEnv[i] - eMean;
    rmsEnvCentered[i] = d;
    eNormSq += d * d;
  }
  const rmsEnvNorm = Math.sqrt(eNormSq) + 1e-8;

  const binHz = (srDs * 0.5) / (mag.nBins - 1);
  const centScale = Math.max(target.f0Hz * 10.0, 1600.0);
  const centroidEnv = new Float64Array(mag.nFrames);
  for (let f = 0; f < mag.nFrames; f++) {
    const fOff = f * mag.nBins;
    let num = 0, den = 1e-8;
    for (let b = 0; b < mag.nBins; b++) {
      const v = mag.data[fOff + b];
      num += v * b * binHz;
      den += v;
    }
    centroidEnv[f] = Math.max(0, Math.min(1, (num / den) / centScale));
  }

  return {
    sampleRate: srDs,
    nSamples: n2,
    durationS: durDs,
    noteOffS: Math.min(target.noteOffS, durDs),
    f0Hz: target.f0Hz,
    targetRms,
    nFrames: mag.nFrames,
    nBins: mag.nBins,
    nMels,
    stftMagLog,
    melBands,
    melLin,
    melLog,
    melFloor,
    rmsEnv,
    rmsEnvCentered,
    rmsEnvNorm,
    centroidEnv,
    binHz,
    centScale,
    scratchY: new Float64Array(n2),
    scratchEnv: new Float64Array(env.length),
  };
}

export function computeFastLossDs(fast: FastEvalTarget, candAudio: Float64Array): number {
  const n = fast.nSamples;
  const y = fast.scratchY;
  const cpy = Math.min(n, candAudio.length);
  let rmsSq = 0;
  for (let i = 0; i < cpy; i++) {
    const v = candAudio[i];
    y[i] = v;
    rmsSq += v * v;
  }
  for (let i = cpy; i < n; i++) y[i] = 0;
  const cRms = Math.sqrt(rmsSq / n);
  if (cRms < 1e-7) return 20.0;
  const gain = fast.targetRms / cRms;
  for (let i = 0; i < cpy; i++) y[i] *= gain;

  // Fused single-pass STFT (nFft=512, hop=192) -> STFT L1 + Sparse Mel L1 + Centroid L1
  const nFft = 512;
  const hop = 192;
  const nBins = fast.nBins;
  const nFrames = fast.nFrames;
  const nMels = fast.nMels;
  const win = getHann(nFft);
  const plan = getFftPlan(nFft);
  const re = plan.re;
  const im = plan.im;
  const melBands = fast.melBands;
  const melFloor = fast.melFloor;
  const binHz = fast.binHz;
  const invCentScale = 1.0 / fast.centScale;

  let stftSum = 0;
  let melLinSum = 0;
  let melLogSum = 0;
  let centSum = 0;
  const magRow = new Float64Array(nBins);

  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    for (let i = 0; i < nFft; i++) {
      const idx = start + i;
      re[i] = (idx < n ? y[idx] : 0) * win[i];
      im[i] = 0;
    }
    fftInPlace(re, im, false);
    const fOff = f * nBins;
    let cNum = 0, cDen = 1e-8;
    for (let b = 0; b < nBins; b++) {
      const r = re[b], m = im[b];
      const mag = Math.sqrt(r * r + m * m);
      magRow[b] = mag;
      stftSum += Math.abs(Math.log1p(mag * 10.0) - fast.stftMagLog[fOff + b]);
      cNum += mag * b * binHz;
      cDen += mag;
    }
    const cNorm = Math.max(0, Math.min(1, (cNum / cDen) * invCentScale));
    centSum += Math.abs(cNorm - fast.centroidEnv[f]);

    const mOff = f * nMels;
    for (let m = 0; m < nMels; m++) {
      const band = melBands[m];
      let acc = 0;
      const w = band.weights;
      for (let b = band.start; b < band.end; b++) acc += magRow[b] * w[b - band.start];
      const v = acc > 0 ? acc : 0;
      melLinSum += Math.abs(Math.log1p(v * 12.0) - fast.melLin[mOff + m]);
      melLogSum += Math.abs(Math.log(v + melFloor) - fast.melLog[mOff + m]);
    }
  }

  const stftL1 = stftSum / (nFrames * nBins);
  const melLinL1 = melLinSum / (nFrames * nMels);
  const melLogL1 = melLogSum / (nFrames * nMels);
  const centL1 = centSum / nFrames;

  const env = rmsEnvelope(y, 128, 64, fast.scratchEnv);
  let ePeak = 1e-8;
  for (let i = 0; i < env.length; i++) if (env[i] > ePeak) ePeak = env[i];
  const invPeak = 1.0 / ePeak;
  let envL1Sum = 0;
  let eMean = 0;
  for (let i = 0; i < env.length; i++) {
    const yn = env[i] * invPeak;
    env[i] = yn;
    envL1Sum += Math.abs(yn - fast.rmsEnv[i]);
    eMean += yn;
  }
  const envL1 = envL1Sum / env.length;
  eMean /= env.length;
  let dot = 0, enSq = 0;
  for (let i = 0; i < env.length; i++) {
    const d = env[i] - eMean;
    dot += d * fast.rmsEnvCentered[i];
    enSq += d * d;
  }
  const envCorr = dot / ((Math.sqrt(enSq) + 1e-8) * fast.rmsEnvNorm);

  return 1.15 * melLinL1 + 0.45 * melLogL1 + 2.8 * stftL1 + 2.0 * envL1 + 0.35 * (1.0 - envCorr) + 0.85 * centL1;
}

export function computeFastLoss(target: TargetAnalysis, candAudio: Float64Array): number {
  return computeAudioMetrics(target, candAudio).loss;
}

export function computeAudioMetrics(target: TargetAnalysis, candAudio: Float64Array): AudioMetrics {
  const n = target.audio.length;
  const y = new Float64Array(n);
  const cpy = Math.min(n, candAudio.length);
  let rmsSq = 0;
  for (let i = 0; i < cpy; i++) {
    const v = candAudio[i];
    y[i] = v;
    rmsSq += v * v;
  }
  const cRms = Math.sqrt(rmsSq / n);
  if (cRms < 1e-7) {
    return {
      loss: 20, mrStft: 5, logMelL1: 10, perceptualMelL1: 10,
      mfccCosine: 0, envCorr: 0, envL1: 1, centroidL1: 1, matchScore: 0,
    };
  }
  const gain = target.targetRms / cRms;
  for (let i = 0; i < cpy; i++) y[i] *= gain;

  const ms = stftMag(y, 256, 128);
  const ml = stftMag(y, 1024, 256);

  let mrShortSum = 0;
  for (let i = 0; i < target.stftShort.length; i++) {
    mrShortSum += Math.abs(Math.log1p(ms.data[i] * 10.0) - target.stftShort[i]);
  }
  const mrShort = mrShortSum / target.stftShort.length;

  let mrLongSum = 0;
  for (let i = 0; i < target.stftLong.length; i++) {
    mrLongSum += Math.abs(Math.log1p(ml.data[i] * 10.0) - target.stftLong[i]);
  }
  const mrLong = mrLongSum / target.stftLong.length;
  const mrStft = 0.5 * (mrShort + mrLong);

  const nMels = target.nMels;
  const sparse40 = buildSparseMelBands(target.melFb, nMels, ml.nBins);
  const logMel = new Float64Array(ml.nFrames * nMels);
  const candMelPow = new Float64Array(ml.nFrames * nMels);
  const tgtMelLin = new Float64Array(ml.nFrames * nMels);
  let maxTgtMel = 0;
  for (let i = 0; i < target.logMel.length; i++) {
    const v = Math.max(0, Math.exp(target.logMel[i]) - 1e-5);
    tgtMelLin[i] = v;
    if (v > maxTgtMel) maxTgtMel = v;
  }
  const pFloor = (maxTgtMel + 1e-8) * 0.003;

  let melL1Sum = 0;
  let pMelL1Sum = 0;
  let melLinL1Sum = 0;
  const binHz = (target.sampleRate * 0.5) / (ml.nBins - 1);
  const centNormScale = Math.max(target.f0Hz * 12.0, 2000.0);
  let centL1Sum = 0;

  for (let f = 0; f < ml.nFrames; f++) {
    const fOff = f * ml.nBins;
    const mOff = f * nMels;
    let cNum = 0;
    let cDen = 1e-8;
    for (let b = 0; b < ml.nBins; b++) {
      const v = ml.data[fOff + b];
      cNum += v * b * binHz;
      cDen += v;
    }
    const cNorm = Math.max(0, Math.min(1, (cNum / cDen) / centNormScale));
    centL1Sum += Math.abs(cNorm - target.centroidEnv[f]);

    for (let m = 0; m < nMels; m++) {
      const band = sparse40[m];
      let acc = 0;
      const w = band.weights;
      for (let b = band.start; b < band.end; b++) acc += ml.data[fOff + b] * w[b - band.start];
      const mp = Math.max(acc, 1e-8);
      candMelPow[mOff + m] = mp;
      const lm = Math.log(mp + 1e-5);
      logMel[mOff + m] = lm;
      melL1Sum += Math.abs(lm - target.logMel[mOff + m]);
      const tLin = tgtMelLin[mOff + m];
      pMelL1Sum += Math.abs(Math.log(mp + pFloor) - Math.log(tLin + pFloor));
      melLinL1Sum += Math.abs(Math.log1p(mp * 12.0) - Math.log1p(tLin * 12.0));
    }
  }
  const logMelL1 = melL1Sum / logMel.length;
  const perceptualMelL1 = pMelL1Sum / logMel.length;
  const melLinL1 = melLinL1Sum / logMel.length;
  const centroidL1 = centL1Sum / ml.nFrames;

  const mfccMean = dctOrthoMean(logMel, ml.nFrames, nMels, 13);
  let dot = 0, n1 = 0, n2 = 0;
  for (let i = 0; i < 13; i++) {
    dot += mfccMean[i] * target.mfccMean[i];
    n1 += mfccMean[i] * mfccMean[i];
    n2 += target.mfccMean[i] * target.mfccMean[i];
  }
  const mfccCosine = dot / (Math.sqrt(n1 * n2) + 1e-8);

  const env = rmsEnvelope(y, 256, 128);
  let ePeak = 1e-8;
  for (let i = 0; i < env.length; i++) if (env[i] > ePeak) ePeak = env[i];
  let envL1Sum = 0;
  let tMean = 0, yMean = 0;
  for (let i = 0; i < env.length; i++) {
    const yn = env[i] / ePeak;
    env[i] = yn;
    envL1Sum += Math.abs(yn - target.rmsEnv[i]);
    tMean += target.rmsEnv[i];
    yMean += yn;
  }
  const envL1 = envL1Sum / env.length;
  tMean /= env.length;
  yMean /= env.length;
  let cov = 0, tv = 0, yv = 0;
  for (let i = 0; i < env.length; i++) {
    const dt = target.rmsEnv[i] - tMean;
    const dy = env[i] - yMean;
    cov += dt * dy;
    tv += dt * dt;
    yv += dy * dy;
  }
  const corrDen = Math.sqrt(tv * yv);
  const envCorr = corrDen > 1e-8 ? cov / corrDen : 1.0;

  const loss = 1.15 * melLinL1 + 0.45 * perceptualMelL1 + 2.6 * mrStft + 2.2 * envL1 + 0.9 * centroidL1;
  const matchScore = 100.0 * Math.exp(-0.55 * loss);
  return { loss, mrStft, logMelL1, perceptualMelL1, mfccCosine, envCorr, envL1, centroidL1, matchScore };
}
