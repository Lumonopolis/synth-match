import { getAlgorithm } from "./algorithms.js";
import { canonicalArchetypeBank } from "./bank.js";
import {
  analyzeTarget,
  AudioMetrics,
  buildFastEvalTarget,
  buildFullLossTarget,
  computeAudioMetrics,
  computeFastLossDs,
  computeFullLossFast,
  FullLossTarget,
  TargetAnalysis,
  yinF0Frame,
} from "./features.js";
import {
  clampInt,
  clampPatch,
  clonePatch,
  coarseFineFromRatio,
  createOperator,
  createPatch,
  DX7Operator,
  DX7Patch,
  operatorFreqRatio,
  Tuple4,
} from "./patch.js";
import { FastDX7Engine, hzToMidi, keyboardRateScalingOffset, midiToHz, renderPatch } from "./synth.js";
import { getWasmFastcore, WasmFastRunner, WasmFullRunner } from "./wasm_bridge.js";

export type SolveMode = "fast" | "standard" | "master";

export interface FitOptions {
  useBank?: boolean;
  patchName?: string;
  fastMode?: boolean;
  mode?: SolveMode;
  expressive?: boolean;
}

export interface FitResult {
  patch: DX7Patch;
  f0Hz: number;
  midiNote: number;
  centsOffset: number;
  durationS: number;
  noteOffS: number;
  sampleRate: number;
  metrics: AudioMetrics;
  renderedAudio: Float64Array;
  solveTimeMs: number;
  nEvals: number;
  algorithmScores: Record<number, number>;
  mode: SolveMode;
}

export interface ExpressiveLayer {
  audio: Float64Array | Float32Array;
  sampleRate?: number;
  velocity?: number;
  midiNote?: number;
}

export interface ExpressiveLayerMetrics extends AudioMetrics {
  levelErrDb: number;
  velocity: number;
  midiNote: number;
}

export interface ExpressiveFitResult {
  patch: DX7Patch;
  anchorResult: FitResult;
  layerMetrics: ExpressiveLayerMetrics[];
  meanMrStft: number;
  meanPerceptualMelL1: number;
  meanLevelErrDb: number;
  solveTimeMs: number;
  nEvals: number;
}

function slopeToRate(slope: number, rising: boolean): number {
  const s = Math.max(0.2, slope);
  const base = rising ? s / 3.0 : s;
  const r = 6.8 * Math.log2(Math.max(base / 0.8, 1e-4));
  return clampInt(r, 0, 99);
}

function ampToDx7Level(relAmp: number): number {
  if (relAmp <= 1e-4) return 0;
  return clampInt(99.0 + 8.0 * Math.log2(Math.min(1.0, Math.max(relAmp, 1e-4))), 0, 99);
}

export function fitCarrierEg(target: TargetAnalysis): { rates: Tuple4; levels: Tuple4 } {
  const env = target.rmsEnv;
  const n = env.length;
  const hopS = 128.0 / target.sampleRate;
  let atkIdx = -1;
  for (let i = 0; i < n; i++) {
    if (env[i] >= 0.85) { atkIdx = i; break; }
  }
  if (atkIdx < 0) {
    atkIdx = 0;
    for (let i = 1; i < n; i++) if (env[i] > env[atkIdx]) atkIdx = i;
  }
  const tAtk = Math.max(0.002, atkIdx * hopS);

  const lvCurve = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    lvCurve[i] = Math.max(0, Math.min(99, 99.0 + 8.0 * Math.log2(Math.max(env[i], 1e-4))));
  }
  const l1 = 99;
  let hit50 = -1;
  for (let i = 0; i < n; i++) {
    if (env[i] >= 0.5) { hit50 = i; break; }
  }
  const r1 = tAtk > 0.02 && hit50 >= 0
    ? slopeToRate(91.0 / Math.max(0.004, hit50 * hopS), true)
    : slopeToRate(99.0 / tAtk, true);

  const offIdx = Math.max(atkIdx + 2, Math.min(n - 1, Math.round(target.noteOffS / hopS)));
  const midIdx = Math.max(atkIdx + 1, Math.min(offIdx - 1, atkIdx + Math.max(2, Math.floor((offIdx - atkIdx) / 3))));
  const susLo = Math.max(midIdx, offIdx - Math.max(2, Math.floor((offIdx - atkIdx) / 4)));

  let midSum = 0, midCnt = 0;
  for (let i = Math.max(0, midIdx - 1); i < Math.min(n, midIdx + 2); i++) { midSum += lvCurve[i]; midCnt++; }
  let susSum = 0, susCnt = 0;
  for (let i = susLo; i < Math.max(susLo + 1, offIdx); i++) { susSum += lvCurve[i]; susCnt++; }

  const l3 = clampInt(susSum / Math.max(1, susCnt), 0, 99);
  let l2 = clampInt(midSum / Math.max(1, midCnt), 0, 99);
  if (l2 < l3 && l3 - l2 <= 3) l2 = l3;
  const l4 = 0;

  const dt2 = Math.max(0.015, (midIdx - atkIdx) * hopS);
  const r2 = Math.abs(l1 - l2) > 1 ? slopeToRate(Math.max(1.0, Math.abs(l1 - l2)) / dt2, l2 > l1) : 80;
  const dt3 = Math.max(0.025, (offIdx - midIdx) * hopS);
  const r3 = Math.abs(l2 - l3) > 1 ? slopeToRate(Math.max(1.0, Math.abs(l2 - l3)) / dt3, l3 > l2) : 65;

  const tailEnd = lvCurve[n - 1];
  const dt4 = Math.max(0.02, (n - 1 - offIdx) * hopS);
  const r4 = clampInt(slopeToRate(Math.max(5.0, l3 - tailEnd) / dt4, false), 35, 92);

  return { rates: [r1, r2, r3, r4], levels: [l1, l2, l3, l4] };
}

export function fitModulatorEg(
  target: TargetAnalysis,
  cRates: Tuple4,
  cLevels: Tuple4,
  fastTransient = false
): { rates: Tuple4; levels: Tuple4 } {
  const [r1, r2, r3, r4] = cRates;
  const [, l2, l3] = cLevels;
  const bDecay = target.brightnessDecay;

  if (fastTransient) {
    return {
      rates: [Math.min(99, r1 + 4), Math.min(95, Math.max(72, r2 + 16)), Math.min(92, Math.max(62, r3 + 16)), Math.min(92, r4 + 8)],
      levels: [99, clampInt(55 * Math.min(1.0, bDecay), 20, 70), 0, 0],
    };
  }
  if (bDecay < 0.65) {
    return {
      rates: [Math.min(99, r1 + 2), Math.min(94, r2 + 8), Math.min(90, r3 + 10), Math.min(92, r4 + 6)],
      levels: [99, clampInt(l2 * (0.65 + 0.35 * bDecay), 30, 88), clampInt(l3 * bDecay * 0.85, 0, 78), 0],
    };
  }
  if (bDecay > 1.05) {
    return {
      rates: [Math.max(25, r1 - 10), Math.max(35, r2 - 4), Math.max(30, r3 - 4), r4],
      levels: [99, Math.max(82, l2), Math.max(72, l3), 0],
    };
  }
  return {
    rates: [r1, r2, r3, r4],
    levels: [99, clampInt(l2, 45, 94), clampInt(l3 * 0.92, 20, 88), 0],
  };
}

export function fitPitchEg(target: TargetAnalysis): { rates: Tuple4; levels: Tuple4 } {
  const sr = target.sampleRate;
  const f0 = target.f0Hz;
  if (f0 <= 30) {
    return { rates: [99, 99, 99, 99], levels: [50, 50, 50, 50] };
  }

  const x = target.audio;
  const wLen = f0 >= 95.0 ? 512 : 768;
  const hop = 192;
  if (x.length >= wLen + 3 * hop) {
    const fMin = Math.max(45.0, f0 * 0.45);
    const fMax = Math.min(2200.0, f0 * 3.2);
    const [fInit, cInit] = yinF0Frame(x.subarray(0, wLen), sr, fMin, fMax);
    const [fMid, cMid] = yinF0Frame(x.subarray(hop, hop + wLen), sr, fMin, fMax);
    const [fLate, cLate] = yinF0Frame(x.subarray(3 * hop, 3 * hop + wLen), sr, fMin, fMax);
    if (cInit >= 0.72 && fInit >= 0.52 * f0 && fInit <= 2.8 * f0) {
      const semiInit = 12.0 * Math.log2(fInit / f0);
      const semiLate = cLate >= 0.55 && fLate > 30 ? 12.0 * Math.log2(fLate / f0) : 0.0;
      if (Math.abs(semiInit) >= 0.85 && Math.abs(semiInit) <= 18.0 && Math.abs(semiLate) < 0.6 * Math.abs(semiInit)) {
        const pl1 = clampInt(50.0 + semiInit / 0.48, 0, 99);
        const semiMid = cMid >= 0.55 && fMid > 30 ? 12.0 * Math.log2(fMid / f0) : 0.0;
        const remFrac = Math.abs(semiMid) / Math.max(Math.abs(semiInit), 1e-4);
        const pr2 = remFrac < 0.35 ? 91 : remFrac < 0.68 ? 84 : 76;
        return { rates: [99, pr2, 72, 80], levels: [pl1, 50, 50, 50] };
      }
    }
  }

  const contour = target.pitchContourHz;
  if (contour.length < 3) {
    return { rates: [99, 99, 99, 99], levels: [50, 50, 50, 50] };
  }
  const initF0 = contour[0];
  if (initF0 <= 30 || initF0 > f0 * 4.5 || initF0 < f0 * 0.35) {
    return { rates: [99, 99, 99, 99], levels: [50, 50, 50, 50] };
  }
  const deltaSemis = 12.0 * Math.log2(initF0 / f0);
  if (Math.abs(deltaSemis) < 2.0) {
    return { rates: [99, 99, 99, 99], levels: [50, 50, 50, 50] };
  }
  return {
    rates: [99, 82, 70, 80],
    levels: [clampInt(50.0 + deltaSemis / 0.48, 0, 99), 50, 50, 50],
  };
}

function estimateBrightnessOl(target: TargetAnalysis): number {
  let num = 0, den = 1e-6;
  for (let k = 0; k < 16; k++) {
    num += target.harmonicAmps[k] * (k + 1);
    den += target.harmonicAmps[k];
  }
  const spread = num / den;
  if (spread < 1.15 && target.inharmonicRatios.length === 0) return 42;
  return clampInt(54.0 + 18.0 * Math.log2(Math.max(1.0, spread)), 48, 86);
}

function buildAnalyticSeeds(target: TargetAnalysis): DX7Patch[] {
  const { rates: cRates, levels: cLevels } = fitCarrierEg(target);
  const { rates: mRates, levels: mLevels } = fitModulatorEg(target, cRates, cLevels, false);
  const { rates: tRates, levels: tLevels } = fitModulatorEg(target, cRates, cLevels, true);
  const { rates: pRates, levels: pLevels } = fitPitchEg(target);
  const modOl = estimateBrightnessOl(target);
  const primModCoarse = target.oddEvenRatio > 1.85 ? 2 : 1;

  const inharmR = target.inharmonicRatios.length > 0 ? target.inharmonicRatios[0][0] : null;
  const inharmCf: [number, number] = inharmR ? coarseFineFromRatio(inharmR) : [7, 0];
  const inharmR2 = target.inharmonicRatios.length > 1 ? target.inharmonicRatios[1][0] : null;
  const inharmCf2: [number, number] = inharmR2 ? coarseFineFromRatio(inharmR2) : [3, 50];

  const seeds: DX7Patch[] = [];

  // 1) Alg 32: 6-op Additive
  const partials: [number, number, number][] = [];
  for (let k = 1; k <= 16; k++) {
    const amp = target.harmonicAmps[k - 1];
    if (amp >= 0.04 || k === 1) {
      const atkA = Math.max(target.harmonicAttackAmps[k - 1], 1e-4);
      const susA = target.harmonicSustainAmps[k - 1];
      partials.push([k, amp, Math.min(1.5, susA / atkA)]);
    }
  }
  for (const [rVal, amp] of target.inharmonicRatios.slice(0, 4)) {
    partials.push([rVal, amp * 0.95, target.brightnessDecay]);
  }
  partials.sort((a, b) => b[1] - a[1]);
  const selected: [number, number, number][] = [];
  for (const item of partials) {
    if (selected.every(([r]) => Math.abs(item[0] - r) > 0.12)) selected.push(item);
    if (selected.length === 6) break;
  }
  while (selected.length < 6) selected.push([selected.length + 1, 0, 0.5]);

  const ops32: DX7Operator[] = selected.map(([ratio, amp, susR]) => {
    const [c, f] = coarseFineFromRatio(ratio);
    const ol = amp > 0.015 ? ampToDx7Level(amp) : 0;
    const pl2 = clampInt(cLevels[1] * Math.min(1.0, 0.55 + 0.45 * susR), 0, 99);
    const pl3 = clampInt(cLevels[2] * Math.min(1.0, 0.35 + 0.65 * susR), 0, 99);
    return createOperator({ egRates: cRates, egLevels: [99, pl2, pl3, 0], outputLevel: ol, freqCoarse: c, freqFine: f });
  });
  seeds.push(createPatch({
    name: "ADDITIVE  ", algorithm: 32, feedback: modOl > 68 ? 2 : 0,
    pitchEgRates: pRates, pitchEgLevels: pLevels, operators: ops32,
  }));

  // 2) Alg 5: 3x 2-op parallel stacks
  const secondC = target.harmonicAmps[1] > 0.35 ? 2 : 1;
  const thirdCf: [number, number] = inharmR && inharmR < 6.0 ? inharmCf : [1, 0];
  const shimmerCf: [number, number] = inharmR ? inharmCf2 : [target.brightnessDecay < 0.7 ? 14 : 3, 0];
  seeds.push(createPatch({
    name: "FM STACK5 ", algorithm: 5, feedback: modOl >= 72 ? 5 : 3,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 99, freqCoarse: 1 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: modOl, freqCoarse: primModCoarse }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 86, freqCoarse: secondC, detune: 9 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(0, modOl - 6), freqCoarse: 1, detune: 5 }),
      createOperator({
        egRates: cRates, egLevels: cLevels, outputLevel: inharmR || target.brightnessDecay < 0.75 ? 78 : 72,
        freqCoarse: thirdCf[0], freqFine: thirdCf[1],
      }),
      createOperator({
        egRates: tRates, egLevels: tLevels, outputLevel: inharmR ? Math.min(88, modOl + 4) : Math.max(45, modOl - 4),
        freqCoarse: shimmerCf[0], freqFine: shimmerCf[1],
      }),
    ],
  }));

  // 3) Alg 16: Single carrier multi-modulator
  seeds.push(createPatch({
    name: "FM RICH16 ", algorithm: 16, feedback: modOl >= 74 ? 6 : 4,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 99, freqCoarse: 1 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: modOl, freqCoarse: primModCoarse }),
      createOperator({
        egRates: mRates, egLevels: mLevels, outputLevel: Math.max(45, modOl - 6),
        freqCoarse: inharmR ? inharmCf[0] : (primModCoarse === 1 ? 3 : 1), freqFine: inharmR ? inharmCf[1] : 0,
      }),
      createOperator({ egRates: tRates, egLevels: tLevels, outputLevel: Math.max(40, modOl - 12), freqCoarse: 1 }),
      createOperator({
        egRates: tRates, egLevels: tLevels, outputLevel: Math.max(48, modOl - 4),
        freqCoarse: inharmR ? inharmCf2[0] : 2, freqFine: inharmR ? inharmCf2[1] : 0,
      }),
      createOperator({ egRates: tRates, egLevels: tLevels, outputLevel: Math.max(45, modOl - 8), freqCoarse: 1 }),
    ],
  }));

  // 4) Alg 19: Shared modulator bell/string
  seeds.push(createPatch({
    name: "FM BELL19 ", algorithm: 19, feedback: 4,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 98, freqCoarse: 1 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(45, modOl - 4), freqCoarse: primModCoarse }),
      createOperator({ egRates: tRates, egLevels: tLevels, outputLevel: Math.max(35, modOl - 14), freqCoarse: 3 }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 84, freqCoarse: 2, detune: 9 }),
      createOperator({
        egRates: cRates, egLevels: cLevels, outputLevel: 76,
        freqCoarse: inharmR ? inharmCf[0] : 3, freqFine: inharmR ? inharmCf[1] : 0, detune: 5,
      }),
      createOperator({
        egRates: mRates, egLevels: mLevels, outputLevel: modOl,
        freqCoarse: inharmR ? inharmCf2[0] : 1, freqFine: inharmR ? inharmCf2[1] : 0,
      }),
    ],
  }));

  // 5) Alg 1: Deep cascade
  seeds.push(createPatch({
    name: "FM DEEP 1 ", algorithm: 1, feedback: modOl >= 70 ? 6 : 4,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 96, freqCoarse: 1 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: modOl, freqCoarse: primModCoarse }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 92, freqCoarse: 1, detune: 9 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(50, modOl - 2), freqCoarse: 1 }),
      createOperator({ egRates: tRates, egLevels: tLevels, outputLevel: Math.max(45, modOl - 10), freqCoarse: 2 }),
      createOperator({ egRates: tRates, egLevels: tLevels, outputLevel: Math.max(48, modOl - 8), freqCoarse: 1 }),
    ],
  }));

  // 6) Alg 22: 4-carrier shimmer
  seeds.push(createPatch({
    name: "FM SHIM22 ", algorithm: 22, feedback: 4,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 96, freqCoarse: 1 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(44, modOl - 4), freqCoarse: primModCoarse }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 84, freqCoarse: 2, detune: 9 }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 78, freqCoarse: 3, detune: 5 }),
      createOperator({
        egRates: cRates, egLevels: cLevels, outputLevel: 72,
        freqCoarse: inharmR ? inharmCf[0] : 4, freqFine: inharmR ? inharmCf[1] : 0,
      }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(48, modOl - 4), freqCoarse: 1 }),
    ],
  }));

  // 7) Chowning FM Formant Seed (Alg 5)
  const upperPeaks: [number, number][] = [];
  for (let k = 1; k < 16; k++) upperPeaks.push([k + 1, target.harmonicAmps[k]]);
  upperPeaks.sort((a, b) => b[1] - a[1]);
  const [f1K, f1Amp] = upperPeaks[0];
  const [f2K, f2Amp] = upperPeaks.slice(1).find(([k]) => Math.abs(k - f1K) >= 2) ?? upperPeaks[1];
  const f1Ol = clampInt(ampToDx7Level(Math.max(f1Amp, 0.08)), 62, 99);
  const f2Ol = clampInt(ampToDx7Level(Math.max(f2Amp, 0.05)), 55, 96);
  const fundOl = clampInt(ampToDx7Level(Math.max(target.harmonicAmps[0], 0.12)), 72, 99);
  seeds.push(createPatch({
    name: "FORMANT 5 ", algorithm: 5, feedback: modOl >= 70 ? 5 : 3,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: fundOl, freqCoarse: 1 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(48, modOl - 6), freqCoarse: 1 }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: f1Ol, freqCoarse: Math.min(31, f1K) }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(52, modOl - 4), freqCoarse: 1 }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: f2Ol, freqCoarse: Math.min(31, f2K) }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(50, modOl - 6), freqCoarse: 1 }),
    ],
  }));

  // 8) Classic 3-layer DX7 Minimoog / Fat Analog Saw Seed (Alg 5, FB=7)
  const hasSub = target.subOctaveAmp > 0.14;
  const subOl = hasSub ? clampInt(ampToDx7Level(target.subOctaveAmp), 84, 94) : 99;
  const bodyModOl = clampInt(modOl + 4, 72, 84);
  const sawModOl = clampInt(modOl + 10, 80, 92);
  const sawL2 = target.brightnessDecay >= 0.45 ? 95 : 92;
  const sawL3 = target.brightnessDecay >= 0.55 ? 89 : 82;
  const sawR: Tuple4 = [
    Math.min(99, mRates[0] + 4),
    clampInt(mRates[1], 56, 82),
    clampInt(mRates[2], 42, 70),
    mRates[3],
  ];
  seeds.push(createPatch({
    name: "ANALOG 5  ", algorithm: 5, feedback: 7,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: subOl, freqCoarse: hasSub ? 0 : 1, detune: 7 }),
      createOperator({ egRates: sawR, egLevels: [99, 94, 88, 0], outputLevel: hasSub ? 0 : bodyModOl, freqCoarse: primModCoarse }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: hasSub ? 98 : 92, freqCoarse: 1, detune: hasSub ? 7 : 10 }),
      createOperator({ egRates: sawR, egLevels: [99, 94, 88, 0], outputLevel: hasSub ? bodyModOl : Math.min(88, bodyModOl + 4), freqCoarse: hasSub ? 1 : primModCoarse }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: hasSub ? 96 : 94, freqCoarse: 1, detune: hasSub ? 8 : 4 }),
      createOperator({ egRates: sawR, egLevels: [99, sawL2, sawL3, 0], outputLevel: sawModOl, freqCoarse: 1 }),
    ],
  }));

  // 9) Calibrated Analog Resonant-Sweep Cascade Seed (Alg 14, FB=7)
  const cascOl4 = clampInt(modOl + 12, 84, 92);
  const cascOl5 = clampInt(modOl, 70, 80);
  const cascOl6 = clampInt(modOl + 2, 74, 82);
  seeds.push(createPatch({
    name: "ANALOG 14 ", algorithm: 14, feedback: 7,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: hasSub ? clampInt(subOl - 2, 82, 90) : 92, freqCoarse: hasSub ? 0 : 1, detune: hasSub ? 7 : 10 }),
      createOperator({ egRates: sawR, egLevels: [99, 92, 84, 0], outputLevel: hasSub ? 0 : bodyModOl, freqCoarse: primModCoarse }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 99, freqCoarse: 1 }),
      createOperator({ egRates: sawR, egLevels: [99, 94, 88, 0], outputLevel: cascOl4, freqCoarse: 1 }),
      createOperator({
        egRates: [Math.min(99, sawR[0]), Math.max(64, sawR[1] + 6), Math.max(48, sawR[2] + 6), sawR[3]],
        egLevels: [99, 84, 60, 0], outputLevel: cascOl5, freqCoarse: 2,
      }),
      createOperator({ egRates: sawR, egLevels: [99, 92, 84, 0], outputLevel: cascOl6, freqCoarse: 1 }),
    ],
  }));

  // 10) Analog Deep Cascade Seed (Alg 1, FB=7)
  const c1Ol4 = clampInt(modOl + 2, 72, 84);
  const c1Ol5 = clampInt(modOl - 8, 62, 74);
  const c1Ol6 = clampInt(modOl, 70, 82);
  seeds.push(createPatch({
    name: "MOOG SAW1 ", algorithm: 1, feedback: 7,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: hasSub ? subOl : 94, freqCoarse: hasSub ? 0 : 1, detune: hasSub ? 7 : 10 }),
      createOperator({ egRates: sawR, egLevels: [99, 94, 86, 0], outputLevel: hasSub ? 0 : Math.max(68, c1Ol4 - 4), freqCoarse: primModCoarse }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 99, freqCoarse: 1 }),
      createOperator({ egRates: sawR, egLevels: [99, 94, 86, 0], outputLevel: c1Ol4, freqCoarse: 1 }),
      createOperator({ egRates: sawR, egLevels: [99, 90, 80, 0], outputLevel: c1Ol5, freqCoarse: 1 }),
      createOperator({ egRates: sawR, egLevels: [99, 94, 86, 0], outputLevel: c1Ol6, freqCoarse: 1 }),
    ],
  }));

  // 11) Acoustic Piano / Harp / Harpsichord Dual-Stack + Hammer Click (Alg 7, FB=5)
  const hamCf: [number, number] = inharmR ? inharmCf : [Math.min(14, Math.max(3, f1K)), 0];
  seeds.push(createPatch({
    name: "ACOUSTIC 7", algorithm: 7, feedback: modOl >= 65 ? 5 : 3,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 99, freqCoarse: 1 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(50, modOl - 4), freqCoarse: primModCoarse }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 88, freqCoarse: target.harmonicAmps[1] < 0.45 ? 1 : 2, detune: 9 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(54, modOl), freqCoarse: 1 }),
      createOperator({ egRates: tRates, egLevels: tLevels, outputLevel: Math.min(84, modOl + 2), freqCoarse: hamCf[0], freqFine: hamCf[1] }),
      createOperator({
        egRates: tRates, egLevels: tLevels, outputLevel: Math.max(48, modOl - 8),
        freqCoarse: inharmR ? inharmCf2[0] : 2, freqFine: inharmR ? inharmCf2[1] : 0,
      }),
    ],
  }));

  // 12) Dual-Detuned Brass / Pad / Wind Formant Swarm (Alg 20, FB=6)
  seeds.push(createPatch({
    name: "SWARM 20  ", algorithm: 20, feedback: modOl >= 68 ? 6 : 4,
    pitchEgRates: pRates, pitchEgLevels: pLevels,
    operators: [
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 96, freqCoarse: 1, detune: 7 }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: 92, freqCoarse: 1, detune: 11 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(56, modOl + 2), freqCoarse: primModCoarse }),
      createOperator({ egRates: cRates, egLevels: cLevels, outputLevel: f1Ol, freqCoarse: Math.min(31, f1K), detune: 4 }),
      createOperator({ egRates: mRates, egLevels: mLevels, outputLevel: Math.max(52, modOl - 4), freqCoarse: 1 }),
      createOperator({ egRates: tRates, egLevels: tLevels, outputLevel: Math.max(48, modOl - 8), freqCoarse: 2 }),
    ],
  }));

  return seeds;
}

function adaptBankPatchEnvelope(
  patch: DX7Patch,
  cRates: Tuple4,
  cLevels: Tuple4,
  pRates: Tuple4,
  pLevels: Tuple4
): DX7Patch {
  const p = clonePatch(patch);
  const alg = getAlgorithm(p.algorithm);
  for (const cIdx of alg.carriers) {
    const op = p.operators[cIdx - 1];
    if (op.outputLevel > 0) {
      op.egRates = [...cRates] as Tuple4;
      op.egLevels = [...cLevels] as Tuple4;
    }
  }
  if (pLevels[0] !== 50 || pLevels[1] !== 50 || pLevels[2] !== 50 || pLevels[3] !== 50) {
    p.pitchEgRates = [...pRates] as Tuple4;
    p.pitchEgLevels = [...pLevels] as Tuple4;
  }
  return p;
}

interface BankIndexEntry {
  patch: DX7Patch;
  mfccUnit: Float64Array;
  env24: Float64Array;
}

let bankIndexCache: BankIndexEntry[] | null = null;

function resampleEnv24(env: Float64Array): Float64Array {
  const out = new Float64Array(24);
  const n = env.length;
  if (n <= 1) { out.fill(n === 1 ? env[0] : 0); return out; }
  const scale = (n - 1) / 23.0;
  for (let i = 0; i < 24; i++) {
    const pos = i * scale;
    const lo = Math.floor(pos);
    const hi = Math.min(n - 1, lo + 1);
    const frac = pos - lo;
    out[i] = env[lo] * (1.0 - frac) + env[hi] * frac;
  }
  return out;
}

function getBankIndex(): BankIndexEntry[] {
  if (bankIndexCache) return bankIndexCache;
  const idx: BankIndexEntry[] = [];
  const eng = new FastDX7Engine(261.625565, 0.62, 0.48, 16000, 1.0, 8);
  for (const bp of canonicalArchetypeBank()) {
    const y = eng.render(bp, true, true);
    const ana = analyzeTarget(y, 16000);
    let norm = 0;
    for (let i = 0; i < ana.mfccMean.length; i++) norm += ana.mfccMean[i] * ana.mfccMean[i];
    const inv = 1.0 / (Math.sqrt(norm) + 1e-8);
    const unit = new Float64Array(ana.mfccMean.length);
    for (let i = 0; i < unit.length; i++) unit[i] = ana.mfccMean[i] * inv;
    idx.push({ patch: bp, mfccUnit: unit, env24: resampleEnv24(ana.rmsEnv) });
  }
  bankIndexCache = idx;
  return idx;
}

function topBankSeeds(target: TargetAnalysis, topK = 6): DX7Patch[] {
  let norm = 0;
  for (let i = 0; i < target.mfccMean.length; i++) norm += target.mfccMean[i] * target.mfccMean[i];
  const inv = 1.0 / (Math.sqrt(norm) + 1e-8);
  const tMfcc = new Float64Array(target.mfccMean.length);
  for (let i = 0; i < tMfcc.length; i++) tMfcc[i] = target.mfccMean[i] * inv;
  const tEnv = resampleEnv24(target.rmsEnv);

  const scored: { dist: number; patch: DX7Patch }[] = [];
  for (const entry of getBankIndex()) {
    let dot = 0;
    for (let i = 0; i < tMfcc.length; i++) dot += tMfcc[i] * entry.mfccUnit[i];
    let envD = 0;
    for (let i = 0; i < 24; i++) envD += Math.abs(tEnv[i] - entry.env24[i]);
    scored.push({ dist: (1.0 - dot) + 0.35 * (envD / 24.0), patch: entry.patch });
  }
  scored.sort((a, b) => a.dist - b.dist);

  const chosen: DX7Patch[] = [];
  const seenAlgs = new Set<number>();
  for (const item of scored) {
    if (!seenAlgs.has(item.patch.algorithm) || chosen.length < 2) {
      chosen.push(item.patch);
      seenAlgs.add(item.patch.algorithm);
    }
    if (chosen.length >= topK) break;
  }
  for (const item of scored) {
    if (chosen.length >= topK) break;
    if (!chosen.includes(item.patch)) chosen.push(item.patch);
  }
  return chosen;
}

interface ParamSpec {
  kind: "ol" | "rate" | "level" | "c_rate" | "c_level";
  opIdx: number;
  subIdx: number;
}

function extractParamVector(patch: DX7Patch): { vals: number[]; specs: ParamSpec[] } {
  const alg = getAlgorithm(patch.algorithm);
  const carriers = new Set(alg.carriers);
  const vals: number[] = [];
  const specs: ParamSpec[] = [];

  const mutedSubMods = new Set<number>();
  for (const [src, dst] of alg.modulators) {
    if (carriers.has(dst) && patch.operators[dst - 1].freqCoarse === 0 && patch.operators[src - 1].outputLevel === 0) {
      mutedSubMods.add(src - 1);
    }
  }

  for (let i = 0; i < 6; i++) {
    if (mutedSubMods.has(i)) continue;
    if (carriers.has(i + 1) || patch.operators[i].outputLevel > 0) {
      vals.push(patch.operators[i].outputLevel);
      specs.push({ kind: "ol", opIdx: i, subIdx: 0 });
    }
  }
  for (let i = 0; i < 6; i++) {
    if (!carriers.has(i + 1) && patch.operators[i].outputLevel >= 20) {
      const op = patch.operators[i];
      vals.push(op.egRates[1], op.egRates[2], op.egLevels[1], op.egLevels[2]);
      specs.push(
        { kind: "rate", opIdx: i, subIdx: 1 },
        { kind: "rate", opIdx: i, subIdx: 2 },
        { kind: "level", opIdx: i, subIdx: 1 },
        { kind: "level", opIdx: i, subIdx: 2 }
      );
    }
  }
  const firstC = alg.carriers.find((c) => patch.operators[c - 1].outputLevel > 0) ?? alg.carriers[0];
  const cop = patch.operators[firstC - 1];
  vals.push(cop.egRates[0], cop.egRates[1], cop.egRates[2], cop.egRates[3], cop.egLevels[1], cop.egLevels[2]);
  specs.push(
    { kind: "c_rate", opIdx: -1, subIdx: 0 },
    { kind: "c_rate", opIdx: -1, subIdx: 1 },
    { kind: "c_rate", opIdx: -1, subIdx: 2 },
    { kind: "c_rate", opIdx: -1, subIdx: 3 },
    { kind: "c_level", opIdx: -1, subIdx: 1 },
    { kind: "c_level", opIdx: -1, subIdx: 2 }
  );
  return { vals, specs };
}

function setParamInplace(p: DX7Patch, carriers: number[], spec: ParamSpec, val: number): void {
  const iv = val < 0 ? 0 : val > 99 ? 99 : val;
  if (spec.kind === "ol") {
    p.operators[spec.opIdx].outputLevel = iv;
  } else if (spec.kind === "rate") {
    p.operators[spec.opIdx].egRates[spec.subIdx] = iv;
  } else if (spec.kind === "level") {
    p.operators[spec.opIdx].egLevels[spec.subIdx] = iv;
  } else if (spec.kind === "c_rate") {
    for (let k = 0; k < carriers.length; k++) {
      const ci = carriers[k];
      if (p.operators[ci].outputLevel > 0) p.operators[ci].egRates[spec.subIdx] = iv;
    }
  } else if (spec.kind === "c_level") {
    for (let k = 0; k < carriers.length; k++) {
      const ci = carriers[k];
      if (p.operators[ci].outputLevel > 0) p.operators[ci].egLevels[spec.subIdx] = iv;
    }
  }
}

export function calibrateExpressivePatch(patch: DX7Patch, target: TargetAnalysis, midiNote: number): DX7Patch {
  const p = clonePatch(patch);
  const alg = getAlgorithm(p.algorithm);
  const carriers = new Set(alg.carriers);
  const bp = clampInt(midiNote - 21.0, 0, 99);
  const isDecaying = target.decayRatio < 0.72 && target.attackTimeS < 0.06;
  const krsVal = isDecaying && target.decayRatio < 0.35 ? 3 : isDecaying ? 2 : 0;
  const krsBoost = krsVal > 0 ? keyboardRateScalingOffset(krsVal, midiNote) : 0;

  for (let idx = 0; idx < 6; idx++) {
    const op = p.operators[idx];
    if (op.outputLevel <= 0) continue;
    const isCarrier = carriers.has(idx + 1);
    op.kbdBreakPoint = bp;
    if (isCarrier) {
      op.keyVelSens = op.freqCoarse === 0 ? 1 : 2;
      op.kbdRightDepth = 8;
      op.kbdRightCurve = 0;
      op.kbdLeftDepth = 0;
      op.kbdLeftCurve = 0;
    } else {
      if (op.egLevels[2] <= 22) op.keyVelSens = 6;
      else if (op.outputLevel >= 58 || target.brightnessDecay < 0.85) op.keyVelSens = 5;
      else op.keyVelSens = 4;
      op.kbdRightDepth = operatorFreqRatio(op) >= 3.0 || op.outputLevel >= 74 ? 34 : 22;
      op.kbdRightCurve = 1;
      op.kbdLeftDepth = midiNote >= 54.0 ? 14 : 0;
      op.kbdLeftCurve = 0;
    }
    if (krsVal > 0 && krsBoost > 0) {
      const [r1, r2, r3, r4] = op.egRates;
      if (r2 >= krsBoost + 10 && r3 >= krsBoost + 10 && r4 >= krsBoost + 10) {
        op.kbdRateScaling = krsVal;
        const nr1 = r1 >= 95 ? r1 : Math.max(0, r1 - krsBoost);
        op.egRates = [nr1, r2 - krsBoost, r3 - krsBoost, r4 - krsBoost];
      }
    }
  }
  return clampPatch(p);
}

export function fitPatch(
  audio: Float64Array | Float32Array,
  sampleRate = 16000,
  opts: FitOptions = {}
): FitResult {
  const t0 = performance.now();
  const useBank = opts.useBank ?? true;
  const patchName = opts.patchName ?? "SYNTHMATCH";
  const effMode: SolveMode = opts.mode ?? (opts.fastMode ? "fast" : "standard");
  const isFast = effMode === "fast";
  const isMaster = effMode === "master";
  const expressive = opts.expressive ?? true;

  const target = analyzeTarget(audio, sampleRate);
  const fast = buildFastEvalTarget(target);
  const wasm = getWasmFastcore();
  const wasmMark = wasm ? wasm.mark() : 0;

  try {
  const wasmFast = wasm ? new WasmFastRunner(wasm, fast, 1.0) : null;
  const engineFast = wasmFast ? null : new FastDX7Engine(fast.f0Hz, fast.durationS, fast.noteOffS, fast.sampleRate, 1.0, 16);
  let wasmFull: WasmFullRunner | null = null;
  let engineFull: FastDX7Engine | null = null;
  let fullTarget: FullLossTarget | null = null;

  const ensureFull = (): { wasmRunner: WasmFullRunner | null; eng: FastDX7Engine | null; flt: FullLossTarget } => {
    if (!fullTarget) {
      fullTarget = buildFullLossTarget(target);
      if (wasm) {
        wasmFull = new WasmFullRunner(wasm, fullTarget, target.f0Hz, target.durationS, target.noteOffS, target.sampleRate, 1.0);
      } else {
        engineFull = new FastDX7Engine(target.f0Hz, target.durationS, target.noteOffS, target.sampleRate, 1.0, 16);
      }
    }
    return { wasmRunner: wasmFull, eng: engineFull, flt: fullTarget };
  };

  let nEvals = 0;
  const evalFast = (p: DX7Patch): number => {
    nEvals++;
    if (wasmFast) return wasmFast.evalFast(p);
    const y = engineFast!.render(p, false, false);
    return computeFastLossDs(fast, y);
  };
  const evalFullLoss = (p: DX7Patch): number => {
    nEvals++;
    const { wasmRunner, eng, flt } = ensureFull();
    if (wasmRunner) return wasmRunner.evalFullLoss(p);
    const y = eng!.render(p, false, false);
    return computeFullLossFast(flt, y);
  };
  const evalFull = (p: DX7Patch): { metrics: AudioMetrics; audio: Float64Array } => {
    nEvals++;
    const { wasmRunner, eng } = ensureFull();
    const y = wasmRunner ? wasmRunner.renderCopy(p, true) : eng!.render(p, true, true);
    return { metrics: computeAudioMetrics(target, y), audio: y };
  };

  const analyticSeeds = buildAnalyticSeeds(target);
  const candidates = isFast ? analyticSeeds.slice(0, 10) : analyticSeeds;
  if (useBank) {
    const { rates: cRates, levels: cLevels } = fitCarrierEg(target);
    const { rates: pRates, levels: pLevels } = fitPitchEg(target);
    const bankK = isFast ? 5 : isMaster ? 10 : 6;
    for (const bp of topBankSeeds(target, bankK)) {
      candidates.push(adaptBankPatchEnvelope(bp, cRates, cLevels, pRates, pLevels));
    }
  }

  const scored: { loss: number; patch: DX7Patch }[] = [];
  const algBest: Record<number, number> = {};
  for (const cand of candidates) {
    const loss = evalFast(cand);
    scored.push({ loss, patch: cand });
    if (algBest[cand.algorithm] === undefined || loss < algBest[cand.algorithm]) {
      algBest[cand.algorithm] = loss;
    }
  }
  scored.sort((a, b) => a.loss - b.loss);

  const topKAlgs = isFast ? 2 : isMaster ? 5 : 3;
  const topSeeds: { loss: number; patch: DX7Patch }[] = [];
  const seenAlgs = new Set<number>();
  for (const item of scored) {
    if (!seenAlgs.has(item.patch.algorithm) || topSeeds.length < 2) {
      topSeeds.push(item);
      seenAlgs.add(item.patch.algorithm);
    }
    if (topSeeds.length >= topKAlgs) break;
  }

  const ratioSweep = (seed: DX7Patch, initLoss: number, maxOps: number, deep: boolean): { loss: number; patch: DX7Patch } => {
    const p = clonePatch(seed);
    let bestLoss = initLoss;
    const alg = getAlgorithm(p.algorithm);
    const carriers = new Set(alg.carriers);

    if (p.operators[alg.feedbackSrc - 1].outputLevel > 0) {
      const origFb = p.feedback;
      let bestFb = origFb;
      const fbGrid = deep ? [0, 2, 4, 5, 6, 7] : [0, 3, 5, 6, 7];
      for (const fb of fbGrid) {
        if (fb === origFb) continue;
        p.feedback = fb;
        const l = evalFast(p);
        if (l < bestLoss) { bestLoss = l; bestFb = fb; }
      }
      p.feedback = bestFb;
    }

    const candRatios: [number, number][] = deep
      ? [[1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0], [7, 0], [9, 0], [14, 0]]
      : [[1, 0], [2, 0], [3, 0], [4, 0], [7, 0], [14, 0]];

    const hasSubCarrier = alg.carriers.some((c) => p.operators[c - 1].outputLevel >= 40 && p.operators[c - 1].freqCoarse === 0);
    if (target.subOctaveAmp > 0.12 && !hasSubCarrier) {
      candRatios.unshift([0, 0]);
    }
    if (target.inharmonicRatios.length > 0) {
      for (const [rv] of target.inharmonicRatios.slice(0, deep ? 4 : 2)) {
        const cf = coarseFineFromRatio(rv);
        if (!candRatios.some(([c, f]) => c === cf[0] && f === cf[1])) candRatios.push(cf);
      }
    } else {
      candRatios.push([1, 41], [3, 50]);
    }

    let sweepOps = [0, 1, 2, 3, 4, 5]
      .filter((i) => !carriers.has(i + 1) && p.operators[i].outputLevel >= 25)
      .sort((a, b) => p.operators[b].outputLevel - p.operators[a].outputLevel)
      .slice(0, maxOps);
    const secCarriers = alg.carriers
      .slice(1)
      .map((c) => c - 1)
      .filter((ci) =>
        p.operators[ci].outputLevel >= 40 &&
        p.operators[ci].freqCoarse !== 0 &&
        !(hasSubCarrier && p.operators[ci].freqCoarse === 1)
      );
    if (secCarriers.length > 0 && sweepOps.length < maxOps + 1) sweepOps.push(secCarriers[0]);
    if (sweepOps.length === 0) {
      sweepOps = [1, 2, 3, 4].filter((i) => p.operators[i].outputLevel >= 25).slice(0, 2);
    }

    for (const opIdx of sweepOps) {
      const op = p.operators[opIdx];
      const origC = op.freqCoarse, origF = op.freqFine;
      let bestC = origC, bestF = origF;
      for (const [c, f] of candRatios) {
        if (c === origC && f === origF) continue;
        if (c === 0 && f === 0 && !carriers.has(opIdx + 1)) continue;
        op.freqCoarse = c; op.freqFine = f;
        const l = evalFast(p);
        if (l < bestLoss) { bestLoss = l; bestC = c; bestF = f; }
      }
      op.freqCoarse = bestC; op.freqFine = bestF;

      if (deep && bestF > 0) {
        const baseF = bestF;
        let fineBest = baseF;
        for (const delta of [-4, -2, 2, 4]) {
          const nf = clampInt(baseF + delta, 0, 99);
          if (nf === baseF) continue;
          op.freqFine = nf;
          const l = evalFast(p);
          if (l < bestLoss - 1e-4) { bestLoss = l; fineBest = nf; }
        }
        op.freqFine = fineBest;
      }
    }
    return { loss: bestLoss, patch: p };
  };

  // Stage 3A: Clean pre-OL discrete ratio & feedback sweep across top topologies
  const swept = topSeeds.map((s) => ratioSweep(s.patch, s.loss, isMaster ? 3 : 2, false));
  swept.sort((a, b) => a.loss - b.loss);

  const hookeJeeves = (
    seed: DX7Patch,
    initLoss: number,
    steps: number[],
    budget: number
  ): { loss: number; patch: DX7Patch } => {
    const { vals, specs } = extractParamVector(seed);
    let baseVals = [...vals];
    let baseLoss = initLoss;
    const startEvals = nEvals;
    const work = clonePatch(seed);
    const carriers = getAlgorithm(work.algorithm).carriers.map((c) => c - 1);
    const seen = new Map<string, number>();
    seen.set(baseVals.join(","), baseLoss);

    const evalVec = (vec: number[]): number => {
      const key = vec.join(",");
      const cached = seen.get(key);
      if (cached !== undefined) return cached;
      const l = evalFast(work);
      seen.set(key, l);
      return l;
    };

    for (const step of steps) {
      if (nEvals - startEvals >= budget) break;
      let improved = true;
      let rounds = 0;
      while (improved && rounds < 2) {
        improved = false;
        rounds++;
        const trial = [...baseVals];
        let trialLoss = baseLoss;

        for (let d = 0; d < trial.length; d++) {
          if (nEvals - startEvals >= budget) break;
          const spec = specs[d];
          const orig = trial[d];
          let bestD = orig;
          if (orig + step <= 99) {
            trial[d] = orig + step;
            setParamInplace(work, carriers, spec, orig + step);
            const cl = evalVec(trial);
            if (cl < trialLoss - 1e-4) { trialLoss = cl; bestD = orig + step; }
          }
          if (bestD === orig && orig - step >= 0) {
            trial[d] = orig - step;
            setParamInplace(work, carriers, spec, orig - step);
            const cl = evalVec(trial);
            if (cl < trialLoss - 1e-4) { trialLoss = cl; bestD = orig - step; }
          }
          trial[d] = bestD;
          setParamInplace(work, carriers, spec, bestD);
        }
        if (trialLoss < baseLoss - 1e-4) {
          improved = true;
          const pattern = trial.map((t, i) => clampInt(2 * t - baseVals[i], 0, 99));
          const same = pattern.every((v, i) => v === trial[i]);
          if (!same && nEvals - startEvals < budget) {
            for (let d = 0; d < pattern.length; d++) {
              if (pattern[d] !== trial[d]) setParamInplace(work, carriers, specs[d], pattern[d]);
            }
            const patLoss = evalVec(pattern);
            if (patLoss < trialLoss - 1e-4) {
              baseVals = pattern;
              baseLoss = patLoss;
              continue;
            }
            for (let d = 0; d < trial.length; d++) {
              if (trial[d] !== pattern[d]) setParamInplace(work, carriers, specs[d], trial[d]);
            }
          }
          baseVals = trial;
          baseLoss = trialLoss;
        }
      }
    }
    return { loss: baseLoss, patch: work };
  };

  // Stage 3B: Multi-scale Hooke-Jeeves pattern search across top topologies
  const nRefine = isFast ? 1 : isMaster ? 4 : 2;
  let refined = swept.slice(0, nRefine).map((s, rank) => {
    const steps = isFast
      ? [16, 8, 4]
      : isMaster
        ? (rank === 0 ? [16, 8, 4, 2, 1] : [16, 8, 4, 2])
        : (rank === 0 ? [16, 8, 4, 2] : [14, 7, 3]);
    const budget = isFast ? 72 : isMaster ? (rank === 0 ? 190 : rank === 1 ? 130 : 110) : (rank === 0 ? 130 : 72);
    const r = hookeJeeves(s.patch, s.loss, steps, budget);
    if (algBest[r.patch.algorithm] === undefined || r.loss < algBest[r.patch.algorithm]) {
      algBest[r.patch.algorithm] = r.loss;
    }
    return r;
  });
  refined.sort((a, b) => a.loss - b.loss);

  // Stage 3C (Master): Alternating Block Coordinate Descent — deep ratio & micro-fine sweep after OL/EG convergence
  if (isMaster) {
    const bcdRefined: { loss: number; patch: DX7Patch }[] = [];
    for (let rank = 0; rank < refined.length; rank++) {
      const cur = refined[rank];
      if (rank < 2) {
        const sw2 = ratioSweep(cur.patch, cur.loss, 4, true);
        if (sw2.loss < cur.loss - 1e-4) {
          const ref2 = hookeJeeves(sw2.patch, sw2.loss, [8, 4, 2, 1], 96);
          bcdRefined.push(ref2);
          if (algBest[ref2.patch.algorithm] === undefined || ref2.loss < algBest[ref2.patch.algorithm]) {
            algBest[ref2.patch.algorithm] = ref2.loss;
          }
          continue;
        }
      }
      bcdRefined.push(cur);
    }
    refined = bcdRefined.sort((a, b) => a.loss - b.loss);
  }

  // Stage 4: Full-duration 16 kHz scoring + fine polish on winner (fast loss-only during search, full metrics once at end)
  let bestPatch = clonePatch(refined[0].patch);
  let bestFullLoss = evalFullLoss(bestPatch);
  const fullCheckCnt = Math.min(refined.length, isMaster ? 4 : 2);
  for (let i = 1; i < fullCheckCnt; i++) {
    const altLoss = evalFullLoss(refined[i].patch);
    if (altLoss < bestFullLoss) {
      bestPatch = clonePatch(refined[i].patch);
      bestFullLoss = altLoss;
    }
  }

  if (isMaster) {
    const startE = nEvals;
    const maxMasterFull = 96;
    const algM = getAlgorithm(bestPatch.algorithm);
    const carriersM = new Set(algM.carriers);

    // 1. Feedback sweep on 16 kHz
    const origFb = bestPatch.feedback;
    let bestFb = origFb;
    for (const fb of [0, 2, 4, 5, 6, 7]) {
      if (fb === origFb || nEvals - startE >= maxMasterFull) continue;
      bestPatch.feedback = fb;
      const lv = evalFullLoss(bestPatch);
      if (lv < bestFullLoss - 1e-4) { bestFullLoss = lv; bestFb = fb; }
    }
    bestPatch.feedback = bestFb;

    // 2. Multi-carrier detune polish
    for (const cIdx of algM.carriers.slice(1)) {
      const ci = cIdx - 1;
      if (bestPatch.operators[ci].outputLevel < 45 || nEvals - startE >= maxMasterFull) continue;
      const origDet = bestPatch.operators[ci].detune;
      let bestDet = origDet;
      for (const det of [3, 5, 7, 9, 11]) {
        if (det === origDet || nEvals - startE >= maxMasterFull) continue;
        bestPatch.operators[ci].detune = det;
        const lv = evalFullLoss(bestPatch);
        if (lv < bestFullLoss - 1e-4) { bestFullLoss = lv; bestDet = det; }
      }
      bestPatch.operators[ci].detune = bestDet;
    }

    // 3. Direct 16 kHz OL polish
    const activeOps = [0, 1, 2, 3, 4, 5].filter((i) => carriersM.has(i + 1) || bestPatch.operators[i].outputLevel > 0);
    const movedOps = new Set<number>();
    for (const step of [4, 2, 1]) {
      for (const opI of activeOps) {
        if (nEvals - startE >= maxMasterFull) break;
        if (step === 1 && !movedOps.has(opI)) continue;
        const origOl = bestPatch.operators[opI].outputLevel;
        let bestOl = origOl;
        for (const delta of [step, -step]) {
          const nv = origOl + delta;
          if (nv < 0 || nv > 99 || nEvals - startE >= maxMasterFull) continue;
          bestPatch.operators[opI].outputLevel = nv;
          const lv = evalFullLoss(bestPatch);
          if (lv < bestFullLoss - 2e-4) {
            bestFullLoss = lv;
            bestOl = nv;
            movedOps.add(opI);
            break;
          }
        }
        bestPatch.operators[opI].outputLevel = bestOl;
      }
    }

    // 3b. Direct 16 kHz modulator R2/L3 polish on top 2 active modulators
    const topMods = [0, 1, 2, 3, 4, 5]
      .filter((i) => !carriersM.has(i + 1) && bestPatch.operators[i].outputLevel >= 35)
      .sort((a, b) => bestPatch.operators[b].outputLevel - bestPatch.operators[a].outputLevel)
      .slice(0, 2);
    for (const opI of topMods) {
      const op = bestPatch.operators[opI];
      for (const step of [10, 4]) {
        if (nEvals - startE >= maxMasterFull) break;
        const origR2 = op.egRates[1];
        let bestR2 = origR2;
        for (const delta of [step, -step]) {
          const nv = origR2 + delta;
          if (nv < 0 || nv > 99 || nEvals - startE >= maxMasterFull) continue;
          op.egRates[1] = nv;
          const lv = evalFullLoss(bestPatch);
          if (lv < bestFullLoss - 2e-4) { bestFullLoss = lv; bestR2 = nv; break; }
        }
        op.egRates[1] = bestR2;

        const origL3 = op.egLevels[2];
        let bestL3 = origL3;
        for (const delta of [step, -step]) {
          const nv = origL3 + delta;
          if (nv < 0 || nv > 99 || nEvals - startE >= maxMasterFull) continue;
          op.egLevels[2] = nv;
          const lv = evalFullLoss(bestPatch);
          if (lv < bestFullLoss - 2e-4) { bestFullLoss = lv; bestL3 = nv; break; }
        }
        op.egLevels[2] = bestL3;
      }
    }

    // 3c. Direct 16 kHz shared carrier EG (R1, R2, L2, L3) polish
    const cOps = algM.carriers.map((c) => c - 1).filter((ci) => bestPatch.operators[ci].outputLevel > 0);
    if (cOps.length > 0 && nEvals - startE + 8 <= maxMasterFull) {
      const firstC = bestPatch.operators[cOps[0]];
      const cSteps: ["r" | "l", number, number][] = [["r", 0, 8], ["r", 1, 8], ["l", 1, 8], ["l", 2, 8]];
      for (const [kind, subI, step] of cSteps) {
        if (nEvals - startE >= maxMasterFull) break;
        const origV = kind === "r" ? firstC.egRates[subI] : firstC.egLevels[subI];
        let bestV = origV;
        for (const delta of [step, -step]) {
          const nv = origV + delta;
          if (nv < 0 || nv > 99 || nEvals - startE >= maxMasterFull) continue;
          for (const ci of cOps) {
            if (kind === "r") bestPatch.operators[ci].egRates[subI] = nv;
            else bestPatch.operators[ci].egLevels[subI] = nv;
          }
          const lv = evalFullLoss(bestPatch);
          if (lv < bestFullLoss - 2e-4) { bestFullLoss = lv; bestV = nv; break; }
        }
        for (const ci of cOps) {
          if (kind === "r") bestPatch.operators[ci].egRates[subI] = bestV;
          else bestPatch.operators[ci].egLevels[subI] = bestV;
        }
      }
    }

    // 4. Pitch-EG attack transient polish
    if (target.attackTimeS < 0.09 && nEvals - startE + 4 <= maxMasterFull) {
      const origPl: Tuple4 = [...bestPatch.pitchEgLevels];
      const origPr: Tuple4 = [...bestPatch.pitchEgRates];
      let bestPl: Tuple4 = origPl;
      let bestPr: Tuple4 = origPr;
      const origPl1 = origPl[0];
      const pegCands = origPl1 === 50 ? [53, 56, 47] : [50, Math.max(0, origPl1 - 3), Math.min(99, origPl1 + 3)];
      for (const pl1 of pegCands) {
        if (pl1 === origPl1 || nEvals - startE >= maxMasterFull) continue;
        const candPl: Tuple4 = [pl1, 50, 50, 50];
        const candPr: Tuple4 = [99, pl1 !== 50 ? 88 : 99, 72, 80];
        bestPatch.pitchEgLevels = candPl;
        bestPatch.pitchEgRates = candPr;
        const lv = evalFullLoss(bestPatch);
        if (lv < bestFullLoss - 0.004) { bestFullLoss = lv; bestPl = candPl; bestPr = candPr; }
      }
      bestPatch.pitchEgLevels = bestPl;
      bestPatch.pitchEgRates = bestPr;
    }
  } else {
    const origFb = bestPatch.feedback;
    let bestFb = origFb;
    for (const fb of [Math.max(0, origFb - 1), Math.min(7, origFb + 1)]) {
      if (fb === origFb) continue;
      bestPatch.feedback = fb;
      const lv = evalFullLoss(bestPatch);
      if (lv < bestFullLoss - 1e-4) { bestFullLoss = lv; bestFb = fb; }
    }
    bestPatch.feedback = bestFb;

    const alg = getAlgorithm(bestPatch.algorithm);
    if (alg.carriers.length >= 2) {
      const secC = alg.carriers[1] - 1;
      if (bestPatch.operators[secC].outputLevel >= 50) {
        const origDet = bestPatch.operators[secC].detune;
        let bestDet = origDet;
        for (const det of [4, 7, 10]) {
          if (det === origDet) continue;
          bestPatch.operators[secC].detune = det;
          const lv = evalFullLoss(bestPatch);
          if (lv < bestFullLoss - 1e-4) { bestFullLoss = lv; bestDet = det; }
        }
        bestPatch.operators[secC].detune = bestDet;
      }
    }
  }

  const midiFloat = hzToMidi(target.f0Hz);
  const midiNote = Math.round(midiFloat);
  const centsOffset = (midiFloat - midiNote) * 100.0;

  if (expressive) {
    bestPatch = calibrateExpressivePatch(bestPatch, target, midiFloat);
  }

  bestPatch.name = patchName;
  bestPatch = clampPatch(bestPatch);
  const bestEval = evalFull(bestPatch);

  return {
    patch: bestPatch,
    f0Hz: target.f0Hz,
    midiNote,
    centsOffset,
    durationS: target.durationS,
    noteOffS: target.noteOffS,
    sampleRate: target.sampleRate,
    metrics: bestEval.metrics,
    renderedAudio: bestEval.audio,
    solveTimeMs: performance.now() - t0,
    nEvals,
    algorithmScores: algBest,
    mode: effMode,
  };
  } finally {
    if (wasm) wasm.restore(wasmMark);
  }
}

export function fitExpressivePatch(
  layers: ExpressiveLayer[],
  opts: { mode?: SolveMode; patchName?: string; useBank?: boolean } = {}
): ExpressiveFitResult {
  if (layers.length === 0) throw new Error("fitExpressivePatch requires at least one layer");
  const t0 = performance.now();
  const mode = opts.mode ?? "standard";
  const patchName = opts.patchName ?? "SYNTHMATCH";
  const useBank = opts.useBank ?? true;

  const analyzed = layers.map((lay) => {
    const sr = lay.sampleRate ?? 16000;
    const vel = lay.velocity ?? 1.0;
    const ana = analyzeTarget(lay.audio, sr);
    const midiVal = lay.midiNote ?? hzToMidi(ana.f0Hz);
    return { lay, sr, vel, ana, midiVal, rawRms: ana.rawTrimmedRms };
  });

  const sortedMidis = analyzed.map((a) => a.midiVal).sort((a, b) => a - b);
  const midH = sortedMidis.length >> 1;
  const midMidi =
    sortedMidis.length % 2 === 1 ? sortedMidis[midH] : 0.5 * (sortedMidis[midH - 1] + sortedMidis[midH]);
  let anchorIdx = 0;
  for (let i = 1; i < analyzed.length; i++) {
    const a = analyzed[i];
    const b = analyzed[anchorIdx];
    if (a.vel > b.vel + 1e-6 || (Math.abs(a.vel - b.vel) <= 1e-6 && Math.abs(a.midiVal - midMidi) < Math.abs(b.midiVal - midMidi))) {
      anchorIdx = i;
    }
  }
  const anchor = analyzed[anchorIdx];
  const anchorResult = fitPatch(anchor.lay.audio, anchor.sr, { useBank, patchName, mode, expressive: true });
  const patch = clonePatch(anchorResult.patch);
  const alg = getAlgorithm(patch.algorithm);
  const carriers = new Set(alg.carriers);
  let nEvals = anchorResult.nEvals;

  const rmsOf = (y: Float64Array): number => {
    let e = 1e-12;
    for (let i = 0; i < y.length; i++) e += y[i] * y[i];
    return Math.sqrt(e / Math.max(1, y.length));
  };

  // Cached 16 kHz WASM-SIMD128 (or pure-TS FastDX7Engine) per layer (exact 0-8 kHz KLS/KVS/KRS!)
  const wasm = getWasmFastcore();
  const wasmMark = wasm ? wasm.mark() : 0;
  try {
  const fullLayers = analyzed.map((item) => {
    const flt = buildFullLossTarget(item.ana);
    const f0 = item.lay.midiNote !== undefined ? midiToHz(item.midiVal) : item.ana.f0Hz;
    const wasmRunner = wasm
      ? new WasmFullRunner(wasm, flt, f0, item.ana.durationS, item.ana.noteOffS, item.ana.sampleRate, item.vel)
      : null;
    const eng = wasmRunner
      ? null
      : new FastDX7Engine(f0, item.ana.durationS, item.ana.noteOffS, item.ana.sampleRate, item.vel, 8);
    const targetDb = 20.0 * Math.log10((item.rawRms + 1e-8) / (anchor.rawRms + 1e-8));
    return { flt, wasmRunner, eng, targetDb };
  });

  const anchorRms = (p: DX7Patch): number => {
    const aLay = fullLayers[anchorIdx];
    return aLay.wasmRunner ? aLay.wasmRunner.renderRms(p) : rmsOf(aLay.eng!.render(p, false, false));
  };

  const evalLayersFast = (p: DX7Patch, indices: number[], cachedAnchorRms: number | null = null): number => {
    const refRmsSyn = cachedAnchorRms === null ? anchorRms(p) : cachedAnchorRms;
    let total = 0;
    for (const idx of indices) {
      const { flt, wasmRunner, eng, targetDb } = fullLayers[idx];
      nEvals++;
      let loss: number;
      let synRms: number;
      if (wasmRunner) {
        const res = wasmRunner.evalFullLossWithRms(p);
        loss = res.loss;
        synRms = res.rms;
      } else {
        const y = eng!.render(p, false, false);
        synRms = rmsOf(y);
        loss = computeFullLossFast(flt, y);
      }
      const synDb = 20.0 * Math.log10((synRms + 1e-8) / (refRmsSyn + 1e-8));
      const lvlErrDb = Math.abs(synDb - targetDb);
      total += loss + 0.08 * lvlErrDb;
    }
    return total / Math.max(1, indices.length);
  };

  const activeOps = [0, 1, 2, 3, 4, 5].filter((i) => patch.operators[i].outputLevel > 0);
  const velIndices = analyzed.map((_, i) => i).filter((i) => Math.abs(analyzed[i].vel - anchor.vel) > 0.08);
  const pitchIndices = analyzed.map((_, i) => i).filter((i) => Math.abs(analyzed[i].midiVal - anchor.midiVal) >= 3.0);
  const anchorVelFixed = anchor.vel >= 1.0 - 1e-6;

  if (velIndices.length > 0) {
    const aRms = anchorVelFixed ? anchorRms(patch) : null;
    const vEvalSet = anchorVelFixed ? velIndices : [anchorIdx, ...velIndices];
    let bestVLoss = evalLayersFast(patch, vEvalSet, aRms);
    const orderedOps = [
      ...activeOps.filter((i) => !carriers.has(i + 1)),
      ...activeOps.filter((i) => carriers.has(i + 1)),
    ];
    for (let pass = 0; pass < 2; pass++) {
      let improved = false;
      for (const opI of orderedOps) {
        const origK = patch.operators[opI].keyVelSens;
        let bestK = origK;
        for (let kvs = 0; kvs <= 7; kvs++) {
          if (kvs === origK) continue;
          patch.operators[opI].keyVelSens = kvs;
          const lv = evalLayersFast(patch, vEvalSet, aRms);
          if (lv < bestVLoss - 1e-4) { bestVLoss = lv; bestK = kvs; improved = true; }
        }
        patch.operators[opI].keyVelSens = bestK;
      }
      if (!improved) break;
    }
  }

  if (pitchIndices.length > 0) {
    const bp = clampInt(anchor.midiVal - 21.0, 0, 99);
    for (const opI of activeOps) patch.operators[opI].kbdBreakPoint = bp;
    const hiIndices = pitchIndices.filter((i) => analyzed[i].midiVal > anchor.midiVal + 2.5);
    const loIndices = pitchIndices.filter((i) => analyzed[i].midiVal < anchor.midiVal - 2.5);
    const bpExact = Math.abs(anchor.midiVal - (bp + 21.0)) < 1e-6;
    const aRmsP = bpExact ? anchorRms(patch) : null;

    if (hiIndices.length > 0) {
      const hiSet = bpExact ? hiIndices : [anchorIdx, ...hiIndices];
      let bestHi = evalLayersFast(patch, hiSet, aRmsP);
      for (const opI of activeOps) {
        const op = patch.operators[opI];
        let bestRd = op.kbdRightDepth, bestRc = op.kbdRightCurve;
        for (const curve of [0, 1, 3]) {
          for (const depth of [0, 14, 28, 44, 62, 82]) {
            if (depth === 0 && curve !== 0) continue;
            op.kbdRightDepth = depth; op.kbdRightCurve = curve;
            const lv = evalLayersFast(patch, hiSet, aRmsP);
            if (lv < bestHi - 1e-4) { bestHi = lv; bestRd = depth; bestRc = curve; }
          }
        }
        op.kbdRightDepth = bestRd; op.kbdRightCurve = bestRc;
      }
    }

    if (loIndices.length > 0) {
      const loSet = bpExact ? loIndices : [anchorIdx, ...loIndices];
      let bestLo = evalLayersFast(patch, loSet, aRmsP);
      for (const opI of activeOps) {
        const op = patch.operators[opI];
        let bestLd = op.kbdLeftDepth, bestLc = op.kbdLeftCurve;
        for (const curve of [0, 1, 3]) {
          for (const depth of [0, 14, 28, 44, 62, 82]) {
            if (depth === 0 && curve !== 0) continue;
            op.kbdLeftDepth = depth; op.kbdLeftCurve = curve;
            const lv = evalLayersFast(patch, loSet, aRmsP);
            if (lv < bestLo - 1e-4) { bestLo = lv; bestLd = depth; bestLc = curve; }
          }
        }
        op.kbdLeftDepth = bestLd; op.kbdLeftCurve = bestLc;
      }
    }

    const evalSet = [anchorIdx, ...pitchIndices];
    let bestPLoss = evalLayersFast(patch, evalSet, null);
    const origRates = patch.operators.map((op) => [...op.egRates] as Tuple4);
    const origKrs = patch.operators.map((op) => op.kbdRateScaling);
    let bestRates = origRates.map((r) => [...r] as Tuple4);
    let bestKrs = [...origKrs];
    for (const krsCand of [0, 1, 2, 3, 4, 5]) {
      const cand = clonePatch(patch);
      for (const opI of activeOps) {
        const op = cand.operators[opI];
        const deltaB = keyboardRateScalingOffset(krsCand, anchor.midiVal) - keyboardRateScalingOffset(origKrs[opI], anchor.midiVal);
        const [r1, r2, r3, r4] = origRates[opI];
        op.kbdRateScaling = krsCand;
        op.egRates = [
          r1 >= 95 ? r1 : clampInt(r1 - deltaB, 0, 99),
          clampInt(r2 - deltaB, 0, 99),
          clampInt(r3 - deltaB, 0, 99),
          clampInt(r4 - deltaB, 0, 99),
        ];
      }
      const lv = evalLayersFast(cand, evalSet, null);
      if (lv < bestPLoss - 1e-4) {
        bestPLoss = lv;
        bestRates = cand.operators.map((op) => [...op.egRates] as Tuple4);
        bestKrs = cand.operators.map((op) => op.kbdRateScaling);
      }
    }
    for (let i = 0; i < 6; i++) {
      patch.operators[i].egRates = bestRates[i];
      patch.operators[i].kbdRateScaling = bestKrs[i];
    }
  }

  patch.name = patchName;
  const finalPatch = clampPatch(patch);

  // Final honest 16 kHz metrics across all layers
  const yaFull = fullLayers[anchorIdx].wasmRunner
    ? fullLayers[anchorIdx].wasmRunner!.renderCopy(finalPatch, false)
    : fullLayers[anchorIdx].eng!.render(finalPatch, false, true);
  const refRmsFull = rmsOf(yaFull);
  const allRows: ExpressiveLayerMetrics[] = [];
  for (let idx = 0; idx < analyzed.length; idx++) {
    const item = analyzed[idx];
    nEvals++;
    const y = idx === anchorIdx
      ? yaFull
      : fullLayers[idx].wasmRunner
        ? fullLayers[idx].wasmRunner!.renderCopy(finalPatch, false)
        : fullLayers[idx].eng!.render(finalPatch, false, true);
    const synRms = rmsOf(y);
    const targetDb = 20.0 * Math.log10((item.rawRms + 1e-8) / (anchor.rawRms + 1e-8));
    const synDb = 20.0 * Math.log10((synRms + 1e-8) / (refRmsFull + 1e-8));
    const levelErrDb = Math.abs(synDb - targetDb);
    const m = computeAudioMetrics(item.ana, y);
    allRows.push({ ...m, levelErrDb, velocity: item.vel, midiNote: item.midiVal });
  }
  return {
    patch: finalPatch,
    anchorResult,
    layerMetrics: allRows,
    meanMrStft: allRows.reduce((a, r) => a + r.mrStft, 0) / allRows.length,
    meanPerceptualMelL1: allRows.reduce((a, r) => a + r.perceptualMelL1, 0) / allRows.length,
    meanLevelErrDb: allRows.reduce((a, r) => a + r.levelErrDb, 0) / allRows.length,
    solveTimeMs: performance.now() - t0,
    nEvals,
  };
  } finally {
    if (wasm) wasm.restore(wasmMark);
  }
}
