export type Tuple4 = [number, number, number, number];

export interface DX7Operator {
  egRates: Tuple4;
  egLevels: Tuple4;
  kbdBreakPoint: number;
  kbdLeftDepth: number;
  kbdRightDepth: number;
  kbdLeftCurve: number;
  kbdRightCurve: number;
  kbdRateScaling: number;
  ampModSens: number;
  keyVelSens: number;
  outputLevel: number;
  oscMode: number; // 0 = ratio, 1 = fixed Hz
  freqCoarse: number; // 0 => 0.5, 1..31 => integer
  freqFine: number; // 0..99
  detune: number; // 0..14 (7 = 0)
}

export interface DX7Patch {
  name: string;
  algorithm: number; // 1..32
  feedback: number; // 0..7
  oscSync: number; // 0..1
  pitchEgRates: Tuple4;
  pitchEgLevels: Tuple4;
  lfoSpeed: number;
  lfoDelay: number;
  lfoPmd: number;
  lfoAmd: number;
  lfoSync: number;
  lfoWave: number;
  pitchModSens: number;
  transpose: number; // 0..48 (24 = C3)
  operators: DX7Operator[]; // length 6 (OP1..OP6)
}

export function clampInt(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, Math.round(v)));
}

export function createOperator(partial: Partial<DX7Operator> = {}): DX7Operator {
  return clampOperator({
    egRates: partial.egRates ? [...partial.egRates] as Tuple4 : [99, 70, 50, 65],
    egLevels: partial.egLevels ? [...partial.egLevels] as Tuple4 : [99, 85, 70, 0],
    kbdBreakPoint: partial.kbdBreakPoint ?? 39,
    kbdLeftDepth: partial.kbdLeftDepth ?? 0,
    kbdRightDepth: partial.kbdRightDepth ?? 0,
    kbdLeftCurve: partial.kbdLeftCurve ?? 0,
    kbdRightCurve: partial.kbdRightCurve ?? 0,
    kbdRateScaling: partial.kbdRateScaling ?? 0,
    ampModSens: partial.ampModSens ?? 0,
    keyVelSens: partial.keyVelSens ?? 0,
    outputLevel: partial.outputLevel ?? 0,
    oscMode: partial.oscMode ?? 0,
    freqCoarse: partial.freqCoarse ?? 1,
    freqFine: partial.freqFine ?? 0,
    detune: partial.detune ?? 7,
  });
}

export function clampOperator(op: DX7Operator): DX7Operator {
  return {
    egRates: [
      clampInt(op.egRates[0], 0, 99),
      clampInt(op.egRates[1], 0, 99),
      clampInt(op.egRates[2], 0, 99),
      clampInt(op.egRates[3], 0, 99),
    ],
    egLevels: [
      clampInt(op.egLevels[0], 0, 99),
      clampInt(op.egLevels[1], 0, 99),
      clampInt(op.egLevels[2], 0, 99),
      clampInt(op.egLevels[3], 0, 99),
    ],
    kbdBreakPoint: clampInt(op.kbdBreakPoint, 0, 99),
    kbdLeftDepth: clampInt(op.kbdLeftDepth, 0, 99),
    kbdRightDepth: clampInt(op.kbdRightDepth, 0, 99),
    kbdLeftCurve: clampInt(op.kbdLeftCurve, 0, 3),
    kbdRightCurve: clampInt(op.kbdRightCurve, 0, 3),
    kbdRateScaling: clampInt(op.kbdRateScaling, 0, 7),
    ampModSens: clampInt(op.ampModSens, 0, 3),
    keyVelSens: clampInt(op.keyVelSens, 0, 7),
    outputLevel: clampInt(op.outputLevel, 0, 99),
    oscMode: clampInt(op.oscMode, 0, 1),
    freqCoarse: clampInt(op.freqCoarse, 0, 31),
    freqFine: clampInt(op.freqFine, 0, 99),
    detune: clampInt(op.detune, 0, 14),
  };
}

export function createPatch(partial: Partial<DX7Patch> = {}): DX7Patch {
  const ops = partial.operators
    ? partial.operators.map((op) => createOperator(op))
    : [createOperator({ outputLevel: 99 }), createOperator(), createOperator(), createOperator(), createOperator(), createOperator()];
  return clampPatch({
    name: partial.name ?? "INIT VOICE",
    algorithm: partial.algorithm ?? 1,
    feedback: partial.feedback ?? 0,
    oscSync: partial.oscSync ?? 1,
    pitchEgRates: partial.pitchEgRates ? [...partial.pitchEgRates] as Tuple4 : [99, 99, 99, 99],
    pitchEgLevels: partial.pitchEgLevels ? [...partial.pitchEgLevels] as Tuple4 : [50, 50, 50, 50],
    lfoSpeed: partial.lfoSpeed ?? 35,
    lfoDelay: partial.lfoDelay ?? 0,
    lfoPmd: partial.lfoPmd ?? 0,
    lfoAmd: partial.lfoAmd ?? 0,
    lfoSync: partial.lfoSync ?? 1,
    lfoWave: partial.lfoWave ?? 0,
    pitchModSens: partial.pitchModSens ?? 3,
    transpose: partial.transpose ?? 24,
    operators: ops,
  });
}

export function clampPatch(patch: DX7Patch): DX7Patch {
  if (patch.operators.length !== 6) {
    throw new Error(`DX7Patch requires 6 operators, got ${patch.operators.length}`);
  }
  const cleanChars: string[] = [];
  const src = patch.name || "PATCH";
  for (let i = 0; i < 10; i++) {
    const ch = i < src.length ? src.charCodeAt(i) : 32;
    cleanChars.push(ch >= 32 && ch <= 126 ? String.fromCharCode(ch) : " ");
  }
  return {
    name: cleanChars.join(""),
    algorithm: clampInt(patch.algorithm, 1, 32),
    feedback: clampInt(patch.feedback, 0, 7),
    oscSync: clampInt(patch.oscSync, 0, 1),
    pitchEgRates: [
      clampInt(patch.pitchEgRates[0], 0, 99),
      clampInt(patch.pitchEgRates[1], 0, 99),
      clampInt(patch.pitchEgRates[2], 0, 99),
      clampInt(patch.pitchEgRates[3], 0, 99),
    ],
    pitchEgLevels: [
      clampInt(patch.pitchEgLevels[0], 0, 99),
      clampInt(patch.pitchEgLevels[1], 0, 99),
      clampInt(patch.pitchEgLevels[2], 0, 99),
      clampInt(patch.pitchEgLevels[3], 0, 99),
    ],
    lfoSpeed: clampInt(patch.lfoSpeed, 0, 99),
    lfoDelay: clampInt(patch.lfoDelay, 0, 99),
    lfoPmd: clampInt(patch.lfoPmd, 0, 99),
    lfoAmd: clampInt(patch.lfoAmd, 0, 99),
    lfoSync: clampInt(patch.lfoSync, 0, 1),
    lfoWave: clampInt(patch.lfoWave, 0, 5),
    pitchModSens: clampInt(patch.pitchModSens, 0, 7),
    transpose: clampInt(patch.transpose, 0, 48),
    operators: patch.operators.map(clampOperator),
  };
}

export function clonePatch(patch: DX7Patch): DX7Patch {
  return {
    ...patch,
    pitchEgRates: [...patch.pitchEgRates] as Tuple4,
    pitchEgLevels: [...patch.pitchEgLevels] as Tuple4,
    operators: patch.operators.map((op) => ({
      ...op,
      egRates: [...op.egRates] as Tuple4,
      egLevels: [...op.egLevels] as Tuple4,
    })),
  };
}

export function operatorFreqRatio(op: DX7Operator): number {
  const base = op.freqCoarse === 0 ? 0.5 : op.freqCoarse;
  return base * (1.0 + 0.01 * op.freqFine);
}

export function operatorFixedHz(op: DX7Operator): number {
  return Math.pow(10.0, (op.freqCoarse % 4) + op.freqFine / 100.0);
}

export function coarseFineFromRatio(ratio: number): [number, number] {
  const r = Math.max(0.5, Math.min(31.99, ratio));
  if (r < 1.0) {
    return [0, clampInt((r / 0.5 - 1.0) * 100.0, 0, 99)];
  }
  const coarse = clampInt(Math.floor(r), 1, 31);
  const fine = clampInt((r / coarse - 1.0) * 100.0, 0, 99);
  return [coarse, fine];
}
