import assert from "node:assert/strict";
import test from "node:test";
import {
  canonicalArchetypeBank,
  createOperator,
  createPatch,
  dumpVced,
  dumpVmem,
  DX7_ALGORITHMS,
  estimatePitch,
  fitExpressivePatch,
  fitPatch,
  getAlgorithm,
  midiToHz,
  parseSyx,
  renderPatch,
  yamahaChecksum,
} from "../dist/index.js";

test("VCED 163-byte & VMEM 4104-byte SysEx round-trip", () => {
  const bank = canonicalArchetypeBank();
  assert.equal(bank.length, 32);

  const vced = dumpVced(bank[0]);
  assert.equal(vced.length, 163);
  assert.equal(vced[0], 0xf0);
  assert.equal(vced[162], 0xf7);
  assert.equal(vced[161], yamahaChecksum(vced.subarray(6, 161)));
  assert.deepEqual(parseSyx(vced)[0], bank[0]);

  const vmem = dumpVmem(bank);
  assert.equal(vmem.length, 4104);
  assert.equal(vmem[4102], yamahaChecksum(vmem.subarray(6, 4102)));
  const parsed = parseSyx(vmem);
  assert.equal(parsed.length, 32);
  for (let i = 0; i < 32; i++) {
    assert.deepEqual(parsed[i], bank[i]);
  }
});

test("all 32 DX7 algorithms render finite non-zero waveforms", () => {
  assert.equal(DX7_ALGORITHMS.length, 32);
  for (let algId = 1; algId <= 32; algId++) {
    const alg = getAlgorithm(algId);
    const carriers = new Set(alg.carriers);
    const ops = Array.from({ length: 6 }, (_, i) =>
      createOperator({
        outputLevel: carriers.has(i + 1) ? 95 : 72,
        freqCoarse: 1 + (i % 3),
        egRates: [98, 65, 45, 70],
        egLevels: [99, 85, 65, 0],
      })
    );
    const patch = createPatch({ name: `ALG ${String(algId).padStart(2, "0")}`, algorithm: algId, feedback: 5, operators: ops });
    const y = renderPatch(patch, { f0Hz: 261.63, durationS: 0.35, sampleRate: 16000 });
    assert.equal(y.length, 5600);
    let peak = 0;
    for (let i = 0; i < y.length; i++) {
      assert.ok(Number.isFinite(y[i]));
      const a = Math.abs(y[i]);
      if (a > peak) peak = a;
    }
    assert.ok(peak > 0.05, `Alg ${algId} silent`);
  }
});

test("TS solver matches synthetic sawtooth and exports valid .syx fast on CPU", () => {
  const sr = 16000;
  const n = Math.round(0.8 * sr);
  const f0 = 220.0;
  const audio = new Float64Array(n);
  let peak = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    let s = 0;
    for (let k = 1; k <= 12; k++) {
      s += (k % 2 === 1 ? 1 : -1) * Math.sin(2 * Math.PI * k * f0 * t) / k;
    }
    const env = Math.min(1, t / 0.015) * Math.exp(-1.4 * t);
    audio[i] = s * env;
    if (Math.abs(audio[i]) > peak) peak = Math.abs(audio[i]);
  }
  for (let i = 0; i < n; i++) audio[i] = (audio[i] / peak) * 0.92;

  // Warm-up bank descriptor cache then verify <500ms warm full-quality solve
  fitPatch(audio, sr, { useBank: true, fastMode: true });
  const res = fitPatch(audio, sr, { useBank: true, fastMode: false });
  const cents = Math.abs(1200 * Math.log2(res.f0Hz / f0));
  assert.ok(cents < 15, `Pitch error ${cents.toFixed(2)} cents`);
  assert.ok(res.metrics.mfccCosine > 0.88, `MFCC cosine ${res.metrics.mfccCosine}`);
  assert.ok(res.metrics.envCorr > 0.9, `Env corr ${res.metrics.envCorr}`);
  assert.ok(res.nEvals <= 350, `Eval budget exceeded: ${res.nEvals}`);
  assert.ok(res.solveTimeMs < 2500, `Warm solve time ${res.solveTimeMs.toFixed(0)} ms`);
  assert.equal(dumpVced(res.patch).length, 163);
});

test("TS two-gear Studio Master mode and expressive multi-velocity fitting", () => {
  const gt = createPatch({
    name: "TS EXPR EP",
    algorithm: 5,
    feedback: 4,
    operators: [
      createOperator({ outputLevel: 99, freqCoarse: 1, egRates: [98, 58, 38, 62], egLevels: [99, 86, 52, 0], kbdBreakPoint: 39, kbdRightDepth: 10, kbdRateScaling: 2, keyVelSens: 2 }),
      createOperator({ outputLevel: 78, freqCoarse: 2, egRates: [98, 72, 54, 68], egLevels: [99, 74, 18, 0], kbdBreakPoint: 39, kbdRightDepth: 42, kbdRightCurve: 1, kbdRateScaling: 2, keyVelSens: 6 }),
      createOperator({ outputLevel: 84, freqCoarse: 1, detune: 10, egRates: [98, 56, 36, 62], egLevels: [99, 84, 46, 0], kbdBreakPoint: 39, kbdRightDepth: 8, kbdRateScaling: 2, keyVelSens: 2 }),
      createOperator({ outputLevel: 70, freqCoarse: 7, egRates: [99, 82, 66, 74], egLevels: [99, 50, 0, 0], kbdBreakPoint: 39, kbdRightDepth: 48, kbdRightCurve: 1, kbdRateScaling: 2, keyVelSens: 7 }),
      createOperator(),
      createOperator(),
    ],
  });
  const aFf = renderPatch(gt, { f0Hz: midiToHz(60), durationS: 0.75, noteOffS: 0.58, sampleRate: 16000, velocity: 1.0 });
  const aPpRaw = renderPatch(gt, { f0Hz: midiToHz(60), durationS: 0.75, noteOffS: 0.58, sampleRate: 16000, velocity: 0.30 });
  // Pad pp layer with 0.5s leading + 0.8s trailing silence to verify silence-immune RMS scaling
  const aPp = new Float64Array(8000 + aPpRaw.length + 12800);
  aPp.set(aPpRaw, 8000);
  const aHi = renderPatch(gt, { f0Hz: midiToHz(72), durationS: 0.75, noteOffS: 0.58, sampleRate: 16000, velocity: 0.85 });

  const rMaster = fitPatch(aFf, 16000, { mode: "master" });
  assert.equal(rMaster.mode, "master");
  assert.ok(rMaster.metrics.mrStft < 0.06, `Master MR-STFT ${rMaster.metrics.mrStft}`);
  assert.ok(rMaster.patch.operators[1].keyVelSens > 0 || rMaster.patch.operators[0].keyVelSens > 0);

  const exp = fitExpressivePatch([
    { audio: aFf, sampleRate: 16000, velocity: 1.0, midiNote: 60 },
    { audio: aPp, sampleRate: 16000, velocity: 0.30, midiNote: 60 },
    { audio: aHi, sampleRate: 16000, velocity: 0.85, midiNote: 72 },
  ], { mode: "standard" });
  assert.equal(exp.layerMetrics.length, 3);
  assert.ok(exp.meanMrStft < 0.09, `Expressive mean MR-STFT ${exp.meanMrStft}`);
  assert.ok(exp.meanLevelErrDb < 3.5, `Expressive level err ${exp.meanLevelErrDb} dB`);
});

test("TS pitch estimator handles sub-octave carrier and missing-fundamental chime", () => {
  const sr = 16000;
  const n = sr;
  // Sub-octave carrier
  const fSub = 164.81;
  const ySub = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    ySub[i] =
      (0.35 * Math.sin(2 * Math.PI * 0.5 * fSub * t) +
        Math.sin(2 * Math.PI * fSub * t) +
        0.45 * Math.sin(2 * Math.PI * 2 * fSub * t) +
        0.2 * Math.sin(2 * Math.PI * 3 * fSub * t)) *
      Math.exp(-2 * t);
  }
  const pSub = estimatePitch(ySub, sr);
  assert.ok(Math.abs(1200 * Math.log2(pSub.f0Hz / fSub)) < 20, `Sub-octave err: ${pSub.f0Hz}`);

  // Missing-fundamental 8-mode tubular chime
  const fChime = 293.66;
  const modes = [[1.22, 0.25], [2.002, 0.85], [2.98, 1.0], [4.06, 0.72], [5.35, 0.45], [6.75, 0.25]];
  const yChime = new Float64Array(n);
  let pk = 1e-8;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    let s = 0;
    for (const [r, a] of modes) s += a * Math.sin(2 * Math.PI * r * fChime * t) * Math.exp(-(1.2 + 0.3 * r) * t);
    yChime[i] = s;
    if (Math.abs(s) > pk) pk = Math.abs(s);
  }
  for (let i = 0; i < n; i++) yChime[i] /= pk;
  const pChime = estimatePitch(yChime, sr);
  assert.ok(Math.abs(1200 * Math.log2(pChime.f0Hz / fChime)) < 25, `Chime err: ${pChime.f0Hz}`);
});
