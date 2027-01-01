import { FastEvalTarget, FullLossTarget } from "./features.js";
import { DX7Patch } from "./patch.js";
import { FASTCORE_WASM_B64 } from "./fastcore_wasm_bytes.js";

interface FastcoreWasmExports {
  memory: WebAssembly.Memory;
  wasm_init_static(): void;
  wasm_heap_mark(): number;
  wasm_heap_restore(mark: number): void;
  wasm_alloc(sz: number): number;
  dx7_engine_create(f0Hz: number, nSamples: number, noteOffSample: number, sampleRate: number, velocity: number): number;
  dx7_engine_render_into(eng: number, patchPtr: number, normalizePeak: number, outPtr: number): void;
  dx7_engine_mix_ptr(eng: number): number;
  dx7_engine_eval_fast_c(
    eng: number,
    patchPtr: number,
    n: number,
    hop: number,
    nFrames: number,
    nMels: number,
    targetRms: number,
    melFloor: number,
    binHz: number,
    invCentScale: number,
    stftPtr: number,
    melLinPtr: number,
    melLogPtr: number,
    melStartsPtr: number,
    melEndsPtr: number,
    melOffsetsPtr: number,
    melWeightsPtr: number,
    rmsEnvPtr: number,
    rmsEnvCPtr: number,
    rmsEnvNorm: number,
    nEnvFrames: number,
    centPtr: number,
    scratchYPtr: number,
    scratchEnvPtr: number
  ): number;
  dx7_engine_eval_full_c(
    eng: number,
    patchPtr: number,
    n: number,
    nShortFrames: number,
    nLongFrames: number,
    nMels: number,
    targetRms: number,
    pFloor: number,
    binHzLong: number,
    invCentScale: number,
    stftShortPtr: number,
    stftLongPtr: number,
    tMelLinPtr: number,
    tMelPPtr: number,
    melStartsPtr: number,
    melEndsPtr: number,
    melOffsetsPtr: number,
    melWeightsPtr: number,
    rmsEnvPtr: number,
    nEnvFrames: number,
    centPtr: number,
    scratchYPtr: number,
    scratchEnvPtr: number
  ): number;
}

function decodeBase64(b64: string): Uint8Array {
  const g = globalThis as unknown as { Buffer?: { from(s: string, enc: string): Uint8Array } };
  if (typeof g.Buffer !== "undefined") {
    const buf = g.Buffer.from(b64, "base64");
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export class WasmFastcore {
  readonly exp: FastcoreWasmExports;
  private readonly patchPtr: number;
  private cachedBuf: ArrayBuffer;
  private f64View: Float64Array;
  private i32View: Int32Array;

  constructor(exp: FastcoreWasmExports) {
    this.exp = exp;
    exp.wasm_init_static();
    this.patchPtr = exp.wasm_alloc(131 * 4);
    this.cachedBuf = exp.memory.buffer;
    this.f64View = new Float64Array(this.cachedBuf);
    this.i32View = new Int32Array(this.cachedBuf);
  }

  private refresh(): void {
    const buf = this.exp.memory.buffer;
    if (buf !== this.cachedBuf) {
      this.cachedBuf = buf;
      this.f64View = new Float64Array(buf);
      this.i32View = new Int32Array(buf);
    }
  }

  mark(): number {
    return this.exp.wasm_heap_mark();
  }

  restore(mark: number): void {
    this.exp.wasm_heap_restore(mark);
  }

  allocF64(arr: Float64Array): number {
    const ptr = this.exp.wasm_alloc(arr.length * 8);
    this.refresh();
    this.f64View.set(arr, ptr >>> 3);
    return ptr;
  }

  allocF64Empty(len: number): number {
    return this.exp.wasm_alloc(len * 8);
  }

  allocI32(arr: Int32Array): number {
    const ptr = this.exp.wasm_alloc(arr.length * 4);
    this.refresh();
    this.i32View.set(arr, ptr >>> 2);
    return ptr;
  }

  packPatch(patch: DX7Patch): number {
    this.refresh();
    const buf = this.i32View;
    const base = this.patchPtr >>> 2;
    buf[base] = patch.algorithm;
    buf[base + 1] = patch.feedback;
    buf[base + 2] = patch.transpose;
    const pr = patch.pitchEgRates;
    const pl = patch.pitchEgLevels;
    buf[base + 3] = pr[0]; buf[base + 4] = pr[1]; buf[base + 5] = pr[2]; buf[base + 6] = pr[3];
    buf[base + 7] = pl[0]; buf[base + 8] = pl[1]; buf[base + 9] = pl[2]; buf[base + 10] = pl[3];
    let off = base + 11;
    for (let i = 0; i < 6; i++) {
      const op = patch.operators[i];
      const er = op.egRates;
      const el = op.egLevels;
      buf[off] = er[0]; buf[off + 1] = er[1]; buf[off + 2] = er[2]; buf[off + 3] = er[3];
      buf[off + 4] = el[0]; buf[off + 5] = el[1]; buf[off + 6] = el[2]; buf[off + 7] = el[3];
      buf[off + 8] = op.outputLevel;
      buf[off + 9] = op.oscMode;
      buf[off + 10] = op.freqCoarse;
      buf[off + 11] = op.freqFine;
      buf[off + 12] = op.detune;
      buf[off + 13] = op.keyVelSens;
      buf[off + 14] = op.kbdRateScaling;
      buf[off + 15] = op.kbdBreakPoint;
      buf[off + 16] = op.kbdLeftDepth;
      buf[off + 17] = op.kbdRightDepth;
      buf[off + 18] = op.kbdLeftCurve;
      buf[off + 19] = op.kbdRightCurve;
      off += 20;
    }
    return this.patchPtr;
  }

  readMixCopy(engPtr: number, nSamples: number): Float64Array {
    const mixPtr = this.exp.dx7_engine_mix_ptr(engPtr);
    this.refresh();
    const off = mixPtr >>> 3;
    return this.f64View.slice(off, off + nSamples);
  }

  readMixRms(engPtr: number, nSamples: number): number {
    const mixPtr = this.exp.dx7_engine_mix_ptr(engPtr);
    this.refresh();
    const off = mixPtr >>> 3;
    const view = this.f64View;
    let sq = 1e-12;
    for (let i = 0; i < nSamples; i++) {
      const v = view[off + i];
      sq += v * v;
    }
    return Math.sqrt(sq / Math.max(1, nSamples));
  }

  packSparseMel(bands: { start: number; end: number; weights: Float64Array }[]): {
    startsPtr: number;
    endsPtr: number;
    offsetsPtr: number;
    weightsPtr: number;
  } {
    const m = bands.length;
    const starts = new Int32Array(m);
    const ends = new Int32Array(m);
    const offsets = new Int32Array(m);
    let totalW = 0;
    for (let i = 0; i < m; i++) {
      starts[i] = bands[i].start;
      ends[i] = bands[i].end;
      offsets[i] = totalW;
      totalW += bands[i].weights.length;
    }
    const weights = new Float64Array(Math.max(1, totalW));
    let pos = 0;
    for (let i = 0; i < m; i++) {
      weights.set(bands[i].weights, pos);
      pos += bands[i].weights.length;
    }
    return {
      startsPtr: this.allocI32(starts),
      endsPtr: this.allocI32(ends),
      offsetsPtr: this.allocI32(offsets),
      weightsPtr: this.allocF64(weights),
    };
  }
}

export class WasmFastRunner {
  private readonly core: WasmFastcore;
  private readonly engPtr: number;
  private readonly n: number;
  private readonly nFrames: number;
  private readonly nMels: number;
  private readonly targetRms: number;
  private readonly melFloor: number;
  private readonly binHz: number;
  private readonly invCentScale: number;
  private readonly stftPtr: number;
  private readonly melLinPtr: number;
  private readonly melLogPtr: number;
  private readonly melStartsPtr: number;
  private readonly melEndsPtr: number;
  private readonly melOffsetsPtr: number;
  private readonly melWeightsPtr: number;
  private readonly rmsEnvPtr: number;
  private readonly rmsEnvCPtr: number;
  private readonly rmsEnvNorm: number;
  private readonly nEnvFrames: number;
  private readonly centPtr: number;
  private readonly scratchYPtr: number;
  private readonly scratchEnvPtr: number;

  constructor(core: WasmFastcore, fast: FastEvalTarget, velocity = 1.0) {
    this.core = core;
    const nSamples = Math.max(64, Math.round(fast.durationS * fast.sampleRate));
    const noteOffSample = Math.max(1, Math.min(nSamples, Math.round(fast.noteOffS * fast.sampleRate)));
    this.engPtr = core.exp.dx7_engine_create(fast.f0Hz, nSamples, noteOffSample, fast.sampleRate, velocity);
    this.n = fast.nSamples;
    this.nFrames = fast.nFrames;
    this.nMels = fast.nMels;
    this.targetRms = fast.targetRms;
    this.melFloor = fast.melFloor;
    this.binHz = fast.binHz;
    this.invCentScale = fast.invCentScale;
    this.stftPtr = core.allocF64(fast.stftMagLog);
    this.melLinPtr = core.allocF64(fast.melLin);
    this.melLogPtr = core.allocF64(fast.melLog);
    const mel = core.packSparseMel(fast.melBands);
    this.melStartsPtr = mel.startsPtr;
    this.melEndsPtr = mel.endsPtr;
    this.melOffsetsPtr = mel.offsetsPtr;
    this.melWeightsPtr = mel.weightsPtr;
    this.rmsEnvPtr = core.allocF64(fast.rmsEnv);
    this.rmsEnvCPtr = core.allocF64(fast.rmsEnvCentered);
    this.rmsEnvNorm = fast.rmsEnvNorm;
    this.nEnvFrames = fast.rmsEnv.length;
    this.centPtr = core.allocF64(fast.centroidEnv);
    this.scratchYPtr = core.allocF64Empty(Math.max(fast.nSamples, 512));
    this.scratchEnvPtr = core.allocF64Empty(fast.rmsEnv.length);
  }

  evalFast(patch: DX7Patch): number {
    const pPtr = this.core.packPatch(patch);
    return this.core.exp.dx7_engine_eval_fast_c(
      this.engPtr, pPtr, this.n, 192, this.nFrames, this.nMels,
      this.targetRms, this.melFloor, this.binHz, this.invCentScale,
      this.stftPtr, this.melLinPtr, this.melLogPtr,
      this.melStartsPtr, this.melEndsPtr, this.melOffsetsPtr, this.melWeightsPtr,
      this.rmsEnvPtr, this.rmsEnvCPtr, this.rmsEnvNorm, this.nEnvFrames,
      this.centPtr, this.scratchYPtr, this.scratchEnvPtr
    );
  }
}

export class WasmFullRunner {
  private readonly core: WasmFastcore;
  private readonly engPtr: number;
  private readonly nSamples: number;
  private readonly n: number;
  private readonly nShortFrames: number;
  private readonly nLongFrames: number;
  private readonly nMels: number;
  private readonly targetRms: number;
  private readonly pFloor: number;
  private readonly binHzLong: number;
  private readonly invCentScale: number;
  private readonly stftShortPtr: number;
  private readonly stftLongPtr: number;
  private readonly tMelLinPtr: number;
  private readonly tMelPPtr: number;
  private readonly melStartsPtr: number;
  private readonly melEndsPtr: number;
  private readonly melOffsetsPtr: number;
  private readonly melWeightsPtr: number;
  private readonly rmsEnvPtr: number;
  private readonly nEnvFrames: number;
  private readonly centPtr: number;
  private readonly scratchYPtr: number;
  private readonly scratchEnvPtr: number;

  constructor(
    core: WasmFastcore,
    flt: FullLossTarget,
    f0Hz: number,
    durationS: number,
    noteOffS: number,
    sampleRate: number,
    velocity = 1.0
  ) {
    this.core = core;
    const nSamples = Math.max(64, Math.round(durationS * sampleRate));
    const noteOffSample = Math.max(1, Math.min(nSamples, Math.round(noteOffS * sampleRate)));
    this.nSamples = nSamples;
    this.engPtr = core.exp.dx7_engine_create(f0Hz, nSamples, noteOffSample, sampleRate, velocity);
    this.n = flt.nSamples;
    this.nShortFrames = flt.nShortFrames;
    this.nLongFrames = flt.nLongFrames;
    this.nMels = flt.nMels;
    this.targetRms = flt.targetRms;
    this.pFloor = flt.pFloor;
    this.binHzLong = flt.binHzLong;
    this.invCentScale = flt.invCentScale;
    this.stftShortPtr = core.allocF64(flt.stftShortShift);
    this.stftLongPtr = core.allocF64(flt.stftLongShift);
    this.tMelLinPtr = core.allocF64(flt.tMelLinShift);
    this.tMelPPtr = core.allocF64(flt.tMelPLog);
    const mel = core.packSparseMel(flt.melBands);
    this.melStartsPtr = mel.startsPtr;
    this.melEndsPtr = mel.endsPtr;
    this.melOffsetsPtr = mel.offsetsPtr;
    this.melWeightsPtr = mel.weightsPtr;
    this.rmsEnvPtr = core.allocF64(flt.rmsEnv);
    this.nEnvFrames = flt.rmsEnv.length;
    this.centPtr = core.allocF64(flt.centroidEnv);
    this.scratchYPtr = core.allocF64Empty(Math.max(flt.nSamples, 1024));
    this.scratchEnvPtr = core.allocF64Empty(flt.rmsEnv.length);
  }

  evalFullLoss(patch: DX7Patch): number {
    const pPtr = this.core.packPatch(patch);
    return this.core.exp.dx7_engine_eval_full_c(
      this.engPtr, pPtr, this.n, this.nShortFrames, this.nLongFrames, this.nMels,
      this.targetRms, this.pFloor, this.binHzLong, this.invCentScale,
      this.stftShortPtr, this.stftLongPtr, this.tMelLinPtr, this.tMelPPtr,
      this.melStartsPtr, this.melEndsPtr, this.melOffsetsPtr, this.melWeightsPtr,
      this.rmsEnvPtr, this.nEnvFrames, this.centPtr, this.scratchYPtr, this.scratchEnvPtr
    );
  }

  evalFullLossWithRms(patch: DX7Patch): { loss: number; rms: number } {
    const loss = this.evalFullLoss(patch);
    const rms = this.core.readMixRms(this.engPtr, this.nSamples);
    return { loss, rms };
  }

  renderRms(patch: DX7Patch): number {
    const pPtr = this.core.packPatch(patch);
    this.core.exp.dx7_engine_render_into(this.engPtr, pPtr, 0, 0);
    return this.core.readMixRms(this.engPtr, this.nSamples);
  }

  renderCopy(patch: DX7Patch, normalizePeak: boolean): Float64Array {
    const pPtr = this.core.packPatch(patch);
    this.core.exp.dx7_engine_render_into(this.engPtr, pPtr, normalizePeak ? 1 : 0, 0);
    return this.core.readMixCopy(this.engPtr, this.nSamples);
  }
}

let cachedCore: WasmFastcore | null = null;
let triedSync = false;
let asyncStarted = false;

export function getWasmFastcore(): WasmFastcore | null {
  if (cachedCore) return cachedCore;
  if (!triedSync) {
    triedSync = true;
    try {
      const bytes = decodeBase64(FASTCORE_WASM_B64);
      const ab = new ArrayBuffer(bytes.byteLength);
      new Uint8Array(ab).set(bytes);
      const mod = new WebAssembly.Module(ab);
      const inst = new WebAssembly.Instance(mod);
      cachedCore = new WasmFastcore(inst.exports as unknown as FastcoreWasmExports);
      return cachedCore;
    } catch {
      // Browser main thread may restrict sync WebAssembly.Module > 4 KiB; kick off async warmup and fall back to TS
      if (!asyncStarted && typeof WebAssembly !== "undefined" && typeof WebAssembly.instantiate === "function") {
        asyncStarted = true;
        try {
          const bytes = decodeBase64(FASTCORE_WASM_B64);
          const ab = new ArrayBuffer(bytes.byteLength);
          new Uint8Array(ab).set(bytes);
          void WebAssembly.instantiate(ab).then((res) => {
            if (!cachedCore) cachedCore = new WasmFastcore(res.instance.exports as unknown as FastcoreWasmExports);
          }).catch(() => {});
        } catch {
          // ignore
        }
      }
      return null;
    }
  }
  return cachedCore;
}
