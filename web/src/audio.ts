import { DX7Patch, midiToHz, renderPatch } from "synth-match-core";

export interface PhraseNote {
  timeS: number;
  midi: number;
  durS: number;
  velocity: number;
}

const MAX_LIVE_VOICES = 18;

export function buildMusicalPhrase(presetId: string, rootMidi = 60): PhraseNote[] {
  if (presetId === "bass") {
    return [
      { timeS: 0.00, midi: 45, durS: 0.34, velocity: 0.88 },
      { timeS: 0.36, midi: 45, durS: 0.16, velocity: 0.32 },
      { timeS: 0.56, midi: 57, durS: 0.24, velocity: 0.98 },
      { timeS: 0.84, midi: 55, durS: 0.20, velocity: 0.72 },
      { timeS: 1.08, midi: 52, durS: 0.24, velocity: 0.85 },
      { timeS: 1.36, midi: 48, durS: 0.22, velocity: 0.44 },
      { timeS: 1.62, midi: 50, durS: 0.28, velocity: 0.92 },
      { timeS: 1.94, midi: 52, durS: 0.22, velocity: 0.78 },
      { timeS: 2.20, midi: 43, durS: 0.30, velocity: 0.65 },
      { timeS: 2.54, midi: 45, durS: 0.78, velocity: 1.00 },
    ];
  }
  if (presetId === "harp") {
    return [
      // Am9 arpeggio (pp -> mf)
      { timeS: 0.00, midi: 57, durS: 1.15, velocity: 0.55 },
      { timeS: 0.14, midi: 64, durS: 1.05, velocity: 0.62 },
      { timeS: 0.28, midi: 69, durS: 1.00, velocity: 0.70 },
      { timeS: 0.42, midi: 71, durS: 0.95, velocity: 0.76 },
      { timeS: 0.56, midi: 72, durS: 0.95, velocity: 0.82 },
      // Fmaj7 arpeggio
      { timeS: 0.92, midi: 53, durS: 1.10, velocity: 0.60 },
      { timeS: 1.06, midi: 60, durS: 1.00, velocity: 0.68 },
      { timeS: 1.20, midi: 64, durS: 0.95, velocity: 0.76 },
      { timeS: 1.34, midi: 69, durS: 0.95, velocity: 0.86 },
      // Dm9 -> E7 -> Am9 bloom (ff)
      { timeS: 1.72, midi: 50, durS: 0.95, velocity: 0.68 },
      { timeS: 1.86, midi: 57, durS: 0.90, velocity: 0.76 },
      { timeS: 2.00, midi: 64, durS: 0.90, velocity: 0.88 },
      { timeS: 2.14, midi: 65, durS: 0.85, velocity: 0.94 },
      { timeS: 2.48, midi: 57, durS: 1.35, velocity: 0.92 },
      { timeS: 2.55, midi: 64, durS: 1.28, velocity: 0.96 },
      { timeS: 2.62, midi: 69, durS: 1.22, velocity: 1.00 },
      { timeS: 2.69, midi: 72, durS: 1.15, velocity: 1.00 },
    ];
  }
  if (presetId === "epiano") {
    return [
      // Soft Rhodes Cmaj9 (pp)
      { timeS: 0.00, midi: 48, durS: 0.85, velocity: 0.36 },
      { timeS: 0.03, midi: 55, durS: 0.82, velocity: 0.34 },
      { timeS: 0.06, midi: 59, durS: 0.80, velocity: 0.38 },
      { timeS: 0.09, midi: 62, durS: 0.78, velocity: 0.40 },
      { timeS: 0.12, midi: 64, durS: 0.76, velocity: 0.42 },
      // Medium Am9 (mf)
      { timeS: 0.92, midi: 45, durS: 0.82, velocity: 0.64 },
      { timeS: 0.95, midi: 55, durS: 0.80, velocity: 0.66 },
      { timeS: 0.98, midi: 59, durS: 0.78, velocity: 0.68 },
      { timeS: 1.01, midi: 60, durS: 0.76, velocity: 0.70 },
      { timeS: 1.04, midi: 64, durS: 0.74, velocity: 0.72 },
      // Bright Dm9 -> G13 -> Cmaj9 (ff tine bark)
      { timeS: 1.82, midi: 50, durS: 0.68, velocity: 0.88 },
      { timeS: 1.84, midi: 57, durS: 0.66, velocity: 0.90 },
      { timeS: 1.86, midi: 60, durS: 0.64, velocity: 0.92 },
      { timeS: 1.88, midi: 64, durS: 0.62, velocity: 0.95 },
      { timeS: 2.52, midi: 48, durS: 1.25, velocity: 0.98 },
      { timeS: 2.56, midi: 55, durS: 1.20, velocity: 1.00 },
      { timeS: 2.60, midi: 59, durS: 1.15, velocity: 1.00 },
      { timeS: 2.64, midi: 62, durS: 1.10, velocity: 1.00 },
      { timeS: 2.68, midi: 67, durS: 1.05, velocity: 1.00 },
    ];
  }
  if (presetId === "bell") {
    return [
      { timeS: 0.00, midi: 64, durS: 1.05, velocity: 0.55 },
      { timeS: 0.22, midi: 71, durS: 1.00, velocity: 0.68 },
      { timeS: 0.44, midi: 76, durS: 1.05, velocity: 0.80 },
      { timeS: 0.80, midi: 62, durS: 1.00, velocity: 0.62 },
      { timeS: 1.02, midi: 69, durS: 1.00, velocity: 0.75 },
      { timeS: 1.24, midi: 74, durS: 1.05, velocity: 0.88 },
      { timeS: 1.62, midi: 60, durS: 1.15, velocity: 0.78 },
      { timeS: 1.82, midi: 67, durS: 1.10, velocity: 0.86 },
      { timeS: 2.02, midi: 71, durS: 1.10, velocity: 0.94 },
      { timeS: 2.22, midi: 76, durS: 1.35, velocity: 1.00 },
    ];
  }
  if (presetId === "brass") {
    return [
      { timeS: 0.00, midi: 55, durS: 0.65, velocity: 0.52 },
      { timeS: 0.00, midi: 60, durS: 0.65, velocity: 0.55 },
      { timeS: 0.00, midi: 64, durS: 0.65, velocity: 0.58 },
      { timeS: 0.72, midi: 53, durS: 0.58, velocity: 0.76 },
      { timeS: 0.72, midi: 58, durS: 0.58, velocity: 0.78 },
      { timeS: 0.72, midi: 62, durS: 0.58, velocity: 0.80 },
      { timeS: 1.38, midi: 55, durS: 0.48, velocity: 0.90 },
      { timeS: 1.38, midi: 60, durS: 0.48, velocity: 0.92 },
      { timeS: 1.38, midi: 65, durS: 0.48, velocity: 0.95 },
      { timeS: 1.96, midi: 48, durS: 1.30, velocity: 0.96 },
      { timeS: 1.96, midi: 55, durS: 1.30, velocity: 0.98 },
      { timeS: 1.96, midi: 60, durS: 1.30, velocity: 1.00 },
      { timeS: 1.96, midi: 64, durS: 1.30, velocity: 1.00 },
      { timeS: 1.96, midi: 67, durS: 1.30, velocity: 1.00 },
    ];
  }
  if (presetId === "pluck") {
    return [
      { timeS: 0.00, midi: 52, durS: 0.72, velocity: 0.58 },
      { timeS: 0.20, midi: 59, durS: 0.68, velocity: 0.65 },
      { timeS: 0.40, midi: 64, durS: 0.68, velocity: 0.78 },
      { timeS: 0.60, midi: 67, durS: 0.72, velocity: 0.85 },
      { timeS: 0.84, midi: 55, durS: 0.72, velocity: 0.62 },
      { timeS: 1.04, midi: 62, durS: 0.68, velocity: 0.74 },
      { timeS: 1.24, midi: 67, durS: 0.72, velocity: 0.88 },
      { timeS: 1.44, midi: 71, durS: 0.78, velocity: 0.95 },
      { timeS: 1.72, midi: 48, durS: 1.10, velocity: 0.88 },
      { timeS: 1.78, midi: 55, durS: 1.05, velocity: 0.92 },
      { timeS: 1.84, midi: 60, durS: 1.00, velocity: 0.96 },
      { timeS: 1.90, midi: 64, durS: 0.98, velocity: 1.00 },
      { timeS: 1.96, midi: 67, durS: 0.95, velocity: 1.00 },
    ];
  }

  // Smart default phrase centered around detected pitch (works for any uploaded audio)
  const r = Math.max(42, Math.min(68, Math.round(rootMidi)));
  return [
    { timeS: 0.00, midi: r, durS: 0.62, velocity: 0.42 },
    { timeS: 0.34, midi: r + 4, durS: 0.60, velocity: 0.58 },
    { timeS: 0.68, midi: r + 7, durS: 0.62, velocity: 0.74 },
    { timeS: 1.02, midi: r + 12, durS: 0.70, velocity: 0.92 },
    { timeS: 1.46, midi: r - 5, durS: 0.75, velocity: 0.76 },
    { timeS: 1.50, midi: r, durS: 0.72, velocity: 0.82 },
    { timeS: 1.54, midi: r + 7, durS: 0.70, velocity: 0.88 },
    { timeS: 2.18, midi: r, durS: 1.20, velocity: 0.94 },
    { timeS: 2.22, midi: r + 4, durS: 1.16, velocity: 0.98 },
    { timeS: 2.26, midi: r + 7, durS: 1.12, velocity: 1.00 },
    { timeS: 2.30, midi: r + 11, durS: 1.08, velocity: 1.00 },
  ];
}

export function decodePcmWav(arrayBuf: ArrayBuffer): { audio: Float64Array; sampleRate: number } {
  const view = new DataView(arrayBuf);
  if (view.byteLength < 44) throw new Error("Invalid WAV");
  let offset = 12;
  let sr = 16000;
  let channels = 1;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= view.byteLength) {
    const id = String.fromCharCode(
      view.getUint8(offset),
      view.getUint8(offset + 1),
      view.getUint8(offset + 2),
      view.getUint8(offset + 3)
    );
    const size = view.getUint32(offset + 4, true);
    if (id === "fmt " && size >= 16) {
      channels = view.getUint16(offset + 10, true);
      sr = view.getUint32(offset + 12, true);
      bitsPerSample = view.getUint16(offset + 22, true);
    } else if (id === "data") {
      dataOffset = offset + 8;
      dataSize = Math.min(size, view.byteLength - dataOffset);
      break;
    }
    offset += 8 + size + (size & 1);
  }
  if (dataOffset < 0 || bitsPerSample !== 16) throw new Error("Unsupported PCM WAV");
  const frameBytes = 2 * channels;
  const nFrames = Math.floor(dataSize / frameBytes);
  const out = new Float64Array(nFrames);
  for (let i = 0; i < nFrames; i++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) {
      sum += view.getInt16(dataOffset + i * frameBytes + c * 2, true) / 32768.0;
    }
    out[i] = sum / channels;
  }
  return { audio: out, sampleRate: sr };
}

export class StudioAudio {
  private ctx: AudioContext | null = null;
  private masterBus: GainNode | null = null;
  private activeSource: AudioBufferSourceNode | null = null;
  private phraseSource: AudioBufferSourceNode | null = null;
  private phraseTimers: number[] = [];
  private liveVoices: Array<{ src: AudioBufferSourceNode; gain: GainNode }> = [];
  private refPeakCacheKey = "";
  private refPeakCacheVal = 0.88;

  ensureContext(): AudioContext {
    if (!this.ctx) {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AC();
      const comp = this.ctx.createDynamicsCompressor();
      comp.threshold.value = -10;
      comp.knee.value = 12;
      comp.ratio.value = 4;
      comp.attack.value = 0.003;
      comp.release.value = 0.12;
      const master = this.ctx.createGain();
      master.gain.value = 0.82;
      master.connect(comp).connect(this.ctx.destination);
      this.masterBus = master;
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  private getDest(): AudioNode {
    const ctx = this.ensureContext();
    return this.masterBus ?? ctx.destination;
  }

  stopAudition(): void {
    this.activeSource?.stop();
    this.activeSource = null;
  }

  stopPhrase(): void {
    if (this.phraseSource) {
      try { this.phraseSource.stop(); } catch { /* ignore */ }
      this.phraseSource = null;
    }
    for (const id of this.phraseTimers) window.clearTimeout(id);
    this.phraseTimers = [];
  }

  isPhrasePlaying(): boolean {
    return this.phraseSource !== null;
  }

  playBuffer(samples: Float64Array, sampleRate: number): void {
    this.stopPhrase();
    const ctx = this.ensureContext();
    this.stopAudition();
    const buf = ctx.createBuffer(1, samples.length, sampleRate);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < samples.length; i++) ch[i] = samples[i];
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const gain = ctx.createGain();
    gain.gain.value = 0.85;
    src.connect(gain).connect(this.getDest());
    src.start();
    this.activeSource = src;
  }

  private getRefPeak(patch: DX7Patch): number {
    const bp = Math.max(36, Math.min(84, (patch.operators[0]?.kbdBreakPoint ?? 39) + 21));
    const key = `${patch.algorithm}:${patch.feedback}:${bp}:${patch.operators.map((o) => `${o.outputLevel},${o.egLevels[0]},${o.egRates[0]}`).join(";")}`;
    if (key === this.refPeakCacheKey) return this.refPeakCacheVal;
    const refWave = renderPatch(patch, {
      f0Hz: midiToHz(bp),
      durationS: 0.35,
      noteOffS: 0.30,
      sampleRate: 8000,
      velocity: 1.0,
      normalizePeak: false,
    });
    let refPeak = 0.05;
    for (let i = 0; i < refWave.length; i++) {
      const a = Math.abs(refWave[i]);
      if (a > refPeak) refPeak = a;
    }
    this.refPeakCacheKey = key;
    this.refPeakCacheVal = refPeak;
    return refPeak;
  }

  playPatchNote(patch: DX7Patch, midiNote: number, durationS = 1.05, velocity = 1.0): void {
    const ctx = this.ensureContext();
    const sr = Math.min(44100, ctx.sampleRate || 44100);
    const vel = Math.max(0.12, Math.min(1.0, velocity));
    const refPeak = this.getRefPeak(patch);

    const wave = renderPatch(patch, {
      f0Hz: midiToHz(midiNote),
      durationS,
      noteOffS: durationS * 0.72,
      sampleRate: sr,
      velocity: vel,
      normalizePeak: false,
    });
    const normGain = Math.min(2.2, 0.88 / refPeak);
    const fadeN = Math.min(wave.length, Math.round(0.005 * sr));
    for (let i = 0; i < wave.length; i++) {
      let s = wave[i] * normGain;
      if (i >= wave.length - fadeN) s *= 1 - (i - (wave.length - fadeN)) / fadeN;
      wave[i] = Math.tanh(s);
    }

    // Voice stealing if polyphony cap reached
    while (this.liveVoices.length >= MAX_LIVE_VOICES) {
      const oldest = this.liveVoices.shift();
      if (oldest) {
        try {
          oldest.gain.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.006);
          oldest.src.stop(ctx.currentTime + 0.02);
        } catch { /* ignore */ }
      }
    }

    const buf = ctx.createBuffer(1, wave.length, sr);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < wave.length; i++) ch[i] = wave[i];
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const gain = ctx.createGain();
    gain.gain.value = 0.62;
    src.connect(gain).connect(this.getDest());
    const entry = { src, gain };
    this.liveVoices.push(entry);
    src.onended = () => {
      const idx = this.liveVoices.indexOf(entry);
      if (idx >= 0) this.liveVoices.splice(idx, 1);
    };
    src.start();
  }

  playPhrase(
    patch: DX7Patch,
    presetId: string,
    rootMidi: number,
    onNote?: (midi: number, active: boolean, velocity: number) => void,
    onDone?: () => void
  ): void {
    this.stopPhrase();
    this.stopAudition();
    const ctx = this.ensureContext();
    const sr = Math.min(32000, ctx.sampleRate || 32000);
    const notes = buildMusicalPhrase(presetId, rootMidi);
    const totalS = Math.max(...notes.map((n) => n.timeS + n.durS)) + 0.12;
    const totalN = Math.ceil(totalS * sr);
    const mix = new Float64Array(totalN);

    for (const note of notes) {
      const w = renderPatch(patch, {
        f0Hz: midiToHz(note.midi),
        durationS: note.durS,
        noteOffS: note.durS * 0.74,
        sampleRate: sr,
        velocity: note.velocity,
        normalizePeak: false,
      });
      const fadeN = Math.min(w.length, Math.round(0.005 * sr));
      const startIdx = Math.round(note.timeS * sr);
      const endN = Math.min(w.length, totalN - startIdx);
      for (let i = 0; i < endN; i++) {
        let s = w[i];
        if (i >= w.length - fadeN) s *= 1 - (i - (w.length - fadeN)) / fadeN;
        mix[startIdx + i] += s;
      }
    }

    let pk = 1e-8;
    for (let i = 0; i < totalN; i++) {
      const a = Math.abs(mix[i]);
      if (a > pk) pk = a;
    }
    const scale = 0.88 / pk;
    const buf = ctx.createBuffer(1, totalN, sr);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < totalN; i++) ch[i] = Math.tanh(mix[i] * scale * 1.05);

    const src = ctx.createBufferSource();
    src.buffer = buf;
    const gain = ctx.createGain();
    gain.gain.value = 0.9;
    src.connect(gain).connect(this.getDest());
    this.phraseSource = src;

    if (onNote) {
      for (const note of notes) {
        const tOn = window.setTimeout(() => onNote(note.midi, true, note.velocity), Math.round(note.timeS * 1000));
        const tOff = window.setTimeout(
          () => onNote(note.midi, false, note.velocity),
          Math.round((note.timeS + Math.min(note.durS * 0.72, 0.55)) * 1000)
        );
        this.phraseTimers.push(tOn, tOff);
      }
    }

    src.onended = () => {
      if (this.phraseSource === src) {
        this.phraseSource = null;
        for (const id of this.phraseTimers) window.clearTimeout(id);
        this.phraseTimers = [];
        onDone?.();
      }
    };
    src.start();
  }

  async decodeFileTo16k(file: File): Promise<{ audio: Float64Array; sampleRate: number }> {
    const ctx = this.ensureContext();
    const arrayBuf = await file.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
    const targetSr = 16000;
    const offlineLen = Math.max(1, Math.round(decoded.duration * targetSr));
    const offline = new OfflineAudioContext(1, offlineLen, targetSr);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return { audio: Float64Array.from(rendered.getChannelData(0)), sampleRate: targetSr };
  }
}

export function triggerDownload(bytes: Uint8Array, filename: string, mime = "application/octet-stream"): void {
  const blob = new Blob([bytes.buffer as ArrayBuffer], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
