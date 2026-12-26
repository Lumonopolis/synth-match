import { dumpVced, DX7Patch } from "synth-match-core";

export interface MidiConnectStatus {
  supported: boolean;
  connected: boolean;
  sysexEnabled: boolean;
  inputCount: number;
  outputCount: number;
  message: string;
}

export interface MidiBeamResult {
  ok: boolean;
  sentCount: number;
  message: string;
}

export class StudioMidi {
  private access: MIDIAccess | null = null;
  private onNoteOn: ((midi: number, velocity: number) => void) | null = null;
  private onNoteOff: ((midi: number) => void) | null = null;
  private onState: ((status: MidiConnectStatus) => void) | null = null;

  isSupported(): boolean {
    return typeof navigator !== "undefined" && typeof navigator.requestMIDIAccess === "function";
  }

  getStatus(): MidiConnectStatus {
    if (!this.isSupported()) {
      return {
        supported: false,
        connected: false,
        sysexEnabled: false,
        inputCount: 0,
        outputCount: 0,
        message: "WebMIDI unavailable",
      };
    }
    if (!this.access) {
      return {
        supported: true,
        connected: false,
        sysexEnabled: false,
        inputCount: 0,
        outputCount: 0,
        message: "MIDI idle",
      };
    }
    const inputCount = this.access.inputs.size;
    const outputCount = this.access.outputs.size;
    return {
      supported: true,
      connected: true,
      sysexEnabled: this.access.sysexEnabled,
      inputCount,
      outputCount,
      message: outputCount > 0
        ? `MIDI ready (${inputCount} in, ${outputCount} out)`
        : inputCount > 0
          ? `MIDI in (${inputCount})`
          : "No MIDI device",
    };
  }

  async connect(
    onNoteOn: (midi: number, velocity: number) => void,
    onNoteOff: (midi: number) => void,
    onState?: (status: MidiConnectStatus) => void
  ): Promise<MidiConnectStatus> {
    this.onNoteOn = onNoteOn;
    this.onNoteOff = onNoteOff;
    this.onState = onState ?? null;

    if (!this.isSupported()) {
      return this.getStatus();
    }
    if (this.access) {
      this.bindInputs();
      return this.getStatus();
    }

    try {
      this.access = await navigator.requestMIDIAccess({ sysex: true });
    } catch {
      try {
        this.access = await navigator.requestMIDIAccess({ sysex: false });
      } catch {
        return {
          supported: true,
          connected: false,
          sysexEnabled: false,
          inputCount: 0,
          outputCount: 0,
          message: "MIDI permission denied",
        };
      }
    }

    if (this.access) {
      this.bindInputs();
      this.access.onstatechange = () => {
        this.bindInputs();
        if (this.onState) this.onState(this.getStatus());
      };
    }
    return this.getStatus();
  }

  private bindInputs(): void {
    if (!this.access) return;
    this.access.inputs.forEach((input) => {
      input.onmidimessage = (ev: MIDIMessageEvent) => {
        const data = ev.data;
        if (!data || data.length < 2) return;
        const status = data[0] & 0xf0;
        const note = data[1];
        const rawVel = data.length >= 3 ? data[2] : 100;
        if (status === 0x90 && rawVel > 0) {
          this.onNoteOn?.(note, Math.max(0.08, rawVel / 127));
        } else if (status === 0x80 || (status === 0x90 && rawVel === 0)) {
          this.onNoteOff?.(note);
        }
      };
    });
  }

  async beamSysex(
    patch: DX7Patch,
    onNoteOn: (midi: number, velocity: number) => void,
    onNoteOff: (midi: number) => void,
    onState?: (status: MidiConnectStatus) => void
  ): Promise<MidiBeamResult> {
    const status = await this.connect(onNoteOn, onNoteOff, onState);
    if (!status.supported) {
      return { ok: false, sentCount: 0, message: "WebMIDI unsupported" };
    }
    if (!status.connected || !this.access) {
      return { ok: false, sentCount: 0, message: status.message };
    }
    if (!status.sysexEnabled) {
      return { ok: false, sentCount: 0, message: "MIDI SysEx blocked" };
    }
    const syx = dumpVced(patch);
    let sent = 0;
    this.access.outputs.forEach((out) => {
      try {
        out.send(syx);
        sent += 1;
      } catch {
        /* ignore port write errors */
      }
    });
    if (sent === 0) {
      return { ok: false, sentCount: 0, message: "MIDI linked · no HW out" };
    }
    return { ok: true, sentCount: sent, message: `Beamed 163B .syx → ${sent} MIDI out` };
  }
}
