import {
  analyzeTarget,
  computeAudioMetrics,
  createPatch,
  dumpVced,
  dumpVmem,
  DX7Patch,
  FitResult,
  hzToMidi,
  operatorFreqRatio,
  parseSyx,
  renderPatch,
  SolveMode,
  TargetAnalysis,
} from "synth-match-core";
import { decodePcmWav, StudioAudio, triggerDownload } from "./audio";
import { StudioMidi } from "./midi";
import { buildBuiltinSamples } from "./samples";
import { display, drag, miniAlgorithm, playhead, renderAlgorithmSvg, reveal, scopes } from "./visuals";
import { $, key, phone, repeat, slider } from "./controls";

const capture = new URLSearchParams(location.search).has("headless");
const audio = new StudioAudio();
const midi = new StudioMidi();
const presets = buildBuiltinSamples();
const graph = $("#alg-graph");
const sheet = $<HTMLDialogElement>("#alg-sheet");
const inputs = $("#inputs"),
  solve = $("#solve"),
  exportsRow = $("#exports");
const load = key(inputs, "btn-upload", "LOAD", "Load audio file", "load");
const mic = key(inputs, "btn-mic", "MIC", "Record microphone for 1.2 seconds", "mic", "cream", true);
const match = key(solve, "btn-match", "MATCH", "Match DX7 patch", "", "rose", true);
const master = key(solve, "btn-master", "MASTER", "Studio Master deep solve", "", "mauve", true);
const single = key(exportsRow, "btn-syx", ".SYX", "Download DX7 single voice .syx", "save");
const bank = key(exportsRow, "btn-bank", "BANK 32", "Download Dexed 32-voice bank", "bank");
const beam = key(exportsRow, "btn-midi", "MIDI", "Connect MIDI and send patch", "midi", "cream", true);
const src = key($(".keys"), "btn-play-target", "SOURCE", "Play source note", "play");
const dx7 = key($(".keys"), "btn-play-match", "DX7", "Play matched DX7 note", "play");
const octaveDown = key($(".kleft"), "oct-down", "OCT −", "Octave down", "minus");
const octaveUp = key($(".kleft"), "oct-up", "OCT +", "Octave up", "plus");
const phrase = key($(".kleft"), "btn-play-phrase", "PHRASE", "Play polyphonic phrase", "play");
const up = key($(".pm"), "step-up", "+1", "Increase by one", "plus");
const down = key($(".pm"), "step-down", "−1", "Decrease by one", "minus");

type Target = { id: string; label: string; audio: Float64Array; sampleRate: number };
type Voice = Pick<
  FitResult,
  "patch" | "f0Hz" | "durationS" | "noteOffS" | "sampleRate" | "metrics" | "renderedAudio" | "solveTimeMs" | "mode"
>;
let target: Target = { ...presets[0], audio: presets[0].audio! };
let fit: Voice | null = null;
let analysis: TargetAnalysis | undefined;
let selectedOp = 1,
  velocity = 110,
  octave = 3;
let solving = false,
  generation = 0,
  loadSequence = 0;
let editLine = "",
  notification = "",
  noteLine = "";
let messageTimer = 0,
  noteTimer = 0,
  wipeFrame = 0,
  auditionFrame = 0;
const pad = (n: number) => String(n).padStart(2, "0");
const noteName = (n: number) => "C C# D D# E F F# G G# A A# B".split(" ")[n % 12] + (Math.floor(n / 12) - 1);
const bar = (value: number, length: number) => {
  const dots = Math.round(Math.max(0, Math.min(1, value)) * length * 5);
  return "█".repeat(Math.floor(dots / 5)) + " ▏▍▌▊"[dots % 5];
};
const active = (b: HTMLButtonElement, lit: boolean) => {
  b.classList.toggle("active", lit);
  b.setAttribute("aria-pressed", String(lit));
};
function refresh() {
  if (!fit) {
    display(target.label.toUpperCase(), notification || "LOAD A NOTE", null);
    return;
  }
  const { patch, f0Hz, mode, solveTimeMs, metrics } = fit;
  const top =
    patch.name.trim().padEnd(12) +
    (mode === "master" ? "MASTER" : "MATCH ") +
    " " +
    (Math.round(metrics.matchScore) + "%").padStart(4);
  const timeText =
    solveTimeMs < 1000 ? Math.round(solveTimeMs) + "ms" : (solveTimeMs / 1000).toFixed(1) + "s";
  const bottom =
    noteName(Math.round(hzToMidi(f0Hz))).padEnd(4) +
    f0Hz.toFixed(1) +
    "Hz  FB" +
    patch.feedback +
    "  " +
    timeText;
  display(top, notification || noteLine || editLine || bottom, patch.algorithm);
}
function message(text: string) {
  clearTimeout(messageTimer);
  notification = text;
  refresh();
  if (text) messageTimer = window.setTimeout(() => message(""), 2000);
}

const params = {
  coarse: ["RATIO", "RATIO", 31, "frequency ratio"],
  fine: ["FINE", "FINE", 99, "fine tuning"],
  ol: ["OUT LVL", "OUT LVL", 99, "output level"],
  kvs: ["VEL", "VEL SNS", 7, "velocity sensitivity"],
  kls: ["KLS", "KBD SCL", 99, "keyboard scaling"],
  r1: ["ATK", "ATTACK", 99, "attack rate"],
  r2: ["DEC", "DECAY", 99, "decay rate"],
  l3: ["SUS", "SUSTAIN", 99, "sustain level"],
  alg: ["ALG", "ALGORITHM", 32, "algorithm"],
  fb: ["FB", "FEEDBACK", 7, "feedback"],
} as const;
type Param = keyof typeof params;
let parameter: Param = "ol";
function binding(patch: DX7Patch) {
  const op = patch.operators[selectedOp - 1];
  switch (parameter) {
    case "coarse":
      return [op.freqCoarse, (n: number) => (op.freqCoarse = n)] as const;
    case "fine":
      return [op.freqFine, (n: number) => (op.freqFine = n)] as const;
    case "ol":
      return [op.outputLevel, (n: number) => (op.outputLevel = n)] as const;
    case "kvs":
      return [op.keyVelSens, (n: number) => (op.keyVelSens = n)] as const;
    case "kls":
      return [op.kbdRightDepth, (n: number) => (op.kbdRightDepth = n)] as const;
    case "r1":
      return [op.egRates[0], (n: number) => (op.egRates[0] = n)] as const;
    case "r2":
      return [op.egRates[1], (n: number) => (op.egRates[1] = n)] as const;
    case "l3":
      return [op.egLevels[2], (n: number) => (op.egLevels[2] = n)] as const;
    case "alg":
      return [patch.algorithm, (n: number) => (patch.algorithm = n)] as const;
    case "fb":
      return [patch.feedback, (n: number) => (patch.feedback = n)] as const;
  }
}
const fader = slider($("#fader"), setValue);
const wheel = slider($("#play-vel"), (n) => setVelocity(n, true));
function setVelocity(n: number, edit = false) {
  velocity = n;
  wheel(20, 127, n, "Keyboard velocity " + n);
  if (edit) {
    editLine = "KEY VEL " + String(n).padStart(3) + " " + bar(n / 127, 12);
    noteLine = "";
    message("");
  }
}
let routing = createPatch({ algorithm: 1 });
function chart(animate = false) {
  if (fit) routing = fit.patch;
  graph.inert = !fit;
  renderAlgorithmSvg(
    graph,
    routing,
    fit ? selectedOp : 0,
    (n) => select(n, parameter === "alg" || parameter === "fb" ? "ol" : parameter),
    animate
  );
}
function editor(edit: boolean) {
  if (!fit) return;
  const [n] = binding(fit.patch);
  const [, label, max, description] = params[parameter];
  const lo = parameter === "alg" ? 1 : 0;
  const op = parameter === "alg" || parameter === "fb" ? "" : "OP" + selectedOp + " ";
  const value =
    parameter === "coarse"
      ? operatorFreqRatio(fit.patch.operators[selectedOp - 1]).toFixed(2)
      : parameter === "alg"
        ? pad(n)
        : String(n);
  fader(lo, max, n, op + description + " " + value);
  for (const button of paramKeys) active(button, button.dataset.param === parameter);
  if (edit) {
    const line = op + label + " " + value + " ";
    editLine = line + bar((n - lo) / (max - lo), 24 - line.length);
    noteLine = "";
    message("");
  } else refresh();
}
function select(op: number, p: Param) {
  if (!fit) return;
  selectedOp = op;
  parameter = p;
  chart();
  editor(true);
}
function setValue(n: number) {
  if (!fit) return;
  const [old, write] = binding(fit.patch);
  n = Math.max(parameter === "alg" ? 1 : 0, Math.min(params[parameter][2], n));
  if (old === n) return;
  write(n);
  const { patch, f0Hz, durationS, noteOffS, sampleRate } = fit;
  fit.renderedAudio = renderPatch(patch, { f0Hz, durationS, noteOffS, sampleRate, normalizePeak: true });
  analysis ??= analyzeTarget(target.audio, target.sampleRate);
  fit.metrics = computeAudioMetrics(analysis, fit.renderedAudio);
  scopes(target.audio, target.sampleRate, fit.renderedAudio, sampleRate);
  const anchor = phone.matches && parameter === "alg" ? $("#fader") : null;
  const top = anchor?.getBoundingClientRect().top;
  chart();
  if (anchor && top !== undefined) window.scrollBy(0, anchor.getBoundingClientRect().top - top);
  editor(true);
}
function positionSheet() {
  if (!sheet.open) return;
  const chart = graph.getBoundingClientRect();
  sheet.style.width = chart.width + "px";
  sheet.style.left = chart.left + "px";
  const centered = chart.top + (chart.height - sheet.offsetHeight) / 2;
  sheet.style.top = Math.max(72, Math.min(centered, innerHeight - sheet.offsetHeight - 8)) + "px";
}
window.addEventListener("resize", positionSheet);
window.addEventListener("scroll", positionSheet);
function showSheet() {
  sheet.replaceChildren();
  for (let id = 1; id <= 32; id++) {
    const b = document.createElement("button");
    b.dataset.alg = String(id);
    b.setAttribute("aria-label", "Algorithm " + id);
    b.setAttribute("aria-pressed", String(id === fit?.patch.algorithm));
    b.innerHTML = miniAlgorithm(id) + pad(id);
    b.onclick = () => {
      sheet.close();
      setValue(id);
    };
    sheet.append(b);
  }
  if (phone.matches) graph.scrollIntoView({ block: "center", behavior: "instant" });
  sheet.showModal();
  positionSheet();
  $<HTMLButtonElement>("#alg-sheet [aria-pressed=true]").focus();
}
sheet.onclick = (e) => {
  if (e.target === sheet) sheet.close();
};
const paramKeys: HTMLButtonElement[] = [];
for (const groups of [
  [
    ["coarse", "fine"],
    ["ol", "kvs", "kls"],
  ],
  [
    ["r1", "r2", "l3"],
    ["alg", "fb"],
  ],
] as const) {
  const row = document.createElement("div");
  row.className = "prow";
  for (const names of groups) {
    const group = document.createElement("div");
    group.className = "group";
    for (const p of names) {
      const b = key(
        group,
        "param-" + p,
        params[p][0],
        p === "alg" ? "Algorithm · press again for chart" : params[p][3],
        "",
        "green",
        true
      );
      b.dataset.param = p;
      b.onclick = () => (p === "alg" && parameter === "alg" ? showSheet() : select(selectedOp, p));
      paramKeys.push(b);
    }
    row.append(group);
  }
  $(".pgrid").append(row);
}
repeat(up, () => {
  if (fit) setValue(binding(fit.patch)[0] + 1);
});
repeat(down, () => {
  if (fit) setValue(binding(fit.patch)[0] - 1);
});

const keys = new Map<number, HTMLButtonElement>();
const shortcuts = "zsxdcvgbhnjmq2w3er5t6y7ui";
function keyboard() {
  const piano = $("#piano");
  piano.replaceChildren();
  keys.clear();
  let whites = 0;
  const start = phone.matches ? octave * 12 + 12 : 36;
  for (let n = start; n <= (phone.matches ? start + 11 : 72); n++) {
    const b = document.createElement("button");
    const black = noteName(n).includes("#");
    b.className = black ? "key-black" : "key-white";
    if (black) b.style.left = (100 * whites) / (phone.matches ? 7 : 22) + "%";
    else whites++;
    b.dataset.midi = String(n);
    b.setAttribute("aria-label", noteName(n));
    if (n % 12 === 0) b.textContent = noteName(n);
    b.onpointerdown = (e) => {
      if (!e.button) strike(n);
    };
    b.onclick = (e) => {
      if (!e.detail) strike(n);
    };
    piano.append(b);
    keys.set(n, b);
  }
  octaveDown.disabled = octave === 2;
  octaveUp.disabled = octave === 4;
  src.previousElementSibling!.textContent = phone.matches ? "SRC" : "SOURCE";
  setVelocity(velocity);
}
octaveDown.onclick = () => {
  octave--;
  keyboard();
};
octaveUp.onclick = () => {
  octave++;
  keyboard();
};
phone.onchange = () => {
  keyboard();
  editor(false);
  chart();
};
function light(n: number, on: boolean, v = velocity) {
  const k = keys.get(n);
  if (k) {
    k.classList.toggle("active", on);
    k.style.setProperty("--v", String(v / 127));
  }
  if (on && !capture && fit) {
    noteLine = noteName(n).padEnd(4) + "VEL " + String(v).padStart(3) + " " + bar(v / 127, 12);
    clearTimeout(noteTimer);
    noteTimer = window.setTimeout(() => {
      noteLine = "";
      refresh();
    }, 650);
    refresh();
  }
}
function strike(n: number, held = false) {
  if (!fit) return;
  light(n, true);
  audio.playPatchNote(fit.patch, n, 1.05, velocity / 127);
  if (!held) window.setTimeout(() => light(n, false), 180);
}
window.addEventListener("keydown", (e) => {
  if (e.repeat || e.altKey || e.ctrlKey || e.metaKey || sheet.open) return;
  const i = shortcuts.indexOf(e.key.toLowerCase());
  if (i >= 0) strike(48 + i, true);
});
window.addEventListener("keyup", (e) => {
  const i = shortcuts.indexOf(e.key.toLowerCase());
  if (i >= 0) light(48 + i, false);
});
function phraseState(on: boolean) {
  phrase.classList.toggle("playing", on);
  phrase.setAttribute("aria-label", on ? "Stop phrase" : "Play polyphonic phrase");
  if (!on) keys.forEach((k) => k.classList.remove("active"));
}
function stop() {
  audio.stopAudition();
  audio.stopPhrase();
  phraseState(false);
  cancelAnimationFrame(auditionFrame);
  src.classList.remove("active-play");
  dx7.classList.remove("active-play");
  playhead("none", 0);
}
function audition(which: "target" | "match") {
  const clip = which === "target" ? target.audio : fit?.renderedAudio;
  if (!clip) return;
  stop();
  const rate = which === "target" ? target.sampleRate : fit!.sampleRate;
  audio.playBuffer(clip, rate);
  const b = which === "target" ? src : dx7;
  b.classList.add("active-play");
  const start = performance.now();
  function tick(now: number) {
    const t = ((now - start) * rate) / (clip!.length * 1000);
    if (t >= 1) {
      b.classList.remove("active-play");
      playhead("none", 0);
      return;
    }
    playhead(which, t);
    auditionFrame = requestAnimationFrame(tick);
  }
  auditionFrame = requestAnimationFrame(tick);
}
src.onclick = () => audition("target");
dx7.onclick = () => audition("match");
phrase.onclick = () => {
  const playing = audio.isPhrasePlaying();
  stop();
  if (!fit || playing) return;
  phraseState(true);
  audio.playPhrase(
    fit.patch,
    target.id,
    Math.round(hzToMidi(fit.f0Hz)),
    (n, on, v) => light(n, on, Math.round(v * 127)),
    () => phraseState(false)
  );
};
beam.onclick = async () => {
  if (!fit) return;
  function status() {
    const s = midi.getStatus();
    active(beam, s.connected && s.inputCount + s.outputCount > 0);
  }
  const res = await midi.beamSysex(
    fit.patch,
    (n, v) => {
      setVelocity(Math.max(20, Math.round(v * 127)));
      light(n, true, Math.round(v * 127));
      if (fit) audio.playPatchNote(fit.patch, n, 1.1, v);
    },
    (n) => light(n, false),
    status
  );
  status();
  message(
    res.ok
      ? "MIDI SENT 163B"
      : midi.getStatus().connected && !midi.getStatus().outputCount
        ? "MIDI: NO DEVICE"
        : res.message.toUpperCase()
  );
};
for (const b of [single, bank])
  b.onclick = () => {
    if (!fit) return;
    const data = b === single ? dumpVced(fit.patch) : dumpVmem([fit.patch]);
    const slug = fit.patch.name.trim().replaceAll(" ", "-");
    triggerDownload(data, slug.toLowerCase() + (b === single ? "" : "-dexed-bank") + ".syx");
    message(b === single ? "SAVED " + slug + ".SYX 163B" : "BANK 32 VOICE 4104B");
  };

const presetKeys = presets.map((p, index) => {
  const b = key($("#preset-strip"), "preset-" + p.id, p.label, "Select " + p.label, String(index + 1), "green", true);
  b.dataset.preset = p.id;
  b.onclick = async () => {
    const seq = ++loadSequence;
    try {
      if (!p.audio) {
        const response = await fetch(p.url!);
        if (!response.ok) throw new Error("Preset HTTP " + response.status);
        Object.assign(p, decodePcmWav(await response.arrayBuffer()));
      }
      if (seq === loadSequence) run("standard", { ...p, audio: p.audio! });
    } catch (err) {
      if (seq === loadSequence) message("LOAD FAILED");
      console.warn(err);
    }
  };
  return b;
});
function switches() {
  presetKeys.forEach((b) => active(b, b.dataset.preset === target.id));
  active(master, fit?.mode === "master");
  active(match, fit?.mode === "standard");
  for (const b of [dx7, single, bank, beam, phrase, up, down, ...paramKeys]) b.disabled = !fit;
  match.disabled = master.disabled = solving;
  $("#fader").setAttribute("aria-disabled", String(!fit));
  if (!fit) {
    for (const b of paramKeys) active(b, false);
    fader(0, 99, 0, "No patch");
  }
}
function update(animate: boolean) {
  switches();
  scopes(target.audio, target.sampleRate, fit?.renderedAudio, fit?.sampleRate);
  chart(animate);
  if (fit) editor(false);
  if (animate && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const start = performance.now();
    function tick(now: number) {
      const t = Math.min(1, (now - start) / 280);
      reveal("match", t);
      if (t < 1) wipeFrame = requestAnimationFrame(tick);
    }
    tick(start);
  }
}
let worker: Worker | undefined;
function failed(error: unknown) {
  solving = false;
  switches();
  message("MATCH FAILED");
  console.warn(error);
}
function run(mode: SolveMode, next = target) {
  if (solving) {
    worker?.terminate();
    worker = undefined;
  }
  stop();
  cancelAnimationFrame(wipeFrame);
  clearTimeout(messageTimer);
  clearTimeout(noteTimer);
  notification = editLine = noteLine = "";
  target = next;
  fit = null;
  analysis = undefined;
  selectedOp = 1;
  parameter = "ol";
  solving = true;
  const id = ++generation;
  update(false);
  const patchName =
    target.label
      .toUpperCase()
      .replace(/[^A-Z0-9 .-]/g, "")
      .replace(/^[. -]+/, "")
      .trim()
      .slice(0, 10) || "SYNTHMATCH";
  const start = performance.now();
  const progress = () => {
    if (!solving || generation !== id) return;
    const elapsed = performance.now() - start;
    const length = mode === "master" ? 160 : 55;
    display(
      (mode === "master" ? "MASTER" : "MATCH") + " SOLVE   6-OP FM",
      notification || bar(1 - Math.exp(-elapsed / length), 16).padEnd(18) + "ALG--",
      null
    );
    requestAnimationFrame(progress);
  };
  progress();
  try {
    worker ??= new Worker(new URL("./solve.worker.ts", import.meta.url), { type: "module" });
    worker.onerror = (e) => {
      worker?.terminate();
      worker = undefined;
      failed(e.message);
    };
    worker.onmessage = ({ data }) => {
      if (data.id !== generation) return;
      if (data.error) {
        failed(data.error);
        return;
      }
      fit = data.result;
      solving = false;
      update(true);
    };
    worker.postMessage({ id, mode, patchName, audio: target.audio, sampleRate: target.sampleRate });
  } catch (error) {
    failed(error);
  }
}
match.onclick = () => run("standard");
master.onclick = () => run("master");
const fileInput = $<HTMLInputElement>("#file-input");
async function openAudio(file: File) {
  const seq = ++loadSequence;
  try {
    const data = await audio.decodeFileTo16k(file);
    if (seq === loadSequence) run("standard", { id: "custom", label: file.name.replace(/\.[^.]+$/, ""), ...data });
  } catch (err) {
    if (seq === loadSequence) message("LOAD FAILED");
    console.warn(err);
  }
}
load.onclick = () => fileInput.click();
fileInput.onchange = () => {
  const file = fileInput.files?.[0];
  fileInput.value = "";
  if (file) void openAudio(file);
};
const chassis = $("#drop-zone");
chassis.ondragover = (e) => {
  e.preventDefault();
  drag(true);
  message("DROP AUDIO TO LOAD");
};
chassis.ondragleave = (e) => {
  if (!chassis.contains(e.relatedTarget as Node | null)) {
    drag(false);
    message("");
  }
};
chassis.ondrop = (e) => {
  e.preventDefault();
  drag(false);
  message("");
  const file = e.dataTransfer?.files[0];
  if (file) void openAudio(file);
};
mic.onclick = async () => {
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    message("MIC UNAVAILABLE");
    return;
  }
  let stream: MediaStream | undefined;
  const end = () => {
    stream?.getTracks().forEach((t) => t.stop());
    mic.disabled = false;
    active(mic, false);
  };
  try {
    mic.disabled = true;
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const recorder = new MediaRecorder(stream);
    const chunks: Blob[] = [];
    recorder.ondataavailable = (e) => chunks.push(e.data);
    recorder.onstop = () => {
      end();
      void openAudio(new File(chunks, "mic-clip.webm", { type: recorder.mimeType }));
    };
    recorder.start();
    active(mic, true);
    message("MIC REC 1.2S");
    setTimeout(() => {
      if (recorder.state === "recording") recorder.stop();
    }, 1200);
  } catch (error) {
    end();
    message("MIC UNAVAILABLE");
    console.warn(error);
  }
};
keyboard();
new IntersectionObserver(([entry]) => {
  $(".lcd-case").classList.toggle("pinned", entry.isIntersecting);
}, { rootMargin: "0px 0px -100px" }).observe($(".ops"));
new ResizeObserver(() => {
  const svg = graph.querySelector("svg");
  if (svg && (svg.viewBox.baseVal.width !== graph.clientWidth || svg.viewBox.baseVal.height !== graph.clientHeight))
    chart();
}).observe(graph);
Object.assign(window, {
  __synthMatchState: () => ({
    presetId: target.id,
    mode: fit?.mode,
    algorithm: fit?.patch.algorithm ?? null,
    feedback: fit?.patch.feedback,
    velocity: velocity / 127,
    phrasePlaying: audio.isPhrasePlaying(),
    selectedOp,
    parameter,
    solving,
    score: fit?.metrics.matchScore,
    f0Hz: fit?.f0Hz,
    solveMs: fit?.solveTimeMs,
  }),
});

if (capture) {
  Object.assign(window, {
    __synthMatchStudio: {
      loadScene(sc: {
        presetId: string;
        label: string;
        targetAudio: number[];
        sampleRate: number;
        syxBytes: number[];
        f0Hz: number;
        durationS: number;
        noteOffS: number;
        solveMs: number;
        solved: boolean;
      }) {
        const { f0Hz, durationS, noteOffS, sampleRate } = sc;
        const patch = parseSyx(new Uint8Array(sc.syxBytes), true)[0];
        target = { id: sc.presetId, label: sc.label, audio: Float64Array.from(sc.targetAudio), sampleRate };
        analysis = analyzeTarget(target.audio, sampleRate);
        const renderedAudio = renderPatch(patch, { f0Hz, durationS, noteOffS, sampleRate, normalizePeak: true });
        const metrics = computeAudioMetrics(analysis, renderedAudio);
        fit = sc.solved
          ? {
              patch,
              f0Hz,
              durationS,
              noteOffS,
              sampleRate,
              metrics,
              renderedAudio,
              solveTimeMs: sc.solveMs,
              mode: "master",
            }
          : null;
        selectedOp = 1;
        editLine = "";
        update(false);
        return {
          name: patch.name.trim(),
          score: metrics.matchScore,
          algorithm: patch.algorithm,
          note: noteName(Math.round(hzToMidi(f0Hz))),
          hz: f0Hz,
        };
      },
      setKeys(midis: number[], vel: number, playing: boolean, values: Record<number, number> = {}) {
        phraseState(playing);
        keys.forEach((_, n) => light(n, midis.includes(n), values[n] ?? vel));
        setVelocity(vel);
      },
      tweakOp(op: number, value: number) {
        select(op, "ol");
        setValue(value);
      },
      display,
      select,
      reveal,
      setPlayhead: playhead,
    },
  });
} else {
  switches();
  let boot = 6;
  function wake() {
    if (generation > 0) return;
    if (boot-- > 0) {
      display("█".repeat(24), "", null);
      requestAnimationFrame(wake);
    } else run("standard");
  }
  wake();
}
