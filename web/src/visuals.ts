import { buildMelFilterbank, DX7Algorithm, DX7Patch, getAlgorithm, operatorFreqRatio, stftMag } from "synth-match-core";

const glyphs: Record<string, number[]> = {
  "A": [14, 17, 17, 17, 31, 17, 17],  "B": [30, 17, 17, 30, 17, 17, 30],
  "C": [14, 17, 16, 16, 16, 17, 14],  "D": [28, 18, 17, 17, 17, 18, 28],
  "E": [31, 16, 16, 30, 16, 16, 31],  "F": [31, 16, 16, 30, 16, 16, 16],
  "G": [14, 17, 16, 23, 17, 17, 15],  "H": [17, 17, 17, 31, 17, 17, 17],
  "I": [14, 4, 4, 4, 4, 4, 14],  "J": [7, 2, 2, 2, 2, 18, 12],
  "K": [17, 18, 20, 24, 20, 18, 17],  "L": [16, 16, 16, 16, 16, 16, 31],
  "M": [17, 27, 21, 21, 17, 17, 17],  "N": [17, 17, 25, 21, 19, 17, 17],
  "O": [14, 17, 17, 17, 17, 17, 14],  "P": [30, 17, 17, 30, 16, 16, 16],
  "Q": [14, 17, 17, 17, 21, 18, 13],  "R": [30, 17, 17, 30, 20, 18, 17],
  "S": [15, 16, 16, 14, 1, 1, 30],  "T": [31, 4, 4, 4, 4, 4, 4],
  "U": [17, 17, 17, 17, 17, 17, 14],  "V": [17, 17, 17, 17, 17, 10, 4],
  "W": [17, 17, 17, 21, 21, 21, 10],  "X": [17, 17, 10, 4, 10, 17, 17],
  "Y": [17, 17, 17, 10, 4, 4, 4],  "Z": [31, 1, 2, 4, 8, 16, 31],
  "0": [14, 17, 19, 21, 25, 17, 14],  "1": [4, 12, 4, 4, 4, 4, 14],
  "2": [14, 17, 1, 2, 4, 8, 31],  "3": [31, 2, 4, 2, 1, 17, 14],
  "4": [2, 6, 10, 18, 31, 2, 2],  "5": [31, 16, 30, 1, 1, 17, 14],
  "6": [6, 8, 16, 30, 17, 17, 14],  "7": [31, 1, 2, 4, 8, 8, 8],
  "8": [14, 17, 17, 14, 17, 17, 14],  "9": [14, 17, 17, 15, 1, 2, 12],
  " ": [0, 0, 0, 0, 0, 0, 0],  ".": [0, 0, 0, 0, 0, 12, 12],
  "-": [0, 0, 0, 31, 0, 0, 0],  "%": [24, 25, 2, 4, 8, 19, 3],
  ">": [8, 4, 2, 1, 2, 4, 8],  "→": [0, 4, 2, 31, 2, 4, 0],
  "z": [0, 0, 31, 2, 4, 8, 31],  "+": [0, 4, 4, 31, 4, 4, 0],
  ":": [0, 12, 12, 0, 12, 12, 0],  "·": [0, 0, 0, 12, 12, 0, 0],
  "#": [10, 10, 31, 10, 31, 10, 10],  "/": [1, 1, 2, 4, 8, 16, 16],
  "s": [0, 0, 15, 16, 14, 1, 30],  "m": [0, 0, 26, 21, 21, 21, 17],
  "−": [0, 0, 0, 31, 0, 0, 0],  "×": [0, 17, 10, 4, 10, 17, 0],  "?": [14, 17, 1, 2, 4, 0, 4],
};
[..."▏▍▌▊█"].forEach((key, i) => glyphs[key] = Array(7).fill(31 << (4 - i)));

const segments: Record<string, string> = {
  a: "M3 0h14l-3 3H6z",
  b: "M18 1l-2 15-2.6 1.8-1.4-1.8 1.6-12z",
  c: "M16.4 20l-2 15-3-3 1.4-11.2 1.8-1z",
  d: "M1 36h14l-3-3H4z",
  e: "M2.6 20l-2 15 3-3 1.4-11.2-1.8-1z",
  f: "M4.6 1l-2 15 1.4 1.8L6.6 16 8 4z",
  g: "M3.2 18l2-1.6h9.6l1.6 1.6-2 1.6H5z",
};
const patterns: Record<string, string> = {
  0: "abcdef", 1: "bc", 2: "abdeg", 3: "abcdg", 4: "bcfg", 5: "acdfg",
  6: "acdefg", 7: "abc", 8: "abcdefg", 9: "abcdfg", "-": "g",
};

const phone = matchMedia("(max-width: 860px)");
const capture = new URLSearchParams(location.search).has("headless");
const pixelRatio = () => Math.max(devicePixelRatio, capture ? 3 : 1);
const clamp = (fraction: number) => Math.min(1, Math.max(0, fraction));
const ink = "#1b220f";

function led(alg: number | null) {
  const digits = alg == null ? "--" : String(alg).padStart(2, "0");
  const svg = document.getElementById("led")!;
  if (svg.dataset.digits === digits) return;
  svg.dataset.digits = digits;
  svg.setAttribute("aria-label", alg == null ? "No algorithm" : "Algorithm " + alg);
  let out = '<defs><filter id="bloom" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="1.6" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>';
  [...digits].forEach((ch, i) => {
    out += `<g transform="translate(${5 + i * 28},4) skewX(-6)">`;
    for (const [key, path] of Object.entries(segments)) {
      const lit = patterns[ch].includes(key);
      out += `<path d="${lit && ch === "-" ? "M2 18l2-2h11l2 2-2 2H4z" : path}" fill="${lit ? "#ff3a2e" : "#2a0d09"}" ${lit ? 'filter="url(#bloom)"' : ""}/>`;
    }
    out += "</g>";
  });
  svg.innerHTML = out;
}

type Context = CanvasRenderingContext2D;

function surface(id: string) {
  const canvas = document.getElementById(id) as HTMLCanvasElement;
  const parent = canvas.parentElement!;
  const scale = pixelRatio();
  const width = parent.clientWidth, height = parent.clientHeight;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const pitch = Math.round((phone.matches ? 7 / 3 : 3) * scale);
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = ink;
  return { canvas, ctx, pitch };
}

function glyphLine(ctx: Context, line: string, cols: number, x: number, y: number, pitch: number) {
  const size = 0.84 * pitch;
  for (let c = 0; c < cols; c++) {
    const rows = glyphs[line[c] ?? " "] ?? glyphs["?"];
    for (let j = 0; j < 8; j++) {
      for (let i = 0; i < 5; i++) {
        ctx.globalAlpha = rows[j] & (16 >> i) ? 0.92 : 0.07;
        ctx.fillRect(x + (c * 6 + i) * pitch, y + j * pitch, size, size);
      }
    }
  }
}

let lines = ["", ""];

function paintLcd() {
  const { ctx, canvas, pitch } = surface("lcd");
  const step = Math.min(pitch, canvas.width / 145, canvas.height / 18);
  const x = Math.round((canvas.width - step * 143) / 2);
  const y = Math.round((canvas.height - step * 16) / 2);
  lines.forEach((line, i) => glyphLine(ctx, line, 24, x, y + i * step * 9, step));
}

export function display(line1: string, line2: string, alg: number | null) {
  led(alg);
  if (lines[0] === line1 && lines[1] === line2) return;
  lines = [line1, line2];
  paintLcd();
  const mirror = document.getElementById("lcd-text")!;
  const readout = lines.map(line => line.slice(0, 24).replace(/[▏▍▌▊█]/g, "").trim()).join("\n");
  if (mirror.textContent !== readout) mirror.textContent = readout;
}

const bands = 40;

function fittedTop(source: Analysis) {
  const { db, maxDb, rate } = source;
  const maxHz = rate * 0.48;
  const interval = Math.log((maxHz + 700) / 740) / (bands + 1);
  let highest = 0;
  for (let i = 0; i < db.length; i++) {
    if (db[i] >= maxDb - 50) highest = Math.max(highest, i % bands);
  }
  const centerHz = 740 * Math.exp((highest + 1) * interval) - 700;
  return Math.min(maxHz, Math.max(2000, centerHz * 2));
}

function analyze(audio: Float64Array, rate: number) {
  const filters = buildMelFilterbank(rate, 1024, bands);
  const { nFrames, nBins, data } = stftMag(audio, 1024, 256);
  const db = new Float32Array(nFrames * bands);
  let maxDb = -100, peak = 1e-8;
  for (const sample of audio) peak = Math.max(peak, Math.abs(sample));
  for (let m = 0; m < bands; m++) {
    const row = filters.subarray(m * nBins, (m + 1) * nBins);
    const start = Math.max(0, row.findIndex(v => v > 0));
    for (let f = 0; f < nFrames; f++) {
      let magnitude = 0;
      for (let b = start; row[b] > 0; b++) magnitude += data[f * nBins + b] * row[b];
      const value = 20 * Math.log10(Math.max(magnitude, 1e-8));
      db[f * bands + m] = value;
      maxDb = Math.max(value, maxDb);
    }
  }
  return { audio, rate, nFrames, db, maxDb, peak };
}

type Analysis = ReturnType<typeof analyze>;
type Pane = "target" | "match";
let sourceData: (Analysis & { topHz: number }) | undefined;
let matchData: Analysis | undefined;
const visible = { target: 1, match: 1 };
let cursor: Pane | "none" = "none";
let position = 0;
let dropping = false;

function pane(id: Pane, signal?: Analysis) {
  const { ctx, canvas, pitch } = surface("canvas-" + id);
  const cols = Math.floor(canvas.width / pitch) - 2;
  const rows = Math.floor(canvas.height / pitch) - 2;
  const left = Math.round((canvas.width - cols * pitch) / 2);
  const top = Math.round((canvas.height - rows * pitch) / 2);
  const spec = Math.round((rows - 2) * 0.65), wave = rows - spec - 2;
  const size = pitch * 0.84;
  const ref = sourceData!;
  const topBand = signal ? Math.min(bands - 1, (bands + 1) * Math.log((ref.topHz + 700) / 740) /
    Math.log((signal.rate * 0.48 + 700) / 740) - 1) : 0;
  const blank = document.createElement("canvas");
  blank.width = canvas.width;
  blank.height = canvas.height;
  const off = blank.getContext("2d")!;
  off.fillStyle = ink;
  off.globalAlpha = 0.07;
  const lit = document.createElement("canvas");
  lit.width = canvas.width;
  lit.height = canvas.height;
  const on = lit.getContext("2d")!;
  on.fillStyle = ink;
  for (let col = 0; col < cols; col++) {
    const x = left + col * pitch;
    for (let row = 0; row < rows; row++) off.fillRect(x, top + row * pitch, size, size);
    if (!signal) continue;
    const { audio, db, nFrames } = signal;
    const frame = col * (nFrames - 1) / (cols - 1);
    const t = Math.floor(frame), dt = frame - t;
    const next = Math.min(t + 1, nFrames - 1);
    const atBand = (b: number) => db[t * bands + b] * (1 - dt) + db[next * bands + b] * dt;
    for (let row = 0; row < spec; row++) {
      const fraction = 1 - row / (spec - 1);
      const mel = topBand * (ref.topHz < 4000 ? fraction : fraction ** 1.5);
      const b = Math.floor(mel), frac = mel - b;
      const level = atBand(b) * (1 - frac) + atBand(Math.min(b + 1, bands - 1)) * frac;
      on.globalAlpha = 0.07 + 0.88 * clamp(1 + (level - ref.maxDb) / 80) ** 0.6;
      on.fillRect(x, top + row * pitch, size, size);
    }
    const start = Math.floor(col * audio.length / cols);
    const end = Math.ceil((col + 1) * audio.length / cols);
    let amplitude = 0;
    for (let i = start; i < end; i++) amplitude = Math.max(amplitude, Math.abs(audio[i]));
    const half = Math.sqrt(clamp(amplitude / ref.peak)) * (wave - 1) / 2;
    for (let row = 0; row < wave; row++) {
      on.globalAlpha = Math.abs(row - (wave - 1) / 2) <= Math.max(0.5, half) ? 0.92 : 0.07;
      on.fillRect(x, top + (spec + 2 + row) * pitch, size, size);
    }
  }

  return () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (dropping && id === "target") {
      const step = Math.min(3 * pitch, canvas.width / 61, canvas.height / 10);
      glyphLine(ctx, "DROP AUDIO", 10, (canvas.width - 59 * step) / 2, (canvas.height - 7 * step) / 2, step);
      return;
    }
    ctx.globalAlpha = 1;
    const split = signal ? left + pitch * Math.round(visible[id] * cols) : 0;
    if (split > 0) ctx.drawImage(lit, 0, 0, split, canvas.height, 0, 0, split, canvas.height);
    const rest = canvas.width - split;
    if (rest > 0) ctx.drawImage(blank, split, 0, rest, canvas.height, split, 0, rest, canvas.height);
    if (cursor === id) {
      const x = left + Math.min(cols - 3, Math.round(position * cols)) * pitch;
      ctx.clearRect(x, 0, pitch * 3, canvas.height);
      ctx.globalAlpha = 0.9;
      for (let i = 0; i < 3; i++) {
        for (let row = 0; row < rows; row++) ctx.fillRect(x + i * pitch, top + row * pitch, size, size);
      }
    }
  };
}

const redraw: Partial<Record<Pane, () => void>> = {};

function paintScopes() {
  redraw.target = pane("target", sourceData);
  redraw.match = pane("match", matchData);
  redraw.target();
  redraw.match();
}

export function scopes(source: Float64Array, sourceRate: number, match?: Float64Array, matchRate = sourceRate) {
  const changed = sourceData?.audio !== source || sourceData.rate !== sourceRate;
  if (changed) {
    const data = analyze(source, sourceRate);
    sourceData = { ...data, topHz: fittedTop(data) };
  }
  if (changed || visible.target !== 1 || dropping || !redraw.target) {
    visible.target = 1;
    redraw.target = pane("target", sourceData);
    redraw.target();
  }
  matchData = match ? analyze(match, matchRate) : undefined;
  visible.match = 1;
  redraw.match = pane("match", matchData);
  redraw.match();
}

export function playhead(which: Pane | "none", frac: number) {
  const previous = cursor;
  cursor = which;
  position = clamp(frac);
  if (previous !== "none" && previous !== which) redraw[previous]?.();
  if (which !== "none") redraw[which]?.();
}

export function reveal(which: Pane, frac: number) {
  visible[which] = clamp(frac);
  redraw[which]?.();
}

export function drag(active: boolean) {
  dropping = active;
  redraw.target?.();
}

const screenResize = new ResizeObserver(paintLcd);
screenResize.observe(document.getElementById("lcd")!.parentElement!);
const scopeResize = new ResizeObserver(paintScopes);
scopeResize.observe(document.getElementById("canvas-target")!.parentElement!);
scopeResize.observe(document.getElementById("canvas-match")!.parentElement!);

const operators = [1, 2, 3, 4, 5, 6];
function routing(alg: DX7Algorithm) {
  const targets = Array.from({ length: 7 }, (): number[] => []);
  for (const [src, dst] of alg.modulators) targets[src].push(dst);
  const depth: number[] = [];
  for (const op of operators) depth[op] = Math.max(0, ...targets[op].map(dst => depth[dst] + 1));
  const rows = Math.max(...depth.slice(1)) + 1;
  return { alg, targets, depth, rows };
}

function diagram(route: ReturnType<typeof routing>, width: number, height: number, size: number, mini = false) {
  const { alg, targets, depth, rows } = route;
  const { carriers, modulators, feedbackSrc: source, feedbackDst: dest } = alg;
  const span = width - size - 8;
  const pitch = size + 12;
  const branches = Math.max(...carriers.map(c => targets.filter(list => list[0] === c).length));
  const room = span - pitch * Math.max(0, branches - 1);
  const spacing = Math.min(carriers.length <= 3 ? 130 : Infinity, room / Math.max(1, carriers.length - 1));
  const x: number[] = [];
  carriers.forEach((op, i) => x[op] = width / 2 + (i - (carriers.length - 1) / 2) * spacing);
  for (const op of operators) {
    if (!depth[op]) continue;
    const siblings = operators.filter(other => targets[other][0] === targets[op][0]);
    const center = targets[op].reduce((total, dst) => total + x[dst], 0) / targets[op].length;
    x[op] = center + (siblings.indexOf(op) - (siblings.length - 1) / 2) * pitch;
  }
  const top = 17;
  const clearance = Math.min(44, Math.max(31, height - top - rows * size - (rows - 1) * 14));
  const step = rows === 1 ? 0 : Math.min(2 * size, (height - top - clearance - size) / (rows - 1));
  const first = Math.round((height - clearance - size - step * (rows - 1) + top) / 2);
  const base = first + step * (rows - 1);
  const y = depth.map(d => base - d * step);
  const bus = base + size + Math.min(22, clearance - 16);
  const left = x[carriers[0]] - size / 2;
  let paths = `M${left} ${bus}H${width - left}`;
  if (!mini) paths += `M${width / 2} ${bus}v14m-5 -5l5 6 5 -6`;
  for (const c of carriers) paths += `M${x[c]} ${y[c] + size}V${bus}`;
  for (const [s, d] of modulators) paths += `M${x[s]} ${y[s] + size}L${x[d]} ${y[d]}`;
  if (source === dest) {
    paths += `M${x[source] - 10} ${y[source]}v-11h20v11`;
  } else {
    paths += `M${x[source] + size / 2} ${y[source] + size / 2}h15V${y[dest] - 11}H${x[dest]}v11`;
  }
  const flip = x[dest] + 42 > width || (source === dest && operators.some(
    op => depth[op] === depth[source] + 1 && x[op] > x[source] && x[op] - x[source] < size / 2 + 40
  ));
  const label = `x="${x[dest] + (flip ? -15 : 15)}" y="${y[dest] - 3}" text-anchor="${flip ? "end" : "start"}"`;
  return { x, y, paths, label };
}

export function miniAlgorithm(id: number) {
  const { x, y, paths } = diagram(routing(getAlgorithm(id)), 260, 210, 32, true);
  return `<svg aria-hidden="true" viewBox="0 0 260 210" fill="currentColor">
    <path stroke="currentColor" stroke-width="7" fill="none" d="${paths}"/>
    ${operators.map(n => `<rect x="${x[n] - 16}" y="${y[n]}" width="32" height="32"/>`).join("")}
  </svg>`;
}

export function renderAlgorithmSvg(
  container: HTMLElement,
  patch: DX7Patch,
  selectedOp: number,
  onSelectOp: (n: number) => void,
  animate = false
) {
  const route = routing(getAlgorithm(patch.algorithm));
  container.dataset.rows = String(route.rows);
  const width = container.clientWidth, height = container.clientHeight;
  if (!width || !height) return;
  const maxSize = (height - 48 - (route.rows - 1) * 6) / route.rows;
  const size = phone.matches ? 44 : Math.min(56, Math.floor(Math.min(maxSize, (width - 8) / 6) / 2) * 2);
  const header = phone.matches ? 16 : 18;
  const { x, y, paths, label } = diagram(route, width, height, size);
  const halo = Math.min(3, Math.max(0, ((width - size - 8) / 5 - size) / 2));
  const parts = [
    `<svg style="position:absolute;inset:0;display:block" width="100%" height="100%" viewBox="0 0 ${width} ${height}" fill="#e8dec8">`,
    `<path class="op-lines" pathLength="1" d="${paths}" fill="none" stroke="#e8dec8" stroke-width="1.5"/>`,
    `<text class="op-feedback" ${label} font-size="10" font-weight="600" font-stretch="78%" letter-spacing=".06em">FB${patch.feedback}</text>`,
  ];
  for (const n of operators) {
    const op = patch.operators[n - 1];
    const selected = selectedOp === n;
    const color = selected ? "#36a88b" : "#e8dec8";
    const level = (size - header - 2) * op.outputLevel / 99;
    const top = size - 2 - level;
    const ratio = operatorFreqRatio(op);
    const freq = "×" + ratio.toFixed(Number.isInteger(ratio) ? 0 : 2);
    const print = selected ? "url(#op-ink)" : "#e8dec8";
    if (selected) parts.push(
      `<defs><linearGradient id="op-ink" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="${size}">`,
      `<stop offset="${top / size}" stop-color="#e8dec8"/><stop offset="${top / size}" stop-color="#1e1713"/>`,
      "</linearGradient></defs>"
    );
    const hit = size + 2 * halo;
    parts.push(
      `<g class="op-node" data-op="${n}" transform="translate(${x[n] - size / 2} ${y[n]})" tabindex="0" role="button" aria-pressed="${selected}" aria-label="Operator ${n}, ratio ${ratio.toFixed(2)}, output level ${op.outputLevel}" style="cursor:pointer">`,
      `<rect x="${-halo}" y="${-halo}" width="${hit}" height="${hit}" fill="transparent"/>`,
      `<rect x="2" y="${top}" width="${size - 4}" height="${level}" fill="${color}" fill-opacity="${selected ? 1 : 0.24}"/>`,
      `<rect x=".75" y=".75" width="${size - 1.5}" height="${size - 1.5}" fill="none" stroke="${color}" stroke-width="${selected ? 2.5 : 1.5}"/>`,
      `<text x="5" y="${header - 2}" fill="#e8dec8" font-size="${phone.matches ? 13 : 14}" font-weight="720">${n}</text>`,
      `<text x="${size - 4}" y="${size - 5}" text-anchor="end" fill="${print}" font-size="${size > 46 ? 10 : 9}" font-weight="620" font-stretch="78%">${freq}</text></g>`
    );
  }
  parts.push("</svg>");
  const focus = container.contains(document.activeElement);
  container.innerHTML = parts.join("");
  const motion = animate && !capture && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (motion) {
    container.querySelector(".op-lines")!.animate([
      { strokeDasharray: "1", strokeDashoffset: "1" }, { strokeDasharray: "1", strokeDashoffset: "0" }
    ], 220);
  }
  container.querySelectorAll<SVGGElement>(".op-node").forEach((node, i) => {
    if (motion) node.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 110, delay: i * 30, fill: "backwards" });
    node.addEventListener("click", () => onSelectOp(i + 1));
    node.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        onSelectOp(i + 1);
      }
    });
    if (focus && selectedOp === i + 1) node.focus({ preventScroll: true });
  });
}
