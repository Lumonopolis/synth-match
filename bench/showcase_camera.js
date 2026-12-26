({ fps, marks, scenes, tweak, duration_s }) => {
  const studio = window.__synthMatchStudio;
  const $ = selector => document.querySelector(selector);
  const chassis = $(".chassis");
  const rect = selector => $(selector).getBoundingClientRect();
  const frame = seconds => Math.round(seconds * fps);
  const clamp = x => Math.max(0, Math.min(1, x));
  const pad = n => String(n).padStart(2, "0");
  const bar = (fraction, cells) => {
    const fill = Math.round(clamp(fraction) * cells * 5);
    return "█".repeat(Math.floor(fill / 5)) + " ▏▍▌▊"[fill % 5];
  };
  const noteName = midi => ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"][midi % 12] + (Math.floor(midi / 12) - 1);

  const ease = x => {
    let lo = 0, hi = 1;
    for (let k = 0; k < 18; k++) {
      const t = (lo + hi) / 2;
      const time = 3 * t * (1 - t) * (.65 * (1 - t) + .35 * t) + t ** 3;
      if (time < x) lo = t;
      else hi = t;
    }
    return lo * lo * (3 - 2 * lo);
  };

  chassis.style.transformOrigin = "0 0";
  let display, cameras, height, panelHeight;
  const measure = () => {
    chassis.style.transform = "none";
    height = innerHeight;
    panelHeight = chassis.offsetHeight;
    display = rect(".display");
    const right = (display.left + display.right) / 2;
    const divider = rect(".kbd").top;
    const keys = rect("#piano");
    const scope = rect(".scope");
    const ops = rect(".ops");
    const pane = selector => {
      const r = rect(selector);
      return [scope.left + 238, r.y + r.height / 2, 8/3];
    };
    return {
      wide: [640, panelHeight / 2, .92 * 720 / panelHeight],
      lcd: [right, 55, 2.2],
      ctrl: [right, 55, 2.2],
      presets: [344, 87, 1.9],
      src: pane("#canvas-target"),
      dx7: pane("#canvas-match"),
      stage: [640, 444, 1.01],
      ops: [ops.x + ops.width / 2 + 30, ops.y + ops.height / 2 + 2, 1.87],
      low: [584, divider + 130, 2.6],
      keys: [640, divider - 14, .98],
      roll: [640, divider - 14, 1.02],
      high: [keys.right - 271, divider + 150, 2.2],
      chord: [640, divider - 14, 1.02],
      ep: [746, divider + 155, 2.14],
    };
  };
  const shots = [
    [0, "lcd"], [1.10, "lcd", "wide", 1.65],
    [2, "presets"], [2.75, "lcd"], [3.30, "src"], [4.20, "ctrl"],
    [4.95, "stage"], [5.65, "lcd"], [6.20, "low"], [8.76, "lcd"],
    [10.28, "wide"], [12.16, "wide", "low", 13.20],
    [14.31, "presets"], [14.90, "lcd"], [15.61, "src"], [16.76, "ctrl"],
    [17.51, "stage"], [18.21, "lcd"], [18.76, "keys", "roll", 21.86],
    [21.86, "high"], [23.31, "wide"], [24.76, "keys", "chord", 27.16],
    [27.16, "presets"], [27.75, "lcd"], [28.46, "src"], [29.46, "ctrl"],
    [30.21, "stage"], [30.91, "lcd"], [31.46, "ep"], [35.06, "dx7"],
    [35.90, "ops"], [37.04, "dx7"], [37.90, "ctrl"], [39.28, "lcd"],
    [40.40, "wide"],
  ];
  const camera = i => {
    const [start, from, to, end] = shots.findLast(([at]) => i >= frame(at));
    const t = to ? ease(clamp((i - frame(start)) / (frame(end) - frame(start) - 1))) : 0;
    const anchor = [display.left + display.width / 2, display.top + display.height / 2];
    const project = ([x, y, z]) => [640 + (anchor[0] - x) * z, 360 + (anchor[1] - y) * z, z];
    const startPose = project(cameras[from]);
    const endPose = to ? project(cameras[to]) : startPose;
    const z = startPose[2] * (endPose[2] / startPose[2]) ** t;
    const fraction = to ? (z - startPose[2]) / (endPose[2] - startPose[2]) : 0;
    const [left, top] = anchor.map((coord, k) =>
      startPose[k] + fraction * (endPose[k] - startPose[k]) - coord * z
    );
    const snap = to && t < .99999 ? v => v : Math.round;
    return `translate(${snap(left)}px,${snap(top)}px) scale(${z})`;
  };

  for (const sc of scenes) {
    const start = marks[sc.key + "_phrase"][0];
    sc.events = sc.notes.map(([t, midi, gate, vel]) => ({
      at: frame(start + t), off: frame(start + t + gate), midi, velocity: Math.round(127 * vel),
    }));
  }
  const chart = progress => {
    const line = $(".op-lines");
    line.style.strokeDasharray = "1";
    line.style.strokeDashoffset = String(1 - clamp(progress / .22));
    const fb = $(".op-feedback");
    if (fb) fb.style.opacity = String(clamp(progress / .12));
    document.querySelectorAll(".op-node").forEach((op, j) => {
      op.style.opacity = String(clamp((progress - j * .03) / .12));
    });
  };
  const keyStates = (sc, i) => {
    const voices = {};
    let last;
    for (const e of sc.events) {
      if (e.at > i) break;
      if (i < e.off) voices[e.midi] = e.velocity;
      last = e;
    }
    return { voices, last };
  };
  let loaded, patch, previous, lastEdit;
  window.captureFrame = i => {
    const sc = scenes.findLast(s => i >= frame(marks[s.key + "_select"][0])) || scenes[0];
    const source = frame(marks[sc.key + "_src"][0]);
    const solve = marks[sc.key + "_solve"][0];
    const play = marks[sc.key + "_phrase"][0];
    const solved = i >= frame(solve + .75);
    const id = sc.key + solved;
    if (loaded !== id) {
      patch = studio.loadScene({...sc, solved});
      loaded = id;
      studio.setPlayhead("none", 0);
      if (solved) studio.select(1, "coarse");
      else studio.reveal("target", 0);
    }

    const voice = patch.name.trim();
    const file = voice.replaceAll(" ", "-") + ".SYX";
    const size = sc.syxBytes.length;
    const { voices, last } = keyStates(sc, i);
    if (height !== innerHeight || panelHeight !== chassis.offsetHeight) cameras = measure();
    const transform = camera(i);
    let line1 = voice.padEnd(12) + "MASTER " + (Math.round(patch.score) + "%").padStart(4);
    let line2 = `DX7 PATCH  ${size} BYTES`;
    let led = solved ? patch.algorithm : null;
    let press = "", selected = sc.presetId, wipe = 1, edit, param = "coarse";
    const revealTime = (i - frame(solve + .75)) / fps;
    const draw = solved ? Math.min(.30, clamp(revealTime - .1)) : 0;
    if (i < frame(2)) {
      led = i < 6 ? 88 : null;
      line1 = i < 6 ? "█".repeat(24) : "SYNTH-MATCH".slice(0, 2 * (i - 5));
      line2 = i < 6 ? "" : "1 AUDIO NOTE → DX7 PATCH".slice(0, 2 * (i - 5));
      selected = "";
    } else if (i < frame(solve)) {
      const down = frame({bass: 2.10, harp: 14.40, ep: 27.25}[sc.key]);
      if (i < down) selected = scenes[scenes.indexOf(sc)-1]?.presetId || "";
      else if (i < down + 7) press = `[data-preset="${sc.presetId}"]`;
      line1 = voice.padEnd(14) + "SOURCE";
      line2 = sc.key === "harp" ? "1 STUDIO RECORDING  " + patch.note :
        `1 NOTE  ${patch.note}  ${patch.hz.toFixed(1)}Hz`;
      if (i >= source) {
        press = "#btn-play-target";
        wipe = (i - source + 1) / (frame(solve) - source);
        studio.reveal("target", wipe);
        studio.setPlayhead("target", wipe);
      }
    } else if (!solved) {
      const down = frame(solve + .05);
      const f = clamp((i - down) / (frame(solve + .70) - down));
      if (i >= down && i < down + 8) press = "#btn-master";
      led = f === 1 ? patch.algorithm : sc.scored[Math.floor(f * sc.scored.length)];
      line1 = "MASTER SOLVE   6-OP FM";
      line2 = bar(f, 16).padEnd(18) + "ALG" + pad(led);
    } else if (i < frame(play)) {
      wipe = clamp(revealTime / .30);
      studio.reveal("match", wipe);
      chart(draw);
    } else if (last) {
      line2 = noteName(last.midi).padEnd(4) + "VEL " + String(last.velocity).padStart(3) + " " + bar(last.velocity / 127, 11);
    }

    if (i >= frame(35.98)) {
      const [op, from, to] = tweak.operator;
      if (i >= frame(36.10)) param = "ol";
      if (i === frame(35.98) || i === frame(36.10)) studio.select(op, param);
      if (i >= frame(36.10) && i < frame(36.32)) press = "[data-param=ol]";
      if (i >= frame(play + tweak.start)) {
        const progress = clamp((i / fps - play - tweak.start) / (tweak.end - tweak.start));
        edit = Math.round(from + progress * (to - from));
        if (i >= frame(play + tweak.end)) edit = to;
        if (edit !== lastEdit) {
          studio.tweakOp(op, edit, true);
          lastEdit = edit;
        }
        wipe = clamp((i - frame(play + tweak.end)) / (.2 * fps));
        studio.reveal("match", wipe);
        line2 = `OP${op} OUT LVL ${edit} ` + bar(edit / 99, 9);
      }
      if (i >= frame(38.40)) {
        if (i < frame(38.67)) press = "#btn-syx";
        line2 = `SAVED ${file} ${size}B`;
      }
      if (i >= frame(marks.tail[0])) {
        line1 = file.padEnd(14) + size + " BYTES";
        line2 = "DEXED · DX7 · VOLCA FM";
      }
    }
    const signature = JSON.stringify([id, transform, line1, line2, led, press, selected, voices, wipe, draw, edit, param, i >= frame(35.98)]);
    if (signature === previous) return false;
    previous = signature;
    chassis.style.transform = transform;
    studio.setKeys(Object.keys(voices).map(Number), last?.velocity || 110, !!last && i < frame(marks[sc.key + "_phrase"][1]), voices);
    studio.display(line1, line2, led);
    document.querySelectorAll("#preset-strip button").forEach(b => b.classList.toggle("active", b.dataset.preset === selected));
    document.querySelectorAll("button.down").forEach(b => b.classList.remove("down"));
    if (press) $(press).classList.add("down");
    return true;
  };
  const tall = new Set(["src", "dx7", "keys", "high", "ep"]);
  return {
    midpoints: shots.map(([at], j) => frame((at + (shots[j+1]?.[0] ?? duration_s)) / 2)),
    heights: Object.fromEntries(shots.map(([at, name]) => [frame(at), tall.has(name) ? 972 : 720])),
  };
}
