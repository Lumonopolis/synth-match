# synth-match

Turn any single-note audio clip into a playable, velocity- and keyboard-scaled Yamaha DX7 / Dexed 6-operator FM `.syx` patch on CPU — locally in the browser, Python, or TypeScript.

**Try it:** [Browser Studio](https://lumonopolis.github.io/synth-match/) · [Watch Film (41.1 s, audio)](https://lumonopolis.github.io/synth-match/showcase/) · [Benchmarks](BENCHMARKS.md)

<p align="center">
  <a href="https://lumonopolis.github.io/synth-match/showcase/">
    <img src="docs/assets/synth-match-showcase.webp" alt="synth-match Studio — animated preview of bass note to bassline, concert harp arpeggios, and live E.Piano operator editing — click to watch full film with audio" width="100%" />
  </a>
  <br />
  <em>Silent preview — <a href="https://lumonopolis.github.io/synth-match/showcase/">click to watch the full 41.1 s film with audio</a> · <a href="https://lumonopolis.github.io/synth-match/">Open Studio</a></em>
</p>

## Why use it

- **Playable across octaves and dynamics:** A raw single-note sample breaks down when pitched across a keyboard; `synth-match` solves directly in 6-operator DX7 FM parameter space on CPU with no cloud API or paid plugin.
- **Instant preview + deep `--master` fit:** Matches a note in `26–41 ms` (`standard`, `28–48 ms` in TypeScript/WASM) or runs a deeper multi-topology `--master` pass in `77–116 ms` (`86–147 ms` in TypeScript/WASM) that tightens attack transients and upper harmonics.
- **Expressive DX7 scaling:** Calibrates real DX7 keyboard level scaling, keyboard rate scaling, and per-operator velocity sensitivity automatically from one note — or jointly across multi-velocity and multi-octave recordings (`--layer`, `~103 ms` for 5 layers).
- **Hardware- and Dexed-ready `.syx`:** Supports all 32 DX7 algorithms, exports exact 163 B single-voice (VCED) and 4,104 B 32-voice cartridge (VMEM) `.syx` files, and can send SysEx over Web MIDI to all connected outputs when you grant SysEx permission.
- **Your files stay on your device:** Runs locally on CPU with zero model weights, zero external runtime dependencies, and no cloud uploads.

## Play and edit a patch

1. Open the [Browser Studio](https://lumonopolis.github.io/synth-match/), drop a single note onto the panel, record with **MIC**, or pick a preset. The first match runs automatically; press **MASTER** for a deeper fit.
2. Switch between **SOURCE** and **DX7** to compare original vs. patch. Play the keyboard or press **PHRASE** (on mobile, **OCT −/+** shifts across three octaves).
3. Select an operator and a parameter such as **OUT LVL**, then drag **DATA** or hold **−1/+1**. Press **ALG** twice to browse all 32 routings.
4. Download the 163 B voice with **.SYX**, save a 32-voice Dexed bank with **BANK 32**, or press **MIDI** to send the voice over Web MIDI to all connected outputs with SysEx permission.

## Quickstart

```bash
pip install synth-match
synth-match fit sample.wav -o matched.syx --master --render preview.wav
synth-match fit note_ff.wav -o expr.syx --layer note_pp.wav:0.30 --layer note_hi.wav:1.0:72
synth-match fit sample.wav -o dexed-bank.syx --bank
```

```python
from synth_match import fit_patch, load_wav, save_vced

audio, sr = load_wav("sample.wav", target_sr=16000)
save_vced(fit_patch(audio, sample_rate=sr, mode="master").patch, "matched.syx")
```

```ts
// npm install synth-match-core
import { dumpVced, fitPatch } from "synth-match-core";

const syx = dumpVced(fitPatch(monoFloatSamples, 16000, { mode: "master" }).patch);
```

## Benchmarks (84 notes + 32 unseen expressive notes)

| Benchmark | `standard` | **`--master`** | `--master` vs. a 240-evaluation evolutionary baseline |
| --- | ---: | ---: | --- |
| Held-out DX7 (`48` patches, `29` algs) | `0.0325` MR-STFT (`26 ms`) | **`0.0276` MR-STFT** (`0.0429` pMel, `77 ms`) | `-58.8%` MR-STFT |
| Acoustic & analog synths (`24` targets) | `0.1365` MR-STFT (`31 ms`) | **`0.1150` MR-STFT** (`0.1654` pMel, `90 ms`) | `-52.3%` MR-STFT |
| Real CC0 studio WAVs (`12` clips) | `0.2840` MR-STFT (`41 ms`) | **`0.2768` MR-STFT** (`0.3098` pMel, `116 ms`) | `-23.5%` MR-STFT |

Pitch detection hits `0/84` octave slips (`0.82¢`–`1.67¢` median error across all three suites), including sub-octave carriers, steep Pitch-EG plucks, and missing-fundamental tubular bells. On 32 unseen `(note, velocity)` pairs across 8 expressive instruments, a 5-layer `standard` expressive fit (`103 ms` median) cuts held-out MR-STFT from `0.0321` to `0.0213` and dynamic-range error `12.8×` (`3.83 → 0.30 dB`) compared with a static single-note patch without scaling. Full per-instrument tables, eval budgets, Python↔TS parity, and diagnostic A/B audio: [BENCHMARKS.md](BENCHMARKS.md).

## Limits and license

- Targets single pitched or percussive notes (`0.25–1.25 s`) per layer; polyphonic chords and noisy field recordings are out of scope.
- Approximates analog lowpass sweeps, breathiness, and dense metallic chimes within 6 FM operators and feedback; does not clone room reverb, stereo chorus, or continuous wind tremulants.

- **Code:** [MIT](LICENSE).
- **Studio font:** Uppercase subset of [Archivo](web/public/archivo-OFL.txt) under the SIL Open Font License 1.1.
- **Real studio audio samples (`CC0-1.0`):** Versilian Community Sample Library ([VCSL](https://github.com/sgossner/VCSL); provenance in [`bench/real_cc0/MANIFEST.json`](bench/real_cc0/MANIFEST.json)).
