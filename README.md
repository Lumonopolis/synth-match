# synth-match

Turn any single-note audio clip into a **playable, velocity- and keyboard-scaled Yamaha DX7 / Dexed 6-operator FM `.syx` patch** on CPU — zero upload in the browser, Python, or TypeScript.

**Try it:** [Browser Studio](https://lumonopolis.github.io/synth-match/) · [Watch Film (41.1 s, audio)](https://lumonopolis.github.io/synth-match/showcase/) · [Benchmarks](BENCHMARKS.md)

<p align="center">
  <a href="https://lumonopolis.github.io/synth-match/showcase/">
    <img src="docs/assets/synth-match-showcase.webp" alt="synth-match Studio — animated preview of bass note to bassline, concert harp arpeggios, and live E.Piano operator editing — click to watch full film with audio" width="100%" />
  </a>
  <br />
  <em>Silent preview — <a href="https://lumonopolis.github.io/synth-match/showcase/">click to watch the full 41.1 s film with audio</a> · <a href="https://lumonopolis.github.io/synth-match/">Open Studio</a></em>
</p>

Watch one bass note become a live bassline, a recorded CC0 concert harp turn into polyphonic arpeggios, and an electric piano chord brighten live as operator 2 moves from 40 to 78.

## Why

A single sampled note breaks down across octaves and velocity dynamics. Existing inverse-synthesis tools require paid closed plugins (`Synplant 2`, $149), cloud APIs (`sound2vital`), or static preset lookup. `synth-match` solves directly in Yamaha DX7 space on CPU with zero GPU or uploads:

- **Two-gear FM solver:** Instant live preview (`standard`, ~285 evals, `492–736 ms` Python) + **Studio Master** (`--master`, ~740 evals, `1.38–2.03 s` Python) adding 12 physics-guided seeds, top-5 topologies, Pitch-EG onset transient fitting, and full-rate `16 kHz` dual-STFT polish.
- **Expressive DX7 cloning:** Authentic Keyboard Level Scaling (`KLS` 4 curves), Keyboard Rate Scaling (`KRS 0..7`), and velocity sensitivity (`key_vel_sens 0..7`), auto-calibrated from 1 note or fitted jointly across multi-velocity/octave takes (`--layer`).
- **Exact 32-algorithm DX7 parity:** 2-sample self-feedback, bit-exact 163 B VCED & 4,104 B Dexed VMEM `.syx` export, and `<1e-6` Python↔TypeScript waveform parity.

## Play and edit a patch

<p align="center">
  <img src="docs/assets/studio-dark.png" alt="synth-match Browser Studio with dual spectra on a shared 80 dB scale, six-operator routing diagram, DATA fader, and playable keyboard" width="100%" />
</p>

1. Open the [Browser Studio](https://lumonopolis.github.io/synth-match/), drop a single note on the panel, record with **MIC**, or choose a preset. The first match runs automatically; press **MASTER** for a deeper search.
2. Use **SOURCE** and **DX7** to compare original vs. patch. Play the keyboard or press **PHRASE** (on mobile, **OCT −/+** shifts across three octaves).
3. Select an operator in the chart and a parameter such as **OUT LVL**, then drag **DATA** or hold **−1/+1**. Press **ALG** twice to browse all 32 routings.
4. Save the 163 B voice with **.SYX**, export a 4,104 B Dexed cartridge with **BANK 32**, or press **MIDI** to beam the voice live to hardware (DX7 / Volca FM / Opsix / Dexed) over WebMIDI SysEx.

## Benchmarks

<p align="center">
  <img src="docs/assets/hero-compare.png" alt="Source and matched spectra for FM, analog bass, and real CC0 studio recordings" width="100%" />
</p>

84 single-note targets + 32 unseen expressive `(midi, velocity)` notes (full tables, eval budgets, & single-note A/B clip in [BENCHMARKS.md](BENCHMARKS.md)):

- **Held-out DX7 (48 patches, 29 algs):** `standard` (~287 evals) `0.0322` MR-STFT (`-52.4%` vs 240-eval GA), `0.0513` pMel L1 (`-60.3%`); **Master** (~750 evals) `0.0288` MR-STFT (`-57.5%`), `0.0448` pMel L1 (`-65.3%`), `0.9984` MFCC, `0.9589` Env.
- **Out-of-model acoustic & analog (24 targets):** `standard` `0.1376` MR-STFT (`-42.9%` vs GA); **Master** `0.1217` MR-STFT (`-49.5%`), `0.1749` pMel L1 (`-61.1%`), `0.8895` Log-Mel L1 (`-53.8%`), `0/24` octave slips.
- **Real CC0 studio WAVs (12 clips, 44.1/48 kHz):** **Master** `0.2836` MR-STFT (`-21.0%` vs GA; Harp `0.0810`, Marimba `0.0822`, Upright `0.1003`, Steinway `0.1474`), `0.3161` pMel L1 (`-39.8%`), `1.67 cents` median pitch error (`0/11` slips on harmonic instruments).
- **Expressive multi-velocity & multi-octave (8 instruments, 32 unseen notes):** Cuts held-out MR-STFT `-34.3%` (`0.0321 → 0.0211`), pMel L1 `-40.5%` (`0.0595 → 0.0354`), and dynamic-range error `12.9×` (`3.83 → 0.30 dB`; 1-note auto-calibration alone reaches `0.67 dB`).

## Quick Start

```bash
pip install -e ./python   # or install the .whl from GitHub Releases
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
import { dumpVced, fitPatch } from "synth-match-core";
const syx = dumpVced(fitPatch(monoFloatSamples, 16000, { mode: "master" }).patch);
```

```bash
npm --prefix packages/synth-match-core ci && npm --prefix packages/synth-match-core run build
npm --prefix web ci && npm --prefix web run dev
```

## Limits

- Single pitched or percussive notes (`0.25–1.25 s`) per layer; polyphonic chords and noisy field recordings are out of scope.
- Approximates analog lowpass sweeps and breathiness via FM + feedback; does not clone room reverb, stereo chorus, or continuous wind tremulants.
- Prominent `0.5×` sub-octave carriers or steep percussive pitch drops shift `F0` toward the dominant sub-octave or sweep centroid.

## License & Attribution

- **Code:** [MIT](LICENSE).
- **Studio Font:** Uppercase subset of [Archivo](web/public/archivo-OFL.txt) under the SIL Open Font License 1.1.
- **Real Studio Audio Samples (`CC0-1.0`):** Versilian Community Sample Library ([VCSL](https://github.com/sgossner/VCSL); exact provenance in [`bench/real_cc0/MANIFEST.json`](bench/real_cc0/MANIFEST.json)).
