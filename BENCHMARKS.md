# synth-match Benchmarks

Reproduce the full 4-regime CPU benchmark (84 single-note targets + 32 held-out expressive multi-velocity/multi-octave notes):

```bash
PYTHONPATH=python:. python3 bench/run_benchmark.py
```

All measurements ran strictly CPU-only (macOS arm64, Python 3.14 / NumPy 2.4 / SciPy 1.17, zero GPU/MPS; raw results in [`bench/results/benchmark_v2.json`](bench/results/benchmark_v2.json)). Wall-clock medians (`492–736 ms` `standard`, `1385–2032 ms` `master`, `3448 ms` 5-layer expressive) reflect shared-host CPU load under `nice -n 10`; deterministic evaluation budgets are `~285` evals (`standard`) and `~740` evals (`master`).

Diagnostic single-note Target → DX7 A/B audio clip: [`docs/assets/ab-demo.mp3`](docs/assets/ab-demo.mp3). Watch the `41.10 s` Studio video (41.08 s audio, 1,233 frames at 30 fps) in [`docs/assets/synth-match-showcase.mp4`](docs/assets/synth-match-showcase.mp4), with a standalone `30.3 s` audio-only mix in [`docs/assets/showcase-demo.mp3`](docs/assets/showcase-demo.mp3).

## Protocol & Anti-Leakage Design

1. **Zero overlap between bank and test set:** The 32-patch canonical archetype bank (`synth_match/bank.py`, spanning 7 algorithms: `1, 5, 7, 16, 19, 22, 32`) is strictly patch-disjoint from all 48 held-out DX7 test patches (`bench/corpus.py`), which span **29 distinct DX7 algorithms** (44/48 patches use 25 topologies absent from the bank; 4 share an algorithm with distinct parameters).
2. **Real studio audio provenance:** Regime 3 evaluates 12 native `44.1 / 48 kHz` recorded one-shots trimmed to `1.60 s` from the Versilian Community Sample Library ([VCSL](https://github.com/sgossner/VCSL), CC0-1.0 Universal), with exact source paths and acoustically verified fundamentals recorded in [`bench/real_cc0/MANIFEST.json`](bench/real_cc0/MANIFEST.json).
3. **Held-out expressive evaluation (Regime 4):** Fits on 5 layers `(base, 1.0), (base, 0.65), (base, 0.30), (base-12, 1.0), (base+12, 1.0)` and scores exclusively on the 4 unseen `(midi, velocity)` combinations `(base±12, 0.30)` and `(base±12, 0.65)` across 8 ground-truth expressive DX7 instruments (32 held-out notes).
4. **Ablation & baselines:**
   - `sine_env`: Pitch-matched pure sine with analytically inverted amplitude envelope (trivial floor).
   - `nearest_bank`: Retrieval-only nearest neighbor over the 32-patch canonical bank via MFCC cosine + resampled RMS envelope distance (mirrors preset-embedding retrieval tools such as `DBraun/SynAPSE`).
   - `blackbox_de`: Unguided random-init + `(1+1)` evolutionary hill climber with 240 evaluations over DX7 algorithms, ratios, feedback, output levels, and envelopes (mirrors genetic-algorithm FM fitters such as `fmprog`).
   - `synth_match_no_bank`: Disables the 32-patch bank warm-start entirely, running purely from the 12 physics-guided analytic seeds + ratio/feedback sweep + Hooke–Jeeves optimization.
   - `synth_match` (`standard`, ~285 evals) vs `synth_match_master` (`master`, ~740 evals): Two-gear solver comparison (instant live preview vs deep 5-topology + `16 kHz` dual-STFT Studio Master polish).

## Metrics (RMS-Aligned)

Candidate audio is RMS-aligned to target loudness before spectral metric computation so high-crest resonant/recorded waveforms and constant-envelope FM patches compare on equal loudness footing; Regime 4 additionally tracks unnormalized inter-note dynamic-range MAE (`Dyn dB MAE`):

- **MR-STFT** (lower better): Mean L1 across dual-resolution log-magnitude STFTs (`n_fft=256` + `n_fft=1024`).
- **pMel L1** (lower better): Perceptual `-50 dB`-floored 40-band Log-Mel L1 (`floor = 0.003 × peak`), preventing inaudible `-90 dB` stopband tails from distorting analog lowpass and studio-noise comparisons.
- **Log-Mel L1** (lower better): Classic unfloored (`+1e-5`) 40-band Log-Mel L1 (`40–7680 Hz`).
- **MFCC Cos** (higher better): Cosine similarity of 13-coefficient temporal-mean MFCCs.
- **Env Corr** (higher better): Pearson correlation between normalized RMS amplitude envelopes.
- **Dyn dB MAE** (Regime 4, lower better): Mean absolute error (dB) of unnormalized RMS loudness delta relative to each instrument's `(base, ff)` anchor note.

---

## Regime 1: Held-Out In-Domain DX7 Recovery (48 patches, 8 families, 29 algorithms)

- **Pitch detection:** Median error **0.83 cents**, p90 **3.98 cents**.
- **Exceptions (>100 cents):** 3/48 (`6.2%`) — `dx7_bass_02` (contains an `OL=88` `0.5×` sub-octave carrier) and two short percussive Pitch-EG drop patches (`dx7_plk_05`, `dx7_plk_06`).

| Method | MR-STFT ↓ | pMel L1 ↓ | Log-Mel L1 ↓ | MFCC Cos ↑ | Env Corr ↑ | Median ms | Mean Evals |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sine_env` | 0.1010 | 0.2170 | 1.6510 | 0.9681 | 0.9223 | 5 | 1 |
| `nearest_bank` | 0.0817 | 0.1669 | 1.0529 | 0.9877 | 0.8414 | 7 | 1 |
| `blackbox_de` | 0.0677 | 0.1291 | 0.9734 | 0.9897 | 0.8573 | 906 | 240 |
| `synth_match_no_bank` | 0.0338 | 0.0523 | 0.5000 | 0.9982 | 0.9532 | 511 | 280 |
| `synth_match` (`standard`) | 0.0322 | 0.0513 | 0.4821 | 0.9983 | 0.9544 | 492 | 287 |
| **`synth_match_master`** | **0.0288** | **0.0448** | **0.4637** | **0.9984** | **0.9589** | 1385 | 750 |

**Gain vs strongest baseline (`blackbox_de`):** Standard `-52.4%` MR-STFT / `-60.3%` pMel L1; **Master `-57.5%` MR-STFT / `-65.3%` pMel L1 / `-52.4%` Log-Mel L1** (`-64.8%` / `-73.1%` vs `nearest_bank`).

### Per-Family Breakdown (Regime 1: MR-STFT / pMel L1)

| Family (n=6 each) | `nearest_bank` | `blackbox_de` | `synth_match` | **`synth_match_master`** | Master MFCC / Env |
|---|---:|---:|---:|---:|---:|
| `bass` | 0.0323 / 0.0845 | 0.0227 / 0.0376 | 0.0148 / 0.0281 | **0.0133 / 0.0274** | 0.9998 / 0.9801 |
| `bell` | 0.0786 / 0.1635 | 0.0559 / 0.1102 | 0.0412 / 0.0767 | **0.0382 / 0.0687** | 0.9962 / 0.9930 |
| `brass` | 0.0596 / 0.0943 | 0.0666 / 0.0925 | 0.0354 / 0.0419 | **0.0279 / 0.0313** | 0.9997 / 0.9832 |
| `epiano` | 0.0240 / 0.0513 | 0.0244 / 0.0558 | 0.0114 / 0.0193 | **0.0106 / 0.0176** | 0.9998 / 0.9914 |
| `lead` | 0.1201 / 0.1892 | 0.1229 / 0.2097 | 0.0553 / 0.0693 | **0.0500 / 0.0602** | 0.9939 / 0.9888 |
| `organ` | 0.1758 / 0.4112 | 0.1219 / 0.2542 | 0.0254 / 0.0367 | **0.0221 / 0.0306** | 0.9988 / 0.7774 |
| `pad` | 0.1332 / 0.2479 | 0.0893 / 0.1634 | 0.0549 / 0.0849 | **0.0513 / 0.0793** | 0.9994 / 0.9644 |
| `pluck` | 0.0298 / 0.0930 | 0.0378 / 0.1091 | 0.0195 / 0.0533 | **0.0167 / 0.0436** | 0.9994 / 0.9926 |

*(Drawbar organ patches have near-flat step envelopes, making Pearson `Env Corr` sensitive to small release-slope differences despite `0.0221` MR-STFT and `0.9988` MFCC cosine.)*

---

## Regime 2: Out-of-Model Acoustic & Analog Targets (24 non-DX7 targets)

Band-limited subtractive saw/square/PWM voices with time-varying resonant SVF lowpass sweeps, Karplus–Strong plucked strings, modal percussion/bells, and multi-formant vocal/reed spectra.

- **Pitch detection:** Median error **1.26 cents**, p90 **10.74 cents**, **0/24 (0.0%)** octave slips.

| Method | MR-STFT ↓ | pMel L1 ↓ | Log-Mel L1 ↓ | MFCC Cos ↑ | Env Corr ↑ | Median ms | Mean Evals |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sine_env` | 0.3671 | 0.8406 | 4.2796 | 0.8514 | 0.9622 | 9 | 1 |
| `nearest_bank` | 0.3340 | 0.6437 | 3.0526 | 0.9173 | 0.8213 | 12 | 1 |
| `blackbox_de` | 0.2410 | 0.4492 | 1.9270 | 0.9373 | 0.8504 | 977 | 240 |
| `synth_match_no_bank` | 0.1401 | 0.2118 | 1.2094 | 0.9669 | 0.9693 | 514 | 272 |
| `synth_match` (`standard`) | 0.1376 | 0.2047 | 1.1820 | 0.9672 | 0.9710 | 546 | 278 |
| **`synth_match_master`** | **0.1217** | **0.1749** | **0.8895** | **0.9793** | **0.9719** | 1431 | 723 |

**Gain vs strongest baseline (`blackbox_de`):** Standard `-42.9%` MR-STFT / `-54.4%` pMel L1; **Master `-49.5%` MR-STFT / `-61.1%` pMel L1 / `-53.8%` Log-Mel L1** (`-63.5%` / `-72.8%` vs `nearest_bank`).

### Per-Family Breakdown (Regime 2: MR-STFT / pMel L1)

| Family | `nearest_bank` | `blackbox_de` | `synth_match` | **`synth_match_master`** | Master MFCC / Env |
|---|---:|---:|---:|---:|---:|
| `analog_bass` (2) | 0.2662 / 0.6195 | 0.1832 / 0.3842 | 0.1294 / 0.1878 | **0.1110 / 0.1613** | 0.9613 / 0.9789 |
| `analog_brass` (1) | 0.5119 / 0.7717 | 0.4009 / 0.5823 | 0.2492 / 0.2772 | **0.2205 / 0.2464** | 0.9883 / 0.9130 |
| `analog_flute` (1) | 0.1302 / 0.1745 | 0.0660 / 0.0765 | 0.0450 / 0.0446 | **0.0403 / 0.0411** | 0.9806 / 0.9640 |
| `analog_lead` (2) | 0.4345 / 0.7056 | 0.3066 / 0.4450 | 0.2216 / 0.2868 | **0.1889 / 0.2456** | 0.9623 / 0.9528 |
| `analog_pad` (1) | 0.4197 / 0.6120 | 0.3531 / 0.5238 | **0.2603 / 0.2992** | 0.2631 / 0.3215 | 0.9853 / 0.8673 |
| `analog_pluck` (1) | 0.1930 / 0.4132 | 0.1071 / 0.1655 | 0.0646 / 0.1021 | **0.0639 / 0.0942** | 0.9926 / 0.9960 |
| `modal_perc` (6) | 0.1670 / 0.2698 | 0.0837 / 0.1613 | 0.0347 / 0.0569 | **0.0315 / 0.0474** | 0.9976 / 0.9993 |
| `organ_wind` (5) | 0.5746 / 1.1004 | 0.5101 / 1.0264 | 0.2626 / 0.4066 | **0.2220 / 0.3235** | 0.9484 / 0.9653 |
| `plucked_string` (5) | 0.2970 / 0.7412 | 0.1648 / 0.3351 | 0.0921 / 0.1731 | **0.0870 / 0.1558** | 0.9962 / 0.9797 |

**Key analog subtractive wins (`synth_match_master`):** `oom_sub_moog_bass` (`Alg 5, FB=6`, `0.1311` MR-STFT, `0.966` Env), `oom_sub_acid_sq` (`Alg 5`, `0.0909` MR-STFT, `0.992` Env), `oom_sub_hollow_sq` (`Alg 7, FB=5`, `0.1038` MR-STFT, `0.979` MFCC), `oom_sub_saw_pluck` (`Alg 1, FB=6`, `0.0639` MR-STFT, `0.993` MFCC), `oom_sub_juno_brass` (`Alg 22, FB=7`, `0.2205` MR-STFT, `0.988` MFCC).

---

## Regime 3: Real Recorded CC0 Studio Audio (12 WAVs, 44.1 / 48 kHz)

Real acoustic & hardware recordings with natural room tails, subtle pitch/transient imperfections, and non-stationary breath/tremulant fluctuations (`sgossner/VCSL`, CC0-1.0).

- **Pitch detection:** Median error **1.67 cents**, p90 **19.62 cents**, **1/12 (8.3%)** slip (`real_tubular_bell_c3` is an inharmonic orchestral chime whose `3:4:5` upper modes around `1069/1400/1768 Hz` pull YIN to `354 Hz` above its `261.63 Hz` C4 virtual strike tone; across all 11 harmonic instruments: `1.60 cents` median, **0/11** slips; across all 84 targets: **4/84 = 4.8%**).

| Method | MR-STFT ↓ | pMel L1 ↓ | Log-Mel L1 ↓ | MFCC Cos ↑ | Env Corr ↑ | Median ms | Mean Evals |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sine_env` | 0.5033 | 0.9436 | 6.2714 | 0.8767 | 0.8799 | 15 | 1 |
| `nearest_bank` | 0.4386 | 0.7232 | 3.9746 | 0.9316 | 0.4597 | 18 | 1 |
| `blackbox_de` | 0.3591 | 0.5255 | 2.9641 | 0.9501 | 0.7902 | 1252 | 240 |
| `synth_match_no_bank` | 0.2876 | 0.3888 | 2.1042 | 0.9522 | 0.9059 | 740 | 280 |
| `synth_match` (`standard`) | 0.2876 | 0.3660 | 2.2142 | 0.9581 | 0.9088 | 736 | 285 |
| **`synth_match_master`** | **0.2836** | **0.3161** | **1.8037** | **0.9640** | **0.9098** | 2032 | 743 |

**Gain vs strongest baseline (`blackbox_de`):** Standard `-19.9%` MR-STFT / `-30.3%` pMel L1; **Master `-21.0%` MR-STFT / `-39.8%` pMel L1 / `-39.1%` Log-Mel L1** (`-35.3%` / `-56.3%` vs `nearest_bank`).

### Per-Recording Results (Regime 3 — `synth_match_master`)

| Recording (CC0-1.0) | Family | Alg / FB | MR-STFT ↓ | pMel L1 ↓ | MFCC Cos ↑ | Env Corr ↑ |
|---|---|---|---:|---:|---:|---:|
| `real_concert_harp_a4` | plucked | 22 / 6 | 0.0810 | 0.1328 | 0.9873 | 0.9747 |
| `real_marimba_c4` | mallet_bell | 1 / 5 | 0.0822 | 0.1135 | 0.9920 | 0.9889 |
| `real_upright_c3` | piano | 32 / 2 | 0.1003 | 0.2262 | 0.9765 | 0.9886 |
| `real_steinway_c3` | piano | 1 / 7 | 0.1474 | 0.2276 | 0.9754 | 0.9865 |
| `real_strumstick_a3` | plucked | 7 / 7 | 0.2046 | 0.3442 | 0.9505 | 0.9887 |
| `real_harpsichord_c3` | plucked | 22 / 7 | 0.2056 | 0.2618 | 0.9884 | 0.9869 |
| `real_tx81z_ep_c3` | fm_hardware | 7 / 6 | 0.2459 | 0.1947 | 0.9302 | 0.9810 |
| `real_tx81z_clavi_c3` | fm_hardware | 5 / 7 | 0.3363 | 0.5306 | 0.9196 | 0.9978 |
| `real_pipe_organ_a3` | organ | 14 / 7 | 0.3766 | 0.3560 | 0.9738 | 0.5373 |
| `real_tubular_bell_c3` | mallet_bell | 5 / 7 | 0.4715 | 0.6184 | 0.9710 | 0.9904 |
| `real_recorder_c4` | woodwind | 22 / 7 | 0.4902 | 0.3292 | 0.9635 | 0.6130 |
| `real_tenor_sax_c3` | brass_reed | 14 / 7 | 0.6613 | 0.4585 | 0.9405 | 0.8834 |

*(Pipe organ and alto recorder exhibit natural wind/tremulant amplitude modulation during sustained holds that a 4-stage DX7 EG smooths over, lowering `Env Corr` while `MFCC Cos` stays `0.964–0.974`; tubular bell has dense non-integer strike chimes above the 6-operator limit. On `real_tenor_sax_c3` and `real_recorder_c4`, `master` trades slight MR-STFT variance for lower composite loss / pMel L1.)*

---

## Regime 4: Expressive Multi-Velocity & Multi-Octave Cloning (8 instruments, 32 held-out notes)

Evaluates generalization to **strictly unseen `(midi, velocity)` combinations** `(base±12, pp=0.30)` and `(base±12, mf=0.65)` across 8 expressive DX7 instruments (`epiano`, `brass`, `bass`, `bell`, `pluck`, `clav`, `pad`, `reed`) with non-zero velocity sensitivity (`KVS 1–6`), keyboard level scaling (`KLS 10–50`), and keyboard rate scaling (`KRS 0–4`).

| Method | Held-Out MR-STFT ↓ | Held-Out pMel L1 ↓ | Dyn Range MAE ↓ | Median ms |
|---|---:|---:|---:|---:|
| `static_single` (no KVS/KLS/KRS) | 0.0321 | 0.0595 | 3.83 dB | 421 |
| `calibrated_single` (1-note auto-calibration) | 0.0242 (`-24.6%`) | 0.0440 (`-26.2%`) | 0.67 dB (`5.7×`) | 443 |
| **`expressive_multilayer`** (`fit_expressive_patch`, 5 layers) | **0.0211 (`-34.3%`)** | **0.0354 (`-40.5%`)** | **0.30 dB (`12.9×`)** | 3448 |

## Cross-Language Parity & Browser Studio Runtime

- **SysEx binary parity:** Bit-identical 163-byte VCED and 4,104-byte VMEM cartridge dumps between Python (`synth_match`) and TypeScript (`synth-match-core`), verified with Yamaha 2's-complement 7-bit checksums.
- **Waveform & solver parity across all 32 algorithms & expressive controls:** Max sample-level absolute difference `<1e-6` between Python and TypeScript across all 32 official DX7 topologies (including envelope-scaled self-feedback, multi-operator loops on Algorithms 4 and 6, active Pitch EGs, KLS across all 4 `-LIN/-EXP/+EXP/+LIN` curves, KRS `0..7`, and `0.30–1.00` velocity scaling).
- **Browser Studio** ([Playwright evidence](qa/frontend-review.json)). Chromium exercises the production build at 1280×900 and 390×844 (3×), including all 32 routing diagrams, touch and keyboard chords, a simulated WebMIDI port, and byte-exact VCED and VMEM round trips. The report records per-viewport solve times, target sizes and overflow. Warm solves on this host took 492–1137 ms for harp and bass in standard mode and 1.36–1.83 s for bass in Master mode. The phone viewport runs on the same desktop CPU.

Build the core and Studio before running the browser checks. Install the Python dependencies, Playwright with Chromium, and FFmpeg for the video. The timed review sheets also use Pillow 10.1 or later.

```bash
npm --prefix packages/synth-match-core run build
npm --prefix web run build
python3 web/qa/verify_ui.py
python3 bench/render_showcase_video.py --review-dir /tmp/synth-match-review
```
