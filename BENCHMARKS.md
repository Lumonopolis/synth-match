# synth-match Benchmarks

Reproduce the full 4-regime CPU benchmark (84 single-note targets + 32 held-out expressive multi-velocity/multi-octave notes):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=python:. python3 bench/run_benchmark.py
```

All measurements ran strictly CPU-only on a single thread (`OMP_NUM_THREADS=1`, macOS arm64, Python 3.14 / NumPy 2.4 / SciPy 1.17 + portable zero-dependency C99 SIMD fastcore with automatic pure-NumPy fallback; zero GPU/MPS; raw results in [`bench/results/benchmark_v2.json`](bench/results/benchmark_v2.json)). Wall-clock medians under `nice -n 10` are **`26–41 ms`** (`standard`), **`77–116 ms`** (`master`), and **`103 ms`** (5-layer expressive); TypeScript / Browser Studio (`packages/synth-match-core` with embedded 50.9 KiB freestanding WASM-SIMD128 compiled from the same C99 core, plus automatic pure-TS fallback) runs in **`28–48 ms`** (`standard`), **`86–147 ms`** (`master`), and **`131 ms`** (5-layer expressive). Deterministic evaluation budgets are `~280` evals (`standard`) and `~930` evals (`master`).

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
   - `synth_match` (`standard`, ~280 evals) vs `synth_match_master` (`master`, ~930 evals): Two-gear solver comparison (instant live preview vs deep 5-topology + Alternating Block Coordinate Descent ratio↔OL/EG refinement + `16 kHz` dual-STFT Studio Master polish).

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

- **Pitch detection:** Median error **0.82 cents**, p90 **2.98 cents**, **0/48 (0.0%)** octave slips (including sub-octave carriers and percussive Pitch-EG drop patches).

| Method | MR-STFT ↓ | pMel L1 ↓ | Log-Mel L1 ↓ | MFCC Cos ↑ | Env Corr ↑ | Median ms | Mean Evals |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sine_env` | 0.1000 | 0.2121 | 1.6436 | 0.9682 | 0.9220 | 5 | 1 |
| `nearest_bank` | 0.0805 | 0.1615 | 1.0411 | 0.9878 | 0.8413 | 6 | 1 |
| `blackbox_de` | 0.0670 | 0.1274 | 0.9626 | 0.9897 | 0.8584 | 503 | 240 |
| `synth_match_no_bank` | 0.0341 | 0.0517 | 0.5181 | 0.9970 | 0.9529 | 25 | 278 |
| `synth_match` (`standard`) | 0.0325 | 0.0504 | 0.5044 | 0.9970 | 0.9537 | 26 | 284 |
| **`synth_match_master`** | **0.0276** | **0.0429** | **0.4370** | **0.9987** | **0.9577** | **77** | 949 |

**Gain vs strongest baseline (`blackbox_de`):** Standard `-51.5%` MR-STFT / `-60.5%` pMel L1; **Master `-58.8%` MR-STFT / `-66.3%` pMel L1 / `-54.6%` Log-Mel L1** (`-65.7%` / `-73.4%` vs `nearest_bank`).

### Per-Family Breakdown (Regime 1: MR-STFT / pMel L1)

| Family (n=6 each) | `nearest_bank` | `blackbox_de` | `synth_match` | **`synth_match_master`** | Master MFCC / Env |
|---|---:|---:|---:|---:|---:|
| `bass` | 0.0281 / 0.0641 | 0.0217 / 0.0384 | 0.0145 / 0.0277 | **0.0124 / 0.0231** | 0.9998 / 0.9827 |
| `bell` | 0.0786 / 0.1635 | 0.0559 / 0.1102 | 0.0411 / 0.0770 | **0.0367 / 0.0684** | 0.9961 / 0.9938 |
| `brass` | 0.0596 / 0.0943 | 0.0666 / 0.0925 | 0.0354 / 0.0419 | **0.0288 / 0.0321** | 0.9997 / 0.9747 |
| `epiano` | 0.0240 / 0.0513 | 0.0244 / 0.0558 | 0.0114 / 0.0191 | **0.0108 / 0.0181** | 0.9997 / 0.9916 |
| `lead` | 0.1201 / 0.1892 | 0.1229 / 0.2097 | 0.0576 / 0.0684 | **0.0434 / 0.0591** | 0.9960 / 0.9846 |
| `organ` | 0.1758 / 0.4112 | 0.1219 / 0.2542 | 0.0253 / 0.0365 | **0.0221 / 0.0312** | 0.9993 / 0.7739 |
| `pad` | 0.1332 / 0.2479 | 0.0893 / 0.1634 | 0.0549 / 0.0847 | **0.0514 / 0.0793** | 0.9989 / 0.9647 |
| `pluck` | 0.0246 / 0.0707 | 0.0332 / 0.0949 | 0.0198 / 0.0478 | **0.0153 / 0.0318** | 0.9998 / 0.9952 |

*(Drawbar organ patches have near-flat step envelopes, making Pearson `Env Corr` sensitive to small release-slope differences despite `0.0221` MR-STFT and `0.9993` MFCC cosine.)*

---

## Regime 2: Out-of-Model Acoustic & Analog Targets (24 non-DX7 targets)

Band-limited subtractive saw/square/PWM voices with time-varying resonant SVF lowpass sweeps, Karplus–Strong plucked strings, modal percussion/bells, and multi-formant vocal/reed spectra.

- **Pitch detection:** Median error **1.26 cents**, p90 **10.74 cents**, **0/24 (0.0%)** octave slips.

| Method | MR-STFT ↓ | pMel L1 ↓ | Log-Mel L1 ↓ | MFCC Cos ↑ | Env Corr ↑ | Median ms | Mean Evals |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sine_env` | 0.3671 | 0.8406 | 4.2796 | 0.8514 | 0.9622 | 5 | 1 |
| `nearest_bank` | 0.3340 | 0.6437 | 3.0526 | 0.9173 | 0.8213 | 7 | 1 |
| `blackbox_de` | 0.2409 | 0.4491 | 1.9249 | 0.9373 | 0.8503 | 572 | 240 |
| `synth_match_no_bank` | 0.1390 | 0.2094 | 1.2044 | 0.9667 | 0.9692 | 28 | 269 |
| `synth_match` (`standard`) | 0.1365 | 0.2023 | 1.1770 | 0.9670 | 0.9710 | 31 | 275 |
| **`synth_match_master`** | **0.1150** | **0.1654** | **0.9022** | **0.9769** | **0.9693** | **90** | 905 |

**Gain vs strongest baseline (`blackbox_de`):** Standard `-43.3%` MR-STFT / `-55.0%` pMel L1; **Master `-52.3%` MR-STFT / `-63.2%` pMel L1 / `-53.1%` Log-Mel L1** (`-65.6%` / `-74.3%` vs `nearest_bank`).

### Per-Family Breakdown (Regime 2: MR-STFT / pMel L1)

| Family | `nearest_bank` | `blackbox_de` | `synth_match` | **`synth_match_master`** | Master MFCC / Env |
|---|---:|---:|---:|---:|---:|
| `analog_bass` (2) | 0.2662 / 0.6195 | 0.1832 / 0.3842 | 0.1294 / 0.1878 | **0.1050 / 0.1542** | 0.9627 / 0.9779 |
| `analog_brass` (1) | 0.5119 / 0.7717 | 0.4009 / 0.5823 | 0.2492 / 0.2772 | **0.2313 / 0.2532** | 0.9882 / 0.9239 |
| `analog_flute` (1) | 0.1302 / 0.1745 | 0.0660 / 0.0765 | 0.0450 / 0.0446 | **0.0328 / 0.0389** | 0.9902 / 0.9671 |
| `analog_lead` (2) | 0.4345 / 0.7056 | 0.3066 / 0.4450 | 0.2216 / 0.2868 | **0.1874 / 0.2517** | 0.9633 / 0.9558 |
| `analog_pad` (1) | 0.4197 / 0.6120 | 0.3517 / 0.5214 | 0.2601 / 0.2986 | **0.2286 / 0.3024** | 0.9673 / 0.8418 |
| `analog_pluck` (1) | 0.1930 / 0.4132 | 0.1071 / 0.1655 | 0.0646 / 0.1021 | **0.0655 / 0.0939** | 0.9881 / 0.9941 |
| `modal_perc` (6) | 0.1670 / 0.2698 | 0.0837 / 0.1613 | 0.0347 / 0.0573 | **0.0324 / 0.0429** | 0.9974 / 0.9993 |
| `organ_wind` (5) | 0.5746 / 1.1004 | 0.5101 / 1.0264 | 0.2572 / 0.3947 | **0.1986 / 0.2934** | 0.9390 / 0.9582 |
| `plucked_string` (5) | 0.2970 / 0.7412 | 0.1648 / 0.3351 | 0.0921 / 0.1732 | **0.0856 / 0.1491** | 0.9963 / 0.9766 |

**Key analog subtractive wins (`synth_match_master`):** `oom_sub_moog_bass` (`Alg 5, FB=6`, `0.1289` MR-STFT, `0.968` Env), `oom_sub_acid_sq` (`Alg 5, FB=7`, `0.0812` MR-STFT, `0.988` Env), `oom_sub_hollow_sq` (`Alg 7, FB=0`, `0.1036` MR-STFT, `0.979` MFCC), `oom_sub_saw_pluck` (`Alg 20, FB=7`, `0.0655` MR-STFT, `0.988` MFCC), `oom_sub_juno_brass` (`Alg 22, FB=7`, `0.2313` MR-STFT, `0.988` MFCC).

---

## Regime 3: Real Recorded CC0 Studio Audio (12 WAVs, 44.1 / 48 kHz)

Real acoustic & hardware recordings with natural room tails, subtle pitch/transient imperfections, and non-stationary breath/tremulant fluctuations (`sgossner/VCSL`, CC0-1.0).

- **Pitch detection:** Median error **1.67 cents**, p90 **9.66 cents**, **0/12 (0.0%)** octave slips (SWIPE-Terhardt virtual-pitch resolution locks `real_tubular_bell_c3` cleanly onto its `261.63 Hz` C4 strike tone within `2.6 cents`; across all 84 targets: **0/84 = 0.0%** octave slips).

| Method | MR-STFT ↓ | pMel L1 ↓ | Log-Mel L1 ↓ | MFCC Cos ↑ | Env Corr ↑ | Median ms | Mean Evals |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sine_env` | 0.5043 | 0.9444 | 6.2883 | 0.8752 | 0.8799 | 6 | 1 |
| `nearest_bank` | 0.4387 | 0.7140 | 3.9925 | 0.9323 | 0.4598 | 8 | 1 |
| `blackbox_de` | 0.3620 | 0.5269 | 2.9433 | 0.9497 | 0.7930 | 686 | 240 |
| `synth_match_no_bank` | 0.2840 | 0.3662 | 1.9208 | 0.9605 | 0.9057 | 39 | 277 |
| `synth_match` (`standard`) | 0.2840 | 0.3435 | 2.0308 | 0.9664 | 0.9086 | 41 | 282 |
| **`synth_match_master`** | **0.2768** | **0.3098** | **1.6233** | **0.9631** | **0.9227** | **116** | 935 |

**Gain vs strongest baseline (`blackbox_de`):** Standard `-21.6%` MR-STFT / `-34.8%` pMel L1; **Master `-23.5%` MR-STFT / `-41.2%` pMel L1 / `-44.8%` Log-Mel L1** (`-36.9%` / `-56.6%` vs `nearest_bank`).

### Per-Recording Results (Regime 3 — `synth_match_master`)

| Recording (CC0-1.0) | Family | Alg / FB | MR-STFT ↓ | pMel L1 ↓ | MFCC Cos ↑ | Env Corr ↑ |
|---|---|---|---:|---:|---:|---:|
| `real_concert_harp_a4` | plucked | 22 / 6 | 0.0813 | 0.1333 | 0.9879 | 0.9727 |
| `real_marimba_c4` | mallet_bell | 1 / 7 | 0.0817 | 0.1004 | 0.9925 | 0.9852 |
| `real_upright_c3` | piano | 32 / 2 | 0.1004 | 0.2257 | 0.9764 | 0.9933 |
| `real_steinway_c3` | piano | 5 / 5 | 0.1417 | 0.2153 | 0.9774 | 0.9964 |
| `real_harpsichord_c3` | plucked | 22 / 7 | 0.2056 | 0.2618 | 0.9884 | 0.9869 |
| `real_strumstick_a3` | plucked | 7 / 5 | 0.2101 | 0.3039 | 0.9556 | 0.9794 |
| `real_tx81z_ep_c3` | fm_hardware | 7 / 5 | 0.2206 | 0.1613 | 0.9678 | 0.9930 |
| `real_tx81z_clavi_c3` | fm_hardware | 5 / 7 | 0.3304 | 0.5385 | 0.9219 | 0.9982 |
| `real_pipe_organ_a3` | organ | 22 / 6 | 0.3765 | 0.3571 | 0.9692 | 0.5404 |
| `real_tubular_bell_c3` | mallet_bell | 22 / 7 | 0.4760 | 0.7378 | 0.9244 | 0.9778 |
| `real_recorder_c4` | woodwind | 22 / 7 | 0.4857 | 0.3308 | 0.9708 | 0.7085 |
| `real_tenor_sax_c3` | brass_reed | 5 / 7 | 0.6115 | 0.3515 | 0.9253 | 0.9411 |

*(Pipe organ and alto recorder exhibit natural wind/tremulant amplitude modulation during sustained holds that a 4-stage DX7 EG smooths over, lowering `Env Corr` while `MFCC Cos` stays `0.969–0.971`; tubular bell has dense non-integer strike chimes above the 6-operator limit.)*

---

## Regime 4: Expressive Multi-Velocity & Multi-Octave Cloning (8 instruments, 32 held-out notes)

Evaluates generalization to **strictly unseen `(midi, velocity)` combinations** `(base±12, pp=0.30)` and `(base±12, mf=0.65)` across 8 expressive DX7 instruments (`epiano`, `brass`, `bass`, `bell`, `pluck`, `clav`, `pad`, `reed`) with non-zero velocity sensitivity (`KVS 1–6`), keyboard level scaling (`KLS 10–50`), and keyboard rate scaling (`KRS 0–4`).

| Method | Held-Out MR-STFT ↓ | Held-Out pMel L1 ↓ | Dyn Range MAE ↓ | Median ms |
|---|---:|---:|---:|---:|
| `static_single` (no KVS/KLS/KRS) | 0.0321 | 0.0593 | 3.83 dB | 25 |
| `calibrated_single` (1-note auto-calibration) | 0.0242 (`-24.7%`) | 0.0437 (`-26.3%`) | 0.67 dB (`5.7×`) | 25 |
| **`expressive_multilayer`** (`fit_expressive_patch`, 5 layers) | **0.0213 (`-33.8%`)** | **0.0358 (`-39.6%`)** | **0.30 dB (`12.8×`)** | **103** |

## Cross-Language Parity & Browser Studio Runtime

- **SysEx binary parity:** Bit-identical 163-byte VCED and 4,104-byte VMEM cartridge dumps between Python (`synth_match`) and TypeScript (`synth-match-core`), verified with Yamaha 2's-complement 7-bit checksums, including end-to-end `fit_patch` ↔ `fitPatch` `.syx` identity in both `standard` and `master` modes.
- **Waveform & solver parity across all 32 algorithms & expressive controls:** Max sample-level absolute difference `<1e-6` (`2.84e-8` on CC0 concert harp in Chromium) between Python and TypeScript across all 32 official DX7 topologies (including envelope-scaled self-feedback, multi-operator loops on Algorithms 4 and 6, active Pitch EGs, KLS across all 4 `-LIN/-EXP/+EXP/+LIN` curves, KRS `0..7`, and `0.30–1.00` velocity scaling).
- **Browser Studio** ([Playwright evidence](qa/frontend-review.json)). Chromium exercises the production build at 1280×900 and 390×844 (3×), including all 32 routing diagrams, touch and keyboard chords, a simulated WebMIDI port, and byte-exact VCED and VMEM round trips. The report records per-viewport solve times, target sizes and overflow. Warm solves inside the WASM-SIMD128 Web Worker on this host took **`33–52 ms`** for harp and bass in `standard` mode and **`99–112 ms`** for bass in `Master` mode (`0` console/page/HTTP errors). The phone viewport runs on the same desktop CPU.

Build the core and Studio before running the browser checks. Install the Python dependencies, Playwright with Chromium, and FFmpeg for the video. The timed review sheets also use Pillow 10.1 or later.

```bash
npm --prefix packages/synth-match-core run build
npm --prefix web run build
python3 web/qa/verify_ui.py
python3 bench/render_showcase_video.py --review-dir /tmp/synth-match-review
```
