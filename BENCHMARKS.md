# Benchmarks & Evaluation Methodology

All results below are measured on **real measured room impulse responses** or **real simultaneous multi-microphone location recordings**, with zero overlap between calibration, development, and held-out test rooms or speakers. Run `python3 bench/fetch_corpora.py` to populate `bench/data_cache/` with the primary open-license corpora (pass `--include-legacy-eval` only if reproducing the local research-evaluation continuity suites).

## Datasets & License Hygiene

### Primary Open-License Corpora (Used for Shipped Demos & Primary Open Benchmarks)

- **[`Lumonopolis/openrir-ccby`](https://huggingface.co/datasets/Lumonopolis/openrir-ccby)** (`CC-BY-4.0` / `MIT`, primary-verified real measured RIRs across Aachen AIR, BUT ReverbDB, Darmstadt/Helsinki, Homula-RIR, IEEE ACE, TH Köln, and TU Ilmenau):
  - `openrir_ccby_test` (`n = 20` held-out test rooms, `RT60 ∈ [0.43, 3.16 s]`, `DRR ∈ [-10.3, +12.9 dB]`): reproducible via `PYTHONPATH=python:. python3 bench/evaluate_openrir.py`.
  - All shipped Studio presets (`web/public/demos/*.mp3`), the showcase film (`docs/assets/room-match-showcase.mp4`), and audio demos (`docs/assets/showcase-demo.mp3`, `docs/assets/ab-demo.mp3`) are rendered exclusively from four native `48 kHz` `CC-BY-4.0` rooms (`tu_ilmenau_srir__h1527__0001`, `tu_ilmenau_srir__h3520__0000`, `th_koeln_srir__classroom__0004`, `ieee_ace__office_2__0000`) paired with OpenSLR LibriSpeech `test-clean`.
- **OpenSLR LibriSpeech `test-clean`** (`CC-BY-4.0`): 11 active paired speakers (5 strictly in calibration/`dev`; 6 disjoint speakers strictly in `test`). Every case pairs two distinct utterances from the same speaker (same actor, different lines), mismatched studio vs. location microphone EQ (`bright_condenser`/`flat` → `lav_chest`/`boom_shotgun`/`warm_dynamic`/`flat`), and colored stationary ambient beds at `22–34 dB` SNR.

### Real Simultaneous Multi-Microphone Location Dialogue (`n = 24`)

- **AMI Meeting Corpus** (`edinburghcstr/ami`, `CC-BY-4.0`, `n = 16` pairs across rooms `ES2004`, `EN2002`, `IS1009`, `TS3003`): simultaneous close headset (`IHM`) matched into distant tabletop array (`SDM`) using disjoint utterance slices from the same speaker in the same live room (`9.1–18.9 dB` reference SNR, real non-stationary conference noise, table claps, and mic bleed).
- **ICSI Meeting Corpus** (`n = 8` pairs across rooms `Bdb001`, `Bns001`, `Bro003`): simultaneous close headset matched into distant tabletop `PZM` microphone (`6.5–11.6 dB` reference SNR / `6.8–16.2 dB` target SNR, including real `5.8 kHz` equipment whine).

### Legacy Research-Evaluation-Only Corpora (Local Eval Continuity Only — Never Redistributed)

- **MIT Acoustical Reverberation Scene Statistics Survey** (Traer & McDermott, PNAS 2016; no open redistribution license — local research evaluation only, zero audio shipped or redistributed): 137 indoor rooms (`RT60 ∈ [0.16, 2.30 s]`, `DRR ∈ [-8.0, +10.5 dB]`; 113 disjoint calibration/`dev` rooms + 24 strictly held-out `test_mit` rooms).
- **OpenAIR Library, University of York** (`test_openair`, 4 held-out spaces used strictly for local research evaluation continuity — zero audio shipped or redistributed): `r1-nuclear-reactor-hall` (`CC-BY-4.0`), `usina-del-arte-symphony-hall` (`CC-BY-SA-3.0`), `terrys-typing-room` (unverified per-object license), and `stairway-university-york` (unverified per-object license).

## Primary Open-License Held-Out Test (`Lumonopolis/openrir-ccby`, `n = 20` Rooms, `16 kHz`)

Reproducible via `PYTHONPATH=python:. python3 bench/evaluate_openrir.py`. Raw JSON saved in [`bench/results/openrir_ccby_test.json`](bench/results/openrir_ccby_test.json).

| Method | Log-Mel L1 ↓ | Perceptual Mel L1 ↓ | STFT L1 ↓ | Cross-Utt LTAS Shape vs GT (dB) ↓ | RMS Err (dB) ↓ |
|---|---:|---:|---:|---:|---:|
| `dry_unprocessed` | 1.2950 | 0.7696 | 0.1149 | 5.98 | 1.17 |
| `eq_only` | 1.2250 | 0.6580 | 0.0930 | 3.15 | 1.34 |
| `eq_plus_tone` | 0.5640 | 0.4728 | 0.0886 | 2.92 | 1.33 |
| `eq_fixed_reverb` (`RT60=0.45s, DRR=+6dB`) | 0.4324 | 0.3648 | 0.0829 | **2.89** | 0.99 |
| **`room_match` v6** | **0.3706** | **0.3122** | **0.0774** | 2.97 | **0.92** |

- **Log-Mel L1 reduction:** **-69.7%** vs. `eq_only` and **-34.3%** vs. `eq_plus_tone`.
- **Wins vs. `eq_fixed_reverb`:** **18 / 20** primary-verified held-out rooms.
- **Acoustic estimation accuracy:** **19.3%** subband / **20.6%** broadband `RT60` median relative error; `3.88 dB` `DRR` MAE (includes extreme `-9.6` to `-10.3 dB` `DRR` BUT ReverbDB spaces).

## Real Simultaneous Location Dialogue Benchmark (`AMI + ICSI`, `n = 24`, `16 kHz`)

Raw JSON saved in [`bench/results/real_dialogue_v6_test.json`](bench/results/real_dialogue_v6_test.json) (prior v5 baseline receipt: [`bench/results/real_dialogue_v5_baseline.json`](bench/results/real_dialogue_v5_baseline.json)). Evaluates real close-mic speech matched directly against simultaneous real distant-mic recordings (never convolved with synthetic RIRs):

| Suite & Method | Log-Mel L1 ↓ | Perceptual Mel L1 ↓ | STFT L1 ↓ | LTAS Shape (dB) ↓ | Pause RMS Bias (dB) ↓ | Wins vs `eq_fixed_reverb_tone` |
|---|---:|---:|---:|---:|---:|---:|
| **Combined (`n = 24`) — `dry_unprocessed`** | 1.1898 | 0.8841 | 0.0155 | 4.37 | -5.82 | — |
| Combined (`n = 24`) — `eq_only` | 1.1186 | 0.8365 | 0.0158 | 3.78 | -5.00 | — |
| Combined (`n = 24`) — `eq_plus_tone` | **0.4670** | **0.4065** | **0.0144** | **2.14** | **+0.35** | — |
| Combined (`n = 24`) — `eq_fixed_reverb_tone` | 0.4763 | 0.4156 | 0.0152 | 2.36 | +0.97 | — |
| Combined (`n = 24`) — `room_match` v5 *(prior)* | 0.4908 | 0.4292 | 0.0153 | 2.57 | +1.06 | 8 / 24 |
| **Combined (`n = 24`) — `room_match` v6** | **0.4672** | 0.4077 | 0.0148 | 2.31 | **+0.53** | **17 / 24** |
| **AMI `IHM → SDM` (`n = 16`) — `eq_plus_tone`** | 0.4562 | 0.3991 | **0.0147** | **2.26** | -0.34 | — |
| AMI `IHM → SDM` (`n = 16`) — `eq_fixed_reverb_tone` | 0.4505 | 0.3946 | 0.0155 | 2.40 | +0.51 | — |
| **AMI `IHM → SDM` (`n = 16`) — `room_match` v6** | **0.4477** | **0.3923** | 0.0151 | 2.42 | **-0.18** | **10 / 16** |
| **ICSI `Headset → PZM` (`n = 8`) — `eq_plus_tone`** | **0.4887** | **0.4212** | **0.0139** | **1.90** | **+1.73** | — |
| ICSI `Headset → PZM` (`n = 8`) — `eq_fixed_reverb_tone` | 0.5281 | 0.4577 | 0.0145 | 2.26 | +1.90 | — |
| **ICSI `Headset → PZM` (`n = 8`) — `room_match` v6** | 0.5063 | 0.4385 | 0.0142 | 2.09 | +1.94 | **7 / 8** |

### SNR-Stratified Real-Dialogue Operating Curve (`n = 24`)

| Reference SNR Slice | `n` | `eq_plus_tone` LM ↓ | `eq_fixed_reverb_tone` LM ↓ | **`room_match` v6 LM ↓** | Mean Est `RT60` | Pause Bias |
|---|---:|---:|---:|---:|---:|---:|
| `>= 14 dB` (clean-to-moderate location) | 9 | 0.4497 | 0.4489 | **0.4320** | 0.45 s | -0.59 dB |
| `11–14 dB` (noisy conference room) | 6 | 0.4635 | 0.4605 | **0.4564** | 0.46 s | -0.55 dB |
| `< 11 dB` (heavy ambient floor) | 9 | **0.4867** | 0.5144 | 0.5096 *(v5: 0.5519)* | 0.41 s *(v5: 0.76 s)* | +2.36 dB |

### Real-Dialogue Head-to-Head vs. `sebedard-creator/Mimetic` (`n = 7` Resolved Subset, CPU)

| Method (`n = 7` AMI + ICSI Real Simultaneous Pairs) | Log-Mel L1 ↓ | Perceptual Mel L1 ↓ | STFT L1 ↓ | LTAS Shape (dB) ↓ | Median CPU Solve |
|---|---:|---:|---:|---:|---:|
| `Mimetic` shipped (`Rec-RIR` + Match EQ, no room tone) | 1.1307 | 0.8175 | 0.0139 | 3.60 | 215.3 s |
| `eq_fixed_reverb_tone` | 0.4473 | 0.3828 | 0.0128 | 2.15 | — |
| `eq_plus_tone` | 0.4433 | 0.3790 | 0.0123 | **1.85** | — |
| **`room_match` v6** | **0.4388** *(v5: 0.4642)* | 0.3760 | 0.0125 | 2.02 | **184 ms (`1,168×` faster)** |
| `Mimetic` + `room_match` room tone | **0.4262** | **0.3641** | **0.0121** | 1.96 | 215.3 s |

- `room_match` v6 beats shipped `Mimetic` on **7 / 7** real-dialogue clips, beats both `eq_plus_tone` and `eq_fixed_reverb_tone`, and narrows the gap to `Mimetic` + room tone to `0.0126` Log-Mel L1 at `1,168×` faster CPU latency (`215.3 s` median across the `n = 7` GT subset; `214.9 s` across all 8 attempted clips including a 2 s stress clip).

## Legacy Research-Evaluation Continuity Suites (`v6`)

### Held-Out Dry-ADR Test (`n = 28` MIT + OpenAIR Rooms, `16 kHz`)

Reproducible locally with `--include-legacy-eval` via `PYTHONPATH=python:. python3 bench/evaluate_gate1.py test --details`. Raw JSON: [`bench/results/gate1_test.json`](bench/results/gate1_test.json) and [`bench/results/gate1_dev.json`](bench/results/gate1_dev.json).

| Method | Log-Mel L1 ↓ | Perceptual Mel L1 ↓ | STFT L1 ↓ | LTAS vs Ref (dB) ↓ | Cross-Utt LTAS Shape vs GT (dB) ↓ | RMS Err (dB) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `dry_unprocessed` | 1.1457 | 0.6461 | 0.0934 | 6.26 | 4.68 | 1.27 |
| `eq_only` | 1.1734 | 0.5853 | 0.0720 | 2.75 | 2.78 | 1.29 |
| `eq_plus_tone` | 0.4717 | 0.3900 | 0.0683 | **2.63** | **2.31** | 1.29 |
| `eq_fixed_reverb` (`RT60=0.45s, DRR=+6dB`) | 0.4202 | 0.3477 | 0.0704 | 2.76 | 2.36 | 1.32 |
| **`room_match` v6** | **0.3435** | **0.2814** | **0.0622** | 2.68 | 2.39 | **1.16** |

- **Log-Mel L1 reduction:** **-70.7%** vs. `eq_only` and **-27.2%** vs. `eq_plus_tone` (**-20.7%** on `test_mit`, **-49.9%** on `test_openair`).
- **Wins vs. `eq_fixed_reverb`:** **25 / 28** held-out rooms (**21 / 24** `test_mit`, **4 / 4** `test_openair`).
- **Acoustic estimation & comb ripple:** **13.9%** broadband / **15.5%** subband `RT60` median relative error, `2.50 dB` `DRR` MAE, median `5.73 dB` early-IR comb ripple, `0.20×` 60 s loop seam step ratio, `154 ms` 10 s solve.

### Held-Out `48 kHz` `2.0 s` Short-Splice Stress Benchmark (`n = 28` Rooms)

Reproducible via `PYTHONPATH=python:. python3 bench/evaluate_short_splice.py test` ([`bench/results/short_splice_test.json`](bench/results/short_splice_test.json)):

| Metric (`48 kHz`, `n = 28` Held-Out Rooms) | Raw Pickup vs. Oracle | **`room_match` v6 vs. Oracle** |
|---|---:|---:|
| Log-Mel L1 ↓ | 1.7960 | **0.3776 (-79.0%)** |
| Cross-Utt LTAS Shape RMSE ↓ | 4.76 dB | **2.63 dB** |
| Max `|EQ Δ|` (Median / Worst across 28 rooms) | — | **6.70 dB / 9.75 dB (0 rail pins)** |
| Subband `RT60` Med Rel Err (`4 kHz` / `8 kHz`) | — | **19.4% / 23.5%** |
| High-Frequency `RT60` Inversions (`8 kHz > mid`) | — | **0 / 28** |
| Active Speech RMS MAE ↓ | — | **0.96 dB** |
| `4–10 kHz` HF Balance MAE ↓ | — | **2.45 dB** |
| `DRR` MAE / `C50` MAE ↓ | — | **2.48 dB / 2.40 dB** |

### Held-Out Boxy-Pickup De-Room → Re-Room Benchmark (`n = 20` Room Pairs)

Reproducible via `PYTHONPATH=python:. python3 bench/evaluate_deroom.py test` ([`bench/results/deroom_test.json`](bench/results/deroom_test.json)):

| Method | Log-Mel L1 ↓ | STFT L1 ↓ | Wins vs No-De-Room | Real Dialogue Target Wins (`n=15`) |
|---|---:|---:|---:|---:|
| Raw boxy pickup (unmatched) | 0.8126 | — | — | — |
| `room_match` v6 (no De-Room) | 0.5675 | 0.0779 | — | — |
| **`room_match` v6 (Blind WPE De-Room → Re-Room)** | **0.4810 (-15.2% vs no-De-Room / -40.8% vs raw)** | **0.0727 (-6.7%)** | **19 / 20** | **15 / 15 (100%)** |

- The single tiny miss (`+0.0019` Log-Mel) targets the extreme `3.61 s` `r1-nuclear-reactor-hall`. On all **15 / 15 (100%)** realistic dialogue target rooms (up to `2.34 s`), De-Room → Re-Room improves every pair.

## v1 → v6 Physics Ablation (Zero Test-Set Tuning)

- **v2:** Schroeder power-domain MTF (`env_cv`), multi-scale censored monotonic decay (`64 / 120 / 224 ms`), `4096`-FFT long-term log-spectrum cepstrum (`14–120 ms`), `C50`-gated hall-aware `RT60` fusion, and exact `(DRR, C50)` IR synthesis.
- **v3:** Band-split causal minimum-phase homomorphic specular early reflections + BWF `bext` `TimeReference`, 2-ch Boom+Lav, `wet-only` stem, CLI `batch`.
- **v4:** Auto-gated blind variance-normalized **STFT-WPE De-Room → Re-Room**, living non-stationary room-tone synthesis, and native C++17 DAW plugins (`CLAP + VST3 + AUv2 + ARA2`).
- **v5:** Upper-half trimmed log-mean LTAS + duration-adaptive Tikhonov-smoothed EQ, Empirical-Bayes subband `RT60` with physical Sabine/ISO-9613 HF absorption prior (`0/28` HF inversions), pause-invariant `log_std` + split-half unbiased cepstral ripple `rip_u_db`, strict ISO-3382 `2.8–56 ms` early-homomorphic window, and sibilant-immune minimum-statistics ambient PSD.
- **v6:** Four targeted real-location-dialogue fixes implemented at full parity across Python, TypeScript, and C++17 (`RMM4` state with `RMM2`/`RMM3` migration):
  1. **Low-SNR (`< 18 dB`) noise-floor compensation:** partial noise subtraction in `log_std` (`0.50 * I_amb`, `0.20` floor) and censored decay slopes (`0.90 * I_amb`), unbiased ripple floor `0.63` (capping synthetic noise blow-up at `+2 dB`), and analytical `snr_conf` gating on `log_std`, `wpe48`, `DRR`, and `w_hall` — eliminating hollow `0.94–1.41 s` wet-hall hallucinations on noisy `< 14 dB` recordings with zero shift at `SNR >= 18 dB`.
  2. **Stationary-verified energy-conserving room-tone mix (`bed_mix_scale`):** measures stationary direct-path source ADR noise floor on `adr_eq` (without synthesized reverb tail) and scales the mixed room-tone bed (`>= 0.35`) to conserve target pause RMS while keeping exported `room_tone_bed` at full level — halving real-dialogue pause bias (`+1.06 → +0.53 dB`).
  3. **Broadband-impulse transient rejection:** spectral-flatness (`SFM > 0.06`, `> p90 + 6 dB`) frame masking plus `50–92%` trimmed upper-half LTAS averaging and `+12 dB` `p95` speech-RMS impulse guard — rejecting table claps without clipping emphatic vowels.
  4. **Up-to-`8 kHz` narrowband tonal synthesis:** widens tonal hum detection from `4 kHz` to `min(8000, 0.45 * sr)` with prominence ranking (`mean_psd * 1e-3` floor) so `5.8 kHz` equipment whine is no longer masked behind `50/60 Hz` HVAC rumble.

| Split | Version | Log-Mel L1 ↓ | STFT L1 ↓ | Wins vs `eq_fixed_reverb` | Subband RT60 Med Rel Err | DRR MAE (dB) |
|---|---|---:|---:|---:|---:|---:|
| `dev` (`n=16` MIT) | v5 | 0.3098 | 0.0501 | 12/16 | 16.7% (`17.8%` broadband) | 1.75 |
| `dev` (`n=16` MIT) | **v6** | **0.3126** | **0.0502** | **12/16** | **16.7%** (`17.8%` broadband) | **1.80** |
| `test_mit` (`n=24` MIT) | v5 | 0.3402 | — | 21/24 | 15.5% | 2.30 |
| `test_mit` (`n=24` MIT) | **v6** | **0.3394** | — | **21/24** | **15.5%** | **2.30** |
| `test_openair` (`n=4` York halls) | v5 | 0.3677 | — | 4/4 | 20.5% | 3.52 |
| `test_openair` (`n=4` York halls) | **v6** | **0.3677** | — | **4/4** | **20.8%** | **3.71** |
| **`test` Combined (`n=28`)** | v1 | 0.3823 | — | 15/28 | 17.8% | 3.71 |
| **`test` Combined (`n=28`)** | v2 | 0.3472 | 0.0637 | 22/28 | 16.1% | 2.94 |
| **`test` Combined (`n=28`)** | v3 | 0.3427 | 0.0605 | 23/28 | 16.1% | 2.94 |
| **`test` Combined (`n=28`)** | v4 | 0.3429 | 0.0605 | 23/28 | 16.1% | 2.94 |
| **`test` Combined (`n=28`)** | v5 | 0.3441 | 0.0622 | 25/28 | 15.5% (`14.3%` broadband) | 2.48 |
| **`test` Combined (`n=28`)** | **v6** | **0.3435** | **0.0622** | **25/28** | **15.5%** (`13.9%` broadband) | **2.50** |

### Per-Hall Legacy OpenAIR Breakdown (`test_openair`, `n=4`, Local Eval Only)

| Room (`48 kHz` real measured IR) | True RT60 → Est | True DRR → Est | Log-Mel (`eq_only → eq+tone → v6`) |
|---|---:|---:|---:|
| `r1-nuclear-reactor-hall` | `3.61 s → 2.80 s` | `-7.4 dB → -3.6 dB` | `1.829 → 0.862 → 0.421` |
| `terrys-typing-room` | `2.34 s → 1.67 s` | `-5.1 dB → -4.7 dB` (**+0.5 dB**) | `1.177 → 0.616 → 0.302` |
| `usina-del-arte-symphony-hall` | `1.91 s → 2.02 s` | `-9.8 dB → -2.4 dB` | `1.995 → 0.817 → 0.368` |
| `stairway-university-york` | `1.04 s → 0.85 s` | `-3.1 dB → +0.1 dB` | `1.133 → 0.642 → 0.380` |

## Native DAW Plugin (`CLAP + VST3 + AUv2 + ARA2`) & REAPER 7.79 Verification

Reproducible via `cmake -S plugin -B plugin/build -DCMAKE_BUILD_TYPE=Release && cmake --build plugin/build -j && python3 plugin/tests/verify_reaper.py --save bench/results/plugin_reaper_verify.json`. Raw receipt: [`bench/results/plugin_reaper_verify.json`](bench/results/plugin_reaper_verify.json).

- **Architecture & License Hygiene:** 100% permissive C++17 (`free-audio/clap` 1.2.9 MIT, `free-audio/clap-wrapper` v0.18.0 MIT, `vst3sdk` v3.8.0 MIT, `AudioUnitSDK` 1.1.0 Apache-2.0, `Celemony/ARA_SDK` 2.3.0 Apache-2.0; zero GPLv3). Zero locks or heap allocations on the real-time audio thread (`plug_process`), unbounded lock-free Treiber-stack retirement, atomic `ReadyEngine` swap with 20 ms equal-power crossfade, native macOS CoreGraphics/AppKit UI, backward-compatible `RMM4` state serialization (migrating legacy `RMM2` and `RMM3` chunks cleanly and carrying unit-gain `src_noise_floor_p` so `bed_mix_scale` recomputes live whenever `Room Tone`, `Match Level`, or `Reverb` changes), exact single-`tanh` `scale_eq_delta_db` scaling, and lock-free atomic snapshot ARA2 `DocumentController` + `AudioSource` + `PlaybackRenderer` timeline rendering.
- **Core DSP & v6 Unit Verification (`room_match_cpp_test`):** `PartitionedConvolver` achieves **`3.020e-14`** max error vs. offline `fft_convolve`; causal `OnlineDereverbWpe` verifies exact impulse latency (`384` @ 16 kHz / `768` @ 48 kHz) and suppresses reverberant inter-syllabic tails by **`2.69 dB`**; v6 unit tests pass low-SNR stability (`rt60 = 0.54 s`, `drr = +2.6 dB`), noisy-ADR `bed_mix_scale` attenuation (`0.940`) + live `build_dsp_snapshot` recomputation across `Room Tone` (`0%`/`100%`/`200%`), `Match Level`, and `Reverb` changes, table-clap LTAS robustness (`1.16 dB` max shift), and `5.85 kHz` whine preservation (`+30.0 dB` prominence).
- **C++ ↔ Python 48 kHz De-Room Parity (CC-BY-4.0 Lecture Hall `H1527` + Boxy `H3520`):** `0.00017 s` RT60 diff, `0.0006 dB` DRR diff, `0.0009 dB` C50 diff, `0.0002 dB` source WPE diff, `0.275 dB` matched RMS diff (different stochastic tail PRNGs), **`183.5 ms`** full C++ 48 kHz De-Room + Match solve.
- **Direct CLAP & Steinberg VST3 Host Verification (`clap-host-verify` / `vst3-host-verify`):** Both `RoomMatch.clap` and `RoomMatch.vst3` achieve **`151.86 dB` SNR** (`max_err = 1.490e-08`), reject truncated/NaN/mismatched-vector corrupt states, migrate legacy `RMM2` and `RMM3` states cleanly, verify `RMM4` `src_noise_floor_p` save/load round-trip and live room-tone attenuation (`0.50×` target ratio), continuous `Match EQ` `0/50/100/150%` scaling, active `OnlineDereverbWpe` (`lat=768`), macOS Cocoa GUI lifecycle cleanup, live Sidechain Bus 1 Learn (`diff_rms = 0.1016`), and ARA2 mono-bus timeline rendering (`ARAFactory = Room Match`).
- **Native Apple CoreAudio AUv2 Verification (`auv2-host-verify`):** `RoomMatch.component` passes `AudioToolbox` `AudioComponentRegister` → `AudioUnitInitialize` (`10` params) → `AudioUnitRender = 0` → `ARA2 = Room Match`.
- **Live REAPER `7.79/macOS-arm64` Verification:** Isolated `-cfgfile` + `-batchconvert` render on primary-verified `CC-BY-4.0` `48 kHz` Lecture Hall audio confirms REAPER scans and indexes BOTH `RoomMatch.clap` and `RoomMatch.vst3`, renders `RoomMatch.clap` with learned `RMM4` state at **`129.48 dB` SNR** (`max_err = 1.192e-07`, `-0.21 dB` RMS diff vs. Python CLI), renders `RoomMatch.clap` with active Online RLS-WPE state (`diff_rms = 0.0795`), and instantiates/renders `RoomMatch.vst3` cleanly.

## Speed, Parity & Artifact Checks

- **Python ↔ TypeScript Parity (`packages/room-match-core/tests/parity.test.mjs`, `6/6` pass; `python/tests/test_room_match.py`, `13/13` pass):**
  - At `16 kHz`: `< 1e-10` across `wpe48_db`, `env_cv`, `log_std`, `c4_14_db`, `c32_db`, `c64_db`, `rip_hi_db`, `rip_u_db`, `rt_ml120`, `rt_ml224`, `rt60_speech_mean`, `drr_db`, `c50_db`, `ambient_mod_db`, `ltas_db` (including table-clap transient inputs), all `896` `early_hom_16k` samples, all `29` `modal_db` points, `dereverbWpe`, and all `1024` `eq_fir` taps.
  - At `48 kHz`: `< 0.05 dB` on `wpe48_db`/`drr_db`/`c50_db` and `< 0.01 s` on `rt60_speech_mean`.
- **Solve Latency (CPU-only Apple Silicon under `nice -n 10`):**
  - Python `16 kHz` 10 s clip: `154 ms` (`gate1_test.json`, `140 ms` `dev`); C++ native `48 kHz` full match + WPE (`plugin_reaper_verify.json`): `183 ms`.
  - Pure TypeScript / Node V8 (`@lumonopolis/room-match`): `< 1000 ms` CPU & wall on 10 s `48 kHz` dry solves, `< 1000 ms` wall with full 48 kHz WPE De-Room active, and `< 500 ms` CPU on cached slider render.
- **Showcase Video & Audio Artifacts (100% `CC-BY-4.0` OpenRIR + LibriSpeech):** Frame-exact `30 fps` `1280×720` architectural-survey Studio showcase film ([`docs/assets/room-match-showcase.mp4`](docs/assets/room-match-showcase.mp4), `44.53 s`, H.264 Main `yuv420p` + `48 kHz` AAC, `+faststart`, reproducible via `bench/render_showcase_video.py`) plus `< 4.5 MB` animated WebP preview ([`docs/assets/room-match-showcase.webp`](docs/assets/room-match-showcase.webp)) featuring **Boxy Small Room (`H3520`) → Lecture Hall (`H1527`)** `De-Room → Re-Room`, **Boom-to-Lav Cut + Living Room-Tone Bridge (`TH Köln Classroom`)**, and **Doc Studio Pickup Fix (`IEEE ACE Office 2`)**; standalone `45.6 s` audio mix in [`docs/assets/showcase-demo.mp3`](docs/assets/showcase-demo.mp3) and isolated room-diagnostic + 60 s room-tone seam preview in [`docs/assets/ab-demo.mp3`](docs/assets/ab-demo.mp3).
- **Zero-Click Living 60 s Room Tone:** Separates up to 16 narrowband tonal peaks (`40..min(8000, 0.45*sr) Hz`) as exact integer-cycle circular sinusoids from circular OLA stochastic noise (`sqrt(sum(win²))` COLA) modulated by strictly periodic 3-band organic air drift (`0.20×` loop-boundary step).
- **Causal Minimum-Phase EQ & Post-Production I/O:** `> 92%` (`99.9%` typical) of FIR energy in the first 12.5% of taps; BWF `bext` `TimeReference` (`uint64` @ offset 338) preserved verbatim and rescaled with exact integer/BigInt arithmetic clamped to `2^64 - 1`; independent 2-channel Boom+Lav interleaved matching (`48 kHz 24-bit`); 100% wet parallel reverb stems; CLI `batch` mode.
- **Bundle & UI QA (`web/qa/frontend-review.json`):** `35.52 KiB` (`36.37 kB`) gzip-9 total (`2.08 KiB` HTML + `2.84 KiB` CSS + `30.60 KiB` JS), `0` console/page errors, `0` horizontal overflow or clipped/blocked controls across `1280×900` desktop and `390×844` mobile, and all 7 DAW exports (5 office exports + custom 2-ch BWF `TimeReference = 172800000` matched and wet WAVs) byte-identical across desktop and mobile.

## Limits

1. **Extreme `< 11 dB` SNR reference clips:** Below `11 dB` reference SNR on real multi-mic conference recordings, dense ambient noise masks late-tail reflections; v6 prevents wet-hall hallucination (`0.76 s → 0.41 s`, cutting `< 11 dB` Log-Mel from `0.552 → 0.510`), though plain EQ + room tone (`0.487`) still edges slightly ahead when room decay is buried under the noise floor.
2. **Pure-DSP single-channel DRR floor on 4 s clips:** Single-channel 4–5 s speech hits an empirical pure-DSP `DRR` floor near `1.8–3.9 dB` MAE across clean corpora, with largest residuals on extreme `-7..-10 dB` `DRR` spaces. Both the Studio and DAW plugin expose live `RT60` and `DRR` trim sliders.
3. **Upper-band specular detail vs. neural RIRs on hard reflective halls:** Homomorphic cepstral early-reflection extraction relies on voiced speech SNR (`100–5800 Hz`) and `256 ms` frame coherence (`RT60 < 1.65 s`). Where neural RIR models resolve direct paths cleanly, they can preserve sharper `> 4 kHz` reflection transients at `~288–1,168×` higher CPU cost and without room-tone synthesis.
4. **Non-stationary noise & Pro Tools `.ptx` relinking:** Ambient PSD extraction assumes a stationary or slowly drifting background bed during pauses (isolated impulses like table claps are masked, while overlapping voices or continuous sirens still need dialogue isolation). `room-match` ships native `CLAP + VST3 + AUv2 + ARA2` plugins plus BWF-timecoded `48 kHz 24-bit` WAV stems for Spot-to-Timecode in any DAW, but does not directly mutate `.ptx` session files.
