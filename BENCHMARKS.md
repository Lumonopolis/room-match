# Benchmarks & Evaluation Methodology

All results below are measured on **real measured room impulse responses** and **real human speech** with **zero overlap** between calibration, development, and held-out test rooms or speakers. Run `python3 bench/fetch_corpora.py` to populate `bench/data_cache/`.

## Datasets & Split Hygiene

- **MIT Acoustical Reverberation Scene Statistics Survey** (`CC-BY 4.0`, Traer & McDermott, PNAS 2016): 137 indoor rooms (`RT60 ∈ [0.16, 2.30 s]`, `DRR ∈ [-8.0, +10.5 dB]`, outdoor streets/forests/lawns excluded).
  - Calibration / CV pool: 113 disjoint indoor MIT rooms (`97 train_pool + 16 dev`) plus disjoint synthetic Schroeder diffuse halls (`RT60 ∈ [0.75, 3.6 s]`, `DRR ∈ [-10.0, +0.5 dB]`) using only the 5 development speakers — used for closed-form acoustic physics calibration, v3 specular-reflection / `RT60`-coherence gate validation, and v4 WPE auto-gate threshold calibration without touching any test room or test speaker.
  - `dev` (16 rooms): disjoint indoor MIT rooms used during iteration (supplemented during v3 development with 8 disjoint hard-walled MIT bathrooms, showers, stairwells, hallways, and kitchens outside both `dev` and `test`).
  - `test_mit` (24 rooms): strictly held-out indoor MIT rooms spanning offices, bedrooms, bathrooms, classrooms, lobbies, hallways, gyms, and train stations.
- **OpenAIR Library, University of York** (`test_openair`, 4 strictly held-out spaces at `48 kHz 24-bit`, `RT60 ∈ [1.04, 3.61 s]`, `DRR ∈ [-9.8, -3.1 dB]`):
  - `r1-nuclear-reactor-hall` (`https://webfiles.york.ac.uk/OPENAIR/IRs/r1-nuclear-reactor-hall/mono/r1_omni.wav`)
  - `terrys-typing-room` (`https://webfiles.york.ac.uk/OPENAIR/IRs/terrys-typing-room/mono/terrys_typing_omni.wav`)
  - `usina-del-arte-symphony-hall` (`https://webfiles.york.ac.uk/OPENAIR/IRs/usina-del-arte-symphony-hall/mono/ir_posic2-pb.wav`)
  - `stairway-university-york` (`https://webfiles.york.ac.uk/OPENAIR/IRs/stairway-university-york/stereo/stairwell_ortf.wav`)
- **OpenSLR LibriSpeech `test-clean`** (`CC-BY 4.0`): **11 active paired speakers** (5 speakers strictly in calibration/`dev`; 6 disjoint speakers strictly in `test`; 2 single-utterance speakers from the 13-speaker manifest are excluded by the `>=2` utterance filter). Every case pairs **two distinct utterances from the same speaker** (authentic ADR: same actor, different lines), mismatched studio vs. location microphone EQ (`bright_condenser`/`flat` → `lav_chest`/`boom_shotgun`/`warm_dynamic`/`flat`), and colored stationary ambient beds (`hvac_office`, `street_rumble`, `room_air`) at `22–34 dB` SNR.

## Held-Out Dry-ADR Test Results (`n = 28` Real Rooms, `16 kHz`)

Reproducible via `PYTHONPATH=python:. python3 bench/evaluate_gate1.py test --details`. Raw JSON saved in [`bench/results/gate1_test.json`](bench/results/gate1_test.json) and [`bench/results/gate1_dev.json`](bench/results/gate1_dev.json).

| Method | Log-Mel L1 ↓ | Perceptual Mel L1 ↓ | STFT L1 ↓ | LTAS vs Ref (dB) ↓ | Cross-Utt LTAS Shape vs GT (dB) ↓ | RMS Err (dB) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `dry_unprocessed` | 1.1455 | 0.6467 | 0.0936 | 6.20 | 4.72 | 1.24 |
| `eq_only` | 1.1720 | 0.5822 | 0.0716 | 2.66 | 2.70 | 1.25 |
| `eq_plus_tone` | 0.4683 | 0.3871 | 0.0679 | 2.59 | 2.33 | 1.25 |
| `eq_fixed_reverb` (`RT60=0.45s, DRR=+6dB`) | 0.4208 | 0.3480 | 0.0704 | 2.71 | 2.37 | 1.27 |
| **`room_match` v5** | **0.3441** | **0.2819** | **0.0622** | **2.65** | **2.41** | **1.13** |

- **Log-Mel L1 reduction vs `eq_only`:** **-70.6%** (target `≥ 25%`).
- **Log-Mel L1 reduction vs `eq_plus_tone`:** **-26.5%** overall (**-19.8%** on `test_mit`, **-49.8%** on `test_openair`).
- **Wins vs `eq_fixed_reverb`:** **25/28** held-out rooms (**21/24** `test_mit`, **4/4** `test_openair`), plus **12/16** on `dev` (`0.3098` vs `0.3471`).
- **Dry-source auto-bypass verified:** on dry studio ADR inputs, the centered-5 s WPE gate evaluates to `0.00` (zero unwanted coloration).
- **Early-IR comb ripple:** median `6.00 dB` on `test` (`5.47 dB` on `dev`; captures real early wall reflections without metallic ringing).
- **Note on LTAS metrics:** Two different 4 s utterances from the same speaker through the exact same room and microphone exhibit a `2.67 dB` intrinsic 1/3-octave phonetic LTAS difference (`dev` measurement). Regularized v5 EQ deliberately avoids fitting that utterance-specific phonetic variance (`2.65 dB` vs. raw reference LTAS, `2.41 dB` cross-utterance shape RMSE vs. ground-truth Oracle).

## Held-Out `48 kHz` `2.0 s` Short-Splice Stress Benchmark (`n = 28` Real Rooms)

Real ADR pickups and documentary punch-ins are frequently only `1.8–2.4 s` long. Reproducible via `PYTHONPATH=python:. python3 bench/evaluate_short_splice.py test` (raw JSON: [`bench/results/short_splice_test.json`](bench/results/short_splice_test.json)). Every case matches a `2.0 s` mismatched-mic clip against a `2.2 s` location reference and scores directly against the true Oracle location splice:

| Metric (`48 kHz`, `n = 28` Held-Out Rooms) | Raw Pickup vs. Oracle | **`room_match` v5 vs. Oracle** |
|---|---:|---:|
| Log-Mel L1 ↓ | 1.7960 | **0.3819 (-78.7%)** |
| Cross-Utt LTAS Shape RMSE ↓ | 4.76 dB | **2.67 dB** |
| Max `|EQ Δ|` (Median / Worst across 28 rooms) | — | **6.76 dB / 9.87 dB (0 rail pins)** |
| Subband `RT60` Med Rel Err (`4 kHz` / `8 kHz`) | — | **19.4% / 28.8%** |
| High-Frequency `RT60` Inversions (`8 kHz > mid`) | — | **0 / 28** |
| Active Speech RMS MAE ↓ | — | **0.95 dB** |
| `4–10 kHz` HF Balance MAE ↓ | — | **2.41 dB** |
| `DRR` MAE / `C50` MAE ↓ | — | **2.75 dB / 2.78 dB** |

## Held-Out Boxy-Pickup De-Room → Re-Room Benchmark (`n = 20` Real-Room Pairs)

Real pickups are often recorded in boxy untreated bedrooms, offices, or bathrooms rather than an anechoic booth. Reproducible via `PYTHONPATH=python:. python3 bench/evaluate_deroom.py test`. Raw JSON saved in [`bench/results/deroom_test.json`](bench/results/deroom_test.json).

Every pair takes a held-out boxy source recording (`RT60 ∈ [0.33, 3.61 s]` + `25 dB` source room noise) and matches it into a **different** held-out target room (`FastFoodRestaurant`, `Classroom`, `Auditorium`, `Terry's Typing Room`, or `R1 Nuclear Reactor Hall`) using disjoint test speakers:

| Method | Log-Mel L1 ↓ | STFT L1 ↓ | Wins vs No-De-Room | Real Dialogue Target Wins (`n=15`) |
|---|---:|---:|---:|---:|
| Raw boxy pickup (unmatched) | 0.8126 | — | — | — |
| `room_match` v5 (no De-Room) | 0.5739 | 0.0790 | — | — |
| **`room_match` v5 (Blind WPE De-Room → Re-Room)** | **0.4834 (-15.8% vs no-De-Room / -40.5% vs raw)** | **0.0735 (-7.0%)** | **18 / 20** | **15 / 15 (100%)** |

- **Auto-gate precision:** the near-dry `h177_LaundryRoom` (`source_wpe = 25.23 dB`) gently trims at `0.05` strength (still winning `0.613 → 0.604`), while genuinely reverberant sources (`10.5–22.4 dB`) smoothly engage blind variance-normalized STFT-WPE (`0.52–1.00`).
- **Honest edge case:** the 2 tiny misses (`+0.0025` and `+0.0045` Log-Mel) both target the extreme `3.61 s` `r1-nuclear-reactor-hall`. On all **15/15 (100%)** realistic dialogue target spaces (up to `2.34 s` `terrys-typing-room`), De-Room → Re-Room improves every single pair (up to **-28.2%** Log-Mel on `h252_Auditorium → h245_Classroom` and `h064_Classroom → h245_Classroom`).

## v1 → v2 → v3 → v4 → v5 Physics Ablation (Zero Test-Set Tuning)

- **v2:** Schroeder power-domain MTF (`env_cv`), multi-scale censored monotonic decay (`64 / 120 / 224 ms`), `4096`-FFT long-term log-spectrum cepstrum (`14–120 ms`), `C50`-gated hall-aware `RT60` fusion, and unclamped exact `(DRR, C50)` IR synthesis.
- **v3:** Band-split causal minimum-phase homomorphic specular early reflections (`2.8–105 ms`, SNR-gated `100–5800 Hz`, gated by `RT60` frame coherence `1.05–1.65 s`) + post-production I/O (BWF `bext` `TimeReference`, 2-ch Boom+Lav, `wet-only` stem, CLI `batch`).
- **v4:** Auto-gated blind variance-normalized **STFT-WPE De-Room → Re-Room** (3-iter Hermitian Cholesky WPE + gentle source ambient Wiener guard), **living non-stationary room-tone synthesis** (separating continuous integer-cycle tonal hums from strictly periodic 3-band organic air drift with `0.20×` loop-boundary step), and **native MIT/Apache-2.0 C++17 DAW plugins (`CLAP + VST3 + AUv2 + ARA2`)** with real-time lock-free partitioned convolution + causal online RLS-WPE.
- **v5:** **Upper-half trimmed log-mean LTAS + duration-adaptive Tikhonov-smoothed EQ with zero-slope band-edge damping** (eliminating `±24 dB` phoneme overfitting on `1.8–2.4 s` splices and sub-bass/ultrasonic noise-floor lift on `48 kHz` band-limited clips), **noise-subtracted Empirical-Bayes subband `RT60`** with physical Sabine/ISO-9613 HF absorption prior (`0/28` HF inversions), **pause-invariant active `log_std` + split-half unbiased cepstral ripple `rip_u_db`** NNLS `(C50, DRR)` laws (calibrated strictly on disjoint `dev` rooms at `4.6 s` & `2.2 s`), strict ISO-3382 `2.8–56 ms` early-homomorphic windowing (`896` samples @ `16 kHz`), **sibilant-immune minimum-statistics ambient PSD**, and **exact single-`tanh` C++ EQ scaling + backward-compatible `RMM3` (`RMM2` migration) plugin state**.

| Split | Version | Log-Mel L1 ↓ | STFT L1 ↓ | Wins vs `eq_fixed_reverb` | Subband RT60 Med Rel Err | DRR MAE (dB) |
|---|---|---:|---:|---:|---:|---:|
| `dev` (`n=16` MIT) | v1 | 0.3439 | — | 5/16 | 20.5% | 1.90 |
| `dev` (`n=16` MIT) | v2 | 0.3115 | 0.0524 | 11/16 | 20.5% (`13.1%` broadband) | 2.31 |
| `dev` (`n=16` MIT) | v3 | 0.3021 | 0.0492 | 13/16 | 20.5% (`13.1%` broadband) | 2.31 |
| `dev` (`n=16` MIT) | v4 | 0.3042 | 0.0492 | 13/16 | 20.5% (`13.1%` broadband) | 2.31 |
| `dev` (`n=16` MIT) | **v5** | **0.3098** | **0.0501** | **12/16** | **16.7%** (`17.8%` broadband) | **1.75** |
| `test_mit` (`n=24` MIT) | v1 | 0.3643 | — | 12/24 | 15.7% | 2.97 |
| `test_mit` (`n=24` MIT) | v2 | 0.3373 | — | 18/24 | 15.7% | 2.86 |
| `test_mit` (`n=24` MIT) | v3 | 0.3325 | — | 19/24 | 15.7% | 2.86 |
| `test_mit` (`n=24` MIT) | v4 | 0.3328 | — | 19/24 | 15.7% | 2.86 |
| `test_mit` (`n=24` MIT) | **v5** | **0.3402** | — | **21/24** | **15.5%** | **2.30** |
| `test_openair` (`n=4` York halls) | v1 | 0.4902 | — | 3/4 | 39.5% | 8.17 |
| `test_openair` (`n=4` York halls) | v2 | 0.4064 | — | 4/4 | 29.6% | 3.47 |
| `test_openair` (`n=4` York halls) | v3 | 0.4043 | — | 4/4 | 29.6% | 3.47 |
| `test_openair` (`n=4` York halls) | v4 | 0.4036 | — | 4/4 | 29.6% | 3.47 |
| `test_openair` (`n=4` York halls) | **v5** | **0.3677** | — | **4/4** | **20.5%** | **3.52** |
| **`test` Combined (`n=28`)** | v1 | 0.3823 | — | 15/28 | 17.8% | 3.71 |
| **`test` Combined (`n=28`)** | v2 | 0.3472 | 0.0637 | 22/28 | 16.1% | 2.94 |
| **`test` Combined (`n=28`)** | v3 | 0.3427 | 0.0605 | 23/28 | 16.1% | 2.94 |
| **`test` Combined (`n=28`)** | v4 | 0.3429 | 0.0605 | 23/28 | 16.1% | 2.94 |
| **`test` Combined (`n=28`)** | **v5** | **0.3441** | **0.0622** | **25/28** | **15.5%** (`14.3%` broadband) | **2.48** |

### Head-to-Head vs. `sebedard-creator/Mimetic` (`Rec-RIR` + Match EQ, `n = 12` Held-Out Rooms)

Evaluated on CPU across 12 stratified held-out test rooms (8 MIT rooms + all 4 OpenAIR York halls) against `sebedard-creator/Mimetic` v1.5 (`Audio-WestlakeU/Rec-RIR` `epoch35.tar` + `hybrid-hf-v2` + `Match EQ`, loudness-matched to reference active speech RMS). Bold marks the lowest error per row across all methods shown:

| Room (Held-Out `16 kHz`) | `room-match` v2 LM | `room-match` v3 LM | `Mimetic` Shipped LM | `Mimetic` + Tone LM | `v3` vs `Mim+T` STFT |
|---|---:|---:|---:|---:|---:|
| `test_mit_01_h009_Office` | 0.301 | **0.282** | 0.853 | 0.413 | **0.0603** vs 0.0974 |
| `test_mit_04_h155_FastFoodRestaurant` | 0.384 | **0.371** | 0.604 | 0.385 | **0.0513** vs 0.0522 |
| `test_mit_07_h024_Bathroom` | 0.373 | **0.334** | *REFUSED* (`DIRECT_PATH_UNRESOLVED`) | *REFUSED* | **0.0684** vs *REFUSED* |
| `test_mit_08_h266_StudentLounge` | **0.300** | 0.312 | 0.538 | 0.412 | **0.0361** vs 0.0392 |
| `test_mit_12_h102_Stairwell` | 0.331 | 0.320 | 0.835 | **0.284** | 0.0419 vs **0.0380** |
| `test_mit_14_h028_Classroom` | **0.331** | 0.346 | 0.613 | 0.375 | 0.0513 vs **0.0481** |
| `test_mit_16_h231_Classroom` | 0.413 | 0.409 | 0.467 | **0.391** | 0.0801 vs **0.0610** |
| `test_mit_20_h082_HomeFoyer` | **0.327** | 0.336 | 0.511 | 0.462 | **0.0321** vs 0.0341 |
| `test_openair_25_r1-nuclear-reactor` | 0.526 | **0.526** | *REFUSED* (`DIRECT_PATH_UNRESOLVED`) | *REFUSED* | **0.1172** vs *REFUSED* |
| `test_openair_26_terrys-typing-room` | 0.333 | 0.333 | 0.713 | **0.316** | 0.0682 vs **0.0515** |
| `test_openair_27_usina-del-arte` | 0.356 | **0.356** | 0.966 | 0.473 | **0.0721** vs 0.0734 |
| `test_openair_28_stairway-york` | 0.411 | 0.403 | 0.325 | **0.302** | 0.1156 vs **0.0644** |
| **10-Resolved Mean** | 0.3486 | **0.3468** | 0.6426 | 0.3814 | 0.0609 vs **0.0559** |

- **Win rates & speedup:** `room-match` beats shipped `Mimetic` on **11/12 rooms** overall (**9/10** on `Mimetic`-resolved rooms; `0/12` vs `2/12` `DIRECT_PATH_UNRESOLVED` refusals) and beats `Mimetic` with `room-match`'s room tone added on **8/12 rooms** overall (**6/10** on resolved rooms, `0.3468` vs `0.3814` mean Log-Mel L1; `Mimetic+Tone` leads 10-resolved mean STFT `0.0559` vs `0.0609`). Under v5 (`gate1_test.json`), win rates remain **11/12** vs. shipped `Mimetic` and **8/12** vs. `Mimetic+Tone` (`0.3641` vs. `0.3814` 10-resolved mean), with `terrys-typing-room` (`0.305`) beating `Mimetic+Tone` (`0.316`), `stairway-york` improving to `0.380`, and `r1-nuclear-reactor` improving to `0.421`. On the exact same 12 clips, median solve is **`410 ms`** (`259–487 ms`) vs `118.0 s` median `Rec-RIR` CPU inference (**`288×` faster**).

### Per-Hall Held-Out OpenAIR Breakdown (`test_openair`, `n=4`)

| Room (`48 kHz` real measured IR) | True RT60 → Est | True DRR → Est | Log-Mel (`eq_only → eq+tone → v5`) |
|---|---:|---:|---:|
| `r1-nuclear-reactor-hall` | `3.61 s → 2.81 s` | `-7.4 dB → -3.8 dB` | `1.825 → 0.861 → 0.421` |
| `terrys-typing-room` | `2.34 s → 1.69 s` | `-5.1 dB → -4.8 dB` (**+0.3 dB**) | `1.170 → 0.616 → 0.305` |
| `usina-del-arte-symphony-hall` | `1.91 s → 2.11 s` | `-9.8 dB → -2.7 dB` | `2.014 → 0.814 → 0.364` |
| `stairway-university-york` | `1.04 s → 0.85 s` | `-3.1 dB → +0.0 dB` | `1.128 → 0.640 → 0.380` |

## Native DAW Plugin (`CLAP + VST3 + AUv2 + ARA2`) & REAPER Verification

Reproducible via `cmake -S plugin -B plugin/build -DCMAKE_BUILD_TYPE=Release && cmake --build plugin/build -j && python3 plugin/tests/verify_reaper.py --save bench/results/plugin_reaper_verify.json`. Raw verification output saved in [`bench/results/plugin_reaper_verify.json`](bench/results/plugin_reaper_verify.json).

- **Architecture & License Hygiene:** 100% permissive C++17 (`free-audio/clap` 1.2.9 MIT, `free-audio/clap-wrapper` v0.18.0 MIT, `vst3sdk` v3.8.0 MIT, `AudioUnitSDK` 1.1.0 Apache-2.0, `Celemony/ARA_SDK` 2.3.0 Apache-2.0; zero GPLv3). Zero locks or heap allocations on the real-time audio thread (`plug_process`), unbounded lock-free Treiber-stack retirement, atomic `ReadyEngine` swap with 20 ms equal-power crossfade, native macOS CoreGraphics/AppKit UI (`Learn SC` / `Learn In` / `Ref WAV` + live LTAS/EQ & RT60 plots), backward-compatible `RMM3` state serialization (accepting legacy `RMM2` chunks), exact single-`tanh` `scale_eq_delta_db` scaling, and lock-free atomic snapshot ARA2 `DocumentController` + `AudioSource` + `PlaybackRenderer` offline timeline rendering (zero audio dropouts on parameter edits, mono & stereo bus safe).
- **Zero-Latency Partitioned Convolution & Haykin Online RLS-WPE:** `PartitionedConvolver` (`512`-sample direct FIR + `1024`-pt overlap-save FFT tail) achieves **`3.020e-14`** max absolute error vs. offline `fft_convolve`; causal `OnlineDereverbWpe` passes exact impulse latency verification (`384` @ 16 kHz / `768` @ 48 kHz) and suppresses reverberant inter-syllabic tails by **`2.69 dB`** (zero-latency bypass when source is dry, phase-matched 20 ms dry/wet crossfade when active).
- **C++ ↔ Python 48 kHz De-Room Parity:** `0.00044 s` RT60 diff, `0.0027 dB` DRR diff, `0.0056 dB` C50 diff, `0.0004 dB` source WPE diff, `0.079 dB` matched RMS diff (different stochastic tail PRNGs).
- **Direct CLAP & Steinberg VST3 Host Verification (`clap-host-verify` / `vst3-host-verify`):** Both `RoomMatch.clap` and `RoomMatch.vst3` (`IComponent::setState`/`getState` + `IAudioProcessor::process`) achieve **`151.88 dB` SNR** (`max_err = 2.980e-08`), reject truncated/NaN/mismatched-vector corrupt states cleanly, migrate legacy `RMM2` states cleanly, verify exact single-`tanh` continuous `Match EQ` `0/50/100/150%` scaling, active `OnlineDereverbWpe` (`lat=768`), macOS Cocoa GUI create/destroy timer cleanup, live Sidechain Bus 1 Learn (`diff_rms = 0.1048`), and end-to-end ARA2 mono-bus timeline rendering (`ARAFactory = Room Match`).
- **Native Apple CoreAudio AUv2 Verification (`auv2-host-verify`):** `RoomMatch.component` passes `plutil -lint`, `codesign --verify`, and in-process Apple `AudioToolbox` `AudioComponentRegister` → `AudioUnitInitialize` (`10` params) → `AudioUnitRender = 0` → `ARA2 = Room Match` (`'AraF'`). *(Note: Apple's CLI `auval` does not enumerate user components outside an Aqua GUI session; in headless CI environments, native `AudioToolbox` registration + render exercises the exact CoreAudio component entry point.)*
- **Live REAPER `7.79/macOS-arm64` Verification:** Isolated `-cfgfile` + `-batchconvert` render on held-out `48 kHz` York Stairwell ADR confirms REAPER scans and indexes BOTH `RoomMatch.clap` (`com.lumonopolis.room-match`) and `RoomMatch.vst3` (`B1DEEFBE69DA517BB2FF285EC93D513E`), renders `RoomMatch.clap` with dry learned state at **`129.90 dB` SNR** (`max_err = 1.192e-07`, ~1 LSB of 24-bit PCM; `0.079 dB` RMS diff vs. Python CLI), renders `RoomMatch.clap` with active Online RLS-WPE state (`diff_rms = 0.0900`), and instantiates/renders `RoomMatch.vst3` cleanly.

## Speed, Parity & Artifact Checks

- **Python ↔ TypeScript Parity (`packages/room-match-core/tests/parity.test.mjs`, `5/5` pass):**
  - At `16 kHz`: `< 1e-10` across `wpe48_db`, `env_cv`, `log_std`, `c4_14_db`, `c32_db`, `c64_db`, `rip_hi_db`, `rip_u_db`, `rt_ml120`, `rt_ml224`, `rt60_speech_mean`, `drr_db`, `c50_db`, `ambient_mod_db`, `ltas_db`, all `896` `early_hom_16k` samples (`56 ms`), all `29` `modal_db` points, all `early_taps`, `dereverbWpe` (`sourceWpeDb`, `appliedStrength`, and output waveform), and all `1024` `eq_fir` taps (`< 1e-6` on `ambient_rms`, `speech_rms`, and 24-bit WAV round-trips).
  - At `48 kHz`: `< 0.05 dB` (`~0.015 dB` typical) on `wpe48_db`/`drr_db`/`c50_db` and `< 0.01 s` (`~0.0003 s` typical) on `rt60_speech_mean` (small downsampling filter difference between `scipy.signal.resample_poly` and TS `resampleLinearSinc`; `16k→48k` early-IR upsampling matches to `< 1e-15`).
- **Solve Latency (CPU-only Apple Silicon under `nice -n 10`):**
  - Python `16 kHz` 10 s clip: `304 ms` (`gate1_test.json`, `189 ms` `dev`; incl. centered-5 s De-Room auto-gate probe); C++ native `48 kHz` full match + WPE (`adr` boxy pickup in `plugin_reaper_verify.json`, under `nice -n 10`): `442 ms`.
  - Pure TypeScript / Node V8 (`@lumonopolis/room-match`): verified `< 1000 ms` CPU & wall on 10 s `48 kHz` dry solves, `< 1000 ms` wall with full 48 kHz WPE De-Room active, and `< 500 ms` CPU on cached slider render (`parity.test.mjs`).
  - Browser Studio (Headless Chromium CPU-only under `nice -n 10`, `48 kHz` real-world splice presets, `web/qa/frontend-review.json`): desktop `1349 ms` (`ADR Splice` cold with full 48 kHz WPE De-Room on boxy source), `622 ms` (`Boom → Lav` dry auto-bypass), `689 ms` (`Doc Pickup` dry auto-bypass); mobile `358 ms` (`Boom → Lav`).
- **Showcase Video & Audio Artifacts:** Frame-exact `30 fps` `1280×720` architectural-survey Studio showcase film ([`docs/assets/room-match-showcase.mp4`](docs/assets/room-match-showcase.mp4), `44.53 s`, `7.90 MiB`, H.264 Main `yuv420p` + `48 kHz` AAC, `+faststart`, reproducible via `bench/render_showcase_video.py`) featuring all 3 real-world `Before → After` cuts (**Boxy-Room Pickup → York Stairwell** `De-Room → Re-Room`, **Boom-to-Lav Cut + Living Room-Tone Bridge**, and **Doc Studio Pickup Fix**); standalone `45.6 s` audio-only mix lives in [`docs/assets/showcase-demo.mp3`](docs/assets/showcase-demo.mp3) (`bench/render_showcase_demo.py`) and isolated room-diagnostic + 60 s room-tone seam reference lives in [`docs/assets/ab-demo.mp3`](docs/assets/ab-demo.mp3) (`bench/render_ab_demo.py`).
- **Zero-Click Living 60 s Room Tone:** Separates narrowband tonal hums (exact integer-cycle circular sinusoids) from circular OLA stochastic noise (`sqrt(sum(win²))` COLA) modulated by strictly periodic 3-band (`<250 / 250–1800 / >1800 Hz`, `0.055–0.34 Hz`) organic air drift. At `16 kHz`, loop boundary step `|bed[-1] - bed[0]|` is **`0.20×`** adjacent-sample step RMS (`-24.2 dB` vs bed peak; zero audible seam verified firsthand).
- **Causal Minimum-Phase EQ:** `> 92%` (`99.9%` typical) of FIR energy concentrated in the first 12.5% of taps (zero pre-ringing).
- **Post-Production I/O Verified:** EBU Tech 3285 BWF `bext` `TimeReference` (`uint64` @ offset 338) preserved verbatim at native SR and rescaled with exact integer/BigInt arithmetic clamped to `2^64 - 1` across SR changes (including trailing `bext` chunks placed after `data`); independent 2-channel Boom+Lav interleaved matching (`48 kHz 24-bit`); 100% wet parallel reverb stems (`--wet` CLI + Studio `Wet .wav` button); CLI `batch` mode with pre-validated paired directories, cached single-ref profile reuse, and `batch_report.json`.
- **Bundle & UI QA:** `34.6 KiB` gzip-9 total (`32.6 KiB` JS+CSS: `2,035 B` HTML + `2,910 B` CSS + `30,463 B` JS), architectural-survey drafting sheet with live **Section A–A** `Raw cut` vs `Matched cut` splice monitor, revision-cloud pickup indicator, dynamic LTAS + octave-band RT60/IR decay drawings, 6 direct-manipulation drafting rulers + `Reset`, and 4 solo stem tabs (`Dry | Ref | Match | Tone`), `0` console/page errors, `0` horizontal overflow or clipped/blocked controls across `1280×900` desktop and `390×844` mobile, and all 7 DAW exports (5 foyer exports + custom 2-ch BWF `TimeReference = 172800000` matched and wet WAVs) byte-identical across desktop and mobile (`web/qa/frontend-review.json`).

## Honest Limitations

1. **Pure-DSP single-channel DRR floor on 4 s clips:** Across `dev` MIT (`1.75 dB` MAE), held-out `test_mit` (`2.30 dB` MAE), and held-out `test_openair` (`3.52 dB` MAE; `2.48 dB` combined), single-channel 4–5 s speech hits an empirical pure-DSP floor near `1.8–3.5 dB` MAE (consistent with published IEEE ACE Challenge single-channel baselines), with deepest residuals on extreme `-7..-10 dB` DRR spaces (`usina-del-arte-symphony-hall`, `r1-nuclear-reactor-hall`). Both the Studio and DAW plugin expose live `RT60` and `DRR` trim sliders.
2. **Upper-band specular detail vs. neural RIRs on hard stone halls:** Homomorphic cepstral early-reflection extraction relies on voiced speech SNR (`100–5800 Hz`) and `256 ms` STFT frame coherence (`RT60 < 1.65 s`). On hard stone spaces where neural `Rec-RIR` resolves direct paths cleanly (such as York Stairwell), a neural model can retain sharper `> 4 kHz` reflection transients at `~288×` higher CPU latency and without room-tone synthesis.
3. **Non-stationary noise & ultrasonic floor:** Ambient PSD extraction assumes a stationary or slowly drifting background bed during pauses (`6%` quietest frames clamped by minimum-statistics median tracking); transient sirens, footsteps, or overlapping voices require prior dialogue isolation.
4. **Pro Tools `.ptx` session relinking:** `room-match` ships native `CLAP + VST3 + AUv2 + ARA2` plugins plus BWF-timecoded `48 kHz 24-bit` mono/2-ch matched and wet WAV stems for Spot-to-Timecode in any DAW (Pro Tools, DaVinci Resolve, REAPER, Nuendo), but does not directly open or mutate `.ptx` project files (see `sebedard-creator/Mimetic` for direct `.ptx` integration).
