# room-match

Match studio ADR takes, boxy bedroom pickups, boom-to-lav cuts, and documentary punch-ins to the room acoustics, specular early reflections, microphone EQ, loudness, and living room tone of any 3–5 s location recording — in Python, zero-upload in the browser (`34.6 KiB` gzipped total, `32.6 KiB` JS+CSS), or natively inside your DAW (`CLAP + VST3 + AUv2 + ARA2`).

**Try it:** [Browser Studio](https://lumonopolis.github.io/room-match/) · [Watch Film (44.5 s, audio)](https://lumonopolis.github.io/room-match/showcase/) · [Benchmarks](BENCHMARKS.md)

<p align="center">
  <a href="https://lumonopolis.github.io/room-match/showcase/">
    <img src="docs/assets/room-match-showcase.webp" alt="room-match browser studio — animated preview of York stairwell ADR splice, classroom boom-to-lav cut, and home foyer pickup — click to watch full film with audio" width="100%" />
  </a>
  <br />
  <em>Silent preview — <a href="https://lumonopolis.github.io/room-match/showcase/">click to watch the full 44.5 s film with audio</a> · <a href="https://lumonopolis.github.io/room-match/">Open Studio</a></em>
</p>

iZotope discontinued Dialogue Match on September 24, 2026; commercial replacements split reverb and EQ across $259–$319+ plugins. `room-match` runs blind **De-Room → Re-Room** (auto-gated STFT-WPE source dereverberation before target room matching), extracts physically grounded subband RT60, pause-invariant C50/DRR, early wall reflections, duration-regularized 1/3-octave LTAS match EQ, and living non-stationary room tone with zero ML weights, lets you A/B live **Raw cut** vs. **Matched cut** splices in the browser, and exports DAW-ready `48 kHz 24-bit` matched and 100% wet parallel stems (preserving EBU BWF `bext` `TimeReference` and 2-ch Boom+Lav tracks), room IRs, parametric EQ, and seamless 60 s room tone.

In **Section A–A**, click or drag the drawing to seek and switch between **Raw cut** and **Matched cut** while playing to compare the exact same instant (the revision cloud marks the raw pickup; in the classroom preset, listen for dead air turning into continuous room tone). Load your own files with **Ref · Location** and **ADR · Pickup** — every sample stays in the browser.

## Held-Out Real-Room Results

Evaluated on **28 held-out real rooms** (24 MIT IR Survey + 4 OpenAIR York), **28 held-out `48 kHz` `2.0 s` short-splice stress cases**, and **20 held-out boxy-source → target-room** De-Room → Re-Room pairs across 6 disjoint LibriSpeech speakers (different sentences, mismatched mics, `22–34 dB` SNR). Full v1 → v5 ablations, C++/REAPER parity, and head-to-head vs. `sebedard-creator/Mimetic` (`Rec-RIR`): [BENCHMARKS.md](BENCHMARKS.md).

| Method | Log-Mel L1 ↓ | STFT L1 ↓ | LTAS Shape vs GT ↓ | Subband RT60 Err ↓ | 10 s Solve (Py / TS) |
|---|---:|---:|---:|---:|---:|
| Dry unprocessed | 1.145 | 0.094 | 4.72 dB | — | — |
| EQ only | 1.172 | 0.072 | 2.69 dB | — | — |
| EQ + room tone | 0.469 | 0.068 | 2.33 dB | — | — |
| EQ + fixed reverb + tone | 0.421 | 0.070 | 2.38 dB | — | — |
| **`room-match` v5** | **0.344 (-70.6% vs EQ)** | **0.062** | **2.41 dB** | **15.5%** | **304 ms / <1.0 s** |

- **Dry ADR (`n = 28` held-out rooms):** beats `eq_fixed_reverb` on **25/28** rooms (**21/24** MIT, **4/4** OpenAIR) and `eq_plus_tone` by **-26.5%** (**-49.8%** on OpenAIR halls), with **`14.3%`** broadband RT60 error, **`2.48 dB`** DRR MAE (`2.30 dB` MIT), and `0.00` auto-bypass on dry takes.
- **Short-Clip `48 kHz` Splice Stress (`n = 28`, `2.0 s` cuts vs. Oracle):** cuts Log-Mel L1 **`1.796 → 0.382` (-78.7%)** and LTAS shape error **`4.76 → 2.67 dB`** with **`6.76 dB`** median max EQ (`9.87 dB` worst, `0` rail pins), **`0/28`** HF RT60 inversions (`19.4%` at `4 kHz`), and **`0.95 dB`** active speech RMS MAE.
- **Boxy Pickup De-Room → Re-Room (`n = 20` held-out pairs):** cuts Log-Mel L1 from `0.813` (raw) and `0.574` (without De-Room) to **`0.483` (-15.8% vs. no-De-Room, -40.5% vs. raw)**, winning **18/20** overall and **15/15 (100%)** non-reactor dialogue rooms.
- **Native DAW Plugin (`CLAP + VST3 + AUv2 + ARA2`):** 100% permissive C++17 (`plugin/`), lock-free audio thread, zero-latency partitioned convolution (`3.0e-14` parity), sidechain Learn + native macOS CoreGraphics UI. Verified live in **REAPER 7.79** at **`129.9 dB` SNR** (`1.19e-7` max error, `0.079 dB` RMS diff vs. Python CLI).
- **vs. `sebedard-creator/Mimetic` (`Rec-RIR`, 12 held-out rooms on CPU):** runs **`288×` faster** (`410 ms` v3 head-to-head median vs. `118 s`; `346 ms` v5 median on `gate1_test`), never refuses (`0/12` vs. `2/12` `DIRECT_PATH_UNRESOLVED`), and wins **11/12** overall against shipped `Mimetic` (**8/12** with `room-match`'s room tone added to `Mimetic`).
- **Limits:** Single-channel 4 s `DRR` MAE floors at `1.75 dB` (`dev`) / `2.48 dB` (`test`), mitigated by live `RT60` and `DRR` controls. On reverberant stone stairwells where neural `Rec-RIR` resolves direct paths cleanly, neural RIRs can retain sharper `> 4 kHz` reflection transients (`0.302` vs. `0.380` Log-Mel) without room tone. For direct Pro Tools `.ptx` session relinking, see [`sebedard-creator/Mimetic`](https://github.com/sebedard-creator/Mimetic).

## Quick Start

### Python CLI & Library

```bash
pip install -e python/   # or install the .whl from GitHub Releases

# Single take (auto De-Room on boxy sources, preserves BWF bext TimeReference & 2-ch Boom+Lav)
room-match match location_ref.wav pickup.wav -o matched_48k24b.wav \
  --wet wet_stem.wav --ir room_ir.wav --eq eq.json --room-tone tone_60s.wav

# Batch an ADR scene folder against one ref WAV (or a paired ref folder)
room-match batch location_ref.wav ./adr_takes/ -o ./matched_out/ --wet --room-tone --eq
```

### TypeScript / JavaScript (`@lumonopolis/room-match`)

```ts
import { decodeWavWithMeta, encodeWav, matchAdr } from "@lumonopolis/room-match";

const adr = decodeWavWithMeta(adrBytes);
const res = matchAdr(refSamples, adr.samples, 48000, { roomToneDurationS: 60 });
const wav24 = encodeWav(res.matchedAudio, 48000, 24, { bextChunk: adr.meta.bextChunk });
const wet24 = encodeWav(res.wetReverbOnly, 48000, 24, { bextChunk: adr.meta.bextChunk });
```

### Native DAW Plugins (`CLAP`, `VST3`, `AUv2`, `ARA2`)

Requires CMake `>= 3.21` and a C++17 compiler (FetchContent pulls permissive MIT/Apache-2.0 SDKs automatically on first configure):

```bash
cmake -S plugin -B plugin/build -DCMAKE_BUILD_TYPE=Release
cmake --build plugin/build -j
# Outputs plugin/build/plugins/{RoomMatch.clap, RoomMatch.vst3, RoomMatch.component (macOS)}
```

Copy the built bundle(s) into your DAW plugin folder and rescan:
- **macOS:** `~/Library/Audio/Plug-Ins/CLAP/`, `~/Library/Audio/Plug-Ins/VST3/`, `~/Library/Audio/Plug-Ins/Components/` (AUv2)
- **Linux:** `~/.clap/`, `~/.vst3/`
- **Windows:** `%COMMONPROGRAMFILES%\CLAP\`, `%COMMONPROGRAMFILES%\VST3\`

In REAPER, Cubase, Logic, or Studio One, insert `Room Match` on the dialogue track, route location dialogue to the sidechain input (or load a reference WAV), click **Learn SC** / **Learn In**, and trim `De-Room`, `EQ`, `Reverb`, `Tone`, `RT60`, and `DRR` live (or attach via ARA2 for offline clip-level matching).

### Local Browser Studio & Verification

```bash
cd web && npm ci && npm run dev    # local Studio at http://localhost:5173
cd web && npm run build && cd .. && python3 web/qa/verify_ui.py
```

## License & Attribution

- **Code:** [MIT](LICENSE). Native DAW plugin builds wrap permissive SDKs: `clap` (`1.2.9`, MIT), `clap-wrapper` (`v0.18.0`, MIT), `vst3sdk` (`v3.8.0`, MIT), `AudioUnitSDK` (`1.1.0`, Apache-2.0), and `ARA_SDK` (`2.3.0`, Apache-2.0).
- **Studio Fonts:** Self-hosted subsets of [Newsreader](web/public/fonts/newsreader-OFL.txt) (SIL OFL 1.1) and [osifont](web/public/fonts/osifont-LICENSE.txt) (LGPL 3.0 with the font exception).
- **Audio & Evaluation Corpora (`CC-BY 4.0`):** MIT Acoustical Reverberation Scene Statistics Survey (Traer & McDermott, PNAS 2016), OpenSLR LibriSpeech `test-clean`, and four University of York OpenAIR Library spaces ([BENCHMARKS.md](BENCHMARKS.md)).
