# room-match

Match dry studio ADR, boxy bedroom pickups, and boom-to-lav cuts to the room acoustics, microphone EQ, loudness, and room tone of any 3–5 s location recording — in Python, TypeScript, a zero-upload Browser Studio, or native DAW plugins (`CLAP`, `VST3`, `AUv2`, `ARA2`).

**Try it:** [Browser Studio](https://lumonopolis.github.io/room-match/) · [Watch Film (44.5 s, audio)](https://lumonopolis.github.io/room-match/showcase/) · [Benchmarks](BENCHMARKS.md)

<p align="center">
  <a href="https://lumonopolis.github.io/room-match/showcase/">
    <img src="docs/assets/room-match-showcase.webp" alt="room-match browser studio — animated preview of York stairwell ADR splice, classroom boom-to-lav cut, and home foyer pickup — click to watch full film with audio" width="100%" />
  </a>
  <br />
  <em>Silent preview — <a href="https://lumonopolis.github.io/room-match/showcase/">click to watch the full 44.5 s film with audio</a> · <a href="https://lumonopolis.github.io/room-match/">Open Studio</a></em>
</p>

## Why use it

- **Dry or boxy pickups to target space:** Strips boxy bedroom or office reverb automatically before matching the location recording's reverb decay, early wall reflections, microphone EQ, and loudness. Dry studio takes skip dereverberation and still receive the target EQ, reverb, and room tone.
- **Seamless 60 s room tone:** Generates continuous, loop-free room tone from the reference recording so dead air around splices blends into the scene.
- **Post-production exports:** Writes `48 kHz 24-bit` matched dialogue, 100% wet parallel reverb stems, room impulse responses, parametric EQ presets, and 60 s room tone while preserving BWF `bext` `TimeReference` and 2-channel Boom+Lav tracks.
- **Your files stay on your device:** Runs deterministically on CPU with no neural weights or cloud uploads — in the Browser Studio, Python CLI, TypeScript, or native C++17 DAW plugins (`CLAP`, `VST3`, `AUv2`, `ARA2`).

## Using the Studio

In **Section A–A**, click or drag the drawing to seek and switch between **Raw cut** and **Matched cut** while playing to compare the exact same instant (the revision cloud marks the raw pickup; in the classroom preset, listen for dead air turning into continuous room tone). Load your own files with **Ref · Location** and **ADR · Pickup** — every sample stays in the browser.

## Quickstart

### Python CLI

```bash
# Download the wheel from GitHub Releases (or install from a local checkout: pip install -e python/)
pip install ./room_match-0.1.0-py3-none-any.whl

# Single take (auto dereverb on boxy pickups, preserves BWF timecode & 2-ch Boom+Lav)
room-match match location_ref.wav pickup.wav -o matched_48k24b.wav \
  --wet wet_stem.wav --ir room_ir.wav --eq eq.json --room-tone tone_60s.wav

# Batch an ADR scene folder against one reference WAV (or a paired folder)
room-match batch location_ref.wav ./adr_takes/ -o ./matched_out/ --wet --room-tone --eq
```

### TypeScript (`@lumonopolis/room-match`)

Install `lumonopolis-room-match-0.1.0.tgz` from [GitHub Releases](https://github.com/Lumonopolis/room-match/releases) (`npm install ./lumonopolis-room-match-0.1.0.tgz`). The example below runs on the mono downmix (both WAVs must share the same sample rate); for stereo or 2-channel Boom+Lav tracks, use `matchAdrMultichannel` with `.channels`.

```ts
import { decodeWavWithMeta, encodeWav, matchAdr } from "@lumonopolis/room-match";

const ref = decodeWavWithMeta(refBytes);
const adr = decodeWavWithMeta(adrBytes);
if (ref.sampleRate !== adr.sampleRate) throw new Error("Sample rates must match");
const res = matchAdr(ref.samples, adr.samples, adr.sampleRate, { roomToneDurationS: 60 });
const wav24 = encodeWav(res.matchedAudio, adr.sampleRate, 24, { bextChunk: adr.meta.bextChunk });
const wet24 = encodeWav(res.wetReverbOnly, adr.sampleRate, 24, { bextChunk: adr.meta.bextChunk });
```

### Native DAW plugins (`CLAP`, `VST3`, `AUv2`, `ARA2`)

Requires CMake `>= 3.21` and a C++17 compiler (FetchContent pulls the MIT/Apache-2.0 plugin SDKs on first configure):

```bash
cmake -S plugin -B plugin/build -DCMAKE_BUILD_TYPE=Release
cmake --build plugin/build -j
# Outputs plugin/build/plugins/{RoomMatch.clap, RoomMatch.vst3, RoomMatch.component (macOS)}
```

Copy the built plugin into your DAW folder (`~/Library/Audio/Plug-Ins/{CLAP,VST3,Components}` on macOS, `~/.clap` or `~/.vst3` on Linux, `%COMMONPROGRAMFILES%\{CLAP,VST3}` on Windows) and rescan. Insert `Room Match` on the dialogue track, route location audio to the sidechain (or load a reference WAV), click **Learn SC** / **Learn In**, and trim `De-Room`, `EQ`, `Reverb`, `Tone`, `RT60`, and `DRR` live — or attach via ARA2 for clip-level matching.

## Benchmarks (28 held-out real rooms)

Evaluated on 24 MIT IR Survey rooms and 4 OpenAIR University of York spaces across 6 held-out LibriSpeech speakers (different sentences, mismatched mics, `22–34 dB` SNR).

| Method | Log-Mel L1 ↓ | STFT L1 ↓ | LTAS Shape ↓ | Subband RT60 Err ↓ | 10 s Solve (Py 16 kHz / TS 48 kHz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dry unprocessed | 1.145 | 0.094 | 4.72 dB | — | — |
| EQ only | 1.172 | 0.072 | 2.70 dB | — | — |
| EQ + room tone | 0.468 | 0.068 | **2.33 dB** | — | — |
| EQ + fixed reverb + tone | 0.421 | 0.070 | 2.37 dB | — | — |
| **`room-match`** | **0.344** | **0.062** | 2.41 dB | **15.5%** | **304 ms / <1.0 s** |

On 20 held-out boxy-room pickup pairs, automatic dereverb + re-room cuts Log-Mel L1 from `0.813` (raw) and `0.574` (without dereverb) to **`0.483`**. Against `sebedard-creator/Mimetic` on 12 held-out rooms on CPU, `room-match` runs `288×` faster (`410 ms` median vs. `118 s`) and wins `9/10` resolved rooms on Log-Mel (`11/12` overall). Full tables, short-splice stress tests, and REAPER DAW parity: [BENCHMARKS.md](BENCHMARKS.md).

## Limits and license

Single-channel `DRR` estimation from a 4 s clip has `2.48 dB` MAE on held-out rooms, which you can trim live with the `RT60` and `DRR` controls. On reverberant stone stairwells where neural room-IR models resolve direct paths cleanly, neural RIRs can preserve sharper `> 4 kHz` reflection transients. For direct Pro Tools `.ptx` session relinking, see [`sebedard-creator/Mimetic`](https://github.com/sebedard-creator/Mimetic).

- **Code:** [MIT](LICENSE). Native DAW plugin builds wrap permissive SDKs: `clap` (`1.2.9`, MIT), `clap-wrapper` (`v0.18.0`, MIT), `vst3sdk` (`v3.8.0`, MIT), `AudioUnitSDK` (`1.1.0`, Apache-2.0), and `ARA_SDK` (`2.3.0`, Apache-2.0).
- **Studio fonts:** Self-hosted subsets of [Newsreader](web/public/fonts/newsreader-OFL.txt) (SIL OFL 1.1) and [osifont](web/public/fonts/osifont-LICENSE.txt) (LGPL 3.0 with the font exception).
- **Audio & evaluation corpora (`CC-BY 4.0`):** MIT Acoustical Reverberation Scene Statistics Survey (Traer & McDermott, PNAS 2016), OpenSLR LibriSpeech `test-clean`, and four University of York OpenAIR Library spaces ([BENCHMARKS.md](BENCHMARKS.md)).
