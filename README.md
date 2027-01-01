# room-match

Match dry studio ADR, boxy bedroom pickups, and boom-to-lav cuts to the room acoustics, microphone EQ, loudness, and room tone of any 3–5 s location recording — in Python, TypeScript, a zero-upload Browser Studio, or native DAW plugins (`CLAP`, `VST3`, `AUv2`, `ARA2`).

**Try it:** [Browser Studio](https://lumonopolis.github.io/room-match/) · [Watch Film (44.5 s, audio)](https://lumonopolis.github.io/room-match/showcase/) · [Benchmarks](BENCHMARKS.md)

<p align="center">
  <a href="https://lumonopolis.github.io/room-match/showcase/">
    <img src="docs/assets/room-match-showcase.webp" alt="room-match browser studio — animated preview of lecture hall ADR splice, classroom boom-to-lav cut, and office interview pickup — click to watch full film with audio" width="100%" />
  </a>
  <br />
  <em>Silent preview — <a href="https://lumonopolis.github.io/room-match/showcase/">click to watch the full 44.5 s film with audio</a> · <a href="https://lumonopolis.github.io/room-match/">Open Studio</a></em>
</p>

## Why use it

- **Dry or boxy pickups to target space:** Strips boxy bedroom or office reverb automatically before matching the location recording's reverb decay, early wall reflections, microphone EQ, and loudness. Dry studio takes skip dereverberation and still receive the target EQ, reverb, and room tone.
- **Built for real location recordings:** Handles noisy `< 14 dB` SNR reference clips without hallucinating wet hall tails, conserves pause room tone when the pickup already carries mic noise, rejects isolated table claps from EQ fitting, and preserves narrowband equipment hums up to `8 kHz`.
- **Seamless 60 s room tone:** Generates continuous, loop-free room tone from the reference recording so dead air around splices blends into the scene.
- **Post-production exports:** Writes `48 kHz 24-bit` matched dialogue, 100% wet parallel reverb stems, room impulse responses, parametric EQ presets, and 60 s room tone while preserving BWF `bext` `TimeReference` and 2-channel Boom+Lav tracks.
- **Your files stay on your device:** Runs deterministically on CPU with no neural weights or cloud uploads — in the Browser Studio, Python CLI, TypeScript, or native C++17 DAW plugins (`CLAP`, `VST3`, `AUv2`, `ARA2`).

## Using the Studio

In **Section A–A**, click or drag the drawing to seek and switch between **Raw cut** and **Matched cut** while playing to compare the exact same instant (the revision cloud marks the raw pickup; in the classroom preset, listen for dead air turning into continuous room tone). Load your own files with **Ref · Location** and **ADR · Pickup** — every sample stays in the browser.

## Quickstart

### Python CLI

```bash
pip install room-match

# Single take (auto dereverb on boxy pickups, preserves BWF timecode & 2-ch Boom+Lav)
room-match match location_ref.wav pickup.wav -o matched_48k24b.wav \
  --wet wet_stem.wav --ir room_ir.wav --eq eq.json --room-tone tone_60s.wav

# Batch an ADR scene folder against one reference WAV (or a paired folder)
room-match batch location_ref.wav ./adr_takes/ -o ./matched_out/ --wet --room-tone --eq
```

### TypeScript (`@lumonopolis/room-match`)

Install with `npm install @lumonopolis/room-match`. The example below runs on the mono downmix (both WAVs must share the same sample rate); for stereo or 2-channel Boom+Lav tracks, use `matchAdrMultichannel` with `.channels`.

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

## Benchmarks

Evaluated on 20 held-out open-license real rooms (`Lumonopolis/openrir-ccby`, `CC-BY-4.0` / `MIT`, paired with 6 held-out LibriSpeech speakers, mismatched mics, and `22–34 dB` SNR) as well as 24 real simultaneous location dialogue pairs (AMI `IHM → SDM` and ICSI `Headset → PZM`, `6.5–18.9 dB` reference SNR).

| Method | OpenRIR Held-Out (`n=20`) Log-Mel ↓ | OpenRIR STFT ↓ | Real AMI+ICSI (`n=24`) Log-Mel ↓ | Real Pause Bias ↓ | 10 s Solve (Py / C++ 48k) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dry unprocessed | 1.295 | 0.115 | 1.190 | -5.82 dB | — |
| EQ only | 1.225 | 0.093 | 1.119 | -5.00 dB | — |
| EQ + room tone | 0.564 | 0.089 | **0.467** | +0.35 dB | — |
| EQ + fixed reverb + tone | 0.432 | 0.083 | 0.476 | +0.97 dB | — |
| **`room-match` (v6)** | **0.371** (`18/20` wins) | **0.077** | **0.467** (`17/24` vs fix-rev) | **+0.53 dB** | **154 ms / 183 ms** |

On real simultaneous AMI dialogue (`n = 16`), `room-match` scores `0.448` Log-Mel L1 (`-0.18 dB` pause bias), beating both EQ + room tone (`0.456`) and EQ + fixed reverb + tone (`0.451`), and it leads across every `>= 11 dB` SNR slice (`0.432` vs `0.450` at `>= 14 dB`; `0.456` vs `0.464` at `11–14 dB`). On the 7-clip real-dialogue subset evaluated against `sebedard-creator/Mimetic` on CPU, `room-match` beats shipped `Mimetic` `7/7` (`0.439` vs `1.131`) and trails `Mimetic` + `room-match` room tone (`0.426`) by `0.013` while running `1,168×` faster (`184 ms` vs `215.3 s`). On legacy held-out synthetic dry-ADR (`n = 28`), `48 kHz` `2.0 s` short-splice (`n = 28`), and boxy-pickup De-Room (`n = 20`) suites, `room-match` scores `0.344`, `0.378`, and `0.481` (`19/20` wins). Full tables, SNR breakdowns, and REAPER 7.79 plugin parity: [BENCHMARKS.md](BENCHMARKS.md).

## Limits and license

Below `11 dB` reference SNR, dense ambient noise masks room decay cues and plain EQ plus room tone can slightly edge out blind reverb synthesis (`0.487` vs `0.510` on `< 11 dB` AMI/ICSI clips). On clean `4 s` clips, single-channel `DRR` estimation has `2.50–3.88 dB` MAE depending on room extremity, which you can trim live with the `RT60` and `DRR` controls. Where neural room-IR models resolve direct paths cleanly on hard reflective halls, they can keep sharper `> 4 kHz` reflection transients at much higher CPU cost. For direct Pro Tools `.ptx` session relinking, see [`sebedard-creator/Mimetic`](https://github.com/sebedard-creator/Mimetic).

- **Code:** [MIT](LICENSE). Native DAW plugin builds wrap permissive SDKs: `clap` (`1.2.9`, MIT), `clap-wrapper` (`v0.18.0`, MIT), `vst3sdk` (`v3.8.0`, MIT), `AudioUnitSDK` (`1.1.0`, Apache-2.0), and `ARA_SDK` (`2.3.0`, Apache-2.0).
- **Studio fonts:** Self-hosted subsets of [Newsreader](web/public/fonts/newsreader-OFL.txt) (SIL OFL 1.1) and [osifont](web/public/fonts/osifont-LICENSE.txt) (LGPL 3.0 with the font exception).
- **Shipped demo & showcase audio (`CC-BY-4.0`):** Primary-verified `48 kHz` room impulse responses from [`Lumonopolis/openrir-ccby`](https://huggingface.co/datasets/Lumonopolis/openrir-ccby) (TU Ilmenau `H1527` / `H3520`, TH Köln Classroom, IEEE ACE Office 2) paired with OpenSLR LibriSpeech `test-clean` (`CC-BY-4.0`). Legacy research-evaluation-only corpora cited in [BENCHMARKS.md](BENCHMARKS.md) (MIT IR Survey and mixed-license OpenAIR spaces) are never redistributed in this repository or its demos.
