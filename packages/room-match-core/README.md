# @lumonopolis/room-match

Zero-dependency TypeScript / JavaScript engine to match ADR and pickup dialogue to any location recording's room acoustics, EQ, and seamless 60 s room tone, matching the Python `room-match` CLI.

- **Browser Studio:** https://lumonopolis.github.io/room-match/
- **Repository & Benchmarks:** https://github.com/Lumonopolis/room-match

## Install

Download `lumonopolis-room-match-0.1.0.tgz` from [GitHub Releases](https://github.com/Lumonopolis/room-match/releases):

```bash
npm install ./lumonopolis-room-match-0.1.0.tgz
```

## Quickstart

The example below operates on the mono downmix (both WAVs must share the same sample rate); for stereo or 2-channel Boom+Lav tracks, use `matchAdrMultichannel` with `.channels`.

```ts
import { decodeWavWithMeta, encodeWav, matchAdr } from "@lumonopolis/room-match";

const ref = decodeWavWithMeta(refWavBytes);
const adr = decodeWavWithMeta(adrWavBytes);
if (ref.sampleRate !== adr.sampleRate) throw new Error("Sample rates must match");
const res = matchAdr(ref.samples, adr.samples, adr.sampleRate, { roomToneDurationS: 60 });

const matchedWav24 = encodeWav(res.matchedAudio, adr.sampleRate, 24, { bextChunk: adr.meta.bextChunk });
const wetStemWav24 = encodeWav(res.wetReverbOnly, adr.sampleRate, 24, { bextChunk: adr.meta.bextChunk });
const roomTone60s = encodeWav(res.roomToneBed, adr.sampleRate, 24);
```

## License

MIT
