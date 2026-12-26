# @lumonopolis/room-match

Zero-dependency TypeScript / JavaScript engine for blind **De-Room → Re-Room** ADR dialogue acoustics matching, causal minimum-phase match EQ, specular early reflections, and seamless 60 s living room-tone synthesis — with exact `< 1e-10` numerical parity against the Python `room-match` implementation.

- **Browser Studio:** https://lumonopolis.github.io/room-match/
- **Repository & Benchmarks:** https://github.com/Lumonopolis/room-match

## Install

```bash
npm install @lumonopolis/room-match
```

## Quick Start

```ts
import { decodeWavWithMeta, encodeWav, matchAdr } from "@lumonopolis/room-match";

const ref = decodeWavWithMeta(refWavBytes);
const adr = decodeWavWithMeta(adrWavBytes);
const res = matchAdr(ref.samples, adr.samples, 48000, { roomToneDurationS: 60 });

const matchedWav24 = encodeWav(res.matchedAudio, 48000, 24, { bextChunk: adr.meta.bextChunk });
const wetStemWav24 = encodeWav(res.wetReverbOnly, 48000, 24, { bextChunk: adr.meta.bextChunk });
const roomTone60s = encodeWav(res.roomTone, 48000, 24);
```

## License

MIT
