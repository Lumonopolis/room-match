# room-match

Blind **De-Room → Re-Room** ADR dialogue room-acoustics, minimum-phase match EQ, and living 60 s room-tone matcher — zero ML weights, preserving EBU BWF `bext` `TimeReference` and 2-channel Boom+Lav tracks.

- **Browser Studio:** https://lumonopolis.github.io/room-match/
- **Repository, Native DAW Plugins (`CLAP`/`VST3`/`AUv2`/`ARA2`) & Benchmarks:** https://github.com/Lumonopolis/room-match

## Install

```bash
pip install room-match
```

## Quick Start

```bash
# Single take (auto De-Room on boxy sources, preserves BWF bext TimeReference & 2-ch Boom+Lav)
room-match match location_ref.wav pickup.wav -o matched_48k24b.wav \
  --wet wet_stem.wav --ir room_ir.wav --eq eq.json --room-tone tone_60s.wav

# Batch an ADR scene folder against one reference WAV (or paired reference folder)
room-match batch location_ref.wav ./adr_takes/ -o ./matched_out/ --wet --room-tone --eq
```

## License

MIT
