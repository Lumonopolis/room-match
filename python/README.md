# room-match

Match dry studio ADR, boxy bedroom pickups, and boom-to-lav cuts to any location recording's room acoustics, EQ, and 60 s room tone — preserving BWF `bext` `TimeReference` and 2-channel Boom+Lav tracks.

- **Browser Studio:** https://lumonopolis.github.io/room-match/
- **Repository, Native DAW Plugins (`CLAP`/`VST3`/`AUv2`/`ARA2`) & Benchmarks:** https://github.com/Lumonopolis/room-match

## Install

Download `room_match-0.1.0-py3-none-any.whl` from [GitHub Releases](https://github.com/Lumonopolis/room-match/releases) (or install from a local checkout):

```bash
pip install ./room_match-0.1.0-py3-none-any.whl
# or from a checkout: pip install -e python/
```

## Quickstart

```bash
# Single take (auto dereverb on boxy pickups, preserves BWF timecode & 2-ch Boom+Lav)
room-match match location_ref.wav pickup.wav -o matched_48k24b.wav \
  --wet wet_stem.wav --ir room_ir.wav --eq eq.json --room-tone tone_60s.wav

# Batch an ADR scene folder against one reference WAV (or a paired folder)
room-match batch location_ref.wav ./adr_takes/ -o ./matched_out/ --wet --room-tone --eq
```

## License

MIT
