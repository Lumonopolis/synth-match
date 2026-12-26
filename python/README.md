# synth-match

Turn any single-note audio clip into a playable, velocity- and keyboard-scaled Yamaha DX7 / Dexed 6-operator FM `.syx` patch on CPU (163-byte single voice or 4,104-byte 32-voice bank).

- **Browser Studio:** https://lumonopolis.github.io/synth-match/
- **Repository & Benchmarks:** https://github.com/Lumonopolis/synth-match

## Install

Download `synth_match-0.1.0-py3-none-any.whl` from [GitHub Releases](https://github.com/Lumonopolis/synth-match/releases) (or install from a local checkout):

```bash
pip install ./synth_match-0.1.0-py3-none-any.whl
# or from a checkout: pip install -e ./python
```

## Quickstart

```bash
synth-match fit sample.wav -o matched.syx --master --render preview.wav
synth-match fit note_ff.wav -o expr.syx --layer note_pp.wav:0.30 --layer note_hi.wav:1.0:72
synth-match fit sample.wav -o dexed-bank.syx --bank
```

```python
from synth_match import fit_patch, load_wav, save_vced

audio, sr = load_wav("sample.wav", target_sr=16000)
save_vced(fit_patch(audio, sample_rate=sr, mode="master").patch, "matched.syx")
```

## License

MIT
