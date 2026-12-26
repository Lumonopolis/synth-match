# synth-match-core

Zero-dependency TypeScript Yamaha DX7 6-operator FM synthesizer, 163-byte VCED / 4,104-byte VMEM `.syx` encoder & decoder, and CPU audio-to-patch solver across all 32 DX7 algorithms.

- **Browser Studio:** https://lumonopolis.github.io/synth-match/
- **Repository & Benchmarks:** https://github.com/Lumonopolis/synth-match

## Install

Download `synth-match-core-0.1.0.tgz` from [GitHub Releases](https://github.com/Lumonopolis/synth-match/releases):

```bash
npm install ./synth-match-core-0.1.0.tgz
```

## Quickstart

```ts
import { dumpVced, fitPatch } from "synth-match-core";

const result = fitPatch(monoFloatSamples, 16000, { mode: "master" });
const syxBytes = dumpVced(result.patch); // 163-byte Yamaha DX7 VCED SysEx
```

## License

MIT
