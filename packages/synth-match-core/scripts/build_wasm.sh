#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
SRC="$ROOT/python/synth_match/_fastcore.c"
OUT_TS="$ROOT/packages/synth-match-core/src/fastcore_wasm_bytes.ts"
TMP_WASM="$(mktemp /tmp/synth_match_fastcore.XXXXXX.wasm)"
trap 'rm -f "$TMP_WASM"' EXIT

CLANG="${WASM_CLANG:-}"
if [ -z "$CLANG" ]; then
  if [ -x /opt/homebrew/opt/llvm/bin/clang ]; then
    CLANG=/opt/homebrew/opt/llvm/bin/clang
  else
    CLANG="$(command -v clang)"
  fi
fi

"$CLANG" --target=wasm32 -msimd128 -mbulk-memory -O3 \
  -fno-math-errno -fno-trapping-math -nostdlib \
  -Wl,--no-entry -Wl,--strip-all \
  -Wl,-z,stack-size=262144 -Wl,--initial-memory=4194304 \
  -Wl,--export=wasm_init_static \
  -Wl,--export=wasm_heap_mark \
  -Wl,--export=wasm_heap_restore \
  -Wl,--export=wasm_alloc \
  -Wl,--export=dx7_engine_create \
  -Wl,--export=dx7_engine_render_into \
  -Wl,--export=dx7_engine_mix_ptr \
  -Wl,--export=dx7_engine_eval_fast_c \
  -Wl,--export=dx7_engine_eval_full_c \
  -Wl,--export=fast_loss_ds_c \
  -Wl,--export=full_loss_16k_c \
  "$SRC" -o "$TMP_WASM"

node --input-type=module -e '
import fs from "node:fs";
const bytes = fs.readFileSync(process.argv[1]);
const b64 = bytes.toString("base64");
const content = `// Auto-generated from python/synth_match/_fastcore.c via scripts/build_wasm.sh\nexport const FASTCORE_WASM_BYTES = ${bytes.length};\nexport const FASTCORE_WASM_B64 = "${b64}";\n`;
fs.writeFileSync(process.argv[2], content);
console.log(`Wrote ${process.argv[2]} (${bytes.length} bytes raw WASM-SIMD128)`);
' "$TMP_WASM" "$OUT_TS"
