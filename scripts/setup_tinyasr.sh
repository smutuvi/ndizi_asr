#!/usr/bin/env bash
# Fetch lapkeilabs/tinyasr-sw weights and build the Rust bridge.
# Needs: huggingface-cli (or curl), gunzip, and a Rust toolchain (cargo).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL_DIR="third_party/tinyasr-sw"
mkdir -p "$MODEL_DIR"

echo "== 1/3 download weights -> $MODEL_DIR"
if command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download lapkeilabs/tinyasr-sw \
    sw.tzf.gz silero_vad.onnx.gz SHA256SUMS.txt --local-dir "$MODEL_DIR"
else
  base="https://huggingface.co/lapkeilabs/tinyasr-sw/resolve/main"
  for f in sw.tzf.gz silero_vad.onnx.gz SHA256SUMS.txt; do
    curl -fsSL -o "$MODEL_DIR/$f" "$base/$f"
  done
fi

echo "== 2/3 verify checksums and unpack"
( cd "$MODEL_DIR" && sha256sum -c SHA256SUMS.txt 2>/dev/null || shasum -a 256 -c SHA256SUMS.txt )
( cd "$MODEL_DIR" && gunzip -kf sw.tzf.gz silero_vad.onnx.gz )

echo "== 3/3 build tools/tinyasr_bridge (release)"
cargo build --release --manifest-path tools/tinyasr_bridge/Cargo.toml

BIN="tools/tinyasr_bridge/target/release/tinyasr_bridge"
test -x "$BIN" || { echo "bridge binary missing at $BIN" >&2; exit 1; }
echo
echo "ready:"
echo "  bridge : $ROOT/$BIN"
echo "  model  : $ROOT/$MODEL_DIR/sw.tzf"
echo "  vad    : $ROOT/$MODEL_DIR/silero_vad.onnx"
