#!/usr/bin/env bash
# Export a checkpoint to a .tzf the Rust runtime can load. Run in the tinyasr-train environment.
#
#   bash scripts/tinyasr_export.sh CHECKPOINT OUT.tzf [4|8]
#
# 4 = 4-bit encoder (the published layout), 8 = 8-bit everywhere.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONNOUSERSITE=1
T="$ROOT/third_party/tinyasr-train/train"
SW="$ROOT/third_party/tinyasr-sw"
[[ "${3:-4}" == 8 ]] && Q=(--int4 0 --int8 1) || Q=(--int4 1 --int8 0)
python "$T/export_tzf_zapformer.py" "$1" "$SW/tok" "$2" --langs sw "${Q[@]}"
