#!/usr/bin/env bash
# TinyASR-SW on the ndizi-1-sw test split, then rescore under the paper's
# Legacy / Fixed / Fair / Fair-Clean regimes next to the existing systems.
#
#   bash scripts/setup_tinyasr.sh
#   bash scripts/run_tinyasr_sw.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

echo "== 1/2 transcribe"
python -m ndizi_asr.cli \
  --config configs/ndizi_tinyasr_sw.yaml \
  --env-file .env \
  "$@"

TINY="$(ls results/tinyasr_sw_ndizi1sw_test/*/predictions.jsonl 2>/dev/null | head -1)"
[ -n "$TINY" ] || { echo "no predictions written" >&2; exit 1; }
echo "predictions: $TINY"

OUT="results/variant_audit/final"
LISTS="${LISTS:-results/variant_audit/fair_train.json}"
CLEAN="${CLEAN:-$OUT/outliers/common.txt}"
V2="${V2:-$(ls results/sunflower51_ndizi1sw_lora_qc_v2_test/*/predictions.jsonl 2>/dev/null | head -1)}"
ZS="${ZS:-results/sunflower51_zeroshot_ndizi1sw_test/predictions.jsonl}"
C1="smutuvi_ndizi-1-sw:smutuvi_ndizi-1-sw_403:403"
C2="smutuvi_ndizi-1-sw:smutuvi_ndizi-1-sw_829:829"

echo "== 2/2 rescore"
SYS=("TinyASR-SW=$TINY")
[ -f "$ZS" ] && SYS+=("SF51 zero-shot=$ZS")
[ -n "$V2" ] && [ -f "$V2" ] && SYS+=("LoRA-QC-v2=$V2")

ARGS=(--systems "${SYS[@]}" --cer --exclude-sample-ids "$C1" "$C2")
[ -f "$LISTS" ] && ARGS+=(--lists "$LISTS")
[ -f "$CLEAN" ] && ARGS+=(--clean-ids-file "$CLEAN")

python scripts/rescore_systems.py "${ARGS[@]}" \
  --out results/variant_audit/rescore_tinyasr.csv
echo
echo "wrote results/variant_audit/rescore_tinyasr.csv"
