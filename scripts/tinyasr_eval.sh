#!/usr/bin/env bash
# Transcribe one split with a given .tzf and print its scores. Run in the ndizi environment.
#
#   bash scripts/tinyasr_eval.sh MODEL.tzf NAME [validation|test]
#
# Choose checkpoints on validation; use test once, for the final model.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
MODEL="$(realpath "$1")"
EXP="tinyasr_$2_${3:-validation}"
CFG="$(mktemp --suffix=.yaml)"
sed -e "s/^experiment_name:.*/experiment_name: $EXP/" -e "s/split: test/split: ${3:-validation}/" \
  configs/ndizi_tinyasr_sw.yaml > "$CFG"
TINYASR_MODEL="$MODEL" python -m ndizi_asr.cli --config "$CFG" --env-file .env
PRED="$(ls results/"$EXP"/*/predictions.jsonl | head -1)"
python scripts/rescore_systems.py --systems "$2=$PRED" --cer \
  --lists results/variant_audit/fair_train.json --out "results/variant_audit/rescore_$EXP.csv"
