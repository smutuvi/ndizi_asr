#!/usr/bin/env bash
# Fine-tune TinyASR-SW on the prepared ndizi data. Run in the tinyasr-train environment.
#
#   SMOKE=1 DATA=data/tinyasr_smoke bash scripts/tinyasr_train.sh    # 100-step trial
#   bash scripts/tinyasr_train.sh                                    # full run
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONNOUSERSITE=1
T="$ROOT/third_party/tinyasr-train/train"
SW="$ROOT/third_party/tinyasr-sw"
DATA="$(realpath "${DATA:-data/tinyasr_ndizi}")"
EXP="${EXP:-$ROOT/outputs/tinyasr_ndizi_$(date +%m%d_%H%M)}"
EPOCHS="${EPOCHS:-20}"
MAX_DURATION="${MAX_DURATION:-600}"

for name in train dev; do
  rm -f "$DATA/$name.cuts.jsonl.gz" "$DATA/$name.mix.json"
  python "$T/prepare_cuts.py" --input "$DATA/$name.jsonl" --lang sw \
    --out-cuts "$DATA/$name.cuts.jsonl.gz" --out-mix "$DATA/$name.mix.json"
done

# The recipe multiplexes the training sources and needs at least two. With only one
# dataset, list it twice at half weight each.
cp -f "$DATA/train.cuts.jsonl.gz" "$DATA/train_b.cuts.jsonl.gz"
printf '{"%s": 0.5, "%s": 0.5}\n' "$DATA/train.cuts.jsonl.gz" "$DATA/train_b.cuts.jsonl.gz" > "$DATA/train.mix.json"

python - "$SW" <<'PY'
import json, sys
from pathlib import Path
sw = Path(sys.argv[1])
cfg = json.loads((sw / "float32/runtime_config.json").read_text(encoding="utf-8"))
(sw / "tok/own.json").write_text(json.dumps({"sw": cfg["text_config"]["lang.0.own"]}), encoding="utf-8")
PY

read -r STEPS SAVE COOL < <(python - "$DATA/train.jsonl" "$EPOCHS" "$MAX_DURATION" <<'PY'
import json, sys
from pathlib import Path
import soundfile as sf
path = Path(sys.argv[1])
secs = sum(sf.info(str(path.parent / json.loads(l)["audio"])).duration for l in path.open(encoding="utf-8"))
steps = max(500, round(secs * int(sys.argv[2]) / int(sys.argv[3]) / 100) * 100)
print(steps, max(100, steps // 1000 * 100), steps * 3 // 10)
PY
)
if [[ "${SMOKE:-0}" == 1 ]]; then STEPS=100; SAVE=100; COOL=50; fi
echo "steps=$STEPS save_every=$SAVE cooldown=$COOL exp=$EXP"

# Lhotse 2 cannot save the state of a lazy multiplexed sampler, so checkpoints would fail.
# The recipe never restores it (run.py does not resume), so save checkpoints without it.
sed -i 's/sampler=train_dl\.sampler,/sampler=None,/' "$T/zapformer_v10/train.py"

EXP_DIR="$EXP" INIT_CKPT="$SW/float32/model.dequantized.safetensors" TOK_DIR="$SW/tok" \
MIX_JSON="$DATA/train.mix.json" DEV_CUTS="$DATA/dev.cuts.jsonl.gz" MODEL_LANGS=sw \
ICEFALL_ROOT="$ROOT/third_party/icefall" V9_SPEED="${V9_SPEED:-0.9,1.1:0.5}" \
START_STEP=1000 END_STEP=$((1000 + STEPS)) COOLDOWN_STEPS="$COOL" \
bash "$T/finetune.sh" --partial-init --lr-scale "${LR_SCALE:-0.15}" \
  --max-duration "$MAX_DURATION" --save-every "$SAVE"
echo "done: $EXP"
ls "$EXP"/checkpoint-*.pt
