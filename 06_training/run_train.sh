#!/usr/bin/env bash
# Train & evaluate whisper-medium on the hybrid dataset (pulled from the Hub).
# Fail-fast: each stage runs only if the previous succeeded. Model is NOT pushed;
# add --push_to <repo> to the train step yourself, or publish separately.
set -euo pipefail
cd "$(dirname "$0")"

BASE="${BASE:-openai/whisper-medium}"                 # override: BASE=openai/whisper-small
OUT="outputs/whisper-medium-hybrid-full"

# transformers/datasets audio decode + generate need cuDNN on the library path
CUDNN=$(python -c "import os,nvidia.cudnn as c;print(os.path.join(list(c.__path__)[0],'lib'))" 2>/dev/null || true)
if [ -n "${CUDNN:-}" ] && [ -e "$CUDNN/libcudnn_ops.so.9" ]; then
  export LD_LIBRARY_PATH="$CUDNN:${LD_LIBRARY_PATH:-}"; echo "cuDNN: $CUDNN"
else
  echo "WARNING: cuDNN not found — set LD_LIBRARY_PATH if training/eval fails." >&2
fi

mkdir -p logs
LOG="logs/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1
T0=$SECONDS
stage(){ echo; echo "===== $1 =====  $(date '+%F %T')"; S=$SECONDS; }
endst(){ echo "----- $1 done in $((SECONDS-S))s -----"; }

echo "########## 06 · training & evaluation ##########"
echo "base: $BASE   start: $(date)"

stage "download · hybrid dataset from the Hub"
python download_data.py
endst download

stage "train · full fine-tune of $BASE on the train split (~1 h on a 4090)"
python train_hybrid.py --base "$BASE" --full --out "$OUT"
endst train

stage "eval · zero-shot baseline (test + gold)"
python eval_hybrid.py --model "$BASE" --tag zeroshot
endst "eval zeroshot"

stage "eval · fine-tuned (test + gold)"
python eval_hybrid.py --model "$OUT" --tag finetuned
endst "eval finetuned"

stage "analysis · per-clip test error CSV (zero-shot vs fine-tuned)"
python gen_error_csv.py
endst analysis

TOT=$((SECONDS-T0))
echo
echo "########## COMPLETE in $((TOT/60))m $((TOT%60))s ##########"
echo "model    -> $OUT"
echo "results  -> logs/eval_results.json   (test + gold WER/CER)"
echo "analysis -> analysis/test_error_analysis.csv"
echo "log      -> $LOG"
