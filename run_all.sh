#!/usr/bin/env bash
# Build the hybrid (best-of-both) dataset end-to-end. Edit the two paths in config.py first.
# Fail-fast: each stage runs only if the previous succeeded.
set -euo pipefail
cd "$(dirname "$0")"

# faster-whisper / stable-ts need cuDNN on the library path (nvidia.cudnn is a namespace pkg)
CUDNN=$(python -c "import os,nvidia.cudnn as c;print(os.path.join(list(c.__path__)[0],'lib'))" 2>/dev/null || true)
if [ -n "${CUDNN:-}" ] && [ -e "$CUDNN/libcudnn_ops.so.9" ]; then
  export LD_LIBRARY_PATH="$CUDNN:${LD_LIBRARY_PATH:-}"; echo "cuDNN: $CUDNN"
else
  echo "WARNING: cuDNN not found — long-file MMS anchoring + Whisper align may fail. Set LD_LIBRARY_PATH." >&2
fi

mkdir -p logs
LOG="logs/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1
T0=$SECONDS
stage(){ echo; echo "===== $1 =====  $(date '+%F %T')"; S=$SECONDS; }
endst(){ echo "----- $1 done in $((SECONDS-S))s -----"; }

echo "########## hybrid (best-of-both) dataset pipeline ##########"
echo "start: $(date)"

stage "01 · text extraction (PDF -> cleaned JSON)"
python 01_text_extraction/clean_transcripts.py
endst 01

# MMS alignment for all hearings. Files listed in config.START_PHRASE are auto-trimmed to
# their real audio start (un-spoken [NO LIVE FEED] preamble dropped) — no per-file flags needed.
stage "02 · MMS/CTC alignment  (start-phrase auto-applied from config.START_PHRASE)"
python 02_mms_alignment/align_mms.py
endst 02

stage "03a · Whisper large-v3 forced alignment"
python 03_whisper_alignment/align_whisper.py
endst 03a

stage "03b · Whisper end-padding (capped at next sentence)"
python 03_whisper_alignment/pad_whisper.py
endst 03b

stage "04 · best-of-both  (whisper-medium CER judge -> keep lower-CER boundary)"
python 04_best_of_both/best_of_both.py
endst 04

stage "05 · build dataset  (drop min_cer>50 + silence clean + chunk <=28s + by-case split)"
python 05_build_dataset/build_dataset.py
endst 05

stage "05b · post-chunk CER filter  (re-judge each chunk, drop test CER>50, flag `chunked`)"
python 05_build_dataset/postchunk_filter.py --splits test
endst 05b

TOT=$((SECONDS-T0))
echo
echo "########## COMPLETE in $((TOT/60))m $((TOT%60))s ##########"
echo "dataset -> outputs/dataset/{train,val,test}.json  +  outputs/clips/metadata.csv (HF audiofolder)"
echo "log     -> $LOG"
